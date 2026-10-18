#include "CarState.hpp"
#include "GpuAlgo.cuh"
#include "Model.hpp"
#include <cstdio>
#include <vector>

#define cudaCheck(expr)                                                        \
    do {                                                                       \
        cudaError_t e = (expr);                                                \
        if (e != cudaSuccess) {                                                \
            fprintf(stderr,                                                    \
                    "CUDA error: %s (%s:%d)\n",                                \
                    cudaGetErrorString(e),                                     \
                    __FILE__,                                                  \
                    __LINE__);                                                 \
            abort();                                                           \
        }                                                                      \
    } while (false)

namespace { // Anonymous namespace for hidden functions

__device__ __forceinline__ double model_desired_gap(double velocity,
                                                    double deltaVelocity)
{
    return MIN_GAP + velocity * MIN_TIME +
           (velocity * deltaVelocity) /
               (2 * std::sqrt(MAX_ACCELERATION * TARGET_DECELERATION));
}

__device__ __forceinline__ double
model_idm(double velocity, double deltaVelocity, double gap)
{
    double desiredGap = model_desired_gap(velocity, deltaVelocity);

    double vFree =
        MAX_ACCELERATION * (1 - pow(velocity / TARGET_VELOCITY, MODEL_EXP));
    double vInteraction = -MAX_ACCELERATION * pow(desiredGap / gap, 2.f);
    double result = vFree + vInteraction;

    return result;
}

__device__ __forceinline__ double
idm_acceleration(const double* pos, const double* vel, int vehicle, int leader)
{
    if (leader == -1) {
        return MAX_ACCELERATION *
               (1.0 - std::pow(vel[vehicle] / TARGET_VELOCITY, MODEL_EXP));
    }

    double gap = pos[leader] - pos[vehicle];
    double dv = vel[vehicle] - vel[leader];

    return model_idm(vel[vehicle], dv, gap);
}

__device__ __forceinline__ double
idm_acceleration(const CarState& cars, int vehicle, int leader)
{
    if (leader == -1) {
        return MAX_ACCELERATION *
               (1.0 -
                std::pow(cars.velocity[vehicle] / TARGET_VELOCITY, MODEL_EXP));
    }

    double gap = cars.position[leader] - cars.position[vehicle];
    double dv = cars.velocity[vehicle] - cars.velocity[leader];

    return model_idm(cars.velocity[vehicle], dv, gap);
}

__device__ __forceinline__ bool
mobil_safe(const CarState& cars, int vehicle, int newFollower)
{
    if (newFollower == -1)
        return true;

    double gap = cars.position[vehicle] - cars.position[newFollower];
    double dv = cars.velocity[newFollower] - cars.velocity[vehicle];
    double a = model_idm(cars.velocity[newFollower], dv, gap);

    return a > -SAFE_BRAKING;
}

__device__ __forceinline__ double mobil_gain(const CarState& cars,
                                             int vehicle,
                                             int oldLeader,
                                             int oldFollower,
                                             int newLeader,
                                             int newFollower)
{
    double a_old = idm_acceleration(cars, vehicle, oldLeader);
    double a_new = idm_acceleration(cars, vehicle, newLeader);

    double self_gain = a_new - a_old;
    double follower_effect = 0.0;

    if (newFollower != -1) {
        double before = idm_acceleration(cars, newFollower, newLeader);

        double after =
            model_idm(cars.velocity[newFollower],
                      cars.velocity[newFollower] - cars.velocity[vehicle],
                      cars.position[vehicle] - cars.position[newFollower]);

        follower_effect += after - before;
    }

    if (oldFollower != -1) {
        double before = idm_acceleration(cars, oldFollower, vehicle);
        double after = idm_acceleration(cars, oldFollower, oldLeader);

        follower_effect += after - before;
    }

    return self_gain + POLITENESS * follower_effect;
}

__device__ Neighbours target_neighbours(const int* laneVehicles,
                                        int begin,
                                        int end,
                                        const double* pos,
                                        double myPos)
{
    int lo = begin, hi = end;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (pos[laneVehicles[mid]] <= myPos)
            lo = mid + 1;
        else
            hi = mid;
    }
    Neighbours nb;
    nb.leader = (lo < end) ? laneVehicles[lo] : -1;
    nb.follower = (lo > begin) ? laneVehicles[lo - 1] : -1;
    return nb;
}

/**
 * @brief helper to get the position of the car basd on its ID
 * non-valid indexes (relative to the lane size n) are padded with INFINITY
 *
 * @param carId desired car id
 * @param pos array of all positions of vehicles in the program
 * @param n number of cars in the lane
 */
__device__ __forceinline__ double get_position(int car, const double* pos)
{
    return (car < 0) ? INFINITY : pos[car]; // #include <math_constants.h>
}

/**
 * @brief kernel to launch bitonic sort on pairs of elements in the array
 *
 * @param cars array of all car ids in the lane
 * @param pos array of all car positions in the program
 * @param number of cars in lane
 * @param j index to get the partnering pair
 * @param k index for the direction of this thread's bitonic sequence
 */

__global__ void
bitonic_sort_kernel(int* cars, const double* pos, int n, int j, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int partner = i ^ j;
    if (partner <= i || partner >= n)
        return;

    int ci = cars[i];
    int cp = cars[partner];
    double pi = get_position(ci, pos);
    double pp = get_position(cp, pos);

    bool ascending = ((i & k) == 0);
    bool swap = ascending ? (pi > pp) : (pi < pp);

    if (swap) {
        cars[i] = cp;
        cars[partner] = ci;
    }
}

} // namespace

/**
 * @brief kernel to update all the cars' states in the program
 *
 * @param x read only array of all car positions in the program
 * @param v read only array of all car velocities in the program
 * @param a read only array of all car accelerations in the program
 * @param x_out output array for the new updated positions of all cars
 * @param v_out output array for the new updated velocities of all cars
 * @param dt global change in time every timestep
 */
__global__ void GpuAlgo::update_car_x_v(const double* x,
                                        const double* v,
                                        const double* a,
                                        double* x_out,
                                        double* v_out,
                                        const double dt)
{
    int gid = blockDim.x * blockIdx.x + threadIdx.x;

    double velocity = v[gid];

    velocity += a[gid] * dt;

    if (velocity < 0.0) {
        velocity = 0.0;
    }

    x_out[gid] = x[gid] + velocity * dt;
    v_out[gid] = velocity;
}

__global__ void GpuAlgo::update_car_a(const int* lanes,
                                      const int* laneOffsets,
                                      const int* laneSizes,
                                      const double* pos,
                                      const double* vel,
                                      double* acc,
                                      int numLanes)
{
    int laneId = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (laneId >= numLanes || k >= laneSizes[laneId])
        return;

    int idx = laneOffsets[laneId] + k;
    int car = lanes[idx];

    int leader = (k + 1 < laneSizes[laneId]) ? lanes[idx + 1] : -1;

    acc[car] = idm_acceleration(pos, vel, car, leader);
}

__host__ void GpuAlgo::bitonic_sort(int* d_cars, const double* d_pos, int n)
{
    constexpr int THREADS = 256;
    int blocks = (n + THREADS - 1) / THREADS;

    // size of the bitonic sequence being constructed.
    for (int k = 2; k <= n; k *= 2) {

        // distance between the elements being compared.
        for (int j = k / 2; j > 0; j /= 2) {
            bitonic_sort_kernel<<<blocks, THREADS>>>(d_cars, d_pos, n, j, k);
        }
    }
}

/**
 * @brief helper to pad the input array and launch cuda kernels
 *
 * @param inCars array of all car ids in the lane
 * @param inPos array of all car positions in the program
 * @param output array to store sorted cars within lane
 * @param n lane size
 */
__host__ bool GpuAlgo::cuda_bitonic_sort(
    const int* inCars, const double* inPos, int total_cars, int* outCars, int n)
{
    if (n <= 0 || total_cars <= 0 || !inCars || !inPos || !outCars)
        return false;

    int padded_n = 1;
    while (padded_n < n) {
        if (padded_n > std::numeric_limits<int>::max() / 2)
            return false;
        padded_n <<= 1;
    }

    std::vector<int> h_cars(padded_n, -1); // -1 = padding sentinel
    std::copy(inCars, inCars + n, h_cars.begin());

    int* d_cars;
    double* d_pos;
    cudaCheck(cudaMalloc(&d_cars, padded_n * sizeof(int)));
    cudaCheck(cudaMalloc(&d_pos, total_cars * sizeof(double)));

    cudaCheck(cudaMemcpy(
        d_cars, h_cars.data(), padded_n * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(
        d_pos, inPos, total_cars * sizeof(double), cudaMemcpyHostToDevice));

    bitonic_sort(d_cars, d_pos, padded_n);

    cudaCheck(cudaDeviceSynchronize());

    cudaCheck(
        cudaMemcpy(outCars, d_cars, n * sizeof(int), cudaMemcpyDeviceToHost));

    cudaFree(d_cars);
    cudaFree(d_pos);
    return true;
}

__global__ void GpuAlgo::apply_lane_changes_kernel(
    const LaneChange* laneChanges, int numChanges, int* carLanes)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numChanges)
        return;

    const LaneChange change = laneChanges[t];

    // swap but lock on mutex for safety
    atomicCAS(&carLanes[change.vehicle], change.from, change.to);
}

// TODO: remove the copying boilerplate after we refactor the whole fucking
// thing to cstyle arrays
__host__ void GpuAlgo::apply_lane_changes(std::vector<LaneChange>& laneChanges,
                                          size_t numCars,
                                          std::vector<Lane>& lanes,
                                          CarState& cars)
{
    std::vector<int> carLane(numCars);

    for (size_t i = 0; i < numCars; ++i) {
        carLane[i] = static_cast<int>(cars.lane[i]);
    }

    int* d_carLane;
    LaneChange* d_laneChanges;

    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_carLane),
                         numCars * sizeof(int)));
    cudaCheck(cudaMemcpy(d_carLane,
                         carLane.data(),
                         numCars * sizeof(int),
                         cudaMemcpyHostToDevice));

    if (!laneChanges.empty()) {
        cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_laneChanges),
                             laneChanges.size() * sizeof(LaneChange)));

        cudaCheck(cudaMemcpy(d_laneChanges,
                             laneChanges.data(),
                             laneChanges.size() * sizeof(LaneChange),
                             cudaMemcpyHostToDevice));

        // TODO: could likely be a #define
        int threads = 256;
        int blocks =
            (static_cast<int>(laneChanges.size()) + threads - 1) / threads;

        GpuAlgo::apply_lane_changes_kernel<<<blocks, threads>>>(
            d_laneChanges, static_cast<int>(laneChanges.size()), d_carLane);
        cudaCheck(cudaDeviceSynchronize());
    }

    // copy updated lane assignments back
    cudaCheck(cudaMemcpy(carLane.data(),
                         d_carLane,
                         numCars * sizeof(int),
                         cudaMemcpyDeviceToHost));

    // copy all lane lookups back
    for (size_t i = 0; i < numCars; ++i) {
        cars.lane[i] = static_cast<uint8_t>(carLane[i]);
    }

    cudaFree(d_laneChanges);
    cudaFree(d_carLane);

    // update lanes back
    for (Lane& lane : lanes) {
        lane.vehicles.clear();
    }
    for (size_t vehicle = 0; vehicle < numCars; ++vehicle) {
        int laneId = carLane[vehicle];

        lanes[laneId].vehicles.push_back(static_cast<int>(vehicle));
    }
}
