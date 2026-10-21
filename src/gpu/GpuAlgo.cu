#include "CarState.hpp"
#include "GpuAlgo.cuh"
#include "Model.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

constexpr double LANE_CHANGE_THRESHOLD = 0.2;
constexpr int BLOCK_THREADS = 256;

namespace { // Anonymous namespace for hidden functions

inline int blocks_for(int n)
{
    return (n + BLOCK_THREADS - 1) / BLOCK_THREADS;
}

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

__device__ __forceinline__ bool
mobil_safe(const double* pos, const double* vel, int vehicle, int newFollower)
{
    if (newFollower == -1)
        return true;

    double gap = pos[vehicle] - pos[newFollower];
    double dv = vel[newFollower] - vel[vehicle];
    double a = model_idm(vel[newFollower], dv, gap);

    return a > -SAFE_BRAKING;
}

__device__ __forceinline__ double mobil_gain(const double* pos,
                                             const double* vel,
                                             int vehicle,
                                             int oldLeader,
                                             int oldFollower,
                                             int newLeader,
                                             int newFollower)
{
    double a_old = idm_acceleration(pos, vel, vehicle, oldLeader);
    double a_new = idm_acceleration(pos, vel, vehicle, newLeader);

    double self_gain = a_new - a_old;
    double follower_effect = 0.0;

    if (newFollower != -1) {
        double before = idm_acceleration(pos, vel, newFollower, newLeader);

        double after = model_idm(vel[newFollower],
                                 vel[newFollower] - vel[vehicle],
                                 pos[vehicle] - pos[newFollower]);

        follower_effect += after - before;
    }

    if (oldFollower != -1) {
        double before = idm_acceleration(pos, vel, oldFollower, vehicle);
        double after = idm_acceleration(pos, vel, oldFollower, oldLeader);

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
 * @brief strict ordering used by the sort: (lane, position, id).
 * Padding sentinels (id < 0) are greater than everything so they stay at the
 * tail of the array. The id tie-break makes the order fully deterministic.
 */
__device__ __forceinline__ bool
key_less(int a, int b, const uint32_t* lane, const double* pos)
{
    if (a < 0)
        return false;
    if (b < 0)
        return true;

    uint32_t la = lane[a];
    uint32_t lb = lane[b];
    if (la != lb)
        return la < lb;

    double pa = pos[a];
    double pb = pos[b];
    if (pa != pb)
        return pa < pb;

    return a < b;
}

/**
 * @brief one compare-exchange stage of the bitonic sort
 *
 * @note requires that the array is padded to a power of 2
 *
 * @param ids padded array of all car ids, -1 vals are padded indices
 * @param lane lane of every car
 * @param pos position of every car
 * @param n padded length
 * @param j distance between the elements being compared
 * @param k size of the bitonic sequence being built
 */
__global__ void bitonic_sort_kernel(
    int* ids, const uint32_t* lane, const double* pos, int n, int j, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    int partner = i ^ j;
    if (partner <= i || partner >= n)
        return;

    int ci = ids[i];
    int cp = ids[partner];

    bool ascending = ((i & k) == 0);
    bool swap =
        ascending ? key_less(cp, ci, lane, pos) : key_less(ci, cp, lane, pos);

    if (swap) {
        ids[i] = cp;
        ids[partner] = ci;
    }
}

} // namespace

__global__ void GpuAlgo::update_car_x_v(
    double* x, double* v, const double* a, const double dt, int numCars)
{
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    if (gid >= numCars)
        return;

    double velocity = v[gid] + a[gid] * dt;

    if (velocity < 0.0) {
        velocity = 0.0;
    }

    x[gid] += velocity * dt;
    v[gid] = velocity;
}

__global__ void GpuAlgo::update_car_a(const int* sortedIds,
                                      const int* laneOffsets,
                                      const uint32_t* lane,
                                      const double* pos,
                                      const double* vel,
                                      double* acc,
                                      int numCars)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numCars)
        return;

    int car = sortedIds[tid];
    int laneEnd = laneOffsets[lane[car] + 1];

    int leader = (tid + 1 < laneEnd) ? sortedIds[tid + 1] : -1;

    acc[car] = idm_acceleration(pos, vel, car, leader);
}

__global__ void GpuAlgo::decide_lane_changes_kernel(const double* pos,
                                                    const double* vel,
                                                    const uint32_t* lane,
                                                    const int* laneOffsets,
                                                    const int* sortedIds,
                                                    int numLanes,
                                                    int numCars,
                                                    LaneChange* out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numCars)
        return;

    int vehicle = sortedIds[tid];
    int laneId = static_cast<int>(lane[vehicle]);
    int begin = laneOffsets[laneId];
    int end = laneOffsets[laneId + 1];

    Neighbours current;
    current.leader = (tid + 1 < end) ? sortedIds[tid + 1] : -1;
    current.follower = (tid - 1 >= begin) ? sortedIds[tid - 1] : -1;

    LaneChange result;
    result.vehicle = -1;
    result.from = 0;
    result.to = 0;

    for (int dir = -1; dir <= 1; dir += 2) {
        int targetLane = laneId + dir;
        if (targetLane < 0 || targetLane >= numLanes)
            continue;

        Neighbours target = target_neighbours(sortedIds,
                                              laneOffsets[targetLane],
                                              laneOffsets[targetLane + 1],
                                              pos,
                                              pos[vehicle]);

        if (!mobil_safe(pos, vel, vehicle, target.follower))
            continue;

        double gain = mobil_gain(pos,
                                 vel,
                                 vehicle,
                                 current.leader,
                                 current.follower,
                                 target.leader,
                                 target.follower);

        if (gain > LANE_CHANGE_THRESHOLD) {
            result.vehicle = vehicle;
            result.from = laneId;
            result.to = targetLane;

            // only the first decided lane change is taken
            break;
        }
    }

    out[tid] = result;
}

__global__ void GpuAlgo::apply_lane_changes_kernel(const LaneChange* changes,
                                                   int numSlots,
                                                   uint32_t* carLanes)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numSlots)
        return;

    const LaneChange change = changes[t];
    if (change.vehicle < 0)
        return;

    carLanes[change.vehicle] = static_cast<uint32_t>(change.to);
}

__global__ void GpuAlgo::compute_lane_offsets_kernel(const int* sortedIds,
                                                     const uint32_t* lane,
                                                     int numCars,
                                                     int numLanes,
                                                     int* laneOffsets)
{
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l > numLanes)
        return;

    int lo = 0, hi = numCars;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (static_cast<int>(lane[sortedIds[mid]]) < l)
            lo = mid + 1;
        else
            hi = mid;
    }
    laneOffsets[l] = lo;
}

GpuAlgo::GpuState GpuAlgo::initialise(int numCars, int numLanes)
{
    GpuState s;
    s.numCars = numCars;
    s.numLanes = numLanes;

    // padding for bitonic sort implementation
    s.paddedCarsSize = 1;
    while (s.paddedCarsSize < numCars)
        s.paddedCarsSize <<= 1;

    cudaCheck(cudaMalloc(&s.pos, numCars * sizeof(double)));
    cudaCheck(cudaMalloc(&s.vel, numCars * sizeof(double)));
    cudaCheck(cudaMalloc(&s.acc, numCars * sizeof(double)));
    cudaCheck(cudaMalloc(&s.lane, numCars * sizeof(uint32_t)));

    cudaCheck(cudaMalloc(&s.sortedIds, s.paddedCarsSize * sizeof(int)));
    cudaCheck(cudaMalloc(&s.laneOffsets, (numLanes + 1) * sizeof(int)));
    cudaCheck(cudaMalloc(&s.changes, numCars * sizeof(LaneChange)));

    return s;
}

void GpuAlgo::free(GpuState& s)
{
    cudaFree(s.pos);
    cudaFree(s.vel);
    cudaFree(s.acc);
    cudaFree(s.lane);
    cudaFree(s.sortedIds);
    cudaFree(s.laneOffsets);
    cudaFree(s.changes);
}

__host__ void GpuAlgo::to_device(GpuState& s, const CarState& cars)
{
    const size_t n = s.numCars;

    cudaCheck(cudaMemcpy(
        s.pos, cars.position, n * sizeof(double), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(
        s.vel, cars.velocity, n * sizeof(double), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(
        s.acc, cars.acceleration, n * sizeof(double), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(
        s.lane, cars.lane, n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // pad out to power of 2 but fill with -1 indices
    int* ids = static_cast<int*>(malloc(sizeof(int) * s.paddedCarsSize));
    memset(reinterpret_cast<void*>(ids), -1, s.paddedCarsSize * sizeof(int));
    for (int i = 0; i < s.numCars; ++i) {
        ids[i] = i;
    }

    cudaCheck(cudaMemcpy(s.sortedIds,
                         ids,
                         s.paddedCarsSize * sizeof(int),
                         cudaMemcpyHostToDevice));

    sort_lanes(s);

    // ensure synced before any kernels dispatched
    cudaCheck(cudaDeviceSynchronize());
}

__host__ void
GpuAlgo::to_host(const GpuState& s, CarState& cars, std::vector<Lane>* lanes)
{
    const size_t n = s.numCars;

    cudaCheck(cudaMemcpy(
        cars.position, s.pos, n * sizeof(double), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(
        cars.velocity, s.vel, n * sizeof(double), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(
        cars.acceleration, s.acc, n * sizeof(double), cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(
        cars.lane, s.lane, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (lanes) {
        std::vector<int> ids(s.numCars);
        std::vector<int> offsets(s.numLanes + 1);
        cudaCheck(cudaMemcpy(ids.data(),
                             s.sortedIds,
                             s.numCars * sizeof(int),
                             cudaMemcpyDeviceToHost));
        cudaCheck(cudaMemcpy(offsets.data(),
                             s.laneOffsets,
                             (s.numLanes + 1) * sizeof(int),
                             cudaMemcpyDeviceToHost));

        lanes->resize(s.numLanes);
        for (int l = 0; l < s.numLanes; ++l) {
            (*lanes)[l].vehicles.assign(ids.begin() + offsets[l],
                                        ids.begin() + offsets[l + 1]);
        }
    }
}

__host__ void GpuAlgo::decide_lane_changes(GpuState& s)
{
    decide_lane_changes_kernel<<<blocks_for(s.numCars), BLOCK_THREADS>>>(
        s.pos,
        s.vel,
        s.lane,
        s.laneOffsets,
        s.sortedIds,
        s.numLanes,
        s.numCars,
        s.changes);
}

__host__ void GpuAlgo::apply_lane_changes(GpuState& s)
{
    apply_lane_changes_kernel<<<blocks_for(s.numCars), BLOCK_THREADS>>>(
        s.changes, s.numCars, s.lane);
}

__host__ void GpuAlgo::sort_lanes(GpuState& s)
{
    const int n = s.paddedCarsSize;
    const int blocks = blocks_for(n);

    // size of the bitonic sequence being constructed
    for (int k = 2; k <= n; k *= 2) {
        // distance between the elements being compared
        for (int j = k / 2; j > 0; j /= 2) {
            bitonic_sort_kernel<<<blocks, BLOCK_THREADS>>>(
                s.sortedIds, s.lane, s.pos, n, j, k);
        }
    }

    compute_lane_offsets_kernel<<<blocks_for(s.numLanes + 1), BLOCK_THREADS>>>(
        s.sortedIds, s.lane, s.numCars, s.numLanes, s.laneOffsets);
}

__host__ void GpuAlgo::update_car_state(GpuState& s, double dt)
{
    update_car_a<<<blocks_for(s.numCars), BLOCK_THREADS>>>(
        s.sortedIds, s.laneOffsets, s.lane, s.pos, s.vel, s.acc, s.numCars);

    update_car_x_v<<<blocks_for(s.numCars), BLOCK_THREADS>>>(
        s.pos, s.vel, s.acc, dt, s.numCars);
}
