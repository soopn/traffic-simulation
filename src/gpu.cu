#include <algorithm>
#include <cstddef>
#include <iostream>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
// #include <immintrin.h>

#include "CsvWriter.hpp"
#include "CarState.hpp"
#include "Common.hpp"
#include "Model.hpp"
#include "GpuAlgo.cuh"

#define ALIGN 64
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

const char* OUT_FILE = "output.csv";
const uint64_t END_TIME = 1000;

// #define MERGESORT_IMPLEMENTATION
// #define HEAPSORT_IMPLEMENTATION
#define WRITE_TO_CSV

const int NUM_CARS = 150;
const int NUM_LANES = 4;
const double LANE_CHANGE_THRESHOLD = 0.2;

double timestamp = 0.0;
const double dt = 0.1;

// const __m256d DT_VEC = _mm256_set1_pd(dt);
// const __m256d ZERO_VEC = _mm256_setzero_pd();

Arguments parse_args(int argc, char* argv[]);
CarState init_cars(const Arguments& args);
void init_prog_state(CarState& cars,
                     std::vector<Lane>& lanes,
                     const Arguments& args);
void write_car_data(CsvWriter& csv,
                    uint64_t timestamp,
                    const std::vector<Lane>& lanes,
                    const CarState& cars,
                    const Arguments& args);
void sort_lanes(std::vector<Lane>& lanes, const CarState& cars);
void decide_lane_changes(const Arguments& args,
                         CarState& cars,
                         std::vector<Lane>& lanes,
                         std::vector<LaneChange>& laneChanges);
void apply_lane_changes(const LaneChange& change,
                        std::vector<Lane>& lanes,
                        CarState& cars);
void update_car_state(const Arguments& args,
                      CarState& cars,
                      std::vector<Lane>& lanes,
                      double* d_pos,
                      double* d_vel,
                      double* d_acc,
                      double* d_pos_res,
                      double* d_vel_res,
                      dim3 blocksPerGrid,
                      dim3 threadsPerBlock);
void main_loop(const Arguments& args,
               CarState& cars,
               std::vector<Lane>& lanes,
               std::vector<LaneChange>& laneChanges,
               double* d_pos,
               double* d_vel,
               double* d_acc,
               double* d_pos_res,
               double* d_vel_res,
               dim3 blocksPerGrid,
               dim3 threadsPerBlock);

int main(int argc, char* argv[])
{
    const Arguments args = parse_args(argc, argv);

    // For logging and visualising
    CsvWriter csv = CsvWriter(OUT_FILE);

    CarState cars = init_cars(args);
    std::vector<LaneChange> laneChanges;
    std::vector<Lane> lanes(args.numLanes);

    init_prog_state(cars, lanes, args);

    // TODO: optimise this, update loop is only 1D
    dim3 threadsPerBlock(32, 32);
    dim3 blocksPerGrid(
        (args.numCars + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (args.numCars + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // clang-format off
    #ifdef WRITE_TO_CSV
	write_car_data(
		csv, timestamp, lanes, cars, args);
    #endif // WRITE_TO_CSV
    // clang-format on

    auto start = std::chrono::high_resolution_clock::now();

    // gpu memory
    double *d_pos, *d_vel, *d_acc, *d_pos_res, *d_vel_res;
    cudaCheck(cudaMalloc((void**)&d_pos, sizeof(*d_pos) * args.numCars));
    cudaCheck(cudaMalloc((void**)&d_vel, sizeof(*d_vel) * args.numCars));
    cudaCheck(cudaMalloc((void**)&d_acc, sizeof(*d_acc) * args.numCars));
    cudaCheck(
        cudaMalloc((void**)&d_pos_res, sizeof(*d_pos_res) * args.numCars));
    cudaCheck(
        cudaMalloc((void**)&d_vel_res, sizeof(*d_vel_res) * args.numCars));

    while (timestamp < END_TIME) {
        main_loop(args,
                  cars,
                  lanes,
                  laneChanges,
                  d_pos,
                  d_vel,
                  d_acc,
                  d_pos_res,
                  d_vel_res,
                  blocksPerGrid,
                  threadsPerBlock);

        // clang-format off
        #ifdef WRITE_TO_CSV
		write_car_data(
                csv, timestamp, lanes, cars, args);
        #endif // WRITE_TO_CSV
        // clang-format on
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;

    std::cout << "Runtime Loop Duration: " << duration.count() << " seconds"
              << std::endl;

    // freeing
    cudaFree(d_pos);
    cudaFree(d_vel);
    cudaFree(d_acc);
    cudaFree(d_pos_res);
    cudaFree(d_vel_res);

    return 0;
}

Arguments parse_args(int argc, char* argv[])
{
    Arguments args;
    if (argc == 1) {
        args.numLanes = NUM_LANES;
        args.numCars = NUM_CARS;
        args.maxTime = END_TIME;

    } else if (argc == 4) {
        args.numLanes = std::stoi(argv[1]);
        args.numCars = std::stoi(argv[2]);
        args.maxTime = std::stoi(argv[3]);

    } else
        exit(-1);

    return args;
}

CarState init_cars(const Arguments& args)
{
    CarState cars;

    cars.position = static_cast<double*>(aligned_alloc(
        ALIGN, Common::round_to(args.numCars * sizeof(double), ALIGN)));
    cars.velocity = static_cast<double*>(aligned_alloc(
        ALIGN, Common::round_to(args.numCars * sizeof(double), ALIGN)));
    cars.acceleration = static_cast<double*>(aligned_alloc(
        ALIGN, Common::round_to(args.numCars * sizeof(double), ALIGN)));

    cars.lane = static_cast<uint8_t*>(
        malloc(Common::round_to(args.numCars * sizeof(uint8_t), ALIGN)));

    for (int i = 0; i < args.numCars; ++i) {
        cars.position[i] = 100.0 * i;
        cars.velocity[i] = 20.0;
        cars.acceleration[i] = 0.0;
        cars.lane[i] = 0;
    }

    cars.velocity[args.numCars - 1] = 10.0;

    return cars;
}

void init_prog_state(CarState& cars,
                     std::vector<Lane>& lanes,
                     const Arguments& args)
{
    // place all cars in lane 0
    for (int i = 0; i < args.numCars; i++) {
        lanes[0].vehicles.push_back(i);
        cars.lane[i] = 0;
    }
}

void write_car_data(CsvWriter& csv,
                    uint64_t timestamp,
                    const std::vector<Lane>& lanes,
                    const CarState& cars,
                    const Arguments& args)
{
    for (int laneId = 0; laneId < args.numLanes; ++laneId) {
        const Lane& lane = lanes[laneId];

        for (size_t i = 0; i < lane.vehicles.size(); ++i) {
            int vehicle = lane.vehicles[i];

            csv.wl(timestamp,
                   laneId,
                   vehicle,
                   cars.velocity[vehicle],
                   cars.position[vehicle]);
        }
    }
}

bool bitonic_sort_lane(std::vector<int>& vehicles,
                       const double* positions,
                       size_t numCars)
{
    const int n = static_cast<int>(vehicles.size());

    if (n <= 1)
        return true;

    // TODO: use cstyle arrays instead
    std::vector<int> sorted_vehicles(n);

    if (!GpuAlgo::cuda_bitonic_sort(
            vehicles.data(), positions, numCars, sorted_vehicles.data(), n))
    {
        return false;
    }

    vehicles = std::move(sorted_vehicles);
    return true;
}

void sort_lanes(std::vector<Lane>& lanes, const CarState& cars)
{
    for (auto& lane : lanes) {
        if (lane.vehicles.size() > 1) {
            // clang-format off
            #ifdef MERGESORT_IMPLEMENTATION
			Common::merge_sort(lane.vehicles,
							   0,
							   static_cast<int>(lane.vehicles.size()) - 1,
							   cars);

            #elif defined(HEAPSORT_IMPLEMENTATION)
			Common::heap_sort(lane.vehicles, cars);

            #else
            std::sort(
                lane.vehicles.begin(), lane.vehicles.end(), [&](int a, int b) {
                    return cars.position[a] < cars.position[b]; });

            #endif
            // clang-format on
        }
    }
}

void decide_lane_changes(const Arguments& args,
                         CarState& cars,
                         std::vector<Lane>& lanes,
                         std::vector<LaneChange>& laneChanges)
{
    for (int laneId = 0; laneId < args.numLanes; ++laneId) {
        const Lane& lane = lanes[laneId];

        for (size_t k = 0; k < lane.vehicles.size(); ++k) {

            int vehicle = lane.vehicles[k];
            Neighbours current = Model::get_neighbours(lane, k);

            for (int dir : {-1, 1}) {

                int targetLane = laneId + dir;

                if (targetLane < 0 || targetLane >= args.numLanes)
                    continue;

                Neighbours target = Model::target_neighbours(
                    lanes[targetLane], cars, cars.position[vehicle]);

                if (!Model::mobil_safe(cars, vehicle, target.follower))
                    continue;

                double gain = Model::mobil_gain(cars,
                                                vehicle,
                                                current.leader,
                                                current.follower,
                                                target.leader,
                                                target.follower);

                if (gain > LANE_CHANGE_THRESHOLD) {
                    laneChanges.push_back({vehicle, laneId, targetLane});
                    break;
                }
            }
        }
    }
}

void apply_lane_changes(const LaneChange& change,
                        std::vector<Lane>& lanes,
                        CarState& cars)
{
    std::vector<int>& from = lanes[change.from].vehicles;
    std::vector<int>& to = lanes[change.to].vehicles;

    int idx = Common::find_vehicle(from, change.vehicle);
    if (idx != -1) {
        from.erase(from.begin() + idx);
        to.push_back(change.vehicle);

        cars.lane[change.vehicle] = change.to;
    }
}

void update_car_state(const Arguments& args,
                      CarState& cars,
                      std::vector<Lane>& lanes,
                      double* d_pos,
                      double* d_vel,
                      double* d_acc,
                      double* d_pos_res,
                      double* d_vel_res,
                      dim3 blocksPerGrid,
                      dim3 threadsPerBlock)
{
    // copy to device
    cudaCheck(cudaMemcpy(d_pos,
                         cars.position,
                         sizeof(double) * args.numCars,
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_vel,
                         cars.velocity,
                         sizeof(double) * args.numCars,
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_acc,
                         cars.acceleration,
                         sizeof(double) * args.numCars,
                         cudaMemcpyHostToDevice));

    // HACK: guaranteed that lanes contains all the cars in the program
    size_t allLanesSize = args.numCars;
    size_t numLanes = lanes.size();

    int* allLanes = static_cast<int*>(malloc(allLanesSize * sizeof(int)));
    int* laneOffsets = static_cast<int*>(malloc(numLanes * sizeof(int)));
    int* laneSizes = static_cast<int*>(malloc(numLanes * sizeof(int)));

    size_t offset = 0;
    for (size_t i = 0; i < numLanes; ++i) {

        size_t laneSize = lanes[i].vehicles.size();
        laneSizes[i] = laneSize;
        laneOffsets[i] = static_cast<int>(offset);

        // copy lane data into flattened array
        memcpy(allLanes + offset,
               lanes[i].vehicles.data(),
               laneSize * sizeof(int));

        offset += laneSize;
    }

    // device malloc and memcpy'ing
    int *d_laneOffsets, *d_lanes, *d_laneSizes;

    cudaCheck(cudaMalloc((void**)&d_lanes, allLanesSize * sizeof(int)));
    cudaCheck(cudaMalloc((void**)&d_laneOffsets, numLanes * sizeof(int)));
    cudaCheck(cudaMalloc((void**)&d_laneSizes, numLanes * sizeof(int)));

    cudaCheck(cudaMemcpy(
        d_lanes, allLanes, allLanesSize * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_laneSizes,
                         laneSizes,
                         numLanes * sizeof(int),
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_laneOffsets,
                         laneOffsets,
                         numLanes * sizeof(int),
                         cudaMemcpyHostToDevice));

    dim3 threads(256, 1);
    dim3 blocks((args.numCars + threads.x - 1) / threads.x, numLanes);

    GpuAlgo::update_car_a<<<blocks, threads>>>(
        d_lanes, d_laneOffsets, d_laneSizes, d_pos, d_vel, d_acc, numLanes);

    GpuAlgo::update_car_x_v<<<blocksPerGrid, threadsPerBlock>>>(
        d_pos, d_vel, d_acc, d_pos_res, d_vel_res, dt);

    cudaMemcpy(cars.position,
               d_pos_res,
               sizeof(*d_pos_res) * args.numCars,
               cudaMemcpyDeviceToHost);
    cudaMemcpy(cars.velocity,
               d_vel_res,
               sizeof(*d_vel_res) * args.numCars,
               cudaMemcpyDeviceToHost);
}

void main_loop(const Arguments& args,
               CarState& cars,
               std::vector<Lane>& lanes,
               std::vector<LaneChange>& laneChanges,
               double* d_pos,
               double* d_vel,
               double* d_acc,
               double* d_pos_res,
               double* d_vel_res,
               dim3 blocksPerGrid,
               dim3 threadsPerBlock)
{
    // TODO: find someway to remove you
    laneChanges.clear();

    // decide_lane_changes(args, cars, lanes, laneChanges);
    cudaCheck(cudaMemcpy(d_pos,
                         cars.position,
                         sizeof(double) * args.numCars,
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_vel,
                         cars.velocity,
                         sizeof(double) * args.numCars,
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_acc,
                         cars.acceleration,
                         sizeof(double) * args.numCars,
                         cudaMemcpyHostToDevice));

    std::vector<int> h_offsets;
    std::vector<int> h_vehicles;
    std::vector<LaneChange> h_slotChanges;

    if (h_offsets.empty()) {
        h_offsets.resize(args.numLanes + 1);
        h_vehicles.reserve(args.numCars);
        h_slotChanges.resize(args.numCars);
    }

    h_vehicles.clear();
    h_offsets[0] = 0;
    for (int l = 0; l < args.numLanes; ++l) {
        const std::vector<int>& v = lanes[l].vehicles;
        h_vehicles.insert(h_vehicles.end(), v.begin(), v.end());
        h_offsets[l + 1] = static_cast<int>(h_vehicles.size());
    }
    const int numSlots = static_cast<int>(h_vehicles.size());

    uint8_t* d_lane;
    int *d_laneOffsets, *d_laneVehicles;
    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_lane),
                         args.numCars * sizeof(int)));
    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_laneOffsets),
                         (args.numLanes + 1) * sizeof(int)));
    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_laneVehicles),
                         numSlots * sizeof(int)));
    cudaCheck(cudaMemcpy(d_lane,
                         cars.lane,
                         args.numCars * sizeof(uint8_t),
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_laneOffsets,
                         h_offsets.data(),
                         (args.numLanes + 1) * sizeof(int),
                         cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_laneVehicles,
                         h_vehicles.data(),
                         numSlots * sizeof(int),
                         cudaMemcpyHostToDevice));

    if (numSlots > 0) {
        const int threads = 256;
        const int blocks = (numSlots + threads - 1) / threads;

        LaneChange* d_slotChanges;
        cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_slotChanges),
                             numSlots * sizeof(LaneChange)));
        GpuAlgo::decide_lane_changes_kernel<<<blocks, threads>>>(d_pos,
                                                                 d_vel,
                                                                 d_acc,
                                                                 d_lane,
                                                                 d_laneOffsets,
                                                                 d_laneVehicles,
                                                                 args.numLanes,
                                                                 numSlots,
                                                                 args.numCars,
                                                                 d_slotChanges);

        cudaCheck(cudaDeviceSynchronize());
        cudaCheck(cudaMemcpy(h_slotChanges.data(),
                             d_slotChanges,
                             numSlots * sizeof(LaneChange),
                             cudaMemcpyDeviceToHost));

        for (int i = 0; i < numSlots; ++i) {

            if (h_slotChanges[i].vehicle >= 0) {
                laneChanges.push_back(h_slotChanges[i]);
            }
        }
        cudaFree(d_slotChanges);
    }

    cudaFree(d_lane);
    cudaFree(d_laneOffsets);
    cudaFree(d_laneVehicles);
    // devide_lane_changes_kernel<<<255,256>>>(d_pos,d_vel,d_acc,d_carLane,
    // d_laneOffsets, d_laneSizes, args.numLanes, args.);

    // for (const LaneChange& change : laneChanges) {
    //     apply_lane_changes(change, lanes, cars);
    // }
    GpuAlgo::apply_lane_changes(laneChanges, args.numCars, lanes, cars);

    // sort_lanes(lanes, cars);
    for (auto& lane : lanes) {
        if (lane.vehicles.size() <= 1) {
            continue;
        }

        if (!bitonic_sort_lane(lane.vehicles, cars.position, args.numCars)) {
            throw std::runtime_error("CUDA bitonic sort failed");
        }
    }

    update_car_state(args,
                     cars,
                     lanes,
                     d_pos,
                     d_vel,
                     d_acc,
                     d_pos_res,
                     d_vel_res,
                     blocksPerGrid,
                     threadsPerBlock);

    timestamp += dt;
}
