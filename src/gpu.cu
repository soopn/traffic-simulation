#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "CarState.hpp"
#include "Common.hpp"
#include "CsvWriter.hpp"
#include "GpuAlgo.cuh"

#define ALIGN 64

const char* OUT_FILE = "output.csv";
const uint64_t END_TIME = 1000;

// #define MERGESORT_IMPLEMENTATION
// #define HEAPSORT_IMPLEMENTATION
#define WRITE_TO_CSV

const int NUM_CARS = 150;
const int NUM_LANES = 4;

double timestamp = 0.0;
const double dt = 0.1;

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
void main_loop(GpuAlgo::GpuState& gpu);

int main(int argc, char* argv[])
{
    const Arguments args = parse_args(argc, argv);

    // For logging and visualising
    CsvWriter csv = CsvWriter(OUT_FILE);

    // initialise on host cus icba to write more cstyle arrays
    CarState cars = init_cars(args);
    std::vector<Lane> lanes(args.numLanes);
    init_prog_state(cars, lanes, args);

    // clang-format off
    #ifdef WRITE_TO_CSV
    write_car_data(csv, timestamp, lanes, cars, args);
    #endif // WRITE_TO_CSV
    // clang-format on

    // gpu variable allocation
    GpuAlgo::GpuState gpuState =
        GpuAlgo::initialise(args.numCars, args.numLanes);
    GpuAlgo::to_device(gpuState, cars);

    auto start = std::chrono::high_resolution_clock::now();

    while (timestamp < END_TIME) {
        main_loop(gpuState);

        // clang-format off
        #ifdef WRITE_TO_CSV

        // only necessary to copy back to host if we are writing output
        GpuAlgo::to_host(gpuState, cars, &lanes);
        write_car_data(csv, timestamp, lanes, cars, args);

        #endif // WRITE_TO_CSV
        // clang-format on
    }

    // make sure all queued kernels are done before stopping the clock
    cudaCheck(cudaDeviceSynchronize());

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;

    std::cout << "Runtime Loop Duration: " << duration.count() << " seconds"
              << std::endl;

    // final copy just to expose changes but unecessary
    GpuAlgo::to_host(gpuState, cars, &lanes);
    GpuAlgo::free(gpuState);

    // TODO: CarState is a mem leak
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

    cars.lane = static_cast<uint32_t*>(
        malloc(Common::round_to(args.numCars * sizeof(uint32_t), ALIGN)));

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

void main_loop(GpuAlgo::GpuState& gpu)
{
    GpuAlgo::decide_lane_changes(gpu);
    GpuAlgo::apply_lane_changes(gpu);
    GpuAlgo::sort_lanes(gpu);
    GpuAlgo::update_car_state(gpu, dt);

    timestamp += dt;
}
