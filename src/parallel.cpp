#include <algorithm>
#include <cstddef>
#include <iostream>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>
#include <immintrin.h>
#include <omp.h>

#include "CsvWriter.hpp"
#include "CarState.hpp"
#include "Common.hpp"
#include "Model.hpp"

#define ALIGN 64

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

const __m256d DT_VEC = _mm256_set1_pd(dt);
const __m256d ZERO_VEC = _mm256_setzero_pd();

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
                      std::vector<Lane>& lanes);
void main_loop(const Arguments& args,
               CarState& cars,
               std::vector<Lane>& lanes,
               std::vector<LaneChange>& laneChanges);

int main(int argc, char* argv[])
{
    const Arguments args = parse_args(argc, argv);

    // For logging and visualising
    CsvWriter csv = CsvWriter(OUT_FILE);

    CarState cars = init_cars(args);
    std::vector<LaneChange> laneChanges;
    std::vector<Lane> lanes(args.numLanes);

    init_prog_state(cars, lanes, args);

    // clang-format off
    #ifdef WRITE_TO_CSV
	write_car_data(
		csv, timestamp, lanes, cars, args);
    #endif // WRITE_TO_CSV
    // clang-format on

    auto start = std::chrono::high_resolution_clock::now();
    while (timestamp < END_TIME) {
        main_loop(args, cars, lanes, laneChanges);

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

void sort_lanes(std::vector<Lane>& lanes, const CarState& cars)
{
#pragma omp parallel for
    for (size_t i = 0; i < lanes.size(); i++) {
        Lane& lane = lanes[i];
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
                    return cars.position[a] < cars.position[b]; 
                });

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
#pragma omp parallel for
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
                      std::vector<Lane>& lanes)
{
// calculate IDM acceleration
// INFO: omp overhead doesnt do well with n < 100 lanes
#pragma omp parallel for
    for (int laneId = 0; laneId < args.numLanes; ++laneId) {

        const Lane& lane = lanes[laneId];

        for (size_t k = 0; k < lane.vehicles.size(); ++k) {

            int vehicle = lane.vehicles[k];

            Neighbours neighbours = Model::get_neighbours(lane, k);

            cars.acceleration[vehicle] =
                Model::idm_acceleration(cars, vehicle, neighbours.leader);
        }
    }

    int end = args.numCars - (args.numCars % 4);
    // update velocities and positions
#pragma omp parallel for
    for (int i = 0; i < end; i += 4) {
        // load 4 doubles each
        __m256d acceleration = _mm256_load_pd(cars.acceleration + i);
        __m256d velocity = _mm256_load_pd(cars.velocity + i);
        __m256d position = _mm256_load_pd(cars.position + i);

        // cars.velocity += cars.acceleration * dt;
        velocity = _mm256_fmadd_pd(acceleration, DT_VEC, velocity);

        // if vel < 0 then vel = 0
        __m256d mask = _mm256_cmp_pd(velocity, ZERO_VEC, _CMP_GE_OQ);
        velocity = _mm256_and_pd(velocity, mask);
        position = _mm256_fmadd_pd(velocity, DT_VEC, position);

        // save back into vectors
        _mm256_store_pd(cars.velocity + i, velocity);
        _mm256_store_pd(cars.position + i, position);
    }

// remainder
#pragma omp parallel for
    for (int i = end; i < args.numCars; i++) {
        double velocity = cars.velocity[i];
        velocity += cars.acceleration[i] * dt;

        if (velocity < 0.0)
            velocity = 0.0;

        cars.velocity[i] = velocity;
        cars.position[i] += velocity * dt;
    }
}

void main_loop(const Arguments& args,
               CarState& cars,
               std::vector<Lane>& lanes,
               std::vector<LaneChange>& laneChanges)
{
    laneChanges.clear();

    decide_lane_changes(args, cars, lanes, laneChanges);

    // NOTE: cant naive omp, we need to mutex on lanes[from] and lanes[to]
    // #pragma omp parallel for
    // for (size_t i = 0; i < laneChanges.size(); i++) {
    // const LaneChange& change = laneChanges[i];
    for (const LaneChange& change : laneChanges) {
        apply_lane_changes(change, lanes, cars);
    }

    sort_lanes(lanes, cars);

    update_car_state(args, cars, lanes);

    timestamp += dt;
}
