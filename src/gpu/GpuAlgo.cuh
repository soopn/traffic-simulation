#pragma once
#include <cstdint>
#include <vector>

#include "CarState.hpp"

// declare once here for implementation and main use
#ifndef cudaCheck
#    define cudaCheck(expr)                                                    \
        do {                                                                   \
            cudaError_t e = (expr);                                            \
            if (e != cudaSuccess) {                                            \
                fprintf(stderr,                                                \
                        "CUDA error: %s (%s:%d)\n",                            \
                        cudaGetErrorString(e),                                 \
                        __FILE__,                                              \
                        __LINE__);                                             \
                abort();                                                       \
            }                                                                  \
        } while (false)
#endif

namespace GpuAlgo {

struct GpuState
{
    int numCars = 0;
    int numLanes = 0;

    // bitonic sort works in powers of 2
    int paddedCarsSize = 0;

    double* pos = nullptr;
    double* vel = nullptr;
    double* acc = nullptr;
    uint32_t* lane = nullptr;

    int* sortedIds = nullptr;
    int* laneOffsets = nullptr;
    LaneChange* changes = nullptr;
};

/**
 * @brief initialise all necesarry device side pointers from the initial program
 * state
 *
 * @note intended that after this point everything lives on the device side
 *
 * @param numCars fixed number of cars in the program
 * @param numLanes fixed number of lanes in the program
 * @return modifiable state containing all necessary device pointers
 */
GpuState initialise(int numCars, int numLanes);

/**
 * @brief free all device side pointers and allocations
 *
 * @param state current device state pointer
 */
void free(GpuState& state);

/**
 * @brief sends necesarry information from host side `cars` to device
 * side `state`
 *
 * @param state device state pointer
 * @param cars host pointer for program state
 */
void to_device(GpuState& state, const CarState& cars);

/**
 * @brief recalls the current program state in the GPU back onto the host in
 * `cars`
 *
 * @param state current state of the program on the device
 * @param cars host pointer for copied GPU state
 * @param lanes host pointer to the lanes array
 */
void to_host(const GpuState& state,
             CarState& cars,
             std::vector<Lane>* lanes = nullptr);

/**
 * @brief host side wrapper to deploy kernels for all cars to start deciding
 * lane changes, lane changes stored inplace in `state.changes`
 */
__host__ void decide_lane_changes(GpuState& state);

/**
 * @brief host side wrapper to apply lane changes from `state.changes`
 */
__host__ void apply_lane_changes(GpuState& state);

/**
 * @brief host side wrapper to sort lanes inplace (variable wise)
 * from `state.lane`
 */
__host__ void sort_lanes(GpuState& state);

/**
 * @brief host side wrapper that calls kernels to update all positions,
 velocities and accelerations within the program
 *
 * @note modifies `state.pos`, `state.vel`, `state.acc`
 *
 * @param state device side pointer for gpu program state
 * @param dt constant timestep of the program
 */
__host__ void update_car_state(GpuState& state, double dt);

// TODO: kernels may not need to be exposed?
__global__ void decide_lane_changes_kernel(const double* pos,
                                           const double* vel,
                                           const uint32_t* lane,
                                           const int* laneOffsets,
                                           const int* sortedIds,
                                           int numLanes,
                                           int numCars,
                                           LaneChange* out);

__global__ void apply_lane_changes_kernel(const LaneChange* changes,
                                          int numSlots,
                                          uint32_t* carLanes);

/**
 * @brief recompute the lane offesets after applying lane changes
 */
__global__ void compute_lane_offsets_kernel(const int* sortedIds,
                                            const uint32_t* lane,
                                            int numCars,
                                            int numLanes,
                                            int* laneOffsets);

__global__ void update_car_a(const int* sortedIds,
                             const int* laneOffsets,
                             const uint32_t* lane,
                             const double* pos,
                             const double* vel,
                             double* acc,
                             int numCars);

/**
 * @brief integrate velocity and position in place
 *
 * @param x device side pointer for all positions of all cars
 * @param v device side pointer for all velocities of all cars
 * @param a device side pointer for all accelerations of all cars
 * @param dt constant timestep of the program
 * @param numCars number of cars in the program
 */
__global__ void update_car_x_v(
    double* x, double* v, const double* a, const double dt, int numCars);

} // namespace GpuAlgo
