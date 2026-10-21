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

GpuState initialise(int numCars, int numLanes);

void free(GpuState& state);

void to_device(GpuState& state, const CarState& cars);

void to_host(const GpuState& state,
             CarState& cars,
             std::vector<Lane>* lanes = nullptr);

__host__ void decide_lane_changes(GpuState& state);

__host__ void apply_lane_changes(GpuState& state);

__host__ void sort_lanes(GpuState& state);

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

__global__ void update_car_x_v(
    double* x, double* v, const double* a, const double dt, int numCars);

} // namespace GpuAlgo
