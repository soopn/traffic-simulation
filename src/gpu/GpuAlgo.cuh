#include "CarState.hpp"
namespace GpuAlgo {

__global__ void update_car_x_v(const double* x,
                               const double* v,
                               const double* a,
                               double* x_out,
                               double* v_out,
                               const double dt);

__host__ void bitonic_sort(int* d_cars, const double* d_pos, int n);

__host__ bool cuda_bitonic_sort(const int* inCars,
                                const double* inPos,
                                int total_cars,
                                int* outCars,
                                int n);

__global__ void update_car_a(const int* lanes,
                             const int* laneOffsets,
                             const int* laneSizes,
                             const double* pos,
                             const double* vel,
                             double* acc,
                             int numLanes);

__global__ void apply_lane_changes_kernel(const LaneChange* laneChanges,
                                          int numChanges,
                                          int* carLanes);

__host__ void apply_lane_changes(std::vector<LaneChange>& laneChanges,
                                 size_t numCars,
                                 std::vector<Lane>& lanes,
                                 CarState& cars);

__global__ void decide_lane_changes_kernel(const double* pos,
                                           const double* vel,
                                           const double* acc,
                                           const uint32_t* lane,
                                           const int* laneOffsets,
                                           const int* laneSizes,
                                           int numLanes,
                                           int numSlots,
                                           int numCars,
                                           LaneChange* out);

__host__ void decide_lane_changes(CarState& cars,
                                  std::vector<Lane>& lanes,
                                  std::vector<LaneChange>& laneChanges,
                                  const double* d_pos,
                                  const double* d_vel,
                                  const double* d_acc,
                                  const int numCars,
                                  const int numLanes);

} // namespace GpuAlgo
