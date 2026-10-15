#include "Common.hpp"

namespace GpuAlgo {

__global__ void update_car_x_v(const Arguments& args,
                               const double* x,
                               const double* v,
                               const double* a,
                               double* x_out,
                               double* v_out,
                               const double dt);

__host__ void bitonic_sort(int* d_cars, const double* d_pos, int n);
bool cuda_bitonic_sort(const int* input_cars,
                       const double* input_pos,
                       int* output_cars,
                       int n);

} // namespace GpuAlgo
