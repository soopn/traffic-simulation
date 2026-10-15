#include "Common.hpp"

namespace GpuAlgo {

__global__ void update_car_x_v(const Arguments& args,
                               const double* x,
                               const double* v,
                               const double* a,
                               double* x_out,
                               double* v_out,
                               const double dt);

} // namespace GpuAlgo
