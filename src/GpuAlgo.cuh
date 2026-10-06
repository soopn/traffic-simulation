#include "Common.hpp"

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

namespace GpuAlgos {

__global__ void update_car_x_v(const Arguments& args,
                               const double* x,
                               const double* v,
                               const double* a,
                               double* x_out,
                               double* v_out,
                               const double dt)
{
    // int tid = threadIdx.x;
    int gid = blockDim.x * blockIdx.x + threadIdx.x;

    double velocity = v[gid];

    velocity += a[gid] * dt;

    if (velocity < 0.0) {
        velocity = 0.0;
    }

    x_out[gid] = x[gid] + velocity * dt;
    v_out[gid] = velocity;
}

} // namespace GpuAlgos
