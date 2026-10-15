#include "GpuAlgo.cuh"
#include <cstdio>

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

namespace { // Anonymous namespace for hidden functions

__device__ double get_position(int carId, const double* pos, int n)
{
    if (carId < 0 || carId >= n)
        return INFINITY;

    return pos[carId];
}

__global__ void
bitonic_sort_kernel(int* cars, const double* pos, int n, int j, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n)
        return;

    int partner = i ^ j;

    // Each pair must be processed by exactly one thread.
    if (partner <= i || partner >= n)
        return;

    double pos_i = get_position(cars[i], pos, n);
    double pos_partner = get_position(cars[partner], pos, n);

    // when final stage (k == n) sorts the entire array ascending.
    bool ascending = ((i & k) == 0);

    bool swap;
    if (ascending) {
        swap = pos_i > pos_partner;
    } else {
        swap = pos_i < pos_partner;
    }

    if (swap) {
        int tmp = cars[i];
        cars[i] = cars[partner];
        cars[partner] = tmp;
    }
}

} // namespace

__global__ void GpuAlgo::update_car_x_v(const Arguments& args,
                                        const double* x,
                                        const double* v,
                                        const double* a,
                                        double* x_out,
                                        double* v_out,
                                        const double dt)
{
    int gid = blockDim.x * blockIdx.x + threadIdx.x;

    double velocity = v[gid];

    velocity += a[gid] * dt;

    if (velocity < 0.0) {
        velocity = 0.0;
    }

    x_out[gid] = x[gid] + velocity * dt;
    v_out[gid] = velocity;
}

__host__ void GpuAlgo::bitonic_sort(int* d_cars, const double* d_pos, int n)
{
    constexpr int THREADS = 256;
    int blocks = (n + THREADS - 1) / THREADS;

    // size of the bitonic sequence being constructed.
    for (int k = 2; k <= n; k *= 2) {

        // distance between the elements being compared.
        for (int j = k / 2; j > 0; j /= 2) {
            bitonic_sort_kernel<<<blocks, THREADS>>>(d_cars, d_pos, n, j, k);
        }
    }
}

__host__ bool GpuAlgo::cuda_bitonic_sort(const int* inCars,
                                         const double* inPos,
                                         int* outCars,
                                         int n)
{
    if (n <= 0 || inCars == nullptr || inPos == nullptr || outCars == nullptr) {
        return false;
    }

    // bitonic sort requires a power-of-two array size.
    unsigned long padded_n = 1;

    while (padded_n < n) {
        // avoid overflow
        if (padded_n > std::numeric_limits<long>::max() / 2)
            return false;

        padded_n <<= 1;
    }

    std::vector<int> h_cars(padded_n, -1);

    std::vector<double> h_pos(padded_n,
                              std::numeric_limits<double>::infinity());

    for (int i = 0; i < n; ++i) {
        h_cars[i] = inCars[i];
        h_pos[i] = inPos[i];
    }

    int* d_cars;
    double* d_pos;

    cudaCheck(
        cudaMalloc(reinterpret_cast<void**>(&d_cars), padded_n * sizeof(int)));
    cudaCheck(cudaMalloc(reinterpret_cast<void**>(&d_pos),
                         padded_n * sizeof(double)));

    // copy required memory
    cudaCheck(cudaMemcpy(
        d_cars, h_cars.data(), padded_n * sizeof(int), cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(d_pos,
                         h_pos.data(),
                         padded_n * sizeof(double),
                         cudaMemcpyHostToDevice));

    bitonic_sort(d_cars, d_pos, padded_n);
    cudaCheck(cudaDeviceSynchronize());

    cudaCheck(
        cudaMemcpy(outCars, d_cars, n * sizeof(int), cudaMemcpyDeviceToHost));

    // freeing
    cudaFree(d_cars);
    cudaFree(d_pos);

    return true;
}
