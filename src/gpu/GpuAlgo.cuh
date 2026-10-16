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

} // namespace GpuAlgo
