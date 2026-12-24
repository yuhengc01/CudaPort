// Double precision, which Apple GPUs do not have: CudaPort calculates it with whole numbers.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#pragma clang fp contract(off)  // The CPU would otherwise round a * b + c only once.

#define THIRD (1.0 / 3.0)
const double OFFSET = 0.1;
const float SINGLE = 0.1;
struct Point { double x; float y; };

__host__ __device__ double mix(double a, double b) { return a * THIRD + b / (1 + a * a) - OFFSET; }

__global__ void exact(const double* a, const double* b, double* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    __shared__ double shared[64];
    shared[threadIdx.x] = a[i];
    __syncthreads();
    double x = shared[threadIdx.x], total = 0;
    total += x + b[i];
    total -= x * b[i];
    total *= 0.7;
    if (b[i] != 0) total /= b[i];
    out[i] = sqrt(fabs(total)) + mix(x, b[i]);
}
__global__ void inaccurate(const double* a, const double* b, double* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = exp(a[i]) + log(fabs(b[i])) + sin(a[i]) * cos(b[i]) + pow(fabs(a[i]), b[i]) + atan2(a[i], b[i]);
}
template <typename T> __global__ void scale(T* values, T by) { values[threadIdx.x] = values[threadIdx.x] * by + 0.1; }
__global__ void structs(Point* p, double3* v) {
    p[0].x += p[1].y;
    p[0].y = p[1].x * 0.1 + SINGLE;
    v[1] = make_double3(v[0].z, v[0].y + 1, (float)v[0].x);
}

int main() {
    const int count = 200000;
    std::vector<double> a(count), b(count), out(count);
    unsigned long long seed = 1;
    auto random = [&] { return double((seed = seed * 6364136223846793005ull + 1442695040888963407ull) >> 11) / 9007199254740992.0; };
    for (int i = 0; i < count; ++i) a[i] = random() * 20 - 10, b[i] = std::ldexp(random() - 0.5, i % 5);
    double *x, *y, *z, two[2] = {1.5, -2.25};
    cudaMalloc(&x, count * 8), cudaMalloc(&y, count * 8), cudaMalloc(&z, count * 8);
    cudaMemcpy(x, a.data(), count * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(y, b.data(), count * 8, cudaMemcpyHostToDevice);
    exact<<<count / 64 + 1, 64>>>(x, y, z, count);
    cudaMemcpy(out.data(), z, count * 8, cudaMemcpyDeviceToHost);
    int wrong = 0;
    for (int i = 0; i < count; ++i) {
        double total = a[i] + b[i];
        total -= a[i] * b[i];
        total *= 0.7;
        if (b[i] != 0) total /= b[i];
        const double want = std::sqrt(std::fabs(total)) + (a[i] * (1.0 / 3.0) + b[i] / (1 + a[i] * a[i]) - 0.1);
        wrong += std::memcmp(&want, &out[i], 8) != 0;  // The same to the last bit.
    }
    inaccurate<<<count / 64 + 1, 64>>>(x, y, z, count);
    cudaMemcpy(out.data(), z, count * 8, cudaMemcpyDeviceToHost);
    double worst = 0;
    for (int i = 0; i < count; ++i) {
        const double parts[] = {std::exp(a[i]), std::log(std::fabs(b[i])), std::sin(a[i]) * std::cos(b[i]),
                                std::pow(std::fabs(a[i]), b[i]), std::atan2(a[i], b[i])};
        double want = 0, size = 0;
        for (double p : parts) want += p, size += std::fabs(p);
        worst = std::fmax(worst, std::fabs(want - out[i]) / size);
    }
    wrong += !(worst < 1e-15);

    cudaMemcpy(x, two, 16, cudaMemcpyHostToDevice);
    scale<<<1, 2>>>(x, 3.0);
    cudaMemcpy(two, x, 16, cudaMemcpyDeviceToHost);
    wrong += two[0] != 1.5 * 3.0 + 0.1 || two[1] != -2.25 * 3.0 + 0.1;
    Point* p;
    double3* v;
    Point points[2] = {{1, 2}, {3, 0.3f}};
    double3 threes[2] = {{0.1, 0.2, 0.3}};
    cudaMalloc(&p, sizeof points), cudaMalloc(&v, sizeof threes);
    cudaMemcpy(p, points, sizeof points, cudaMemcpyHostToDevice), cudaMemcpy(v, threes, sizeof threes, cudaMemcpyHostToDevice);
    structs<<<1, 1>>>(p, v);
    cudaMemcpy(points, p, sizeof points, cudaMemcpyDeviceToHost), cudaMemcpy(threes, v, sizeof threes, cudaMemcpyDeviceToHost);
    wrong += points[0].x != 1 + (double)0.3f || points[0].y != (float)(3 * 0.1 + 0.1f);
    wrong += threes[1].x != 0.3 || threes[1].y != 1.2 || threes[1].z != (float)0.1;
    const cudaError_t error = cudaGetLastError();
    std::printf("double: %d numbers, %d wrong, largest error of the functions %.1e, %s\n", count, wrong, worst, cudaGetErrorString(error));
    return wrong || error;
}
