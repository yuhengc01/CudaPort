// The "hello world" of GPU programming: add two lists of numbers.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__global__ void vector_add(const float* a, const float* b, float* sum, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        sum[i] = a[i] + b[i];
    }
}

int main() {
    const int count = 1000003;  // Not a multiple of the block size, on purpose.
    std::vector<float> a(count), b(count), sum(count);
    for (int i = 0; i < count; ++i) {
        a[i] = i * 0.25f;
        b[i] = 1000.0f / (i + 1);
    }

    const size_t bytes = count * sizeof(float);
    float *gpu_a, *gpu_b, *gpu_sum;
    cudaMalloc(&gpu_a, bytes);
    cudaMalloc(&gpu_b, bytes);
    cudaMalloc(&gpu_sum, bytes);
    cudaMemcpy(gpu_a, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_b, b.data(), bytes, cudaMemcpyHostToDevice);
    vector_add<<<(count + 255) / 256, 256>>>(gpu_a, gpu_b, gpu_sum, count);
    cudaMemcpy(sum.data(), gpu_sum, bytes, cudaMemcpyDeviceToHost);
    cudaFree(gpu_a);
    cudaFree(gpu_b);
    cudaFree(gpu_sum);

    int wrong = 0;
    for (int i = 0; i < count; ++i) wrong += sum[i] != a[i] + b[i];
    const cudaError_t error = cudaGetLastError();
    std::printf("vector_add: %d numbers, %d wrong, %s\n", count, wrong, cudaGetErrorString(error));
    return wrong || error;
}
