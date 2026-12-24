// A kernel that keeps so many numbers at once that Apple's compiler prefers blocks with fewer threads than CUDA allows.
#include <cuda_runtime.h>
#include <cstdio>

constexpr int THREADS = 1024, KEPT = 96;

__host__ __device__ inline unsigned int busy(unsigned int seed) {
    unsigned int kept[KEPT];
    for (int i = 0; i < KEPT; i++) kept[i] = seed * (2 * i + 1) + i;
    for (int round = 0; round < 8; round++)
        for (int i = 0; i < KEPT; i++) kept[i] = kept[i] * 1664525 + (kept[(i + 37) % KEPT] ^ kept[(i + round) % KEPT]);
    unsigned int sum = 0;
    for (int i = 0; i < KEPT; i++) sum = sum * 31 + kept[i];
    return sum;
}
__global__ void large(unsigned int* out) {
    __shared__ unsigned int neighbours[THREADS];
    neighbours[threadIdx.x] = busy(blockIdx.x * THREADS + threadIdx.x);
    __syncthreads();
    out[blockIdx.x * THREADS + threadIdx.x] = neighbours[threadIdx.x] + neighbours[THREADS - 1 - threadIdx.x];
}

int main() {
    const int blocks = 4, count = blocks * THREADS;
    static unsigned int out[count];
    unsigned int* gpu;
    int wrong = 0;
    cudaMalloc(&gpu, sizeof out);
    large<<<blocks, THREADS>>>(gpu);
    cudaMemcpy(out, gpu, sizeof out, cudaMemcpyDeviceToHost);
    for (int i = 0; i < count; i++) wrong += out[i] != busy(i) + busy(i / THREADS * THREADS + THREADS - 1 - i % THREADS);
    const cudaError_t error = cudaGetLastError();
    std::printf("large_block: %d wrong, %s\n", wrong, cudaGetErrorString(error));
    return wrong || error;
}
