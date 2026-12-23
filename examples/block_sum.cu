// Threads in a block cooperate: each block sums its share using shared memory and barriers.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#define BLOCK 128

__global__ void block_sum(const int* values, int count, long long* sums) {
    __shared__ int partial[BLOCK];
    int me = threadIdx.x;
    int i = blockIdx.x * BLOCK + me;
    partial[me] = i < count ? values[i] : 0;
    __syncthreads();
    for (int half = BLOCK / 2; half > 0; half /= 2) {
        if (me < half) partial[me] += partial[me + half];
        __syncthreads();
    }
    if (me == 0) sums[blockIdx.x] = partial[0];
}

int main() {
    const int count = 500009, blocks = (count + BLOCK - 1) / BLOCK;
    std::vector<int> values(count);
    long long expected = 0, total = 0;
    for (int i = 0; i < count; ++i) {
        values[i] = (i * 7919) % 2001 - 1000;
        expected += values[i];
    }

    int* gpu_values;
    long long* gpu_sums;
    cudaMalloc(&gpu_values, count * sizeof(int));
    cudaMalloc(&gpu_sums, blocks * sizeof(long long));
    cudaMemcpy(gpu_values, values.data(), count * sizeof(int), cudaMemcpyHostToDevice);
    block_sum<<<blocks, BLOCK>>>(gpu_values, count, gpu_sums);
    std::vector<long long> sums(blocks);
    cudaMemcpy(sums.data(), gpu_sums, blocks * sizeof(long long), cudaMemcpyDeviceToHost);
    cudaFree(gpu_values);
    cudaFree(gpu_sums);

    for (long long sum : sums) total += sum;
    const cudaError_t error = cudaGetLastError();
    std::printf("block_sum: total %lld, expected %lld, %s\n", total, expected, cudaGetErrorString(error));
    return total != expected || error;
}
