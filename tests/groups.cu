// Cooperative groups, and __shared__ variables in functions, which Metal only allows in kernels.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <vector>
namespace cg = cooperative_groups;
const int BLOCKS = 5, THREADS = 128, WARPS = THREADS / 32;

template <typename T> __device__ T block_sum(cg::thread_block block, T value) {
    static __shared__ T warps[WARPS];
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    value = cg::reduce(warp, value, cg::plus<T>{});
    if (warp.thread_rank() == 0) warps[warp.meta_group_rank()] = value;
    cg::sync(block);
    T total = 0;
    for (int i = 0; i < WARPS; i++) total += warps[i];
    block.sync();
    return total;
}
__shared__ int everywhere[THREADS];
__device__ int neighbour() { return everywhere[(threadIdx.x + 1) % blockDim.x]; }
__device__ int twice(int value) {
    __shared__ int one[THREADS], other;
    one[threadIdx.x] = value;
    if (threadIdx.x == 0) other = 2;
    __syncthreads();
    return one[threadIdx.x] * other;
}

__constant__ int hundreds[2] = {100, 200};
struct Here {
    int by;
    __device__ Here(int by) : by(by) {}
    static __device__ int lane() { return threadIdx.x % 32; }
    __device__ int number(const int& more) const { return blockIdx.x * blockDim.x + lane() + this->first() + more * by; }
    __device__ int first() const { return threadIdx.x / 32 * 32; }
    __device__ int from_right() const;
    template <int By> __device__ int hundred() const { return hundreds[By]; }
    __device__ int sum() const { __shared__ int all[THREADS]; all[threadIdx.x] = by; __syncthreads(); return all[0] + all[1]; }
};
__device__ int Here::from_right() const { return __shfl_xor_sync(~0u, lane(), 31); }

__global__ void groups(const float* in, float* sums, long long* long_sums, int* others) {
    auto block = cg::this_thread_block();
    const int i = blockIdx.x * block.size() + block.thread_rank();
    sums[i] = block_sum(block, in[i]);
    long_sums[i] = block_sum(block, (long long)i << 32);
    everywhere[threadIdx.x] = i;
    block.sync();
    auto four = cg::tiled_partition<4>(block);
    others[i] = neighbour() + twice(i) + cg::reduce(four, i, cg::greater<int>()) + four.any(i % 8 == 0);
    const Here here(3);
    others[i] += here.number(2) - i - 6 + Here::lane() + here.from_right() - 31 + here.hundred<1>() - 200 + here.sum() - 6;
    if (i % 3 == 0) {
        auto together = cg::coalesced_threads();
        others[i] += 1000 * together.shfl(i, 1) + together.size() + together.thread_rank() + 100 * __popc(__ballot(i % 2 == 0));
    }
}

int main() {
    const int count = BLOCKS * THREADS;
    std::vector<float> in(count), sums(count);
    std::vector<long long> long_sums(count);
    std::vector<int> others(count);
    for (int i = 0; i < count; i++) in[i] = i % 17;
    float *gpu_in, *gpu_sums; long long* gpu_long; int* gpu_others;
    cudaMalloc(&gpu_in, count * 4); cudaMalloc(&gpu_sums, count * 4);
    cudaMalloc(&gpu_long, count * 8); cudaMalloc(&gpu_others, count * 4);
    cudaMemcpy(gpu_in, in.data(), count * 4, cudaMemcpyHostToDevice);
    groups<<<BLOCKS, THREADS>>>(gpu_in, gpu_sums, gpu_long, gpu_others);
    cudaMemcpy(sums.data(), gpu_sums, count * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(long_sums.data(), gpu_long, count * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(others.data(), gpu_others, count * 4, cudaMemcpyDeviceToHost);
    int wrong = 0;
    for (int i = 0; i < count; i++) {
        const int first = i / THREADS * THREADS, warp = i / 32 * 32;
        float sum = 0; long long long_sum = 0;
        for (int j = first; j < first + THREADS; j++) { sum += in[j]; long_sum += (long long)j << 32; }
        int other = first + (i - first + 1) % THREADS + 2 * i + i / 4 * 4 + 3 + (i / 4 % 2 == 0);
        if (i % 3 == 0) {
            const int lowest = (warp + 2) / 3 * 3;
            other += 1000 * (lowest + 3) + (warp + 31 - lowest) / 3 + 1 + (i - lowest) / 3 +
                100 * ((warp + 31 - (warp + 5) / 6 * 6) / 6 + 1);
        }
        if (sums[i] != sum || long_sums[i] != long_sum || others[i] != other) {
            if (++wrong <= 5) printf("%d: %g %lld %d, expected %g %lld %d\n", i, sums[i], long_sums[i], others[i], sum, long_sum, other);
        }
    }
    printf("groups: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong != 0;
}
