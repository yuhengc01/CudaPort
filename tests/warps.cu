// Threads that exchange values within a warp, and atomics that Apple GPUs do not have.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

struct Big { double a; int b; };

__device__ int warp_sum(int value) {
    for (int by = 16; by; by /= 2) value += __shfl_down_sync(0xffffffff, value, by);
    return value;
}
__global__ __launch_bounds__(256) void exchange(int* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % warpSize;
    int* mine = out + 12 * i;
    mine[0] = __shfl_sync(~0u, i, 5);
    mine[1] = __shfl_xor_sync(~0u, i, 3);
    mine[2] = __shfl_up_sync(~0u, i, 2);
    mine[3] = __shfl_down_sync(~0u, i, 2);
    mine[4] = __shfl_sync(~0u, i, 3, 8);
    mine[5] = warp_sum(i);
    mine[6] = __ballot_sync(~0u, lane % 3 == 0);
    mine[7] = __any_sync(~0u, lane == 7) + 2 * __all_sync(~0u, lane < 32) + 4 * __all_sync(~0u, lane != 9) + 8 * __all_sync(1, lane == 0);
    Big big = {i * 0.5, i};
    big = __shfl_xor_sync(~0u, big, 1);
    mine[8] = big.a * 2 + big.b;
    mine[9] = __popc(i) + 100 * __clz(i) + 10000 * __ffs(i);
    mine[10] = __brev(i) >> 20;
    mine[11] = __byte_perm(0x33221100, 0x77665544, 0x0716);
}
__global__ void together(double* sum, unsigned long long* total, float* most, unsigned int* around, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    atomicAdd(sum, 0.25 * i);
    atomicAdd(&sum[1 + i % 7], 1.0);
    atomicAdd(total, 3000000000ull + i);
    atomicMax(most, float(i * 7919 % count));
    atomicInc(around, 9);
}

int main(int arguments, char** argument) {
    const int blocks = 5, threads = 256, count = arguments > 1 ? std::atoi(argument[1]) : 100000;
    static int out[blocks * threads * 12];
    int* gpu_out;
    int wrong = 0;
    cudaMalloc(&gpu_out, sizeof out);
    exchange<<<blocks, threads>>>(gpu_out);
    cudaMemcpy(out, gpu_out, sizeof out, cudaMemcpyDeviceToHost);
    for (int i = 0; i < blocks * threads; ++i) {
        const int* mine = out + 12 * i;
        const int lane = i % 32, warp = i - lane;
        wrong += mine[0] != warp + 5 || mine[1] != (i ^ 3) || mine[2] != (lane < 2 ? i : i - 2) || mine[3] != (lane > 29 ? i : i + 2);
        wrong += mine[4] != i / 8 * 8 + 3 || (lane == 0 && mine[5] != warp * 32 + 31 * 16);
        wrong += (unsigned)mine[6] != 0x49249249u || mine[7] != 1 + 2 + 8 || mine[8] != (i ^ 1) * 2;
        wrong += mine[9] != __builtin_popcount(i) + 100 * (i ? __builtin_clz(i) : 32) + 10000 * __builtin_ffs(i);
        wrong += mine[10] != int(__builtin_bitreverse32(i) >> 20) || mine[11] != 0x00771166;
    }
    struct Sums { double sum[8]; unsigned long long total; float most; unsigned int around; } s = {{}, 5, -1, 0}, *gpu;
    cudaMalloc(&gpu, sizeof s);
    cudaMemcpy(gpu, &s, sizeof s, cudaMemcpyHostToDevice);
    together<<<(count + 255) / 256, 256>>>(gpu->sum, &gpu->total, &gpu->most, &gpu->around, count);
    cudaMemcpy(&s, gpu, sizeof s, cudaMemcpyDeviceToHost);
    const double* sum = s.sum;
    wrong += sum[0] != 0.25 * count * (count - 1.0) / 2 || sum[1] != (count + 6) / 7 || sum[7] != count / 7;
    wrong += s.total != 5 + 3000000000ull * count + (unsigned long long)count * (count - 1) / 2;
    wrong += s.most != count - 1 || s.around != count % 10u;
    const cudaError_t error = cudaGetLastError();
    std::printf("warps: %d wrong, %s\n", wrong, cudaGetErrorString(error));
    return wrong || error;
}
