// Blocks that wait for each other, as in some graph programs: a launch must not be split, and volatile must show new values.
#include <cuda_runtime.h>
#include <cstdio>

const int patience = 5000000;

__global__ void chain(volatile int* done, int* gave_up) {
    if (threadIdx.x) return;
    const int next = blockIdx.x + 1, blocks = gridDim.x;
    for (int turns = 0; next < blocks && done[next] == 0; turns++) {
        if (turns < patience) continue;
        atomicAdd(gave_up, 1);
        break;
    }
    done[blockIdx.x] = 1;
}

// The same with the other usual ways to write it.
__device__ int look(const int* from) { return *((volatile int*)from); }
__device__ int look_again(int* from) {
    const volatile int *fresh = from;
    const int value = *fresh;
    return value;
}
__device__ void put(int* to, int value) { if (value) *(volatile int*)to = value; }
__global__ void other_chain(int* done, int* gave_up) {
    if (threadIdx.x) return;
    const int next = blockIdx.x + 1, blocks = gridDim.x;
    int turns = 0;
    while (next < blocks && !look(&done[next]) && !look_again(done + next) && ++turns < patience) {}
    if (turns >= patience) atomicAdd(gave_up, 1);
    volatile int* mine = done + blockIdx.x;
    if (blockIdx.x % 2) put(done + blockIdx.x, 1);
    else mine[0] |= 1;
}

int main() {
    const int blocks = 64;
    int *done, *gave_up, result[2] = {-1, -1};
    cudaMalloc(&done, blocks * sizeof(int));
    cudaMalloc(&gave_up, sizeof result);
    cudaMemset(gave_up, 0, sizeof result);
    cudaMemset(done, 0, blocks * sizeof(int));
    chain<<<blocks, 32>>>(done, gave_up);
    cudaMemset(done, 0, blocks * sizeof(int));
    other_chain<<<blocks, 32>>>(done, gave_up + 1);
    cudaMemcpy(result, gave_up, sizeof result, cudaMemcpyDeviceToHost);
    std::printf("waiting: %d and %d of %d blocks waited in vain, %s\n", result[0], result[1], blocks, cudaGetErrorString(cudaGetLastError()));
    return result[0] || result[1];
}
