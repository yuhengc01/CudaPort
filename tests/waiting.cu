// Blocks that wait for each other, as in some graph programs. This only works if a launch is not split into parts.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void chain(volatile int* done, int* gave_up) {
    if (threadIdx.x) return;
    const int next = blockIdx.x + 1, blocks = gridDim.x;
    for (int turns = 0; next < blocks && !done[next]; turns++) {
        if (turns < 5000000) continue;
        atomicAdd(gave_up, 1);
        break;
    }
    done[blockIdx.x] = 1;
}

int main() {
    const int blocks = 64;
    int *done, *gave_up, result = -1;
    cudaMalloc(&done, blocks * sizeof(int));
    cudaMalloc(&gave_up, sizeof(int));
    cudaMemset(done, 0, blocks * sizeof(int));
    cudaMemset(gave_up, 0, sizeof(int));
    chain<<<blocks, 32>>>(done, gave_up);
    cudaMemcpy(&result, gave_up, sizeof(int), cudaMemcpyDeviceToHost);
    std::printf("waiting: %d of %d blocks waited in vain, %s\n", result, blocks, cudaGetErrorString(cudaGetLastError()));
    return result != 0;
}
