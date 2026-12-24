// Launches do not wait, but everything must still happen in the order it was written.
#include <cuda_runtime.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>

__global__ void step(int* to, const int* from, int count, int add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    int value = from[(i + 1) % count];  // Another thread's result from the step before.
    for (int j = 0; j < add % 50; j++) value = value * 3 + j;
    if (i < count) to[i] = value + add;
}

// Some tenths of a second. macOS stops work that takes several seconds, so many of these must not become one piece of work.
__global__ void heavy(unsigned int* sums, int turns) {
    unsigned int value = threadIdx.x;
    for (int i = 0; i < turns; i++) value = value * 1664525 + 1013904223;
    atomicAdd(&sums[threadIdx.x], value);
}

// Many seconds in all, which only works in parts. Every block writes down where it is.
__global__ void long_one(unsigned int* where, int turns) {
    unsigned int value = threadIdx.x;
    for (int i = 0; i < turns; i++) value = value * 1664525 + 1013904223;
    if (threadIdx.x == 255) where[blockIdx.y * gridDim.x + blockIdx.x] += value ^ (blockIdx.x * 1000 + blockIdx.y * 10 + gridDim.y);
}

// Blocks that run at the same time and take turns, so this small launch must stay whole.
__global__ void in_turn(int* turn, int* late) {
    if (threadIdx.x) return;
    for (int round = 0; round < 10; round++) {
        int waited = 0;
        while (atomicAdd(turn, 0) != round * int(gridDim.x) + int(blockIdx.x) && ++waited < 1000000) {}
        if (waited == 1000000) atomicAdd(late, 1);
        atomicAdd(turn, 1);
    }
}

int main() {
    const int count = 100000, steps = 300, blocks = (count + 255) / 256;
    static int cpu[2][count], result[count];
    int *a, *b;
    cudaMalloc(&a, count * sizeof(int));
    cudaMalloc(&b, count * sizeof(int));
    for (int i = 0; i < count; i++) cpu[0][i] = i;
    cudaMemcpy(a, cpu[0], count * sizeof(int), cudaMemcpyHostToDevice);
    long long sums = 0, expected_sums = 0;
    for (int s = 0; s < steps; s++) {
        int* extra;  // Freed while the GPU still needs it.
        cudaMalloc(&extra, count * sizeof(int));
        step<<<blocks, 256>>>(extra, a, count, s);
        if (s % 7 == 0) cudaMemset(extra + 10, 0x12, 1000 * sizeof(int));
        cudaMemcpy(b, extra, count * sizeof(int), cudaMemcpyDeviceToDevice);
        cudaMemset(extra, 0xff, count * sizeof(int));
        cudaFree(extra);
        thrust::transform(thrust::device, b, b + count, a, [s] __device__(int x) { return x ^ s; });
        if (s % 50 == 0) sums += thrust::reduce(thrust::device, a, a + count, 0);

        const int *from = cpu[s % 2];
        int *to = cpu[1 - s % 2], sum = 0;
        for (int i = 0; i < count; i++) {
            unsigned int value = from[(i + 1) % count];
            for (int j = 0; j < s % 50; j++) value = value * 3 + j;
            to[i] = s % 7 == 0 && i >= 10 && i < 1010 ? 0x12121212 ^ s : int(value + s) ^ s;
            sum = int(unsigned(sum) + unsigned(to[i]));
        }
        if (s % 50 == 0) expected_sums += sum;
    }
    const cudaError_t waited = cudaDeviceSynchronize();
    cudaMemcpy(result, a, count * sizeof(int), cudaMemcpyDeviceToHost);
    int wrong = sums != expected_sums;
    for (int i = 0; i < count; i++) wrong += result[i] != cpu[steps % 2][i];
    unsigned int *sums_of_all, found[256];
    const int launches = 40, turns = 50000, many = 4096;
    cudaMalloc(&sums_of_all, sizeof found);
    cudaMemset(sums_of_all, 0, sizeof found);
    for (int i = 0; i < launches; i++) heavy<<<many, 256>>>(sums_of_all, turns);
    cudaMemcpy(found, sums_of_all, sizeof found, cudaMemcpyDeviceToHost);
    for (unsigned int i = 0; i < 256; i++) {
        unsigned int value = i;
        for (int j = 0; j < turns; j++) value = value * 1664525 + 1013904223;
        wrong += found[i] != value * launches * many;
    }
    const dim3 grid(700, 9);
    const int long_turns = 1000000;
    unsigned int *where, last = 255;
    static unsigned int places[700 * 9];
    cudaMalloc(&where, sizeof places);
    cudaMemset(where, 0, sizeof places);
    long_one<<<grid, 256>>>(where, long_turns);
    cudaMemcpy(places, where, sizeof places, cudaMemcpyDeviceToHost);
    for (int i = 0; i < long_turns; i++) last = last * 1664525 + 1013904223;
    for (unsigned int i = 0; i < 700 * 9; i++) wrong += places[i] != (last ^ (i % 700 * 1000 + i / 700 * 10 + 9));
    int *turn, turns_and_late[2] = {0, 0};
    cudaMalloc(&turn, sizeof turns_and_late);
    cudaMemcpy(turn, turns_and_late, sizeof turns_and_late, cudaMemcpyHostToDevice);
    in_turn<<<8, 256>>>(turn, turn + 1);
    cudaMemcpy(turns_and_late, turn, sizeof turns_and_late, cudaMemcpyDeviceToHost);
    wrong += turns_and_late[0] != 80 || turns_and_late[1] != 0;
    const cudaError_t error = waited ? waited : cudaGetLastError();
    std::printf("queue: %d dependent steps, %d wrong, %s\n", steps, wrong, cudaGetErrorString(error));
    return wrong || error;
}
