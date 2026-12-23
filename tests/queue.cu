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
    const cudaError_t error = waited ? waited : cudaGetLastError();
    std::printf("queue: %d dependent steps, %d wrong, %s\n", steps, wrong, cudaGetErrorString(error));
    return wrong || error;
}
