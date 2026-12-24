// Memory that the CPU and GPU share, variables on the GPU, and dynamically sized __shared__ memory.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

__constant__ float weights[4] = {1, 2, 3, 4};
__constant__ int scale = 1;
__device__ int counter = 100;
__device__ int table[8];
#define THREAD (blockIdx.x * blockDim.x + threadIdx.x)

struct Node { int value; Node* next; };

__device__ int my_number() { return THREAD; }
__device__ int scaled(const int* p) { return *p * scale + my_number(); }  // Needs both, one of them through a call.
__device__ float total(const float* values, int count) {
    float sum = 0;
    for (int i = 0; i < count; ++i) sum += values[i];
    return sum;
}

__global__ void follow(Node* first, int* sum) {
    for (Node* node = first; node; node = node->next) *sum += node->value;
}
__global__ void variables(int* in, int* out, float* weight) {
    out[THREAD] = scaled(&in[THREAD]);
    atomicAdd(&counter, 1);
    table[threadIdx.x] = threadIdx.x * scale;
    if (threadIdx.x == 0) *weight = total(weights, 4);
}
__global__ void reverse(int* data) {
    extern __shared__ int copy[];
    copy[threadIdx.x] = data[THREAD];
    __syncthreads();
    data[THREAD] = copy[blockDim.x - 1 - threadIdx.x];
}

int main() {
    void* both;
    if (cudaMallocManaged(&both, 4)) return std::puts("memory: not tested, because this Mac cannot share memory"), 0;
    int wrong = 0;
    // A list whose links the CPU writes and the GPU follows: both must see the same addresses.
    Node* nodes;
    int* sum;
    cudaMallocManaged(&nodes, 1000 * sizeof(Node));
    cudaMallocHost(&sum, sizeof(int));
    for (int i = 0; i < 1000; ++i) nodes[i] = {i, i < 999 ? &nodes[i + 1] : nullptr};
    *sum = 5;
    follow<<<1, 1>>>(nodes, sum);
    cudaDeviceSynchronize();
    wrong += *sum != 5 + 999 * 500;

    int *in, *out, numbers[8], count, eight[8];
    float* weight;
    cudaMalloc(&in, 8 * sizeof(int)), cudaMallocManaged(&out, 8 * sizeof(int)), cudaMallocManaged(&weight, sizeof(float));
    for (int i = 0; i < 8; ++i) numbers[i] = i * i;
    cudaMemcpy(in, numbers, sizeof numbers, cudaMemcpyHostToDevice);
    variables<<<2, 4>>>(in, out, weight);
    cudaDeviceSynchronize();
    for (int i = 0; i < 8; ++i) wrong += out[i] != i * i + i;
    wrong += *weight != 10;
    const int three = 3;
    const float more[2] = {30, 40};
    cudaMemcpyToSymbol(scale, &three, sizeof three);
    cudaMemcpyToSymbol(weights, more, sizeof more, 2 * sizeof(float));
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    variables<<<dim3(2), 4, 0, stream>>>(in, out, weight);
    cudaMemcpyFromSymbol(&count, counter, sizeof count);
    cudaMemcpyFromSymbol(eight, table, sizeof eight);
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    for (int i = 0; i < 8; ++i) wrong += out[i] != i * i * 3 + i;
    wrong += *weight != 73 || count != 116 || eight[3] != 9 || eight[4] != 0;

    std::vector<int> many(1024);
    for (int i = 0; i < 1024; ++i) many[i] = i;
    int* data;
    cudaMalloc(&data, 4096);
    cudaMemcpy(data, many.data(), 4096, cudaMemcpyDefault);
    for (int block : {256, 64}) reverse<<<1024 / block, block, block * sizeof(int)>>>(data);
    cudaMemcpy(many.data(), data, 4096, cudaMemcpyDefault);
    for (int i = 0; i < 1024; ++i) wrong += many[i] != i / 256 * 256 + 255 - (i / 64 * 64 % 256 + 63 - i % 64);

    // Rows of 5 bytes, padded on the GPU.
    size_t pitch;
    char *rows, letters[] = "abcdefghijklmno", back[16] = {};
    cudaMallocPitch((void**)&rows, &pitch, 5, 3);
    cudaMemcpy2D(rows, pitch, letters, 5, 5, 3, cudaMemcpyHostToDevice);
    cudaMemset2D(rows + 1, pitch, '-', 2, 2);
    cudaMemcpy2D(back, 5, rows, pitch, 5, 3, cudaMemcpyDeviceToHost);
    wrong += std::string(back) != "a--def--ijklmno";

    cudaFree(nodes), cudaFreeHost(sum), cudaFree(out), cudaFree(weight);
    for (int i = 0; i < 200; ++i) {  // Shared memory is unmapped again.
        int* memory;
        cudaMallocManaged(&memory, 64 << 20);
        memory[(16 << 20) - 1] = i;
        cudaFree(memory);
    }
    wrong += cudaSetDevice(1) != cudaErrorInvalidDevice || cudaPeekAtLastError() != cudaErrorInvalidDevice ||
             cudaGetLastError() != cudaErrorInvalidDevice;
    reverse<<<1, 64, 40000>>>(data);  // More than a GPU has.
    wrong += cudaGetLastError() != cudaErrorInvalidConfiguration;
    const cudaError_t error = cudaGetLastError();
    std::printf("memory: %d wrong, %s\n", wrong, cudaGetErrorString(error));
    return wrong || error;
}
