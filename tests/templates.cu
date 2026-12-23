// Template kernels, kernels in namespaces, reference variables and unnamed parameters.
#include <cuda.h>
#include <cstdio>

enum class Mode { Add, Multiply };
struct Pair { int a; float b; };

template <typename T, int N, Mode mode = Mode::Add>
__global__ void combine(T* out, const T* in, T value) {
    __shared__ T block[N];
    const int t = threadIdx.x;
    block[t] = in[t];
    __syncthreads();
    const T& other = block[(t + 1) % N];
    T& target = out[t];
    target = mode == Mode::Add ? other + value : other * value;
}
template <class T>
__global__ void copy(T* out, const T* in, int) { out[blockIdx.x] = in[blockIdx.x]; }

namespace one { __global__ void number(int* out) { out[0] = 1; } }
namespace two {
namespace inner { template <typename T> __global__ void number(T* out) { out[1] = T(2.5f); } }
__global__ void number(int* out) { out[2] = 3; }
}

int main() {
    int wrong = 0;
    float floats[8], *f;
    unsigned int whole[4], *u;
    Pair pairs[2] = {{1, 2.5f}, {3, 4.5f}}, *p;
    int numbers[3], *n;
    for (int i = 0; i < 8; ++i) floats[i] = i * 0.5f;
    for (int i = 0; i < 4; ++i) whole[i] = 4000000000u + i;
    cudaMalloc(&f, 2 * sizeof floats), cudaMalloc(&u, 2 * sizeof whole), cudaMalloc(&p, 2 * sizeof pairs), cudaMalloc(&n, sizeof numbers);
    cudaMemcpy(f + 8, floats, sizeof floats, cudaMemcpyHostToDevice);
    cudaMemcpy(u + 4, whole, sizeof whole, cudaMemcpyHostToDevice);
    cudaMemcpy(p + 2, pairs, sizeof pairs, cudaMemcpyHostToDevice);
    combine<float, 8, Mode::Multiply><<<1, 8>>>(f, f + 8, 3.0f);
    combine<unsigned int, 4> <<<1, 4>>> (u, u + 4, 7u);
    copy<<<2, 1>>>(p, p + 2, 0);  // The type comes from the arguments.
    one::number<<<1, 1>>>(n);
    two::inner::number<int><<<1, 1>>>(n);
    two::number<<<1, 1>>>(n);
    cudaMemcpy(floats, f, sizeof floats, cudaMemcpyDeviceToHost);
    cudaMemcpy(whole, u, sizeof whole, cudaMemcpyDeviceToHost);
    pairs[0].a = pairs[1].a = 0;
    cudaMemcpy(pairs, p, sizeof pairs, cudaMemcpyDeviceToHost);
    cudaMemcpy(numbers, n, sizeof numbers, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 8; ++i) wrong += floats[i] != (i + 1) % 8 * 0.5f * 3.0f;
    for (unsigned i = 0; i < 4; ++i) wrong += whole[i] != 4000000000u + (i + 1) % 4 + 7u;
    wrong += pairs[0].a != 1 || pairs[0].b != 2.5f || pairs[1].a != 3 || pairs[1].b != 4.5f;
    wrong += numbers[0] != 1 || numbers[1] != 2 || numbers[2] != 3;
    const cudaError_t error = cudaGetLastError();
    std::printf("templates: %d wrong, %s\n", wrong, cudaGetErrorString(error));
    return wrong || error;
}
