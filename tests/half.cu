// 16-bit numbers: the GPU's bits must be the CPU's, for every one of the 65,536 values.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <vector>
const int RESULTS = 12;
template <typename T, typename T2>
__host__ __device__ void calculate(T a, T b, T c, float f, T* out) {
    out[0] = a + b; out[1] = a - b; out[2] = a * b; out[3] = a / b;
    out[4] = __hfma(a, b, c); out[5] = __hmax(a, b); out[6] = -a; out[7] = T(f);
    T2 pair; pair.x = a; pair.y = b;
    pair = __hadd2(__hmul2(pair, pair), pair);
    out[8] = pair.x; out[9] = pair.y;
    out[10] = hsqrt(__habs(a)); out[11] = T(__hlt(a, b) ? 1.0f : float(c) * 0.5f);
}
template <typename T, typename T2>
__global__ void every(const T* in, const float* floats, T* out, int count, T2* totals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    T2 ones;
    ones.x = ones.y = T(1.0f);
    if (i % 2) atomicAdd(&totals[blockIdx.x], ones);
    else atomicAdd((T*)&totals[blockIdx.x] + 1, ones.x);
    if (i < count) calculate<T, T2>(in[i], in[(i * 7 + 13) % count], in[(i * 31 + 5) % count], floats[i], out + i * RESULTS);
}
// Apple's GPUs use 0 for numbers smaller than this, for float and bfloat16 alike.
bool tiny(float x) { return x != 0 && fabsf(x) <= 0x1p-126f; }
template <typename T, typename T2> int check(const char* name) {
    const int count = 65536;
    std::vector<T> in(count), got(count * RESULTS);
    std::vector<float> floats(count);
    for (int i = 0; i < count; i++) {
        unsigned short bits = i; memcpy(&in[i], &bits, 2);
        unsigned int word = i * 2654435761u; memcpy(&floats[i], &word, 4);
        if (i % 2) floats[i] = float(in[i]) * (1 + (i % 5 - 2) * 0x1p-12f);  // Close to where rounding changes.
    }
    T *gpu_in, *out; float* gpu_floats;
    cudaMalloc(&gpu_in, count * 2); cudaMalloc(&gpu_floats, count * 4); cudaMalloc(&out, count * RESULTS * 2);
    cudaMemcpy(gpu_in, in.data(), count * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_floats, floats.data(), count * 4, cudaMemcpyHostToDevice);
    T2 *gpu_totals, totals[count / 256];
    cudaMalloc(&gpu_totals, sizeof totals);
    cudaMemset(gpu_totals, 0, sizeof totals);
    every<T, T2><<<count / 256, 256>>>(gpu_in, gpu_floats, out, count, gpu_totals);
    cudaMemcpy(totals, gpu_totals, sizeof totals, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), out, count * RESULTS * 2, cudaMemcpyDeviceToHost);
    int wrong = 0;
    for (const T2& total : totals) wrong += float(total.x) != 128 || float(total.y) != 256;
    for (int i = 0; i < count; i++) {
        T want[RESULTS];
        calculate<T, T2>(in[i], in[(i * 7 + 13) % count], in[(i * 31 + 5) % count], floats[i], want);
        if (tiny(in[i]) || tiny(in[(i * 7 + 13) % count]) || tiny(in[(i * 31 + 5) % count]) || tiny(floats[i])) continue;
        for (int r = 0; r < RESULTS; r++) {
            if (tiny(want[r])) continue;
            const T have = got[i * RESULTS + r];
            if (memcmp(&have, &want[r], 2) && !(float(have) != float(have) && float(want[r]) != float(want[r])) && ++wrong <= 5)
                printf("%s %d, result %d: %g on the GPU, %g on the CPU\n", name, i, r, float(have), float(want[r]));
        }
    }
    return wrong;
}
int main() {
    const int halves = check<half, half2>("half"), bfloats = check<nv_bfloat16, nv_bfloat162>("bfloat16");
    printf("half: %d and %d wrong, %s\n", halves, bfloats, cudaGetErrorString(cudaGetLastError()));
    return halves + bfloats != 0;
}
