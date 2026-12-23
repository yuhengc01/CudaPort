// 3D vectors, helper_math.h and device functions must give the CPU's answers, bit for bit where IEEE says so.
#include <cuda_runtime.h>
#include <helper_math.h>
#include <cstddef>
#include <cstring>
#include <vector>

struct Mixed { char tag; float3 position; float4 color; uchar4 pixel; short2 pair; int2 cell; };

struct Result {  // Ordered so that there are no unused bytes, which would differ.
    float4 color;
    float3 moved;
    float dotted;
    float3 crossed;
    float total;
    float3 limited;
    int product;
    float2 swapped;
    int3 cell;
    unsigned int layout[15];
};
static_assert(sizeof(Result) == 36 * 4);

template <typename T>
struct Scale {
    T factor;
    __host__ __device__ Scale(T factor) : factor(factor) {}
    __host__ __device__ float3 operator()(const float3& v) const { return v * factor; }
};

// Pointers and references to every kind of memory, a default argument, and a template.
__host__ __device__ void swap(float& a, float& b) { const float old = a; a = b; b = old; }
__host__ __device__ float sum(const float* values, int count = 4) {
    float total = 0.0f;
    for (int i = 0; i < count; i++) total += values[i];
    return total;
}
__host__ __device__ void add_to(float3* target, const float3& amount) { *target += amount; }
template <typename T>
__host__ __device__ T twice(const T& value) { return value + value; }
static inline __host__ __device__ auto cell_of(float3 p, float size) -> int3 { return make_int3(floorf(p / size)); }

__host__ __device__ void compute(const float3* a, const float3* b, int i, Result* out) {
    Result r;
    const float3 p = a[i], q = b[i];
    r.moved = p + 0.5f * q - p / 3.0f;
    add_to(&r.moved, twice(q));
    r.crossed = cross(p, q);
    r.limited = clamp(Scale<float>(2.0f)(p), -1.0f, 1.0f);
    r.color = make_float4(p, dot(p, q)) * 2.0f;
    r.cell = cell_of(p, 0.25f);
    r.swapped = make_float2(p.x, q.y);
    swap(r.swapped.x, r.swapped.y);
    r.dotted = dot(p, q);
    float local[4] = {p.x, p.y, q.z, 1.0f};
    r.total = sum(local) + sum(&a[i].x, 3);
    r.product = 0;
    const unsigned int layout[15] = {sizeof(float2), sizeof(float3), sizeof(float4), sizeof(char3), sizeof(ushort4),
        alignof(float2), alignof(float3), alignof(float4), alignof(uchar4), alignof(int2), alignof(short2), alignof(uint3),
        alignof(int4), sizeof(Mixed), alignof(Mixed)};
    for (int j = 0; j < 15; j++) r.layout[j] = layout[j];
    *out = r;
}

__global__ void vectors(const float3* a, const float3* b, Result* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    compute(a, b, i, &out[i]);
    out[i].product = __mul24(i - 5000 + 0x3000000, 3 - i);  // Uses the low 24 bits, with their sign.
}

// Threads that return before a barrier must not stop the others.
__global__ void block_totals(const float3* values, float3* totals, int count) {
    __shared__ float3 shared[64];
    const int i = blockIdx.x * 64 + threadIdx.x;
    if (threadIdx.x != 0 && i >= count) return;
    shared[threadIdx.x] = values[i];
    __syncthreads();
    if (threadIdx.x != 0) return;
    float3 total = make_float3(0.0f);
    for (int j = 0; j < 64 && i + j < count; j++) total += shared[j];
    totals[blockIdx.x] = total;
}

int main() {
    const int count = 10007, blocks = (count + 63) / 64;
    std::vector<float3> a(count), b(count), totals(blocks);
    for (int i = 0; i < count; i++) {
        a[i] = make_float3(i * 0.37f - 1000.0f, 5.0f - i * 0.011f, float(i % 17));
        b[i] = make_float3(float(i % 5) - 2.0f, i * 0.003f, -0.7f);
    }
    float3 *gpu_a, *gpu_b, *gpu_totals;
    Result* gpu_out;
    cudaMalloc(&gpu_a, count * sizeof(float3));
    cudaMalloc(&gpu_b, count * sizeof(float3));
    cudaMalloc(&gpu_out, count * sizeof(Result));
    cudaMalloc(&gpu_totals, blocks * sizeof(float3));
    cudaMemcpy(gpu_a, a.data(), count * sizeof(float3), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_b, b.data(), count * sizeof(float3), cudaMemcpyHostToDevice);
    vectors<<<blocks, 64>>>(gpu_a, gpu_b, gpu_out, count);
    block_totals<<<blocks, 64>>>(gpu_a, gpu_totals, count);
    std::vector<Result> out(count);
    cudaMemcpy(out.data(), gpu_out, count * sizeof(Result), cudaMemcpyDeviceToHost);
    cudaMemcpy(totals.data(), gpu_totals, blocks * sizeof(float3), cudaMemcpyDeviceToHost);

    int wrong = 0;
    for (int i = 0; i < count; i++) {
        Result expected;
        compute(a.data(), b.data(), i, &expected);
        expected.product = (i - 5000) * (3 - i);
        wrong += std::memcmp(&expected, &out[i], sizeof expected) != 0;
    }
    for (int i = 0; i < blocks; i++) {
        float3 expected = make_float3(0.0f);
        for (int j = i * 64; j < count && j < (i + 1) * 64; j++) expected += a[j];
        wrong += std::memcmp(&expected, &totals[i], sizeof expected) != 0;
    }
    const cudaError_t error = cudaGetLastError();
    std::printf("vectors: %d results, %d wrong, %s\n", count + blocks, wrong, cudaGetErrorString(error));
    return wrong || error;
}
