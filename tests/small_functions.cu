// Smaller parts of CUDA that programs use: complex numbers, functions with a version for one type, constants in sizes, ...
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <utility>

struct Larger {
    template <typename T, typename U> __device__ typename std::common_type<T, U>::type operator()(T&& a, U&& b) const {
        return std::forward<T>(a) > std::move(b) ? a : b;
    }
};
template <typename T> __device__ T next(T x);
template <> __device__ int next<int>(int x) { return x + 1; }
template <> __device__ float next<float>(float x) { return x + 0.5f; }
template <int N> __host__ __device__ constexpr int power(int x);
template <> __host__ __device__ constexpr int power<2>(int x) { return x * x; }

template <typename T> __device__ T sum_of_four(T value) {
    constexpr int GROUPS = 32 / 8;
    const int room = GROUPS + 1;
    __shared__ T values[room];
    if (threadIdx.x < GROUPS) values[threadIdx.x] = value;
    __syncthreads();
    T sum = 0;
    for (int i = 0; i < GROUPS; i++) sum += values[i];
    __syncthreads();
    return sum;
}

struct Results { cuFloatComplex single[3]; cuDoubleComplex precise[3]; float size; double precise_size; long long whole[8]; double scaled[4]; };

__global__ void small_functions(const cuFloatComplex* in, Results* out, const float* numbers, const double* precise) {
    const cuFloatComplex a = in[0], b = in[1];
    const cuDoubleComplex c = cuComplexFloatToDouble(a), d = cuComplexFloatToDouble(b);
    const int four = sum_of_four(int(threadIdx.x) + 1);
    if (threadIdx.x) return;
    Results r;
    r.single[0] = cuCmulf(a, b), r.single[1] = cuCdivf(a, b), r.single[2] = cuCsubf(cuConjf(a), b);
    r.precise[0] = cuCmul(c, d), r.precise[1] = cuCdiv(c, d), r.precise[2] = cuCadd(c, cuConj(d));
    r.size = cuCabsf(a), r.precise_size = cuCabs(c);
    float least = numbers[0], most = numbers[1];
    r.whole[0] = llrint(least) * 1000 + lroundf(most);
    r.whole[1] = llrint(precise[0]);  // More digits than a float has.
    r.whole[2] = (long long)Larger()(least, most) * 100 + next(3) + int(next(1.5f)) * 10;
    r.whole[3] = power<2>(9) + four * 1000;
    r.whole[4] = __vmaxs4(0x80017f05, 0x01028006);
    r.whole[5] = __dp4a(0x01ff0203, 0x02030405, 7);
    r.whole[6] = __dp4a(0x01ff0203u, 0x02030405u, 7u);
    r.whole[7] = (long long)nearbyint(least) + __ldcs(numbers + 1) * 2;
    int exponent;
    r.scaled[0] = ldexp(precise[0], 3), r.scaled[1] = frexp(-precise[0], &exponent);
    r.scaled[1] *= exponent;
    r.scaled[2] = modf(-precise[0], &r.scaled[3]);
    out[0] = r;
    __stcs(&out->size, r.size);
}

int main() {
    const cuFloatComplex in[2] = {make_cuFloatComplex(3, -4), make_cuFloatComplex(0.5f, 2)};
    const float numbers[2] = {2.5f, 7.5f};
    const double precise = 1234567890123.5;
    Results got, *out;
    cuFloatComplex* gpu_in;
    float* gpu_numbers;
    double* gpu_precise;
    cudaMalloc(&out, sizeof got); cudaMalloc(&gpu_in, sizeof in); cudaMalloc(&gpu_numbers, sizeof numbers); cudaMalloc(&gpu_precise, sizeof precise);
    cudaMemcpy(gpu_in, in, sizeof in, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_numbers, numbers, sizeof numbers, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_precise, &precise, sizeof precise, cudaMemcpyHostToDevice);
    small_functions<<<1, 32>>>(gpu_in, out, gpu_numbers, gpu_precise);
    cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost);
    int wrong = 0;
    const cuDoubleComplex c = cuComplexFloatToDouble(in[0]), d = cuComplexFloatToDouble(in[1]);
    const cuDoubleComplex want[6] = {cuCmul(c, d), cuCdiv(c, d), cuCsub(cuConj(c), d), cuCmul(c, d), cuCdiv(c, d), cuCadd(c, cuConj(d))};
    for (int i = 0; i < 6; i++) {
        const cuDoubleComplex found = i < 3 ? cuComplexFloatToDouble(got.single[i]) : got.precise[i - 3];
        if (cuCabs(cuCsub(found, want[i])) > (i < 3 ? 1e-6 : 1e-15) * 8) std::printf("FAIL: complex %d\n", i), wrong++;
    }
    if (fabs(cuCreal(want[1]) + 6.5 / 4.25) > 1e-15 || fabs(cuCimag(want[1]) + 8 / 4.25) > 1e-15) std::printf("FAIL: cuCdiv\n"), wrong++;
    if (fabsf(got.size - 5) > 1e-6f || fabs(got.precise_size - 5) > 1e-14) std::printf("FAIL: size\n"), wrong++;
    const long long whole[8] = {2008, 1234567890124, 724, 10081, 0x01027f06, 29, 797, 17};
    for (int i = 0; i < 8; i++)
        if (got.whole[i] != whole[i]) std::printf("FAIL: %d is %lld and not %lld\n", i, got.whole[i], whole[i]), wrong++;
    const double scaled[4] = {std::ldexp(precise, 3), std::ldexp(-precise, -41) * 41, -0.5, -1234567890123.0};
    for (int i = 0; i < 4; i++)
        if (got.scaled[i] != scaled[i]) std::printf("FAIL: scaled %d is %.17g and not %.17g\n", i, got.scaled[i], scaled[i]), wrong++;
    std::printf("small_functions: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong;
}
