#pragma once
// Complex numbers on the CPU and in kernels, with the names of CUDA's cuComplex.h but written independently.
#include "cuda_runtime.h"
#include "host_math.h"

typedef float2 cuFloatComplex;
typedef double2 cuDoubleComplex;
typedef cuFloatComplex cuComplex;

inline __host__ __device__ cuFloatComplex make_cuFloatComplex(float real, float imaginary) { return make_float2(real, imaginary); }
inline __host__ __device__ cuComplex make_cuComplex(float real, float imaginary) { return make_float2(real, imaginary); }
inline __host__ __device__ float cuCrealf(cuFloatComplex a) { return a.x; }
inline __host__ __device__ float cuCimagf(cuFloatComplex a) { return a.y; }
inline __host__ __device__ cuFloatComplex cuConjf(cuFloatComplex a) { return make_float2(a.x, -a.y); }
inline __host__ __device__ cuFloatComplex cuCaddf(cuFloatComplex a, cuFloatComplex b) { return make_float2(a.x + b.x, a.y + b.y); }
inline __host__ __device__ cuFloatComplex cuCsubf(cuFloatComplex a, cuFloatComplex b) { return make_float2(a.x - b.x, a.y - b.y); }
inline __host__ __device__ cuFloatComplex cuCmulf(cuFloatComplex a, cuFloatComplex b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
inline __host__ __device__ cuFloatComplex cuCdivf(cuFloatComplex a, cuFloatComplex b) {
    const float scale = 1.0f / (fabsf(b.x) + fabsf(b.y));  // Or the squares of large numbers would be infinite.
    const float ax = a.x * scale, ay = a.y * scale, bx = b.x * scale, by = b.y * scale;
    const float size = 1.0f / (bx * bx + by * by);
    return make_float2((ax * bx + ay * by) * size, (ay * bx - ax * by) * size);
}
inline __host__ __device__ float cuCabsf(cuFloatComplex a) { return hypotf(a.x, a.y); }
inline __host__ __device__ cuFloatComplex cuCfmaf(cuFloatComplex a, cuFloatComplex b, cuFloatComplex c) {
    return cuCaddf(cuCmulf(a, b), c);
}

inline __host__ __device__ cuDoubleComplex make_cuDoubleComplex(double real, double imaginary) { return make_double2(real, imaginary); }
inline __host__ __device__ double cuCreal(cuDoubleComplex a) { return a.x; }
inline __host__ __device__ double cuCimag(cuDoubleComplex a) { return a.y; }
inline __host__ __device__ cuDoubleComplex cuConj(cuDoubleComplex a) { return make_double2(a.x, -a.y); }
inline __host__ __device__ cuDoubleComplex cuCadd(cuDoubleComplex a, cuDoubleComplex b) { return make_double2(a.x + b.x, a.y + b.y); }
inline __host__ __device__ cuDoubleComplex cuCsub(cuDoubleComplex a, cuDoubleComplex b) { return make_double2(a.x - b.x, a.y - b.y); }
inline __host__ __device__ cuDoubleComplex cuCmul(cuDoubleComplex a, cuDoubleComplex b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
inline __host__ __device__ cuDoubleComplex cuCdiv(cuDoubleComplex a, cuDoubleComplex b) {
    const double scale = 1.0 / (fabs(b.x) + fabs(b.y));
    const double ax = a.x * scale, ay = a.y * scale, bx = b.x * scale, by = b.y * scale;
    const double size = 1.0 / (bx * bx + by * by);
    return make_double2((ax * bx + ay * by) * size, (ay * bx - ax * by) * size);
}
inline __host__ __device__ double cuCabs(cuDoubleComplex a) { return hypot(a.x, a.y); }
inline __host__ __device__ cuDoubleComplex cuCfma(cuDoubleComplex a, cuDoubleComplex b, cuDoubleComplex c) {
    return cuCadd(cuCmul(a, b), c);
}

inline __host__ __device__ cuDoubleComplex cuComplexFloatToDouble(cuFloatComplex a) { return make_double2(a.x, a.y); }
inline __host__ __device__ cuFloatComplex cuComplexDoubleToFloat(cuDoubleComplex a) { return make_float2(float(a.x), float(a.y)); }
