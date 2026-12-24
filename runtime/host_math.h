#pragma once
// Functions that CUDA adds to ordinary C++ math, for code that runs on the CPU.
#include <cmath>
#include <cstdlib>
#include <cstring>

inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline void sincosf(float x, float* s, float* c) { *s = sinf(x), *c = cosf(x); }
inline void sincos(double x, double* s, double* c) { *s = sin(x), *c = cos(x); }

#define CUDAPORT_SAME_BITS(name, to, from) \
    inline to name(from x) { to result; std::memcpy(&result, &x, sizeof result); return result; }
CUDAPORT_SAME_BITS(__float_as_int, int, float)
CUDAPORT_SAME_BITS(__float_as_uint, unsigned int, float)
CUDAPORT_SAME_BITS(__int_as_float, float, int)
CUDAPORT_SAME_BITS(__uint_as_float, float, unsigned int)
CUDAPORT_SAME_BITS(__double_as_longlong, long long, double)
CUDAPORT_SAME_BITS(__longlong_as_double, double, long long)
#undef CUDAPORT_SAME_BITS

// Linux gives memory of any size here; macOS only of a multiple of the alignment.
inline void* cudaport_aligned_alloc(size_t alignment, size_t size) {
    void* memory = nullptr;
    return posix_memalign(&memory, alignment < sizeof(void*) ? sizeof(void*) : alignment, size) ? nullptr : memory;
}
namespace std { using ::cudaport_aligned_alloc; }
#define aligned_alloc cudaport_aligned_alloc

#define CUDAPORT_MIN_MAX(result, a_type, b_type) \
    inline result min(a_type a, b_type b) { return result(a) < result(b) ? result(a) : result(b); } \
    inline result max(a_type a, b_type b) { return result(a) > result(b) ? result(a) : result(b); }
typedef unsigned int cudaport_unsigned;
CUDAPORT_MIN_MAX(int, int, int)
CUDAPORT_MIN_MAX(cudaport_unsigned, unsigned int, unsigned int)
CUDAPORT_MIN_MAX(cudaport_unsigned, unsigned int, int)
CUDAPORT_MIN_MAX(cudaport_unsigned, int, unsigned int)
#undef CUDAPORT_MIN_MAX
inline float min(float a, float b) { return fminf(a, b); }
inline float max(float a, float b) { return fmaxf(a, b); }
inline double min(double a, double b) { return fmin(a, b); }
inline double max(double a, double b) { return fmax(a, b); }
