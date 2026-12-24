#pragma once
// Functions that CUDA adds to ordinary C++ math, for code that runs on the CPU.
#include <cmath>
#include <cstdlib>

inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
inline void sincosf(float x, float* s, float* c) { *s = sinf(x), *c = cosf(x); }
inline void sincos(double x, double* s, double* c) { *s = sin(x), *c = cos(x); }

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
