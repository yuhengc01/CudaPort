// Placed before every translated kernel: CUDA names on top of Metal's.
#include <metal_stdlib>

#define __syncthreads() \
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)

using metal::abs;
using metal::max;
using metal::min;

#define CUDAPORT_MATH1(name) \
    inline float name(float x) { return metal::name(x); } \
    inline float name##f(float x) { return metal::name(x); }
#define CUDAPORT_MATH2(name) \
    inline float name(float x, float y) { return metal::name(x, y); } \
    inline float name##f(float x, float y) { return metal::name(x, y); }
CUDAPORT_MATH1(ceil)
CUDAPORT_MATH1(cos)
CUDAPORT_MATH1(exp)
CUDAPORT_MATH1(fabs)
CUDAPORT_MATH1(floor)
CUDAPORT_MATH1(log)
CUDAPORT_MATH1(sin)
CUDAPORT_MATH1(sqrt)
CUDAPORT_MATH1(tanh)
CUDAPORT_MATH2(fmax)
CUDAPORT_MATH2(fmin)
CUDAPORT_MATH2(pow)
