// Placed before every translated file: CUDA names on top of Metal's.
#include <metal_stdlib>
#pragma clang diagnostic ignored "-Wunused"  // Kernels get everything they might need.

#define __CUDACC__ 1
#define __CUDA_ARCH__ 300

// Where a thread is, as CUDA's uint3 variables.
#define CUDAPORT_POSITION \
    cudaport::metal_uint3 cudaport_block [[threadgroup_position_in_grid]], \
    cudaport::metal_uint3 cudaport_grid [[threadgroups_per_grid]], \
    cudaport::metal_uint3 cudaport_thread [[thread_position_in_threadgroup]], \
    cudaport::metal_uint3 cudaport_threads [[threads_per_threadgroup]], \
    constant ulong* cudaport_variables [[buffer(1)]], \
    threadgroup char* cudaport_shared [[threadgroup(0)]]
#define CUDAPORT_HERE \
    const cudaport_context cudaport_here = { \
        {cudaport_block.x, cudaport_block.y, cudaport_block.z}, {cudaport_grid.x, cudaport_grid.y, cudaport_grid.z}, \
        {cudaport_thread.x, cudaport_thread.y, cudaport_thread.z}, \
        {cudaport_threads.x, cudaport_threads.y, cudaport_threads.z}, cudaport_variables, cudaport_shared};
#define CUDAPORT_THREAD_WORDS \
    const uint3 blockIdx = cudaport_here.block, gridDim = cudaport_here.grid; \
    const uint3 threadIdx = cudaport_here.thread_, blockDim = cudaport_here.threads;

namespace cudaport {
typedef uint3 metal_uint3;

// What a pointer points to, and a pointer that must point to a T, wherever it points.
template <typename P> struct pointee;
#define CUDAPORT_POINTER(memory) \
    template <typename T> struct pointee<memory T*> { typedef T type; }; \
    template <typename T> struct pointee<memory const T*> { typedef T type; }; \
    template <typename T> inline memory T* pointer(memory T* p) { return p; }
CUDAPORT_POINTER(device)
CUDAPORT_POINTER(thread)
CUDAPORT_POINTER(threadgroup)
template <typename T> struct pointee<constant T*> { typedef T type; };
template <typename T> inline constant T* pointer(constant T* p) { return p; }
}  // namespace cudaport

// CUDA's vectors. Metal's own have other sizes: its float3 takes 16 bytes, not 12.
#define CUDAPORT_VECTOR(type, name, align2, align4) \
    struct cuda_##name##1 { type x; }; \
    struct alignas(align2) cuda_##name##2 { type x, y; }; \
    struct cuda_##name##3 { type x, y, z; }; \
    struct alignas(align4) cuda_##name##4 { type x, y, z, w; }; \
    inline cuda_##name##1 make_##name##1(type x) { return {x}; } \
    inline cuda_##name##2 make_##name##2(type x, type y) { return {x, y}; } \
    inline cuda_##name##3 make_##name##3(type x, type y, type z) { return {x, y, z}; } \
    inline cuda_##name##4 make_##name##4(type x, type y, type z, type w) { return {x, y, z, w}; }
CUDAPORT_VECTOR(char, char, 2, 4)
CUDAPORT_VECTOR(uchar, uchar, 2, 4)
CUDAPORT_VECTOR(short, short, 4, 8)
CUDAPORT_VECTOR(ushort, ushort, 4, 8)
CUDAPORT_VECTOR(int, int, 8, 16)
CUDAPORT_VECTOR(uint, uint, 8, 16)
CUDAPORT_VECTOR(long, long, 16, 16)
CUDAPORT_VECTOR(ulong, ulong, 16, 16)
CUDAPORT_VECTOR(long, longlong, 16, 16)
CUDAPORT_VECTOR(ulong, ulonglong, 16, 16)
CUDAPORT_VECTOR(float, float, 8, 16)
#define char1 cuda_char1
#define char2 cuda_char2
#define char3 cuda_char3
#define char4 cuda_char4
#define uchar1 cuda_uchar1
#define uchar2 cuda_uchar2
#define uchar3 cuda_uchar3
#define uchar4 cuda_uchar4
#define short1 cuda_short1
#define short2 cuda_short2
#define short3 cuda_short3
#define short4 cuda_short4
#define ushort1 cuda_ushort1
#define ushort2 cuda_ushort2
#define ushort3 cuda_ushort3
#define ushort4 cuda_ushort4
#define int1 cuda_int1
#define int2 cuda_int2
#define int3 cuda_int3
#define int4 cuda_int4
#define uint1 cuda_uint1
#define uint2 cuda_uint2
#define uint3 cuda_uint3
#define uint4 cuda_uint4
#define long1 cuda_long1
#define long2 cuda_long2
#define long3 cuda_long3
#define long4 cuda_long4
#define ulong1 cuda_ulong1
#define ulong2 cuda_ulong2
#define ulong3 cuda_ulong3
#define ulong4 cuda_ulong4
#define longlong1 cuda_longlong1
#define longlong2 cuda_longlong2
#define longlong3 cuda_longlong3
#define longlong4 cuda_longlong4
#define ulonglong1 cuda_ulonglong1
#define ulonglong2 cuda_ulonglong2
#define ulonglong3 cuda_ulonglong3
#define ulonglong4 cuda_ulonglong4
#define float1 cuda_float1
#define float2 cuda_float2
#define float3 cuda_float3
#define float4 cuda_float4

struct cudaport_context {  // What a kernel knows; functions get it if they need it.
    uint3 block, grid, thread_, threads;
    constant ulong* variables;  // Addresses of the __device__ and __constant__ variables.
    threadgroup char* shared;   // Dynamically sized __shared__ memory.
};

#define __syncthreads() \
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)

// Math
using metal::abs;
using metal::isinf;
using metal::isnan;
using metal::max;
using metal::min;

#define CUDAPORT_MATH1(name) \
    inline float name(float x) { return metal::name(x); } \
    inline float name##f(float x) { return metal::name(x); }
#define CUDAPORT_MATH2(name) \
    inline float name(float x, float y) { return metal::name(x, y); } \
    inline float name##f(float x, float y) { return metal::name(x, y); }
CUDAPORT_MATH1(acos)
CUDAPORT_MATH1(asin)
CUDAPORT_MATH1(atan)
CUDAPORT_MATH1(ceil)
CUDAPORT_MATH1(cos)
CUDAPORT_MATH1(cosh)
CUDAPORT_MATH1(exp)
CUDAPORT_MATH1(exp2)
CUDAPORT_MATH1(fabs)
CUDAPORT_MATH1(floor)
CUDAPORT_MATH1(log)
CUDAPORT_MATH1(log10)
CUDAPORT_MATH1(log2)
CUDAPORT_MATH1(round)
CUDAPORT_MATH1(rsqrt)
CUDAPORT_MATH1(sin)
CUDAPORT_MATH1(sinh)
CUDAPORT_MATH1(sqrt)
CUDAPORT_MATH1(tan)
CUDAPORT_MATH1(tanh)
CUDAPORT_MATH1(trunc)
CUDAPORT_MATH2(atan2)
CUDAPORT_MATH2(copysign)
CUDAPORT_MATH2(fmax)
CUDAPORT_MATH2(fmin)
CUDAPORT_MATH2(fmod)
CUDAPORT_MATH2(pow)

inline int __mul24(int a, int b) { return ((a << 8) >> 8) * ((b << 8) >> 8); }
inline uint __umul24(uint a, uint b) { return (a & 0xffffff) * (b & 0xffffff); }

// Atomics: each returns the value from before the change.
#define CUDAPORT_ATOMIC(memory, type, name, operation) \
    inline type name(memory type* p, type value) { \
        return metal::operation((memory metal::_atomic<type>*)p, value, metal::memory_order_relaxed); \
    }
#define CUDAPORT_ATOMICS(memory, type) \
    CUDAPORT_ATOMIC(memory, type, atomicAdd, atomic_fetch_add_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicSub, atomic_fetch_sub_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicMin, atomic_fetch_min_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicMax, atomic_fetch_max_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicAnd, atomic_fetch_and_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicOr, atomic_fetch_or_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicXor, atomic_fetch_xor_explicit) \
    CUDAPORT_ATOMIC(memory, type, atomicExch, atomic_exchange_explicit) \
    inline type atomicCAS(memory type* p, type compare, type value) { \
        type seen = compare; \
        while (!metal::atomic_compare_exchange_weak_explicit((memory metal::_atomic<type>*)p, &seen, value, \
                   metal::memory_order_relaxed, metal::memory_order_relaxed) && seen == compare) {} \
        return seen; \
    }
CUDAPORT_ATOMICS(device, int)
CUDAPORT_ATOMICS(device, uint)
CUDAPORT_ATOMICS(threadgroup, int)
CUDAPORT_ATOMICS(threadgroup, uint)
CUDAPORT_ATOMIC(device, float, atomicAdd, atomic_fetch_add_explicit)
CUDAPORT_ATOMIC(device, float, atomicExch, atomic_exchange_explicit)

// The functions that Thrust programs pass to algorithms.
namespace thrust {
template <typename T> struct plus { T operator()(const T a, const T b) const { return a + b; } };
template <typename T> struct minus { T operator()(const T a, const T b) const { return a - b; } };
template <typename T> struct multiplies { T operator()(const T a, const T b) const { return a * b; } };
template <typename T> struct minimum { T operator()(const T a, const T b) const { return b < a ? b : a; } };
template <typename T> struct maximum { T operator()(const T a, const T b) const { return a < b ? b : a; } };
template <typename T> struct less { bool operator()(const T a, const T b) const { return a < b; } };
template <typename T> struct greater { bool operator()(const T a, const T b) const { return a > b; } };
}  // namespace thrust
