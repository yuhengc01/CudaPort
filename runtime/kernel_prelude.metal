// Placed before every translated file: CUDA names on top of Metal's.
#include <metal_stdlib>
#pragma clang diagnostic ignored "-Wunused"  // Kernels get everything they might need.

#define __CUDACC__ 1
#define __CUDA_ARCH__ 300

// Where a thread is, as CUDA's uint3 variables.
#define CUDAPORT_POSITION \
    cudaport::metal_uint3 cudaport_block [[threadgroup_position_in_grid]], \
    cudaport::metal_uint3 cudaport_thread [[thread_position_in_threadgroup]], \
    cudaport::metal_uint3 cudaport_threads [[threads_per_threadgroup]], \
    uint cudaport_lane [[thread_index_in_simdgroup]], \
    constant ulong* cudaport_variables [[buffer(1)]], \
    constant cudaport::metal_uint3* cudaport_part [[buffer(2)]], /* The first block of this part, and the whole grid. */ \
    threadgroup char* cudaport_shared [[threadgroup(0)]]
#define CUDAPORT_HERE \
    cudaport_context cudaport_here = { \
        {cudaport_part[0].x + cudaport_block.x, cudaport_part[0].y + cudaport_block.y, cudaport_part[0].z + cudaport_block.z}, \
        {cudaport_part[1].x, cudaport_part[1].y, cudaport_part[1].z}, \
        {cudaport_thread.x, cudaport_thread.y, cudaport_thread.z}, \
        {cudaport_threads.x, cudaport_threads.y, cudaport_threads.z}, cudaport_lane, cudaport_variables, cudaport_shared};
#define CUDAPORT_THREAD_WORDS \
    const uint3 blockIdx = cudaport_here.block, gridDim = cudaport_here.grid; \
    const uint3 threadIdx = cudaport_here.thread_, blockDim = cudaport_here.threads;

namespace cudaport {
typedef uint2 metal_uint2;
typedef uint3 metal_uint3;
typedef uint4 metal_uint4;

// What a pointer points to, and a pointer that must point to a T, wherever it points.
template <typename P> struct pointee;
#define CUDAPORT_POINTER(memory) \
    template <typename T> struct pointee<memory T*> { typedef T type; }; \
    template <typename T> struct pointee<memory const T*> { typedef T type; }; \
    template <typename T> struct pointee<memory volatile T*> { typedef T type; }; \
    template <typename T> struct pointee<memory const volatile T*> { typedef T type; }; \
    template <typename T> inline memory T* pointer(memory T* p) { return p; } \
    template <typename T, typename U> inline memory T* pointer_cast(memory U* p) { return (memory T*)p; }
CUDAPORT_POINTER(device)
CUDAPORT_POINTER(thread)
CUDAPORT_POINTER(threadgroup)
template <typename T> struct pointee<constant T*> { typedef T type; };
template <typename T> inline constant T* pointer(constant T* p) { return p; }
template <typename T, typename U> inline constant T* pointer_cast(constant U* p) { return (constant T*)p; }
template <typename T, typename U> inline device T* pointer_cast(U address) { return (device T*)address; }

// Matrix number i, of matrices one after another or of a list of them.
template <typename T> inline device T* matrix(device T* first, uint i, long far) { return first + i * far; }
template <typename T> inline device T* matrix(device T* const device* list, uint i, long) { return list[i]; }
template <typename T> inline device T* matrix(device T* device* list, uint i, long) { return list[i]; }
template <typename T, typename From> inline void store(device T* to, From value) { *to = T(value); }
template <typename T> struct plain { typedef T type; };  // Without const and &, wherever it is.
template <typename T> struct plain<const T> { typedef T type; };
template <typename T> struct plain<thread T&> { typedef typename plain<T>::type type; };
template <typename T> struct plain<device T&> { typedef typename plain<T>::type type; };
template <typename T> struct plain<constant T&> { typedef typename plain<T>::type type; };
template <typename T> struct plain<threadgroup T&> { typedef typename plain<T>::type type; };
template <typename A, typename B> struct common { typedef decltype(true ? A() : B()) type; };
template <typename A> struct common<A, A> { typedef A type; };
template <typename A, typename B> struct common_type {
    typedef typename common<typename plain<A>::type, typename plain<B>::type>::type type;
};
template <typename T, typename From> inline T forward(const From value) { return value; }  // Metal has no moving.
template <typename T> inline T move(const T value) { return value; }
template <typename A, typename B> using common_type_t = typename common_type<A, B>::type;

template <typename To, typename From> inline To copy_bytes(To to, From from, ulong size) {
    for (ulong i = 0; i < size; ++i) pointer_cast<uchar>(to)[i] = pointer_cast<const uchar>(from)[i];
    return to;
}
template <typename To> inline To set_bytes(To to, int value, ulong size) {
    for (ulong i = 0; i < size; ++i) pointer_cast<uchar>(to)[i] = uchar(value);
    return to;
}
template <typename T> inline void swap(thread T& a, thread T& b) { const T old = a; a = b; b = old; }
template <typename T> inline void swap(device T& a, device T& b) { const T old = a; a = b; b = old; }
template <typename T> inline void swap(threadgroup T& a, threadgroup T& b) { const T old = a; a = b; b = old; }

// row_of<T, 3, 4>::type is T[3][4], and cudaport_rows points to such arrays.
template <typename T, int... Sizes> struct row_of { typedef T type; };
template <typename T, int First, int... Sizes> struct row_of<T, First, Sizes...> {
    typedef typename row_of<T, Sizes...>::type type[First];
};
}  // namespace cudaport
template <typename T, int... Sizes> using cudaport_rows = device typename cudaport::row_of<T, Sizes...>::type*;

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

// Metal has types with these names that programs cannot use, so they are free for the programs' own.
#define int8 cuda_int8
#define int16 cuda_int16
#define uint8 cuda_uint8
#define uint16 cuda_uint16
#define float8 cuda_float8
#define float16 cuda_float16

#undef NULL
#define NULL nullptr
#define memcpy cudaport::copy_bytes
#define memset cudaport::set_bytes
struct dim3 {
    uint x, y, z;
    dim3(uint x = 1, uint y = 1, uint z = 1) : x(x), y(y), z(z) {}
};
typedef long clock_t;
#define ssize_t long
#define intptr_t long
#define uintptr_t ulong
#define INT64_C(x) x##l
#define UINT64_C(x) x##ul
#define INT8_MIN (-128)
#define INT8_MAX 127
#define UINT8_MAX 255
#define INT16_MIN (-32768)
#define INT16_MAX 32767
#define UINT16_MAX 65535
#define INT32_MIN INT_MIN
#define INT32_MAX INT_MAX
#define UINT32_MAX UINT_MAX
#define INT64_MIN LONG_MIN
#define INT64_MAX LONG_MAX
#define UINT64_MAX ULONG_MAX
#define LLONG_MAX LONG_MAX
#define LLONG_MIN LONG_MIN
#define ULLONG_MAX ULONG_MAX

struct cudaport_context {  // What a kernel knows; functions get it if they need it.
    uint3 block, grid, thread_, threads;
    uint lane;                  // Number in the warp. Metal's simdgroups have 32 threads too, in the same order.
    constant ulong* variables;  // Addresses of the __device__ and __constant__ variables.
    threadgroup char* shared;   // Dynamically sized __shared__ memory.
#ifdef CUDAPORT_POOLS
    threadgroup void* pools[CUDAPORT_POOLS];  // The __shared__ variables of functions, which only kernels can have in Metal.
#endif
};

#define __syncthreads() \
    metal::threadgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)

// Math
using metal::abs;
using metal::isinf;
using metal::isnan;
using metal::max;
using metal::min;
#define CUDAPORT_MIXED(name) \
    template <typename T, typename U, typename = typename metal::enable_if< \
        !metal::is_same<T, U>::value && metal::is_arithmetic<T>::value && metal::is_arithmetic<U>::value>::type> \
    inline auto name(T a, U b) -> decltype(a + b) { return metal::name(decltype(a + b)(a), decltype(a + b)(b)); }
CUDAPORT_MIXED(max)
CUDAPORT_MIXED(min)

#define CUDAPORT_MATH1(name) \
    inline float name(float x) { return metal::name(x); } \
    inline float name##f(float x) { return metal::name(x); }
#define CUDAPORT_MATH2(name) \
    inline float name(float x, float y) { return metal::name(x, y); } \
    inline float name##f(float x, float y) { return metal::name(x, y); }
CUDAPORT_MATH1(acos)
CUDAPORT_MATH1(acosh)
CUDAPORT_MATH1(asin)
CUDAPORT_MATH1(asinh)
CUDAPORT_MATH1(atan)
CUDAPORT_MATH1(atanh)
CUDAPORT_MATH1(ceil)
CUDAPORT_MATH1(cos)
CUDAPORT_MATH1(cosh)
CUDAPORT_MATH1(cospi)
CUDAPORT_MATH1(exp)
CUDAPORT_MATH1(exp10)
CUDAPORT_MATH1(exp2)
CUDAPORT_MATH1(fabs)
CUDAPORT_MATH1(floor)
CUDAPORT_MATH1(log)
CUDAPORT_MATH1(log10)
CUDAPORT_MATH1(log2)
CUDAPORT_MATH1(rint)
CUDAPORT_MATH1(round)
CUDAPORT_MATH1(rsqrt)
CUDAPORT_MATH1(sin)
CUDAPORT_MATH1(sinh)
CUDAPORT_MATH1(sinpi)
CUDAPORT_MATH1(sqrt)
CUDAPORT_MATH1(tan)
CUDAPORT_MATH1(tanh)
CUDAPORT_MATH1(trunc)
CUDAPORT_MATH2(atan2)
CUDAPORT_MATH2(copysign)
CUDAPORT_MATH2(fdim)
CUDAPORT_MATH2(fmax)
CUDAPORT_MATH2(fmin)
CUDAPORT_MATH2(fmod)
CUDAPORT_MATH2(pow)

using metal::isfinite;
using metal::signbit;
inline float nearbyintf(float x) { return metal::rint(x); }
inline float nearbyint(float x) { return metal::rint(x); }
#define CUDAPORT_TO_LONG(name, how) \
    inline long l##name##f(float x) { return long(metal::how(x)); } inline long l##name(float x) { return long(metal::how(x)); }
CUDAPORT_TO_LONG(rint, rint)
CUDAPORT_TO_LONG(lrint, rint)
CUDAPORT_TO_LONG(round, round)
CUDAPORT_TO_LONG(lround, round)
inline float fmaf(float a, float b, float c) { return metal::fma(a, b, c); }
inline float fma(float a, float b, float c) { return metal::fma(a, b, c); }
inline float ldexpf(float x, int e) { return metal::ldexp(x, e); }
inline float ldexp(float x, int e) { return metal::ldexp(x, e); }
inline float scalbnf(float x, int e) { return metal::ldexp(x, e); }
inline float scalbn(float x, int e) { return metal::ldexp(x, e); }
#define CUDAPORT_TWO_RESULTS(memory) \
    inline void sincosf(float x, memory float* s, memory float* c) { *s = metal::sin(x), *c = metal::cos(x); } \
    inline void sincos(float x, memory float* s, memory float* c) { sincosf(x, s, c); } \
    inline void __sincosf(float x, memory float* s, memory float* c) { sincosf(x, s, c); } \
    inline float modff(float x, memory float* whole) { *whole = metal::trunc(x); return x - *whole; } \
    inline float modf(float x, memory float* whole) { return modff(x, whole); } \
    inline float frexpf(float x, memory int* e) { int power; const float f = metal::frexp(x, power); *e = power; return f; } \
    inline float frexp(float x, memory int* e) { return frexpf(x, e); }
CUDAPORT_TWO_RESULTS(device)
CUDAPORT_TWO_RESULTS(thread)
CUDAPORT_TWO_RESULTS(threadgroup)
inline float hypotf(float x, float y) {
    const float a = metal::max(metal::abs(x), metal::abs(y)), b = metal::min(metal::abs(x), metal::abs(y));
    return a == 0 || isinf(a) ? a : a * metal::sqrt(1 + (b / a) * (b / a));
}
inline float cbrtf(float x) {
    if (x == 0 || !isfinite(x)) return x;
    const float r = metal::exp2(metal::log2(metal::abs(x)) / 3);
    return metal::copysign(r - (r - metal::abs(x) / (r * r)) / 3, x);
}
inline float expm1f(float x) {  // exp(x) - 1 without losing the digits of a small x.
    if (metal::abs(x) > 0.5f) return metal::exp(x) - 1;
    float sum = 1;
    for (int n = 10; n > 1; --n) sum = 1 + sum * x / n;
    return sum * x;
}
inline float log1pf(float x) {
    const float y = 1 + x;
    return y == 1 || isinf(y) ? x : metal::log(y) * (x / (y - 1));
}
inline float erfcf(float x);
inline float erff(float x) {
    if (metal::abs(x) > 2) return metal::copysign(1 - erfcf(metal::abs(x)), x);
    float sum = 0;  // The series 2x/sqrt(pi) * exp(-x^2) * (1 + 2x^2/3 * (1 + 2x^2/5 * ...)).
    for (int n = 24; n > 0; --n) sum = (1 + sum) * 2 * x * x / (2 * n + 1);
    return 1.1283791671f * x * metal::exp(-x * x) * (1 + sum);
}
inline float erfcf(float x) {
    if (x < 0.8f) return 1 - erff(x);
    if (x > 11) return 0;
    const float square = x * x;
    float below = x;  // The continued fraction x + (1/2) / (x + 1 / (x + (3/2) / ...)).
    for (int n = 10 + int(40 / square); n > 0; --n) below = x + 0.5f * n / below;
    return 0.5641895835f * (metal::exp(-square) * (1 - metal::fma(x, x, -square))) / below;
}
inline float hypot(float x, float y) { return hypotf(x, y); }
inline float cbrt(float x) { return cbrtf(x); }
inline float expm1(float x) { return expm1f(x); }
inline float log1p(float x) { return log1pf(x); }
inline float erf(float x) { return erff(x); }
inline float erfc(float x) { return erfcf(x); }

// CUDA's names for single operations and faster versions, which here are the normal ones.
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fdividef(float a, float b) { return a / b; }
inline float __frcp_rn(float a) { return 1 / a; }
inline float __fsqrt_rn(float a) { return metal::sqrt(a); }
inline float __frsqrt_rn(float a) { return metal::rsqrt(a); }
inline float __fmaf_rn(float a, float b, float c) { return metal::fma(a, b, c); }
inline float __saturatef(float a) { return isnan(a) ? 0 : metal::clamp(a, 0.0f, 1.0f); }
inline float __expf(float a) { return metal::exp(a); }
inline float __exp10f(float a) { return metal::exp10(a); }
inline float __logf(float a) { return metal::log(a); }
inline float __log2f(float a) { return metal::log2(a); }
inline float __log10f(float a) { return metal::log10(a); }
inline float __sinf(float a) { return metal::sin(a); }
inline float __cosf(float a) { return metal::cos(a); }
inline float __tanf(float a) { return metal::tan(a); }
inline float __powf(float a, float b) { return metal::pow(a, b); }

// Bits
inline int __float_as_int(float x) { return as_type<int>(x); }
inline uint __float_as_uint(float x) { return as_type<uint>(x); }
inline float __int_as_float(int x) { return as_type<float>(x); }
inline float __uint_as_float(uint x) { return as_type<float>(x); }
inline int __popc(uint x) { return metal::popcount(x); }
inline int __popcll(ulong x) { return int(metal::popcount(x)); }
inline int __clz(uint x) { return metal::clz(x); }
inline int __clzll(ulong x) { return int(metal::clz(x)); }
inline int __ffs(uint x) { return x ? metal::ctz(x) + 1 : 0; }
inline int __ffsll(ulong x) { return x ? int(metal::ctz(x)) + 1 : 0; }
inline uint __brev(uint x) { return metal::reverse_bits(x); }
inline ulong __brevll(ulong x) { return metal::reverse_bits(x); }
inline int __mulhi(int a, int b) { return metal::mulhi(a, b); }
inline uint __umulhi(uint a, uint b) { return metal::mulhi(a, b); }
inline long __mul64hi(long a, long b) { return metal::mulhi(a, b); }
inline ulong __umul64hi(ulong a, ulong b) { return metal::mulhi(a, b); }
inline uint __sad(int a, int b, uint c) { return c + metal::absdiff(a, b); }
inline uint __usad(uint a, uint b, uint c) { return c + metal::absdiff(a, b); }
inline uint __byte_perm(uint a, uint b, uint which) {
    const ulong both = (ulong(b) << 32) | a;
    uint result = 0;
    for (int i = 0; i < 4; ++i) result |= uint((both >> (((which >> (4 * i)) & 7) * 8)) & 0xff) << (8 * i);
    return result;
}
// Two or four small numbers in one.
#define CUDAPORT_PARTS(name, type, count, result) inline uint name(uint x, uint y) { \
    const metal::vec<type, count> a = as_type<metal::vec<type, count>>(x), b = as_type<metal::vec<type, count>>(y); \
    return as_type<uint>(metal::vec<type, count>(result)); }
#define CUDAPORT_MORE_PARTS(name, result) CUDAPORT_PARTS(name##s2, short, 2, result) CUDAPORT_PARTS(name##u2, ushort, 2, result) \
    CUDAPORT_PARTS(name##s4, char, 4, result) CUDAPORT_PARTS(name##u4, uchar, 4, result)
CUDAPORT_MORE_PARTS(__vmax, metal::max(a, b))
CUDAPORT_MORE_PARTS(__vmin, metal::min(a, b))
CUDAPORT_PARTS(__vadd2, ushort, 2, a + b)
CUDAPORT_PARTS(__vadd4, uchar, 4, a + b)
CUDAPORT_PARTS(__vsub2, ushort, 2, a - b)
CUDAPORT_PARTS(__vsub4, uchar, 4, a - b)
#define CUDAPORT_DP4A(type, small) inline type __dp4a(type x, type y, type sum) { \
    const metal::vec<small, 4> a = as_type<metal::vec<small, 4>>(x), b = as_type<metal::vec<small, 4>>(y); \
    for (int i = 0; i < 4; ++i) sum += type(a[i]) * type(b[i]); \
    return sum; }
CUDAPORT_DP4A(int, char)
CUDAPORT_DP4A(uint, uchar)

// Hints for the caches of NVIDIA's cards change nothing here.
template <typename T> inline T __ldg(device const T* p) { return *p; }
template <typename T> inline T __ldcg(device const T* p) { return *p; }
template <typename T> inline T __ldca(device const T* p) { return *p; }
template <typename T> inline T __ldcs(device const T* p) { return *p; }
template <typename T> inline T __ldlu(device const T* p) { return *p; }
template <typename T, typename From> inline void __stcg(device T* p, From value) { *p = value; }
template <typename T, typename From> inline void __stcs(device T* p, From value) { *p = value; }

// Order of memory operations between threads
#define CUDAPORT_ALL_MEMORY (metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup)
inline void __threadfence() {
    metal::atomic_thread_fence(CUDAPORT_ALL_MEMORY, metal::memory_order_seq_cst, metal::thread_scope_device);
}
inline void __threadfence_system() { __threadfence(); }
namespace cudaport {
// Volatile pointers: blocks that run at the same time only see each other's values with a fence before reading and
// after writing. Without them, they can wait for each other forever. The threads of one block do not need that.
template <typename T> struct kept_value {
    device volatile T* at;
    T operator=(T value) { *at = value; __threadfence(); return value; }
#define CUDAPORT_KEPT(symbol) \
    T operator symbol##=(T value) { __threadfence(); return *this = T(*at symbol value); }
    CUDAPORT_KEPT(+) CUDAPORT_KEPT(-) CUDAPORT_KEPT(*) CUDAPORT_KEPT(/) CUDAPORT_KEPT(%)
    CUDAPORT_KEPT(&) CUDAPORT_KEPT(|) CUDAPORT_KEPT(^) CUDAPORT_KEPT(<<) CUDAPORT_KEPT(>>)
#undef CUDAPORT_KEPT
};
template <typename T> struct kept_pointer {
    device volatile T* at;
    kept_value<T> operator[](long i) const { return {at + i}; }
    kept_value<T> operator*() const { return {at}; }
};
template <typename T> inline device volatile T* fresh(device volatile T* p) { __threadfence(); return p; }
template <typename T> inline kept_pointer<T> kept(device volatile T* p) { return {p}; }
#define CUDAPORT_VOLATILE(memory) \
    template <typename T> inline memory volatile T* fresh(memory volatile T* p) { return p; } \
    template <typename T> inline memory volatile T* kept(memory volatile T* p) { return p; }
CUDAPORT_VOLATILE(thread)
CUDAPORT_VOLATILE(threadgroup)
}  // namespace cudaport
inline void __threadfence_block() {
    metal::atomic_thread_fence(CUDAPORT_ALL_MEMORY, metal::memory_order_seq_cst, metal::thread_scope_threadgroup);
}

// Warps
constant int warpSize = 32;
inline void __syncwarp(uint = ~0u) { metal::simdgroup_barrier(CUDAPORT_ALL_MEMORY); }
inline uint __ballot_sync(uint mask, bool vote) {
    volatile bool said = vote;  // Or the compiler moves the vote out of an if, and then threads that skip it vote too.
    return uint(metal::simd_vote::vote_t(metal::simd_ballot(said))) & mask;
}
inline uint __activemask() { return __ballot_sync(~0u, true); }
inline int __any_sync(uint mask, bool vote) { return __ballot_sync(mask, vote) != 0; }
inline int __all_sync(uint mask, bool vote) { return __ballot_sync(mask, !vote) == 0; }
inline uint __ballot(bool vote) { return __ballot_sync(~0u, vote); }
inline int __any(bool vote) { return __any_sync(~0u, vote); }
inline int __all(bool vote) { return __all_sync(~0u, vote); }
template <typename T> inline T __shfl(cudaport_context, T value, uint lane) {
    if (sizeof(T) % 4 == 0) {
        thread uint* parts = (thread uint*)&value;
        for (uint i = 0; i < sizeof(T) / 4; ++i) parts[i] = metal::simd_shuffle(parts[i], ushort(lane));
    } else {
        thread uchar* parts = (thread uchar*)&value;
        for (uint i = 0; i < sizeof(T); ++i) parts[i] = metal::simd_shuffle(parts[i], ushort(lane));
    }
    return value;
}
// With a width of 16, 8, 4 or 2, each part of the warp is on its own.
template <typename T> inline T __shfl(cudaport_context here, T value, uint lane, uint width) {
    return __shfl(here, value, (here.lane & ~(width - 1)) | (lane & (width - 1)));
}
template <typename T> inline T __shfl_xor(cudaport_context here, T value, uint mask, uint width = 32) {
    const uint lane = here.lane ^ mask;
    return __shfl(here, value, lane / width > here.lane / width || lane > 31 ? here.lane : lane);
}
template <typename T> inline T __shfl_up(cudaport_context here, T value, uint by, uint width = 32) {
    return __shfl(here, value, here.lane % width < by ? here.lane : here.lane - by);
}
template <typename T> inline T __shfl_down(cudaport_context here, T value, uint by, uint width = 32) {
    return __shfl(here, value, here.lane % width + by >= width ? here.lane : here.lane + by);
}
#define CUDAPORT_SHUFFLE(name) \
    template <typename T> inline T name##_sync(cudaport_context here, uint, T value, uint lane, uint width = 32) { \
        return name(here, value, lane, width); \
    }
CUDAPORT_SHUFFLE(__shfl)
CUDAPORT_SHUFFLE(__shfl_xor)
CUDAPORT_SHUFFLE(__shfl_up)
CUDAPORT_SHUFFLE(__shfl_down)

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

// Atomics that Metal does not have, made with the ones above.
namespace cudaport {
// Whether a thread has the same address as the first one of its warp that is here.
inline bool with_first(ulong p) {
    volatile ulong read = p;  // Or the compiler may ask outside of an if, and then threads that skip it answer too.
    const metal_uint2 mine = as_type<metal_uint2>(ulong(read));
    return metal::all(metal::simd_broadcast_first(mine) == mine);
}
inline void pause(thread uint& turns) {  // Longer and longer, so that whoever is busy with a number gets through.
    for (volatile uint left = turns; left > 0; left = left - 1) {}
    turns = metal::min(turns * 2, 256u);
}
}  // namespace cudaport
// Threads that do not succeed at once work together: those of a warp that change the same number do it one after another,
// with a single change to the memory. If all of them kept trying, the GPU could freeze.
#define CUDAPORT_UNTIL_UNCHANGED(memory, type, name, next) \
    inline type name(memory type* p, type value) { \
        type old = *(memory volatile type*)p; \
        uint seen = atomicCAS((memory uint*)p, as_type<uint>(old), as_type<uint>(type(next))), turns = 8; \
        bool done = seen == as_type<uint>(old); \
        while (!metal::simd_all(done)) { \
            if (!done && cudaport::with_first(ulong(p))) { \
                volatile uint one = 1; /* Volatile for the same reason as in with_first. */ \
                const uint here = one, turn = metal::simd_prefix_exclusive_sum(here), count = metal::simd_sum(here); \
                const uint start = metal::simd_broadcast_first(seen); \
                uint now = start; \
                for (uint i = 0; i < count; ++i) { \
                    if (turn == i) { \
                        old = as_type<type>(now); \
                        now = as_type<uint>(type(next)); \
                    } \
                    now = metal::simd_or(turn == i ? now : 0u); \
                } \
                if (turn == 0) seen = atomicCAS((memory uint*)p, start, now); \
                seen = metal::simd_or(turn == 0 ? seen : 0u); \
                done = seen == start; \
                if (!done) cudaport::pause(turns); \
            } \
        } \
        return old; \
    }
#define CUDAPORT_MORE_ATOMICS(memory) \
    CUDAPORT_UNTIL_UNCHANGED(memory, uint, atomicInc, old >= value ? 0 : old + 1) \
    CUDAPORT_UNTIL_UNCHANGED(memory, uint, atomicDec, old == 0 || old > value ? value : old - 1) \
    CUDAPORT_UNTIL_UNCHANGED(memory, float, atomicMin, metal::fmin(old, value)) \
    CUDAPORT_UNTIL_UNCHANGED(memory, float, atomicMax, metal::fmax(old, value))
CUDAPORT_MORE_ATOMICS(device)
CUDAPORT_MORE_ATOMICS(threadgroup)
CUDAPORT_UNTIL_UNCHANGED(threadgroup, float, atomicAdd, old + value)
// 64 bits in two halves: the sum is right once all threads are done, but the old value is not known.
#define CUDAPORT_LONG_BITS(memory, name) \
    inline void name(memory ulong* p, ulong value) { \
        name((memory uint*)p, uint(value)); \
        name((memory uint*)p + 1, uint(value >> 32)); \
    } \
    inline void name(memory long* p, long value) { name((memory ulong*)p, ulong(value)); }
#define CUDAPORT_LONG_ATOMICS(memory) \
    inline void atomicAdd(memory ulong* p, ulong value) { \
        const uint low = uint(value), old = atomicAdd((memory uint*)p, low); \
        atomicAdd((memory uint*)p + 1, uint(value >> 32) + uint(old + low < old)); \
    } \
    inline void atomicAdd(memory long* p, long value) { atomicAdd((memory ulong*)p, ulong(value)); } \
    inline void atomicSub(memory ulong* p, ulong value) { atomicAdd(p, 0 - value); } \
    CUDAPORT_LONG_BITS(memory, atomicAnd) CUDAPORT_LONG_BITS(memory, atomicOr) CUDAPORT_LONG_BITS(memory, atomicXor)
CUDAPORT_LONG_ATOMICS(device)
CUDAPORT_LONG_ATOMICS(threadgroup)

// The functions that Thrust programs pass to algorithms.
namespace thrust {
template <typename T> struct plus { T operator()(const T a, const T b) const { return a + b; } };
template <typename T> struct minus { T operator()(const T a, const T b) const { return a - b; } };
template <typename T> struct multiplies { T operator()(const T a, const T b) const { return a * b; } };
template <typename T> struct divides { T operator()(const T a, const T b) const { return a / b; } };
template <typename T> struct identity { T operator()(const T a) const { return a; } };
template <typename T> struct minimum { T operator()(const T a, const T b) const { return b < a ? b : a; } };
template <typename T> struct maximum { T operator()(const T a, const T b) const { return a < b ? b : a; } };
template <typename T> struct less { bool operator()(const T a, const T b) const { return a < b; } };
template <typename T> struct greater { bool operator()(const T a, const T b) const { return a > b; } };
}  // namespace thrust
