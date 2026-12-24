#pragma once
// CUDA's 16-bit numbers for code that runs on the CPU: half, and bfloat16, which is a float without its last 16 bits.
#include <cstring>
#include <type_traits>
#include "cuda_runtime.h"
#include "host_math.h"
#include "half_functions.h"

namespace cudaport {
struct HalfBits {
    static unsigned short from(float value) {
        const __fp16 rounded = value;
        unsigned short bits;
        std::memcpy(&bits, &rounded, 2);
        return bits;
    }
    static float to(unsigned short bits) {
        __fp16 value;
        std::memcpy(&value, &bits, 2);
        return value;
    }
};
struct BfloatBits {
    static unsigned short from(float value) {
        unsigned int bits;
        std::memcpy(&bits, &value, 4);
        return value != value ? 0x7fff : (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;  // To the nearest; ties to even.
    }
    static float to(unsigned short high) {
        const unsigned int bits = (unsigned int)high << 16;
        float value;
        std::memcpy(&value, &bits, 4);
        return value;
    }
};
template <typename Bits> struct Small {
    unsigned short __x;
    Small() = default;
    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>> Small(T value) : __x(Bits::from(float(value))) {}
    operator float() const { return Bits::to(__x); }
    Small operator-() const { Small result; result.__x = __x ^ 0x8000; return result; }
};
template <typename Bits> struct alignas(4) SmallPair { Small<Bits> x, y; };
// Only for two of the same type: with an ordinary number, C++ calculates with floats.
#define CUDAPORT_HALF_OPERATOR(symbol) \
    template <typename Bits> Small<Bits> operator symbol(Small<Bits> a, Small<Bits> b) { return float(a) symbol float(b); } \
    template <typename Bits> Small<Bits>& operator symbol##=(Small<Bits>& a, Small<Bits> b) { return a = a symbol b; } \
    template <typename Bits> SmallPair<Bits> operator symbol(SmallPair<Bits> a, SmallPair<Bits> b) { \
        return {a.x symbol b.x, a.y symbol b.y}; \
    }
CUDAPORT_HALF_OPERATOR(+)
CUDAPORT_HALF_OPERATOR(-)
CUDAPORT_HALF_OPERATOR(*)
CUDAPORT_HALF_OPERATOR(/)
#undef CUDAPORT_HALF_OPERATOR
}  // namespace cudaport

typedef cudaport::Small<cudaport::HalfBits> __half, half;
typedef cudaport::SmallPair<cudaport::HalfBits> __half2, half2;
struct alignas(8) __half4 { __half x, y, z, w; };
typedef __half4 half4;
typedef cudaport::Small<cudaport::BfloatBits> __nv_bfloat16, nv_bfloat16;
typedef cudaport::SmallPair<cudaport::BfloatBits> __nv_bfloat162, nv_bfloat162;
inline __half __hfma(__half a, __half b, __half c) {  // Exact in double, so this rounds once.
    const __fp16 rounded = double(float(a)) * float(b) + float(c);
    return float(rounded);
}
inline __nv_bfloat16 __hfma(__nv_bfloat16 a, __nv_bfloat16 b, __nv_bfloat16 c) { return fmaf(a, b, c); }
CUDAPORT_HALF_FUNCTIONS(__half, __half2)
CUDAPORT_HALF_FUNCTIONS(__nv_bfloat16, __nv_bfloat162)
CUDAPORT_HALF_CONVERSIONS(__half, __half2, half)
CUDAPORT_HALF_CONVERSIONS(__nv_bfloat16, __nv_bfloat162, bfloat16)
inline __half2 __halves2half2(__half a, __half b) { return {a, b}; }
inline __half2 make_half2(__half a, __half b) { return {a, b}; }
inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
inline __nv_bfloat162 make_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
inline unsigned short __half_as_ushort(__half a) { return a.__x; }
inline __half __ushort_as_half(unsigned short a) { __half result; result.__x = a; return result; }
inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 a) { return a.__x; }
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short a) { __nv_bfloat16 result; result.__x = a; return result; }
