// CUDA's functions for 16-bit numbers. Both the CPU's compiler and Metal's read this file; T2 is a pair of T.
#define CUDAPORT_HALF_1(T, name, value) inline T name(T a) { return value; }
#define CUDAPORT_HALF_2(T, name, value) inline T name(T a, T b) { return value; }
#define CUDAPORT_HALF_TEST(T, name, value) inline bool name(T a, T b) { return value; }
#define CUDAPORT_HALF_MATH(T, T2, name) \
    inline T h##name(T a) { return T(name##f(float(a))); } \
    inline T2 h##name##2(T2 a) { return T2{h##name(a.x), h##name(a.y)}; }
#define CUDAPORT_HALF_PAIRS(T, T2, name) \
    inline T2 name##2(T2 a, T2 b) { return T2{name(a.x, b.x), name(a.y, b.y)}; }
#define CUDAPORT_HALF_COMPARE(T, T2, name, test) \
    CUDAPORT_HALF_TEST(T, name, a test b) \
    inline T2 name##2(T2 a, T2 b) { return T2{T(a.x test b.x ? 1.0f : 0.0f), T(a.y test b.y ? 1.0f : 0.0f)}; }
#define CUDAPORT_HALF_FUNCTIONS(T, T2) \
    CUDAPORT_HALF_2(T, __hadd, a + b) CUDAPORT_HALF_PAIRS(T, T2, __hadd) \
    CUDAPORT_HALF_2(T, __hsub, a - b) CUDAPORT_HALF_PAIRS(T, T2, __hsub) \
    CUDAPORT_HALF_2(T, __hmul, a * b) CUDAPORT_HALF_PAIRS(T, T2, __hmul) \
    CUDAPORT_HALF_2(T, __hdiv, a / b) CUDAPORT_HALF_PAIRS(T, T2, __hdiv) \
    CUDAPORT_HALF_2(T, __hmax, a != a ? b : b != b ? a : a > b ? a : b) CUDAPORT_HALF_PAIRS(T, T2, __hmax) \
    CUDAPORT_HALF_2(T, __hmin, a != a ? b : b != b ? a : a < b ? a : b) CUDAPORT_HALF_PAIRS(T, T2, __hmin) \
    CUDAPORT_HALF_1(T, __hneg, -a) CUDAPORT_HALF_1(T2, __hneg2, (T2{-a.x, -a.y})) \
    CUDAPORT_HALF_1(T, __habs, T(fabsf(float(a)))) CUDAPORT_HALF_1(T2, __habs2, (T2{__habs(a.x), __habs(a.y)})) \
    inline T2 __hfma2(T2 a, T2 b, T2 c) { return T2{__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)}; } \
    CUDAPORT_HALF_COMPARE(T, T2, __heq, ==) CUDAPORT_HALF_COMPARE(T, T2, __hne, !=) \
    CUDAPORT_HALF_COMPARE(T, T2, __hlt, <) CUDAPORT_HALF_COMPARE(T, T2, __hle, <=) \
    CUDAPORT_HALF_COMPARE(T, T2, __hgt, >) CUDAPORT_HALF_COMPARE(T, T2, __hge, >=) \
    inline int __hisnan(T a) { return a != a; } \
    CUDAPORT_HALF_MATH(T, T2, sqrt) CUDAPORT_HALF_MATH(T, T2, rsqrt) CUDAPORT_HALF_MATH(T, T2, exp) \
    CUDAPORT_HALF_MATH(T, T2, exp2) CUDAPORT_HALF_MATH(T, T2, log) CUDAPORT_HALF_MATH(T, T2, log2) \
    CUDAPORT_HALF_MATH(T, T2, cos) CUDAPORT_HALF_MATH(T, T2, sin) CUDAPORT_HALF_MATH(T, T2, tanh) \
    CUDAPORT_HALF_MATH(T, T2, ceil) CUDAPORT_HALF_MATH(T, T2, floor) CUDAPORT_HALF_MATH(T, T2, trunc) \
    CUDAPORT_HALF_MATH(T, T2, rint)
// The functions with a type in their name, such as __half2float and __bfloat162float.
#define CUDAPORT_HALF_CONVERSIONS(T, T2, name) \
    inline float __##name##2float(T a) { return float(a); } \
    inline T __float2##name(float a) { return T(a); } \
    inline T __float2##name##_rn(float a) { return T(a); } \
    inline float2 __##name##22float2(T2 a) { return make_float2(float(a.x), float(a.y)); } \
    inline T2 __floats2##name##2_rn(float a, float b) { return T2{T(a), T(b)}; } \
    inline T2 __float22##name##2_rn(float2 a) { return T2{T(a.x), T(a.y)}; } \
    inline T2 __float2##name##2_rn(float a) { return T2{T(a), T(a)}; } \
    inline T2 __##name##2##name##2(T a) { return T2{a, a}; } \
    inline T __low2##name(T2 a) { return a.x; } \
    inline T __high2##name(T2 a) { return a.y; } \
    inline float __low2float(T2 a) { return float(a.x); } \
    inline float __high2float(T2 a) { return float(a.y); } \
    inline int __##name##2int_rn(T a) { return int(rintf(float(a))); } \
    inline int __##name##2int_rz(T a) { return int(float(a)); } \
    inline T __int2##name##_rn(int a) { return T(float(a)); }
