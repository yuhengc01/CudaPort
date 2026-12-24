// CUDA's 16-bit numbers. Metal has them too, with the same bits.
typedef half half_cuda;
typedef half __half;
typedef half2 __half2;
typedef half4 __half4;
typedef bfloat __nv_bfloat16;
typedef bfloat nv_bfloat16;
typedef bfloat2 __nv_bfloat162;
typedef bfloat2 nv_bfloat162;
inline half __hfma(half a, half b, half c) { return metal::fma(a, b, c); }
inline bfloat __hfma(bfloat a, bfloat b, bfloat c) { return bfloat(metal::fma(float(a), float(b), float(c))); }
CUDAPORT_HALF_FUNCTIONS(half, half2)
CUDAPORT_HALF_FUNCTIONS(bfloat, bfloat2)
CUDAPORT_HALF_CONVERSIONS(half, half2, half)
CUDAPORT_HALF_CONVERSIONS(bfloat, bfloat2, bfloat16)
inline __half2 __halves2half2(half a, half b) { return __half2{a, b}; }
inline __half2 make_half2(half a, half b) { return __half2{a, b}; }
inline __nv_bfloat162 __halves2bfloat162(bfloat a, bfloat b) { return __nv_bfloat162{a, b}; }
inline __nv_bfloat162 make_bfloat162(bfloat a, bfloat b) { return __nv_bfloat162{a, b}; }
inline ushort __half_as_ushort(half a) { return as_type<ushort>(a); }
inline half __ushort_as_half(ushort a) { return as_type<half>(a); }
inline ushort __bfloat16_as_ushort(bfloat a) { return as_type<ushort>(a); }
inline bfloat __ushort_as_bfloat16(ushort a) { return as_type<bfloat>(a); }
#define CUDAPORT_PAIR_ATOMIC(memory, pair) \
    inline pair atomicAdd(memory pair* p, pair value) { \
        uint old = *(memory volatile uint*)p; \
        for (uint seen;; old = seen) { \
            seen = atomicCAS((memory uint*)p, old, as_type<uint>(pair(as_type<pair>(old) + value))); \
            if (seen == old) return as_type<pair>(old); \
        } \
    }
#define CUDAPORT_HALF_ATOMIC(type, pair) \
    CUDAPORT_PAIR_ATOMIC(device, pair) CUDAPORT_PAIR_ATOMIC(threadgroup, pair) \
    inline type atomicAdd(device type* p, type value) { /* Metal has none this small, so add -0 to the other half. */ \
        return (ulong)p & 2 ? atomicAdd((device pair*)(p - 1), pair(type(-0.0f), value)).y \
                            : atomicAdd((device pair*)p, pair(value, type(-0.0f))).x; \
    }
CUDAPORT_HALF_ATOMIC(half, half2)
CUDAPORT_HALF_ATOMIC(bfloat, bfloat2)
