// CUDA's double for GPUs without 64-bit floating point: IEEE numbers calculated with whole numbers.
// + - * / sqrt, comparisons and conversions give exactly the results of real hardware. The other
// functions use 64-bit fixed-point numbers inside, and are at most 4 units in the last place away.
// These stay functions of their own: pasted in everywhere, they make kernels too large for Metal's compiler.
#define CUDAPORT_CALL __attribute__((noinline))
struct double_cuda;
namespace cudaport {
constant ulong f64_infinity = 0x7ff0000000000000ul, f64_nan = 0x7ff8000000000000ul, f64_sign = 0x8000000000000000ul;
constant ulong f64_fraction = 0x000ffffffffffffful, f64_hidden = 0x0010000000000000ul;

inline ulong shift_right(ulong f, int by) {  // Lost bits stay visible in the last one, for rounding.
    return by <= 0 ? f : by > 63 ? ulong(f != 0) : (f >> by) | ulong((f << (64 - by)) != 0);
}

// The double nearest to f * 2^(e - 1085). Ties go to the even one.
CUDAPORT_CALL ulong round_f64(ulong sign, int e, ulong f) {
    if (f == 0) return sign;
    const int lead = metal::clz(f);
    if (lead == 0) {
        f = shift_right(f, 1);
        ++e;
    } else {
        f <<= lead - 1;
        e -= lead - 1;
    }
    if (e >= 0x7ff) return sign | f64_infinity;
    if (e < 1) {
        f = shift_right(f, 1 - e);
        e = 1;
    }
    const ulong low = f & 0x3ff;
    f >>= 10;
    f += ulong(low > 0x200 || (low == 0x200 && (f & 1)));
    return sign | ((ulong(e - 1) << 52) + f);  // Carries into the exponent, and up to infinity.
}

struct parts {  // |x| = f * 2^(e - 1085), with bit 62 of f set.
    ulong f;
    int e;
};
inline parts take_apart(ulong x) {
    const int e = int(x >> 52) & 0x7ff;
    ulong f = x & f64_fraction;
    if (e) return {(f | f64_hidden) << 10, e};
    const int lead = metal::clz(f);
    return {f << (lead - 1), 12 - lead};
}

CUDAPORT_CALL ulong add_f64(ulong a, ulong b) {
    if ((a & ~f64_sign) < (b & ~f64_sign)) {
        const ulong t = a;
        a = b;
        b = t;
    }
    const ulong ma = a & ~f64_sign, mb = b & ~f64_sign, sign = a & f64_sign;
    const bool subtract = (a ^ b) >> 63;
    if (ma >= f64_infinity) return ma > f64_infinity || (mb == f64_infinity && subtract) ? f64_nan : a;
    int ea = int(ma >> 52), eb = int(mb >> 52);
    ulong fa = ((ma & f64_fraction) | (ea ? f64_hidden : 0)) << 10, fb = ((mb & f64_fraction) | (eb ? f64_hidden : 0)) << 10;
    ea += !ea;
    eb += !eb;
    fb = shift_right(fb, ea - eb);
    const ulong f = subtract ? fa - fb : fa + fb;
    return f == 0 ? (subtract ? 0 : sign) : round_f64(sign, ea, f);
}

CUDAPORT_CALL ulong mul_f64(ulong a, ulong b) {
    const ulong sign = (a ^ b) & f64_sign, ma = a & ~f64_sign, mb = b & ~f64_sign;
    if (ma >= f64_infinity || mb >= f64_infinity)
        return ma > f64_infinity || mb > f64_infinity || ma == 0 || mb == 0 ? f64_nan : sign | f64_infinity;
    if (ma == 0 || mb == 0) return sign;
    const parts x = take_apart(ma), y = take_apart(mb);
    const ulong low = x.f * (y.f << 1);
    return round_f64(sign, x.e + y.e - 1022, metal::mulhi(x.f, y.f << 1) | ulong(low != 0));
}

// 2^126 / b for b with its top bit set, a few units too large or small.
inline ulong reciprocal(ulong b) {
    ulong r = ulong(1.0f / (float(b >> 40) * 0x1p-24f) * 0x1p62f);
    for (int i = 0; i < 2; ++i) {
        const long off = long((1ul << 62) - metal::mulhi(b, r));
        r += ulong(metal::mulhi(long(r >> 1), off << 3));  // Halved, because r may need all 64 bits.
    }
    return r;
}

CUDAPORT_CALL ulong div_f64(ulong a, ulong b) {
    const ulong sign = (a ^ b) & f64_sign, ma = a & ~f64_sign, mb = b & ~f64_sign;
    if (ma >= f64_infinity || mb >= f64_infinity) {
        if (ma > f64_infinity || mb > f64_infinity || ma == mb) return f64_nan;
        return ma == f64_infinity ? sign | f64_infinity : sign;
    }
    if (mb == 0) return ma == 0 ? f64_nan : sign | f64_infinity;
    if (ma == 0) return sign;
    const parts x = take_apart(ma), y = take_apart(mb);
    const ulong fa = x.f >> 10, fb = y.f >> 10;
    ulong q = metal::mulhi(x.f << 1, reciprocal(y.f << 1)) >> 6;  // About fa * 2^56 / fb; the remainder makes it exact.
    long left = long((fa << 56) - q * fb);
    while (left < 0) {
        --q;
        left += long(fb);
    }
    while (left >= long(fb)) {
        ++q;
        left -= long(fb);
    }
    return round_f64(sign, x.e - y.e + 1023, (q << 6) | ulong(left != 0));
}

CUDAPORT_CALL ulong sqrt_f64(ulong a) {
    if (a == f64_sign || a == 0 || a == f64_infinity) return a;
    if (a > f64_infinity) return f64_nan;
    const parts x = take_apart(a);
    const bool odd = x.e & 1;
    const ulong m = odd ? x.f : x.f << 1;  // From 2^62 to 2^64, for a number between 1/4 and 1.
    ulong r = ulong(metal::rsqrt(float(m >> 40) * 0x1p-24f) * 0x1p62f);
    for (int i = 0; i < 2; ++i) {
        const long off = long((1ul << 60) - metal::mulhi(m, metal::mulhi(r, r)));
        r += ulong(metal::mulhi(long(r >> 1), off << 4));
    }
    ulong s = metal::mulhi(m, r) >> 6;  // About sqrt(m * 2^48); the remainder makes it exact.
    long left = long((m << 48) - s * s);
    while (left < 0) {
        --s;
        left += long(2 * s + 1);
    }
    while (left > long(2 * s)) {
        left -= long(2 * s + 1);
        ++s;
    }
    return round_f64(0, (odd ? x.e - 1021 : x.e - 1022) / 2 + 1022, (s << 7) | ulong(left != 0));
}

// a * b + c, rounded once.
CUDAPORT_CALL ulong fma_f64(ulong a, ulong b, ulong c) {
    const ulong ma = a & ~f64_sign, mb = b & ~f64_sign, mc = c & ~f64_sign;
    if (ma >= f64_infinity || mb >= f64_infinity || mc >= f64_infinity || ma == 0 || mb == 0) return add_f64(mul_f64(a, b), c);
    if (mc == 0 && mul_f64(a, b) << 1) return mul_f64(a, b);
    const parts x = take_apart(ma), y = take_apart(mb), z = mc ? take_apart(mc) : parts{0, 0};
    // Both in 128 bits, with the highest one in bit 126.
    ulong high = metal::mulhi(x.f, y.f), low = x.f * y.f;
    const int lead = metal::clz(high) - 1;
    if (lead) {
        high = (high << lead) | (low >> (64 - lead));
        low <<= lead;
    }
    int e = x.e + y.e - 2170 - lead;  // The product is (high, low) * 2^e.
    ulong sign = (a ^ b) & f64_sign, high2 = z.f, low2 = 0;
    const bool subtract = ((a ^ b ^ c) & f64_sign) != 0;
    int behind = mc ? e - (z.e - 1149) : 0;
    if (mc && (behind < 0 || (behind == 0 && high < high2))) {
        const ulong h = high, l = low;
        high = high2, low = low2, high2 = h, low2 = l;
        e = z.e - 1149;
        behind = -behind;
        sign = c & f64_sign;
    }
    if (behind >= 64) {
        low2 = shift_right(high2, behind - 64) | ulong(low2 != 0);
        high2 = 0;
    } else if (behind) {
        low2 = (high2 << (64 - behind)) | shift_right(low2, behind);
        high2 >>= behind;
    }
    if (subtract) {
        high -= high2 + ulong(low < low2);
        low -= low2;
    } else {
        low += low2;
        high += high2 + ulong(low < low2);
    }
    if (high == 0) {
        if (low == 0) return 0;
        high = low;
        low = 0;
        e -= 64;
    }
    const int more = metal::clz(high);
    if (more) {
        high = (high << more) | (low >> (64 - more));
        low <<= more;
        e -= more;
    }
    return round_f64(sign, e + 64 + 1085, high | ulong(low != 0));
}

// Conversions
CUDAPORT_CALL ulong from_ulong(ulong x, ulong sign) {
    return round_f64(sign, 1085, x);
}
inline ulong from_float(float x) {
    const uint bits = as_type<uint>(x);
    const ulong sign = ulong(bits & 0x80000000u) << 32;
    const uint e = (bits >> 23) & 0xff, f = bits & 0x7fffff;
    if (e == 0xff) return f ? f64_nan : sign | f64_infinity;
    if (e == 0) return round_f64(sign, 1085 - 149, f);
    return sign | (ulong(e + 896) << 52) | (ulong(f) << 29);
}
inline float to_float(ulong x) {
    const uint sign = uint(x >> 32) & 0x80000000u;
    const ulong m = x & ~f64_sign;
    if (m >= f64_infinity) return as_type<float>(m > f64_infinity ? 0x7fc00000u : sign | 0x7f800000u);
    int e = int(m >> 52) - 896;
    ulong f = (m & f64_fraction) | f64_hidden;
    if (e >= 0xff) return as_type<float>(sign | 0x7f800000u);
    if (e < 1) {
        f = shift_right(f, 1 - e);
        e = 1;
    }
    const uint low = uint(f) & 0x1fffffff;
    uint r = uint(f >> 29);
    r += uint(low > 0x10000000 || (low == 0x10000000 && (r & 1)));
    return as_type<float>(sign | ((uint(e - 1) << 23) + r));
}
inline ulong whole_part(ulong x, ulong most) {  // Of |x|, at most `most`.
    const int e = int(x >> 52) & 0x7ff;
    const ulong f = (x & f64_fraction) | f64_hidden;
    if (e < 1023) return 0;
    if (e > 1023 + 63) return most;
    return metal::min(e <= 1075 ? f >> (1075 - e) : f << (e - 1075), most);
}
inline long to_long(ulong x, ulong most) {  // Too large numbers become the largest one, as in CUDA.
    if ((x & ~f64_sign) > f64_infinity) return 0;
    return x >> 63 ? long(0 - whole_part(x, most + 1)) : long(whole_part(x, most));
}
CUDAPORT_CALL ulong to_ulong(ulong x, ulong most) {
    return x >> 63 || x > f64_infinity ? 0 : whole_part(x, most);
}
}  // namespace cudaport

#define CUDAPORT_CONVERT_TO(space) \
    constexpr operator bool() const space { return (bits << 1) != 0; } \
    operator float() const space { return cudaport::to_float(bits); } \
    operator half() const space { return half(cudaport::to_float(bits)); } \
    operator char() const space { return char(cudaport::to_long(bits, 0x7fffffff)); } \
    operator short() const space { return short(cudaport::to_long(bits, 0x7fffffff)); } \
    operator int() const space { return int(cudaport::to_long(bits, 0x7fffffff)); } \
    operator long() const space { return cudaport::to_long(bits, 0x7ffffffffffffffful); } \
    operator uchar() const space { return uchar(cudaport::to_ulong(bits, 0xffffffff)); } \
    operator ushort() const space { return ushort(cudaport::to_ulong(bits, 0xffffffff)); } \
    operator uint() const space { return uint(cudaport::to_ulong(bits, 0xffffffff)); } \
    operator ulong() const space { return cudaport::to_ulong(bits, ~0ul); }

struct double_cuda {
    ulong bits;
    double_cuda() thread = default;
    double_cuda() device = default;
    double_cuda() threadgroup = default;
    double_cuda() constant = default;
    double_cuda(float x) : bits(cudaport::from_float(x)) {}
    double_cuda(half x) : bits(cudaport::from_float(float(x))) {}
    double_cuda(ulong x) : bits(cudaport::from_ulong(x, 0)) {}
    double_cuda(uint x) : bits(cudaport::from_ulong(x, 0)) {}
    double_cuda(ushort x) : bits(cudaport::from_ulong(x, 0)) {}
    double_cuda(uchar x) : bits(cudaport::from_ulong(x, 0)) {}
    double_cuda(bool x) : bits(cudaport::from_ulong(x, 0)) {}
    double_cuda(long x) : bits(cudaport::from_ulong(x < 0 ? 0 - ulong(x) : ulong(x), x < 0 ? cudaport::f64_sign : 0)) {}
    double_cuda(int x) : double_cuda(long(x)) {}
    double_cuda(short x) : double_cuda(long(x)) {}
    double_cuda(char x) : double_cuda(long(x)) {}
    constexpr double_cuda(ulong x, int) : bits(x) {}
    CUDAPORT_CONVERT_TO(thread)
    CUDAPORT_CONVERT_TO(device)
    CUDAPORT_CONVERT_TO(threadgroup)
    CUDAPORT_CONVERT_TO(constant)
};
#undef CUDAPORT_CONVERT_TO
#define CUDAPORT_F64(bits) double_cuda(bits, 0)  // How the translator writes a number such as 0.1.

#define CUDAPORT_NUMBER typename T, typename = metal::enable_if_t<metal::is_arithmetic<T>::value>
#define CUDAPORT_MIXED(result, name) \
    template <CUDAPORT_NUMBER> inline result name(T a, double_cuda b) { return name(double_cuda(a), b); } \
    template <CUDAPORT_NUMBER> inline result name(double_cuda a, T b) { return name(a, double_cuda(b)); }
#define CUDAPORT_OPERATOR(symbol, calculate) \
    inline double_cuda operator symbol(double_cuda a, double_cuda b) { return CUDAPORT_F64(calculate); } \
    CUDAPORT_MIXED(double_cuda, operator symbol) \
    CUDAPORT_ASSIGN(symbol, device) \
    CUDAPORT_ASSIGN(symbol, thread) \
    CUDAPORT_ASSIGN(symbol, threadgroup)
#define CUDAPORT_ASSIGN(symbol, space) \
    inline space double_cuda& operator symbol##=(space double_cuda& a, double_cuda b) { a = double_cuda(a) symbol b; return a; } \
    template <CUDAPORT_NUMBER> inline space double_cuda& operator symbol##=(space double_cuda& a, T b) { \
        a = double_cuda(a) symbol double_cuda(b); return a; } \
    template <CUDAPORT_NUMBER> inline space T& operator symbol##=(space T& a, double_cuda b) { \
        a = T(double_cuda(T(a)) symbol b); return a; }
CUDAPORT_OPERATOR(+, cudaport::add_f64(a.bits, b.bits))
CUDAPORT_OPERATOR(-, cudaport::add_f64(a.bits, b.bits ^ cudaport::f64_sign))
CUDAPORT_OPERATOR(*, cudaport::mul_f64(a.bits, b.bits))
CUDAPORT_OPERATOR(/, cudaport::div_f64(a.bits, b.bits))
inline double_cuda operator-(double_cuda a) { return CUDAPORT_F64(a.bits ^ cudaport::f64_sign); }
inline double_cuda operator+(double_cuda a) { return a; }
#define CUDAPORT_STEP(space) \
    inline space double_cuda& operator++(space double_cuda& a) { return a += 1; } \
    inline space double_cuda& operator--(space double_cuda& a) { return a -= 1; } \
    inline double_cuda operator++(space double_cuda& a, int) { const double_cuda old = a; a += 1; return old; } \
    inline double_cuda operator--(space double_cuda& a, int) { const double_cuda old = a; a -= 1; return old; }
CUDAPORT_STEP(device)
CUDAPORT_STEP(thread)
CUDAPORT_STEP(threadgroup)

CUDAPORT_VECTOR(double_cuda, double, 16, 16)
#define double1 cuda_double1
#define double2 cuda_double2
#define double3 cuda_double3
#define double4 cuda_double4

inline bool isnan(double_cuda x) { return (x.bits & ~cudaport::f64_sign) > cudaport::f64_infinity; }
inline bool isinf(double_cuda x) { return (x.bits & ~cudaport::f64_sign) == cudaport::f64_infinity; }
inline int __double2hiint(double_cuda x) { return int(x.bits >> 32); }
inline int __double2loint(double_cuda x) { return int(x.bits); }
inline double_cuda __hiloint2double(int high, int low) { return CUDAPORT_F64((ulong(uint(high)) << 32) | uint(low)); }
inline bool isfinite(double_cuda x) { return (x.bits & ~cudaport::f64_sign) < cudaport::f64_infinity; }
inline bool signbit(double_cuda x) { return x.bits >> 63; }
namespace cudaport {
inline long in_order(double_cuda x) {  // Whole numbers in the same order as the doubles.
    return x.bits >> 63 ? -long(x.bits & ~f64_sign) : long(x.bits);
}
}
inline bool operator==(double_cuda a, double_cuda b) { return !isnan(a) && !isnan(b) && cudaport::in_order(a) == cudaport::in_order(b); }
inline bool operator!=(double_cuda a, double_cuda b) { return !(a == b); }
inline bool operator<(double_cuda a, double_cuda b) { return !isnan(a) && !isnan(b) && cudaport::in_order(a) < cudaport::in_order(b); }
inline bool operator<=(double_cuda a, double_cuda b) { return !isnan(a) && !isnan(b) && cudaport::in_order(a) <= cudaport::in_order(b); }
inline bool operator>(double_cuda a, double_cuda b) { return b < a; }
inline bool operator>=(double_cuda a, double_cuda b) { return b <= a; }
CUDAPORT_MIXED(bool, operator==)
CUDAPORT_MIXED(bool, operator!=)
CUDAPORT_MIXED(bool, operator<)
CUDAPORT_MIXED(bool, operator<=)
CUDAPORT_MIXED(bool, operator>)
CUDAPORT_MIXED(bool, operator>=)

// Math
#define CUDAPORT_MATH64(name) CUDAPORT_MIXED(double_cuda, name)
inline double_cuda sqrt(double_cuda x) { return CUDAPORT_F64(cudaport::sqrt_f64(x.bits)); }
inline double_cuda rsqrt(double_cuda x) { return 1 / sqrt(x); }
inline double_cuda fabs(double_cuda x) { return CUDAPORT_F64(x.bits & ~cudaport::f64_sign); }
inline double_cuda abs(double_cuda x) { return fabs(x); }
inline double_cuda copysign(double_cuda x, double_cuda y) {
    return CUDAPORT_F64((x.bits & ~cudaport::f64_sign) | (y.bits & cudaport::f64_sign));
}
inline double_cuda fmin(double_cuda a, double_cuda b) { return isnan(a) || b < a || (b == a && signbit(b)) ? b : a; }
inline double_cuda fmax(double_cuda a, double_cuda b) { return isnan(a) || b > a || (b == a && signbit(a)) ? b : a; }
inline double_cuda min(double_cuda a, double_cuda b) { return fmin(a, b); }
inline double_cuda max(double_cuda a, double_cuda b) { return fmax(a, b); }
CUDAPORT_MATH64(copysign)
CUDAPORT_MATH64(fmin)
CUDAPORT_MATH64(fmax)
inline double_cuda fdim(double_cuda x, double_cuda y) { return x <= y ? double_cuda(0) : x - y; }
CUDAPORT_MATH64(fdim)
CUDAPORT_MATH64(min)
CUDAPORT_MATH64(max)
inline double_cuda trunc(double_cuda x) {
    const int e = int(x.bits >> 52) & 0x7ff;
    if (e >= 1075) return x;
    return CUDAPORT_F64(x.bits & (e < 1023 ? cudaport::f64_sign : ~(cudaport::f64_fraction >> (e - 1023))));
}
inline double_cuda floor(double_cuda x) {
    const double_cuda t = trunc(x);
    return t.bits != x.bits && signbit(x) ? t - 1 : t;
}
inline double_cuda ceil(double_cuda x) { return -floor(-x); }
inline double_cuda round(double_cuda x) {
    const double_cuda t = trunc(x);
    return copysign(fabs(x - t) >= 0.5f ? fabs(t) + 1 : fabs(t), x);
}
inline double_cuda rint(double_cuda x) {
    const double_cuda big = CUDAPORT_F64(0x4330000000000000ul);  // 2^52: adding it rounds to a whole number.
    return fabs(x) >= big ? x : copysign(fabs(x) + big - big, x);
}
inline double_cuda nearbyint(double_cuda x) { return rint(x); }
inline long lrint(double_cuda x) { return long(rint(x)); }
inline long llrint(double_cuda x) { return long(rint(x)); }
inline long lround(double_cuda x) { return long(round(x)); }
inline long llround(double_cuda x) { return long(round(x)); }
CUDAPORT_CALL double_cuda fmod(double_cuda a, double_cuda b) {
    if (isnan(a) || isnan(b) || isinf(a) || b == 0) return CUDAPORT_F64(cudaport::f64_nan);
    if (isinf(b) || fabs(a) < fabs(b)) return a;
    if (a == 0) return a;
    const cudaport::parts x = cudaport::take_apart(a.bits), y = cudaport::take_apart(b.bits);
    ulong f = x.f;
    for (int e = x.e; f && e > y.e; --e) {
        if (f >= y.f) f -= y.f;
        f <<= 1;
    }
    if (f >= y.f) f -= y.f;
    return CUDAPORT_F64(cudaport::round_f64(a.bits & cudaport::f64_sign, y.e, f));
}
CUDAPORT_MATH64(fmod)

namespace cudaport {
// c[0] + z * (c[1] + z * (c[2] + ...)), where z is a fraction with 64 bits.
template <typename Table>
inline ulong polynomial(Table c, int last, ulong z, bool alternate) {
    ulong sum = c[last];
    while (last-- > 0) sum = alternate ? c[last] - metal::mulhi(sum, z) : c[last] + metal::mulhi(sum, z);
    return sum;
}

// 2^t for t = whole + fraction / 2^64.
constant ulong exp_terms[] = {0x8000000000000000ul, 0x58b90bfbe8e7bcd6ul, 0x1ebfbdff82c58ea8ul, 0x071ac235c1282fe3ul, 0x013b2ab6fba4e773ul, 0x002bb0ffcf14ce62ul, 0x00050c244be1b1e2ul, 0x00007ff2ff1622c3ul, 0x00000b160111d2e4ul, 0x000000da929e9caful, 0x0000000f267a8ac6ul, 0x00000000f465639bul, 0x000000000e1deb28ul, 0x0000000000c0b0caul, 0x0000000000098a4bul, 0x00000000000070dcul, 0x00000000000004e4ul, 0x0000000000000033ul, 0x0000000000000002ul, 0x0000000000000000ul, 0x0000000000000000ul};
inline double_cuda power_of_2(int whole, ulong fraction) {
    return CUDAPORT_F64(round_f64(0, whole + 1022, polynomial(exp_terms, 20, fraction, false)));
}
// 2^(f * factor * 2^(e - 1085)), where f * factor takes 128 bits and the factor has `below` bits after its point.
CUDAPORT_CALL double_cuda power_of_2_product(ulong f, int e, ulong high, ulong low, int below, bool negative) {
    ulong a = metal::mulhi(f, high), b = f * high;
    const ulong c = metal::mulhi(f, low);
    b += c;
    a += ulong(b < c);
    // Now the exponent is (a * 2^64 + b) * 2^-shift.
    const int shift = 1085 - e + below;
    int whole = 0;
    ulong fraction;
    if (shift <= 64 + 40) {  // At least 2^23.
        return CUDAPORT_F64(negative ? 0 : f64_infinity);
    } else if (shift < 128) {
        whole = int(metal::min(a >> (shift - 64), 1ul << 24));
        fraction = (a << (128 - shift)) | (b >> (shift - 64));
    } else {
        fraction = shift == 128 ? a : shift < 192 ? a >> (shift - 128) : 0;
    }
    if (whole > 1100) return CUDAPORT_F64(negative ? 0 : f64_infinity);
    if (negative) {
        whole = -whole - (fraction != 0);
        fraction = 0 - fraction;
    }
    return power_of_2(whole, fraction);
}

struct log_parts {  // log2(x) = whole + fraction * 2^(e - 1085), with the sign of the fraction apart.
    int whole;
    bool negative;
    ulong fraction;
    int e;
};
constant ulong atanh_terms[] = {0x8000000000000000ul, 0x2aaaaaaaaaaaaaaaul, 0x1999999999999999ul, 0x1249249249249249ul, 0x0e38e38e38e38e38ul, 0x0ba2e8ba2e8ba2e8ul, 0x09d89d89d89d89d8ul, 0x0888888888888888ul, 0x0787878787878787ul, 0x06bca1af286bca1aul, 0x0618618618618618ul, 0x0590b21642c8590bul, 0x051eb851eb851eb8ul, 0x04bda12f684bda12ul};
CUDAPORT_CALL log_parts log2_parts(ulong x) {
    parts p = take_apart(x);
    ulong m = p.f << 1;  // From 1 to 2, with 63 bits after the point.
    int whole = p.e - 1023;
    // Between sqrt(1/2) and sqrt(2), where log2((1 + s) / (1 - s)) converges fast.
    const bool upper = m > 0xb504f333f9de6484ul;
    if (upper) ++whole;
    const ulong one = 1ul << 63;
    ulong top = upper ? 0 - m : m - one;            // |m - 1|, or |m / 2 - 1| * 2, both with 63 bits.
    const ulong bottom = (m >> 1) + (upper ? one : one >> 1);  // (m + 1) / 2, or (m / 2 + 1).
    if (top == 0) return {whole, false, 0, 0};
    // s = top / (2 * bottom), or for the upper half (top / 2) / bottom.
    const int lead = metal::clz(top);
    const int lead_bottom = metal::clz(bottom);
    const ulong s = metal::mulhi(top << lead, reciprocal(bottom << lead_bottom));  // About 2^62 times the quotient.
    const int s_bits = 62 + lead - lead_bottom + 1;                                 // Bits after the point of s.
    const ulong z = s_bits >= 96 ? 0 : metal::mulhi(s, s) >> (2 * s_bits - 128);    // s * s, with 64 bits.
    const ulong series = metal::mulhi(polynomial(atanh_terms, 13, z, false), 0xb8aa3b295c17f0bcul);  // 61 bits.
    const ulong f = metal::mulhi(s, series);
    return {whole, upper, f, 1085 + 64 - 61 - s_bits};
}
inline double_cuda log_with(double_cuda x, ulong factor, int factor_bits) {  // log2(x) * factor
    if (isnan(x) || (signbit(x) && x != 0)) return CUDAPORT_F64(f64_nan);
    if (x == 0) return CUDAPORT_F64(f64_sign | f64_infinity);
    if (isinf(x)) return x;
    const log_parts l = log2_parts(x.bits);
    if (l.whole == 0) {
        const int lead = l.fraction ? metal::clz(l.fraction) : 0;
        return CUDAPORT_F64(round_f64(l.negative ? f64_sign : 0, l.e - lead + 64 - factor_bits, metal::mulhi(l.fraction << lead, factor)));
    }
    // The whole part has at most 11 bits; put both together with 52 bits after the point, and more below.
    const bool below = l.whole < 0;
    const int by = 1085 - 63 - l.e;
    const ulong fraction = by < 0 ? l.fraction << -by : shift_right(l.fraction, by);  // 63 bits after the point.
    ulong whole = ulong(below ? -l.whole : l.whole), rest;
    if (below == l.negative) {
        rest = fraction;
    } else if (fraction == 0) {
        rest = 0;
    } else {
        --whole;
        rest = (1ul << 63) - fraction;
    }
    ulong sum = (whole << 63) | rest;  // Bits: the lowest whole bit, then 63 of the rest.
    whole >>= 1;
    const int lead = whole ? metal::clz(whole) : 64;
    int e = 1085 - 63;
    if (whole) {
        sum = (whole << lead) | (lead == 64 ? 0 : sum >> (64 - lead));
        e += 64 - lead;
    } else {
        const int more = metal::clz(sum);
        sum <<= more;
        e -= more;
    }
    return CUDAPORT_F64(round_f64(below ? f64_sign : 0, e + 64 - factor_bits, metal::mulhi(sum, factor)));
}
}  // namespace cudaport

inline double_cuda log2(double_cuda x) { return cudaport::log_with(x, 1ul << 63, 63); }
inline double_cuda log(double_cuda x) { return cudaport::log_with(x, 0xb17217f7d1cf79acul, 64); }
inline double_cuda log10(double_cuda x) { return cudaport::log_with(x, 0x4d104d427de7fbccul, 64); }

namespace cudaport {
CUDAPORT_CALL double_cuda exp_with(double_cuda x, ulong high, ulong low, int below) {
    if (isnan(x)) return x;
    if (isinf(x)) return signbit(x) ? CUDAPORT_F64(0) : x;
    if (x == 0) return CUDAPORT_F64(0x3ff0000000000000ul);
    const parts p = take_apart(x.bits);
    return power_of_2_product(p.f, p.e, high, low, below, signbit(x));
}
}
inline double_cuda exp(double_cuda x) { return cudaport::exp_with(x, 0xb8aa3b295c17f0bcul, 0xbe87fed0691d3e88ul, 63); }
inline double_cuda exp2(double_cuda x) { return cudaport::exp_with(x, 1ul << 63, 0, 63); }
inline double_cuda exp10(double_cuda x) { return cudaport::exp_with(x, 0x6a4d3c25e68dc57ful, 0, 61); }

CUDAPORT_CALL double_cuda pow(double_cuda x, double_cuda y) {
    const double_cuda one = CUDAPORT_F64(0x3ff0000000000000ul);
    if (y == 0 || x == one) return one;
    if (isnan(x) || isnan(y)) return CUDAPORT_F64(cudaport::f64_nan);
    const bool whole = trunc(y) == y, odd = whole && fabs(y) < CUDAPORT_F64(0x4340000000000000ul) && (long(y) & 1);
    const double_cuda size = fabs(x);
    const ulong sign = odd ? x.bits & cudaport::f64_sign : 0;
    if (isinf(y)) return size == one ? one : (size > one) == !signbit(y) ? CUDAPORT_F64(cudaport::f64_infinity) : CUDAPORT_F64(0);
    if (x == 0 || isinf(x)) return CUDAPORT_F64(sign | ((x == 0) == signbit(y) ? cudaport::f64_infinity : 0));
    if (signbit(x) && !whole) return CUDAPORT_F64(cudaport::f64_nan);
    if (whole && fabs(y) <= 3) {  // Common, and exact except for the last rounding of each step.
        const int n = int(fabs(y));
        const double_cuda p = n == 1 ? x : n == 2 ? x * x : x * x * x;
        return signbit(y) ? one / p : p;
    }
    const cudaport::log_parts l = cudaport::log2_parts(size.bits);
    // log2(size) with as many bits as fit, in two words: 11 before the point.
    const bool negative = l.whole < 0 || (l.whole == 0 && l.negative);
    ulong high, low;
    int below;
    if (l.whole == 0) {
        if (l.fraction == 0) return CUDAPORT_F64(one.bits | sign);
        const int lead = metal::clz(l.fraction);
        high = l.fraction << lead;
        low = 0;
        below = 1085 - l.e + lead;
    } else {
        const ulong size_whole = ulong(l.whole < 0 ? -l.whole : l.whole);
        const int shift = 1085 - l.e;  // Bits after the point of the fraction.
        // The fraction with 117 bits after the point: 53 in the high word, 64 in the low one.
        const ulong h = shift - 53 < 64 ? l.fraction >> (shift - 53) : 0;
        const ulong w = shift <= 53 ? 0 : shift < 117 ? l.fraction << (117 - shift) : shift == 117 ? l.fraction : shift < 181 ? l.fraction >> (shift - 117) : 0;
        high = size_whole << 53;
        low = 0;
        if ((l.whole < 0) == l.negative) {
            high += h;
            low = w;
        } else {
            low = 0 - w;
            high -= h + ulong(w != 0);
        }
        const int lead = metal::clz(high);
        if (lead) {
            high = (high << lead) | (low >> (64 - lead));
            low <<= lead;
        }
        below = 53 + lead;
    }
    const cudaport::parts p = cudaport::take_apart(y.bits);
    const double_cuda result = cudaport::power_of_2_product(p.f, p.e, high, low, below, negative != signbit(y));
    return CUDAPORT_F64(result.bits | sign);
}
CUDAPORT_MATH64(pow)

namespace cudaport {
constant ulong two_over_pi[] = {0, 0, 0xa2f9836e4e441529ul, 0xfc2757d1f534ddc0ul, 0xdb6295993c439041ul, 0xfe5163abdebbc561ul, 0xb7246e3a424dd2e0ul, 0x06492eea09d1921cul, 0xfe1deb1cb129a73eul, 0xe88235f52ebb4484ul, 0xe99c7026b45f7e41ul, 0x3991d639835339f4ul, 0x9c845f8bbdf9283bul, 0x1ff897ffde05980ful, 0xef2f118b5a0a6d1ful, 0x6d367ecf27cb09b7ul, 0x4f463f669e5fea2dul, 0x7527bac7ebe5f17bul, 0x3d0739f78a5292eaul, 0x6bfb5fb11f8d5d08ul, 0x56033046fc7b6babul, 0xf0cfbc209af4361dul};
constant ulong sin_terms[] = {0x8000000000000000ul, 0x1555555555555555ul, 0x0111111111111111ul, 0x0006806806806806ul, 0x0000171de3a556c7ul, 0x00000035cc8acfeaul, 0x000000005849184eul, 0x00000000006b9fcful, 0x000000000000654bul, 0x000000000000004bul, 0x0000000000000000ul};
constant ulong cos_terms[] = {0x8000000000000000ul, 0x4000000000000000ul, 0x0555555555555555ul, 0x002d82d82d82d82dul, 0x0000d00d00d00d00ul, 0x0000024fc9f6ef13ul, 0x000000047bb63bfeul, 0x00000000064e5d2aul, 0x000000000006b9fcul, 0x00000000000005a0ul, 0x0000000000000003ul, 0x0000000000000000ul};
// sin(x), or cos(x) if quarter is 1: which quarter of the circle x is in decides about the series.
CUDAPORT_CALL double_cuda sine(double_cuda x, uint quarter) {
    if (!isfinite(x)) return CUDAPORT_F64(f64_nan);
    if (x == 0) return quarter ? CUDAPORT_F64(0x3ff0000000000000ul) : x;
    const parts p = take_apart(x.bits);
    bool negative = signbit(x);
    if (quarter) negative = false;
    // |x| * 2/pi, without the part that is a multiple of 4, in 128 bits: enough even for the doubles that
    // are closest to a multiple of pi/2.
    const int at = p.e - 1085 + 62 + 64;  // The bit of two_over_pi from which on it matters.
    ulong a = 0, b = 0;
    if (at >= 0) {
        const int word = at / 64, bit = at % 64;
        ulong w[4];
        for (int i = 0; i < 4; ++i) {
            const ulong now = two_over_pi[word + i], next = two_over_pi[word + i + 1];
            w[i] = bit ? (now << bit) | (next >> (64 - bit)) : now;
        }
        const ulong c = p.f * w[2] + metal::mulhi(p.f, w[3]);
        const ulong carry = ulong(c < metal::mulhi(p.f, w[3]));
        b = p.f * w[1];
        const ulong d = metal::mulhi(p.f, w[2]) + carry;
        b += d;
        a = p.f * w[0] + metal::mulhi(p.f, w[1]) + ulong(b < d);
    } else {
        // Smaller than 2^-62: sin(x) is x and cos(x) is 1.
        return quarter ? CUDAPORT_F64(0x3ff0000000000000ul) : x;
    }
    // a has two bits before the point.
    uint q = uint(a >> 62);
    ulong high = (a << 2) | (b >> 62), low = b << 2;
    bool back = false;
    if (high >> 63) {  // More than half a quarter: go back from the next one.
        ++q;
        low = 0 - low;
        high = ~high + ulong(low == 0);
        back = true;
    }
    q += quarter;
    if (negative && !quarter) q += 2;
    bool flip = (q & 2) != 0;
    if ((q & 1) == 0 && back) flip = !flip;
    // r = (high, low) * pi/2, at most pi/4.
    int lead = high ? metal::clz(high) : 64 + (low ? metal::clz(low) : 63);
    ulong f = lead >= 64 ? low << (lead - 64) : lead ? (high << lead) | (low >> (64 - lead)) : high;
    f = metal::mulhi(f, 0xc90fdaa22168c235ul);  // r = f * 2^-(63 + lead)
    const ulong r = lead > 62 ? 0 : lead ? f >> (lead - 1) : f << 1;  // r with 64 bits.
    const ulong z = metal::mulhi(r, r);
    const ulong sign = flip ? f64_sign : 0;
    if (q & 1) return CUDAPORT_F64(round_f64(sign, 1085 - 63, polynomial(cos_terms, 11, z, true)));
    return CUDAPORT_F64(round_f64(sign, 1085 - 63 - lead + 1, metal::mulhi(f, polynomial(sin_terms, 10, z, true))));
}
}  // namespace cudaport
inline double_cuda sin(double_cuda x) { return cudaport::sine(x, 0); }
inline double_cuda cos(double_cuda x) { return cudaport::sine(x, 1); }
inline double_cuda tan(double_cuda x) { return sin(x) / cos(x); }

namespace cudaport {
constant ulong atan_terms[] = {0x8000000000000000ul, 0x2aaaaaaaaaaaaaaaul, 0x1999999999999999ul, 0x1249249249249249ul, 0x0e38e38e38e38e38ul, 0x0ba2e8ba2e8ba2e8ul, 0x09d89d89d89d89d8ul, 0x0888888888888888ul, 0x0787878787878787ul, 0x06bca1af286bca1aul, 0x0618618618618618ul, 0x0590b21642c8590bul, 0x051eb851eb851eb8ul, 0x04bda12f684bda12ul, 0x0469ee58469ee584ul, 0x0421084210842108ul, 0x03e0f83e0f83e0f8ul, 0x03a83a83a83a83a8ul, 0x03759f22983759f2ul, 0x0348348348348348ul, 0x031f3831f3831f38ul, 0x02fa0be82fa0be82ul, 0x02d82d82d82d82d8ul, 0x02b9310572620ae4ul};
inline double_cuda small_atan(double_cuda t) {  // |t| up to sqrt(2) - 1.
    if (t == 0 || !isfinite(t)) return t;
    const parts p = take_apart(t.bits);
    const int below = 1085 - p.e;
    const ulong wide = below - 64 >= 64 ? 0 : below > 64 ? p.f >> (below - 64) : p.f << (64 - below);
    return CUDAPORT_F64(round_f64(t.bits & f64_sign, p.e + 1, metal::mulhi(p.f, polynomial(atan_terms, 23, metal::mulhi(wide, wide), true))));
}
}  // namespace cudaport
CUDAPORT_CALL double_cuda atan(double_cuda x) {
    if (isnan(x)) return x;
    const double_cuda half_pi = CUDAPORT_F64(0x3ff921fb54442d18ul), size = fabs(x);
    double_cuda r;
    if (size > 2.414213562f) r = isinf(x) ? half_pi : half_pi - cudaport::small_atan(1 / size);
    else if (size > 0.414213562f) r = CUDAPORT_F64(0x3fe921fb54442d18ul) + cudaport::small_atan((size - 1) / (size + 1));
    else r = cudaport::small_atan(size);
    return copysign(r, x);
}
inline double_cuda atan2(double_cuda y, double_cuda x) {
    if (isnan(x) || isnan(y)) return CUDAPORT_F64(cudaport::f64_nan);
    const double_cuda pi = CUDAPORT_F64(0x400921fb54442d18ul);
    double_cuda r;
    if (y == 0) r = CUDAPORT_F64(0);
    else if (isinf(x) && isinf(y)) r = CUDAPORT_F64(0x3fe921fb54442d18ul);
    else if (x == 0) r = CUDAPORT_F64(0x3ff921fb54442d18ul);
    else r = atan(fabs(y) / fabs(x));
    return copysign(signbit(x) ? pi - r : r, y);
}
CUDAPORT_MATH64(atan2)
inline double_cuda asin(double_cuda x) { return fabs(x) <= 1 ? atan2(x, sqrt((1 - x) * (1 + x))) : CUDAPORT_F64(cudaport::f64_nan); }
inline double_cuda acos(double_cuda x) { return fabs(x) <= 1 ? 2 * atan2(sqrt(1 - x), sqrt(1 + x)) : CUDAPORT_F64(cudaport::f64_nan); }

inline double_cuda fma(double_cuda a, double_cuda b, double_cuda c) { return CUDAPORT_F64(cudaport::fma_f64(a.bits, b.bits, c.bits)); }
inline double_cuda expm1(double_cuda x) {  // exp(x) - 1 without losing the digits of a small x.
    if (!(fabs(x) < 0.5f)) return exp(x) - 1;
    double_cuda sum = 1;
    for (int n = 16; n > 1; --n) sum = 1 + sum * x / n;
    return sum * x;
}
CUDAPORT_CALL double_cuda log1p(double_cuda x) {
    const double_cuda y = 1 + x;
    return y == 1 || isinf(y) ? x : log(y) * (x / (y - 1));
}
CUDAPORT_CALL double_cuda sinh(double_cuda x) {
    const double_cuda t = expm1(fabs(x));
    return copysign(isinf(t) ? t : (t + t / (t + 1)) * 0.5f, x);
}
CUDAPORT_CALL double_cuda cosh(double_cuda x) {
    const double_cuda t = exp(fabs(x));
    return (t + 1 / t) * 0.5f;
}
CUDAPORT_CALL double_cuda tanh(double_cuda x) {
    if (fabs(x) > 20) return copysign(double_cuda(1), x);
    const double_cuda t = expm1(2 * fabs(x));
    return copysign(t / (t + 2), x);
}
CUDAPORT_CALL double_cuda asinh(double_cuda x) {
    const double_cuda a = fabs(x);
    if (!(a < 1e9f)) return isfinite(x) ? copysign(log(a) + CUDAPORT_F64(0x3fe62e42fefa39eful), x) : x;
    return copysign(log1p(a + a * a / (1 + sqrt(a * a + 1))), x);
}
CUDAPORT_CALL double_cuda acosh(double_cuda x) {
    if (x > 1e9f) return log(x) + CUDAPORT_F64(0x3fe62e42fefa39eful);
    const double_cuda t = x - 1;
    return x < 1 ? CUDAPORT_F64(cudaport::f64_nan) : log1p(t + sqrt(t * (t + 2)));
}
CUDAPORT_CALL double_cuda atanh(double_cuda x) {
    const double_cuda a = fabs(x);
    return a > 1 ? CUDAPORT_F64(cudaport::f64_nan) : copysign(log1p(2 * a / (1 - a)) * 0.5f, x);
}
inline double_cuda ldexp(double_cuda x, int e) {
    if (x == 0 || !isfinite(x)) return x;
    const cudaport::parts p = cudaport::take_apart(x.bits & ~cudaport::f64_sign);
    return CUDAPORT_F64(cudaport::round_f64(x.bits & cudaport::f64_sign, p.e + metal::clamp(e, -5000, 5000), p.f));
}
inline double_cuda scalbn(double_cuda x, int e) { return ldexp(x, e); }
#define CUDAPORT_TWO_DOUBLES(memory) \
    inline double_cuda modf(double_cuda x, memory double_cuda* whole) { \
        const double_cuda t = trunc(x); \
        *whole = t; \
        return isinf(x) ? copysign(double_cuda(0), x) : copysign(x - t, x); \
    } \
    inline double_cuda frexp(double_cuda x, memory int* e) { \
        const int power = x == 0 || !isfinite(x) ? 0 : cudaport::take_apart(x.bits & ~cudaport::f64_sign).e - 1022; \
        *e = power; \
        return ldexp(x, -power); \
    }
CUDAPORT_TWO_DOUBLES(device)
CUDAPORT_TWO_DOUBLES(thread)
CUDAPORT_TWO_DOUBLES(threadgroup)
#undef CUDAPORT_TWO_DOUBLES
// sin(pi * (x + quarters / 2)): takes away the nearest multiple of 1/2, which is exact.
CUDAPORT_CALL double_cuda sine_of_pi(double_cuda x, int quarters) {
    if (!isfinite(x)) return CUDAPORT_F64(cudaport::f64_nan);
    const double_cuda half_turns = x - 2 * rint(x * 0.5f), nearest = rint(2 * half_turns);
    const double_cuda angle = (half_turns - nearest * 0.5f) * CUDAPORT_F64(0x400921fb54442d18ul);
    const int quarter = (int(nearest) + quarters) & 3;
    const double_cuda result = quarter & 1 ? cos(angle) : sin(angle);
    return quarter & 2 ? -result : result;
}
inline double_cuda sinpi(double_cuda x) { return sine_of_pi(x, 0); }
inline double_cuda cospi(double_cuda x) { return sine_of_pi(x, 1); }
CUDAPORT_CALL double_cuda hypot(double_cuda x, double_cuda y) {
    const double_cuda a = fmax(fabs(x), fabs(y)), b = fmin(fabs(x), fabs(y));
    return a == 0 || isinf(a) ? a : a * sqrt(1 + (b / a) * (b / a));
}
CUDAPORT_MATH64(hypot)
CUDAPORT_CALL double_cuda cbrt(double_cuda x) {
    if (x == 0 || !isfinite(x)) return x;
    const double_cuda size = fabs(x), r = exp2(log2(size) / 3);
    return copysign(r - (r - size / (r * r)) / 3, x);
}
inline double_cuda erfc(double_cuda x);
CUDAPORT_CALL double_cuda erf(double_cuda x) {
    if (fabs(x) > 2) return copysign(1 - erfc(fabs(x)), x);
    double_cuda sum = 0;  // As in erff.
    for (int n = 38; n > 0; --n) sum = (1 + sum) * 2 * x * x / (2 * n + 1);
    return CUDAPORT_F64(0x3ff20dd750429b6dul) * x * exp(-x * x) * (1 + sum);
}
inline double_cuda erfc(double_cuda x) {  // As erfcf.
    if (x < 1) return 1 - erf(x);
    if (x > 28) return 0;
    const double_cuda square = x * x;
    double_cuda below = x;
    for (int n = 20 + int(180 / float(square)); n > 0; --n) below = x + 0.5f * n / below;
    return CUDAPORT_F64(0x3fe20dd750429b6dul) * (exp(-square) * (1 - fma(x, x, -square))) / below;
}
inline double_cuda __dadd_rn(double_cuda a, double_cuda b) { return a + b; }
inline double_cuda __dsub_rn(double_cuda a, double_cuda b) { return a - b; }
inline double_cuda __dmul_rn(double_cuda a, double_cuda b) { return a * b; }
inline double_cuda __ddiv_rn(double_cuda a, double_cuda b) { return a / b; }
inline double_cuda __drcp_rn(double_cuda a) { return 1 / a; }
inline double_cuda __dsqrt_rn(double_cuda a) { return sqrt(a); }
inline double_cuda __longlong_as_double(long x) { return CUDAPORT_F64(ulong(x)); }
inline long __double_as_longlong(double_cuda x) { return long(x.bits); }
#define CUDAPORT_SINCOS(memory) \
    inline void sincos(double_cuda x, memory double_cuda* s, memory double_cuda* c) { *s = sin(x), *c = cos(x); }
CUDAPORT_SINCOS(device)
CUDAPORT_SINCOS(thread)
CUDAPORT_SINCOS(threadgroup)
#undef CUDAPORT_SINCOS

// Metal has no 64-bit atomics for this. While a thread adds, the upper half of the number is a NaN that no
// calculation gives, and others wait. The threads of a warp that add to the same number first add up their own
// values, and then one of them makes a single, short change to the memory: if thousands of threads waited for each
// other, the GPU could freeze. So the last digits can depend on which threads run together, as they do in CUDA.
// Every access is an exchange or the like, because a plain atomic load may see an old copy in the GPU core's cache
// again and again, and then never notices that it is its turn.
inline double_cuda atomicAdd(device double_cuda* p, double_cuda value) {
    device metal::atomic_uint* const half_of = (device metal::atomic_uint*)p;
    const uint taken = 0x7ff8c0dau;
    double_cuda old = 0;
    bool done = false;
    uint turns = 8;
    while (!metal::simd_all(done)) {
        if (!done && cudaport::with_first(ulong(p))) {
            volatile uint one = 1;  // Volatile for the same reason as in with_first.
            const uint here = one, turn = metal::simd_prefix_exclusive_sum(here), count = metal::simd_sum(here);
            cudaport::metal_uint2 sum = {0, 0x80000000u};  // -0, which changes nothing. Lower and upper half.
            for (uint i = 0; i < count; ++i) {
                if (turn == i) {
                    old = CUDAPORT_F64(as_type<ulong>(sum));
                    sum = as_type<cudaport::metal_uint2>((old + value).bits);
                }
                sum = metal::simd_or(turn == i ? sum : cudaport::metal_uint2(0));
            }
            cudaport::metal_uint2 before = {0, taken};
            while (before.y == taken) {
                if (turn == 0) {
                    before.y = metal::atomic_exchange_explicit(half_of + 1, taken, metal::memory_order_relaxed);
                    if (before.y != taken) {
                        __threadfence();
                        before.x = metal::atomic_fetch_or_explicit(half_of, 0u, metal::memory_order_relaxed);
                        const cudaport::metal_uint2 after = as_type<cudaport::metal_uint2>(
                            (CUDAPORT_F64(as_type<ulong>(before)) + CUDAPORT_F64(as_type<ulong>(sum))).bits);
                        metal::atomic_exchange_explicit(half_of, after.x, metal::memory_order_relaxed);
                        __threadfence();
                        metal::atomic_exchange_explicit(half_of + 1, after.y, metal::memory_order_relaxed);
                    }
                }
                before = metal::simd_or(turn == 0 ? before : cudaport::metal_uint2(0));
                if (before.y == taken) cudaport::pause(turns);
            }
            old = CUDAPORT_F64(as_type<ulong>(before)) + old;
            done = true;
        }
    }
    return old;
}

#undef CUDAPORT_NUMBER
#undef CUDAPORT_MIXED
#undef CUDAPORT_OPERATOR
#undef CUDAPORT_ASSIGN
#undef CUDAPORT_STEP
#undef CUDAPORT_MATH64

// The constants of math.h and float.h, which are doubles.
#define M_E CUDAPORT_F64(0x4005bf0a8b145769ul)
#define M_LOG2E CUDAPORT_F64(0x3ff71547652b82feul)
#define M_LOG10E CUDAPORT_F64(0x3fdbcb7b1526e50eul)
#define M_LN2 CUDAPORT_F64(0x3fe62e42fefa39eful)
#define M_LN10 CUDAPORT_F64(0x40026bb1bbb55516ul)
#define M_PI CUDAPORT_F64(0x400921fb54442d18ul)
#define M_PI_2 CUDAPORT_F64(0x3ff921fb54442d18ul)
#define M_PI_4 CUDAPORT_F64(0x3fe921fb54442d18ul)
#define M_1_PI CUDAPORT_F64(0x3fd45f306dc9c883ul)
#define M_2_PI CUDAPORT_F64(0x3fe45f306dc9c883ul)
#define M_2_SQRTPI CUDAPORT_F64(0x3ff20dd750429b6dul)
#define M_SQRT2 CUDAPORT_F64(0x3ff6a09e667f3bcdul)
#define M_SQRT1_2 CUDAPORT_F64(0x3fe6a09e667f3bcdul)
#define DBL_MAX CUDAPORT_F64(0x7feffffffffffffful)
#define DBL_MIN CUDAPORT_F64(0x0010000000000000ul)
#define DBL_EPSILON CUDAPORT_F64(0x3cb0000000000000ul)
