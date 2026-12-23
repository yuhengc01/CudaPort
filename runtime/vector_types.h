#pragma once
// CUDA's small vectors, with the sizes and alignments they have on NVIDIA hardware.

#define CUDAPORT_VECTOR(type, name, align2, align4) \
    struct name##1 { type x; }; \
    struct alignas(align2) name##2 { type x, y; }; \
    struct name##3 { type x, y, z; }; \
    struct alignas(align4) name##4 { type x, y, z, w; }; \
    inline name##1 make_##name##1(type x) { return {x}; } \
    inline name##2 make_##name##2(type x, type y) { return {x, y}; } \
    inline name##3 make_##name##3(type x, type y, type z) { return {x, y, z}; } \
    inline name##4 make_##name##4(type x, type y, type z, type w) { return {x, y, z, w}; }
CUDAPORT_VECTOR(signed char, char, 2, 4)
CUDAPORT_VECTOR(unsigned char, uchar, 2, 4)
CUDAPORT_VECTOR(short, short, 4, 8)
CUDAPORT_VECTOR(unsigned short, ushort, 4, 8)
CUDAPORT_VECTOR(int, int, 8, 16)
CUDAPORT_VECTOR(unsigned int, uint, 8, 16)
CUDAPORT_VECTOR(long, long, 16, 16)
CUDAPORT_VECTOR(unsigned long, ulong, 16, 16)
CUDAPORT_VECTOR(long long, longlong, 16, 16)
CUDAPORT_VECTOR(unsigned long long, ulonglong, 16, 16)
CUDAPORT_VECTOR(float, float, 8, 16)
CUDAPORT_VECTOR(double, double, 16, 16)
#undef CUDAPORT_VECTOR
