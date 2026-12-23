#pragma once
// Vector math for float2-4, int2-4 and uint2-4, on the CPU and in kernels.
// It has the function names of the helper_math.h in NVIDIA's CUDA samples but is written independently.
#include "cuda_runtime.h"
#include "host_math.h"


// float2
inline __host__ __device__ float2 make_float2(float s) { return make_float2(s, s); }
inline __host__ __device__ float2 make_float2(int2 a) { return make_float2(float(a.x), float(a.y)); }
inline __host__ __device__ float2 make_float2(uint2 a) { return make_float2(float(a.x), float(a.y)); }
inline __host__ __device__ float2 make_float2(float3 a) { return make_float2(a.x, a.y); }
inline __host__ __device__ float2 operator-(float2 a) { return make_float2(-a.x, -a.y); }
inline __host__ __device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
inline __host__ __device__ float2 operator+(float2 a, float b) { return make_float2(a.x + b, a.y + b); }
inline __host__ __device__ float2 operator+(float a, float2 b) { return make_float2(a + b.x, a + b.y); }
inline __host__ __device__ void operator+=(float2& a, float2 b) { a = a + b; }
inline __host__ __device__ void operator+=(float2& a, float b) { a = a + b; }
inline __host__ __device__ float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
inline __host__ __device__ float2 operator-(float2 a, float b) { return make_float2(a.x - b, a.y - b); }
inline __host__ __device__ float2 operator-(float a, float2 b) { return make_float2(a - b.x, a - b.y); }
inline __host__ __device__ void operator-=(float2& a, float2 b) { a = a - b; }
inline __host__ __device__ void operator-=(float2& a, float b) { a = a - b; }
inline __host__ __device__ float2 operator*(float2 a, float2 b) { return make_float2(a.x * b.x, a.y * b.y); }
inline __host__ __device__ float2 operator*(float2 a, float b) { return make_float2(a.x * b, a.y * b); }
inline __host__ __device__ float2 operator*(float a, float2 b) { return make_float2(a * b.x, a * b.y); }
inline __host__ __device__ void operator*=(float2& a, float2 b) { a = a * b; }
inline __host__ __device__ void operator*=(float2& a, float b) { a = a * b; }
inline __host__ __device__ float2 operator/(float2 a, float2 b) { return make_float2(a.x / b.x, a.y / b.y); }
inline __host__ __device__ float2 operator/(float2 a, float b) { return make_float2(a.x / b, a.y / b); }
inline __host__ __device__ float2 operator/(float a, float2 b) { return make_float2(a / b.x, a / b.y); }
inline __host__ __device__ void operator/=(float2& a, float2 b) { a = a / b; }
inline __host__ __device__ void operator/=(float2& a, float b) { a = a / b; }
inline __host__ __device__ float2 fminf(float2 a, float2 b) { return make_float2(fminf(a.x, b.x), fminf(a.y, b.y)); }
inline __host__ __device__ float2 fmaxf(float2 a, float2 b) { return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); }
inline __host__ __device__ float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline __host__ __device__ float2 clamp(float2 a, float2 low, float2 high) { return fmaxf(low, fminf(a, high)); }
inline __host__ __device__ float2 clamp(float2 a, float low, float high) { return clamp(a, make_float2(low), make_float2(high)); }
inline __host__ __device__ float length(float2 a) { return sqrtf(dot(a, a)); }
inline __host__ __device__ float2 normalize(float2 a) { return a * rsqrtf(dot(a, a)); }
inline __host__ __device__ float2 lerp(float2 a, float2 b, float t) { return a + t * (b - a); }
inline __host__ __device__ float2 floorf(float2 a) { return make_float2(floorf(a.x), floorf(a.y)); }
inline __host__ __device__ float2 fabs(float2 a) { return make_float2(fabsf(a.x), fabsf(a.y)); }
inline __host__ __device__ float2 fmodf(float2 a, float2 b) { return make_float2(fmodf(a.x, b.x), fmodf(a.y, b.y)); }
inline __host__ __device__ float2 fracf(float2 a) { return a - floorf(a); }
inline __host__ __device__ float2 reflect(float2 a, float2 normal) { return a - 2.0f * normal * dot(normal, a); }

// float3
inline __host__ __device__ float3 make_float3(float s) { return make_float3(s, s, s); }
inline __host__ __device__ float3 make_float3(int3 a) { return make_float3(float(a.x), float(a.y), float(a.z)); }
inline __host__ __device__ float3 make_float3(uint3 a) { return make_float3(float(a.x), float(a.y), float(a.z)); }
inline __host__ __device__ float3 make_float3(float4 a) { return make_float3(a.x, a.y, a.z); }
inline __host__ __device__ float3 make_float3(float2 a, float s) { return make_float3(a.x, a.y, s); }
inline __host__ __device__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
inline __host__ __device__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline __host__ __device__ float3 operator+(float3 a, float b) { return make_float3(a.x + b, a.y + b, a.z + b); }
inline __host__ __device__ float3 operator+(float a, float3 b) { return make_float3(a + b.x, a + b.y, a + b.z); }
inline __host__ __device__ void operator+=(float3& a, float3 b) { a = a + b; }
inline __host__ __device__ void operator+=(float3& a, float b) { a = a + b; }
inline __host__ __device__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline __host__ __device__ float3 operator-(float3 a, float b) { return make_float3(a.x - b, a.y - b, a.z - b); }
inline __host__ __device__ float3 operator-(float a, float3 b) { return make_float3(a - b.x, a - b.y, a - b.z); }
inline __host__ __device__ void operator-=(float3& a, float3 b) { a = a - b; }
inline __host__ __device__ void operator-=(float3& a, float b) { a = a - b; }
inline __host__ __device__ float3 operator*(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
inline __host__ __device__ float3 operator*(float3 a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
inline __host__ __device__ float3 operator*(float a, float3 b) { return make_float3(a * b.x, a * b.y, a * b.z); }
inline __host__ __device__ void operator*=(float3& a, float3 b) { a = a * b; }
inline __host__ __device__ void operator*=(float3& a, float b) { a = a * b; }
inline __host__ __device__ float3 operator/(float3 a, float3 b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
inline __host__ __device__ float3 operator/(float3 a, float b) { return make_float3(a.x / b, a.y / b, a.z / b); }
inline __host__ __device__ float3 operator/(float a, float3 b) { return make_float3(a / b.x, a / b.y, a / b.z); }
inline __host__ __device__ void operator/=(float3& a, float3 b) { a = a / b; }
inline __host__ __device__ void operator/=(float3& a, float b) { a = a / b; }
inline __host__ __device__ float3 fminf(float3 a, float3 b) { return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
inline __host__ __device__ float3 fmaxf(float3 a, float3 b) { return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
inline __host__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline __host__ __device__ float3 clamp(float3 a, float3 low, float3 high) { return fmaxf(low, fminf(a, high)); }
inline __host__ __device__ float3 clamp(float3 a, float low, float high) { return clamp(a, make_float3(low), make_float3(high)); }
inline __host__ __device__ float length(float3 a) { return sqrtf(dot(a, a)); }
inline __host__ __device__ float3 normalize(float3 a) { return a * rsqrtf(dot(a, a)); }
inline __host__ __device__ float3 lerp(float3 a, float3 b, float t) { return a + t * (b - a); }
inline __host__ __device__ float3 floorf(float3 a) { return make_float3(floorf(a.x), floorf(a.y), floorf(a.z)); }
inline __host__ __device__ float3 fabs(float3 a) { return make_float3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
inline __host__ __device__ float3 fmodf(float3 a, float3 b) { return make_float3(fmodf(a.x, b.x), fmodf(a.y, b.y), fmodf(a.z, b.z)); }
inline __host__ __device__ float3 fracf(float3 a) { return a - floorf(a); }
inline __host__ __device__ float3 reflect(float3 a, float3 normal) { return a - 2.0f * normal * dot(normal, a); }

// float4
inline __host__ __device__ float4 make_float4(float s) { return make_float4(s, s, s, s); }
inline __host__ __device__ float4 make_float4(int4 a) { return make_float4(float(a.x), float(a.y), float(a.z), float(a.w)); }
inline __host__ __device__ float4 make_float4(uint4 a) { return make_float4(float(a.x), float(a.y), float(a.z), float(a.w)); }
inline __host__ __device__ float4 make_float4(float3 a, float s) { return make_float4(a.x, a.y, a.z, s); }
inline __host__ __device__ float4 operator-(float4 a) { return make_float4(-a.x, -a.y, -a.z, -a.w); }
inline __host__ __device__ float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline __host__ __device__ float4 operator+(float4 a, float b) { return make_float4(a.x + b, a.y + b, a.z + b, a.w + b); }
inline __host__ __device__ float4 operator+(float a, float4 b) { return make_float4(a + b.x, a + b.y, a + b.z, a + b.w); }
inline __host__ __device__ void operator+=(float4& a, float4 b) { a = a + b; }
inline __host__ __device__ void operator+=(float4& a, float b) { a = a + b; }
inline __host__ __device__ float4 operator-(float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
inline __host__ __device__ float4 operator-(float4 a, float b) { return make_float4(a.x - b, a.y - b, a.z - b, a.w - b); }
inline __host__ __device__ float4 operator-(float a, float4 b) { return make_float4(a - b.x, a - b.y, a - b.z, a - b.w); }
inline __host__ __device__ void operator-=(float4& a, float4 b) { a = a - b; }
inline __host__ __device__ void operator-=(float4& a, float b) { a = a - b; }
inline __host__ __device__ float4 operator*(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
inline __host__ __device__ float4 operator*(float4 a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }
inline __host__ __device__ float4 operator*(float a, float4 b) { return make_float4(a * b.x, a * b.y, a * b.z, a * b.w); }
inline __host__ __device__ void operator*=(float4& a, float4 b) { a = a * b; }
inline __host__ __device__ void operator*=(float4& a, float b) { a = a * b; }
inline __host__ __device__ float4 operator/(float4 a, float4 b) { return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
inline __host__ __device__ float4 operator/(float4 a, float b) { return make_float4(a.x / b, a.y / b, a.z / b, a.w / b); }
inline __host__ __device__ float4 operator/(float a, float4 b) { return make_float4(a / b.x, a / b.y, a / b.z, a / b.w); }
inline __host__ __device__ void operator/=(float4& a, float4 b) { a = a / b; }
inline __host__ __device__ void operator/=(float4& a, float b) { a = a / b; }
inline __host__ __device__ float4 fminf(float4 a, float4 b) { return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w)); }
inline __host__ __device__ float4 fmaxf(float4 a, float4 b) { return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)); }
inline __host__ __device__ float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline __host__ __device__ float4 clamp(float4 a, float4 low, float4 high) { return fmaxf(low, fminf(a, high)); }
inline __host__ __device__ float4 clamp(float4 a, float low, float high) { return clamp(a, make_float4(low), make_float4(high)); }
inline __host__ __device__ float length(float4 a) { return sqrtf(dot(a, a)); }
inline __host__ __device__ float4 normalize(float4 a) { return a * rsqrtf(dot(a, a)); }
inline __host__ __device__ float4 lerp(float4 a, float4 b, float t) { return a + t * (b - a); }
inline __host__ __device__ float4 floorf(float4 a) { return make_float4(floorf(a.x), floorf(a.y), floorf(a.z), floorf(a.w)); }
inline __host__ __device__ float4 fabs(float4 a) { return make_float4(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)); }
inline __host__ __device__ float4 fmodf(float4 a, float4 b) { return make_float4(fmodf(a.x, b.x), fmodf(a.y, b.y), fmodf(a.z, b.z), fmodf(a.w, b.w)); }
inline __host__ __device__ float4 fracf(float4 a) { return a - floorf(a); }
inline __host__ __device__ float4 reflect(float4 a, float4 normal) { return a - 2.0f * normal * dot(normal, a); }

// int2
inline __host__ __device__ int2 make_int2(int s) { return make_int2(s, s); }
inline __host__ __device__ int2 make_int2(float2 a) { return make_int2(int(a.x), int(a.y)); }
inline __host__ __device__ int2 make_int2(uint2 a) { return make_int2(int(a.x), int(a.y)); }
inline __host__ __device__ int2 make_int2(int3 a) { return make_int2(a.x, a.y); }
inline __host__ __device__ int2 operator-(int2 a) { return make_int2(-a.x, -a.y); }
inline __host__ __device__ int2 operator+(int2 a, int2 b) { return make_int2(a.x + b.x, a.y + b.y); }
inline __host__ __device__ int2 operator+(int2 a, int b) { return make_int2(a.x + b, a.y + b); }
inline __host__ __device__ int2 operator+(int a, int2 b) { return make_int2(a + b.x, a + b.y); }
inline __host__ __device__ void operator+=(int2& a, int2 b) { a = a + b; }
inline __host__ __device__ void operator+=(int2& a, int b) { a = a + b; }
inline __host__ __device__ int2 operator-(int2 a, int2 b) { return make_int2(a.x - b.x, a.y - b.y); }
inline __host__ __device__ int2 operator-(int2 a, int b) { return make_int2(a.x - b, a.y - b); }
inline __host__ __device__ int2 operator-(int a, int2 b) { return make_int2(a - b.x, a - b.y); }
inline __host__ __device__ void operator-=(int2& a, int2 b) { a = a - b; }
inline __host__ __device__ void operator-=(int2& a, int b) { a = a - b; }
inline __host__ __device__ int2 operator*(int2 a, int2 b) { return make_int2(a.x * b.x, a.y * b.y); }
inline __host__ __device__ int2 operator*(int2 a, int b) { return make_int2(a.x * b, a.y * b); }
inline __host__ __device__ int2 operator*(int a, int2 b) { return make_int2(a * b.x, a * b.y); }
inline __host__ __device__ void operator*=(int2& a, int2 b) { a = a * b; }
inline __host__ __device__ void operator*=(int2& a, int b) { a = a * b; }
inline __host__ __device__ int2 operator/(int2 a, int2 b) { return make_int2(a.x / b.x, a.y / b.y); }
inline __host__ __device__ int2 operator/(int2 a, int b) { return make_int2(a.x / b, a.y / b); }
inline __host__ __device__ int2 operator/(int a, int2 b) { return make_int2(a / b.x, a / b.y); }
inline __host__ __device__ void operator/=(int2& a, int2 b) { a = a / b; }
inline __host__ __device__ void operator/=(int2& a, int b) { a = a / b; }
inline __host__ __device__ int2 min(int2 a, int2 b) { return make_int2(min(a.x, b.x), min(a.y, b.y)); }
inline __host__ __device__ int2 max(int2 a, int2 b) { return make_int2(max(a.x, b.x), max(a.y, b.y)); }
inline __host__ __device__ int dot(int2 a, int2 b) { return a.x * b.x + a.y * b.y; }
inline __host__ __device__ int2 clamp(int2 a, int2 low, int2 high) { return max(low, min(a, high)); }
inline __host__ __device__ int2 clamp(int2 a, int low, int high) { return clamp(a, make_int2(low), make_int2(high)); }
inline __host__ __device__ int2 abs(int2 a) { return make_int2(abs(a.x), abs(a.y)); }

// int3
inline __host__ __device__ int3 make_int3(int s) { return make_int3(s, s, s); }
inline __host__ __device__ int3 make_int3(float3 a) { return make_int3(int(a.x), int(a.y), int(a.z)); }
inline __host__ __device__ int3 make_int3(uint3 a) { return make_int3(int(a.x), int(a.y), int(a.z)); }
inline __host__ __device__ int3 make_int3(int4 a) { return make_int3(a.x, a.y, a.z); }
inline __host__ __device__ int3 make_int3(int2 a, int s) { return make_int3(a.x, a.y, s); }
inline __host__ __device__ int3 operator-(int3 a) { return make_int3(-a.x, -a.y, -a.z); }
inline __host__ __device__ int3 operator+(int3 a, int3 b) { return make_int3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline __host__ __device__ int3 operator+(int3 a, int b) { return make_int3(a.x + b, a.y + b, a.z + b); }
inline __host__ __device__ int3 operator+(int a, int3 b) { return make_int3(a + b.x, a + b.y, a + b.z); }
inline __host__ __device__ void operator+=(int3& a, int3 b) { a = a + b; }
inline __host__ __device__ void operator+=(int3& a, int b) { a = a + b; }
inline __host__ __device__ int3 operator-(int3 a, int3 b) { return make_int3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline __host__ __device__ int3 operator-(int3 a, int b) { return make_int3(a.x - b, a.y - b, a.z - b); }
inline __host__ __device__ int3 operator-(int a, int3 b) { return make_int3(a - b.x, a - b.y, a - b.z); }
inline __host__ __device__ void operator-=(int3& a, int3 b) { a = a - b; }
inline __host__ __device__ void operator-=(int3& a, int b) { a = a - b; }
inline __host__ __device__ int3 operator*(int3 a, int3 b) { return make_int3(a.x * b.x, a.y * b.y, a.z * b.z); }
inline __host__ __device__ int3 operator*(int3 a, int b) { return make_int3(a.x * b, a.y * b, a.z * b); }
inline __host__ __device__ int3 operator*(int a, int3 b) { return make_int3(a * b.x, a * b.y, a * b.z); }
inline __host__ __device__ void operator*=(int3& a, int3 b) { a = a * b; }
inline __host__ __device__ void operator*=(int3& a, int b) { a = a * b; }
inline __host__ __device__ int3 operator/(int3 a, int3 b) { return make_int3(a.x / b.x, a.y / b.y, a.z / b.z); }
inline __host__ __device__ int3 operator/(int3 a, int b) { return make_int3(a.x / b, a.y / b, a.z / b); }
inline __host__ __device__ int3 operator/(int a, int3 b) { return make_int3(a / b.x, a / b.y, a / b.z); }
inline __host__ __device__ void operator/=(int3& a, int3 b) { a = a / b; }
inline __host__ __device__ void operator/=(int3& a, int b) { a = a / b; }
inline __host__ __device__ int3 min(int3 a, int3 b) { return make_int3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
inline __host__ __device__ int3 max(int3 a, int3 b) { return make_int3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
inline __host__ __device__ int dot(int3 a, int3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline __host__ __device__ int3 clamp(int3 a, int3 low, int3 high) { return max(low, min(a, high)); }
inline __host__ __device__ int3 clamp(int3 a, int low, int high) { return clamp(a, make_int3(low), make_int3(high)); }
inline __host__ __device__ int3 abs(int3 a) { return make_int3(abs(a.x), abs(a.y), abs(a.z)); }

// int4
inline __host__ __device__ int4 make_int4(int s) { return make_int4(s, s, s, s); }
inline __host__ __device__ int4 make_int4(float4 a) { return make_int4(int(a.x), int(a.y), int(a.z), int(a.w)); }
inline __host__ __device__ int4 make_int4(uint4 a) { return make_int4(int(a.x), int(a.y), int(a.z), int(a.w)); }
inline __host__ __device__ int4 make_int4(int3 a, int s) { return make_int4(a.x, a.y, a.z, s); }
inline __host__ __device__ int4 operator-(int4 a) { return make_int4(-a.x, -a.y, -a.z, -a.w); }
inline __host__ __device__ int4 operator+(int4 a, int4 b) { return make_int4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline __host__ __device__ int4 operator+(int4 a, int b) { return make_int4(a.x + b, a.y + b, a.z + b, a.w + b); }
inline __host__ __device__ int4 operator+(int a, int4 b) { return make_int4(a + b.x, a + b.y, a + b.z, a + b.w); }
inline __host__ __device__ void operator+=(int4& a, int4 b) { a = a + b; }
inline __host__ __device__ void operator+=(int4& a, int b) { a = a + b; }
inline __host__ __device__ int4 operator-(int4 a, int4 b) { return make_int4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
inline __host__ __device__ int4 operator-(int4 a, int b) { return make_int4(a.x - b, a.y - b, a.z - b, a.w - b); }
inline __host__ __device__ int4 operator-(int a, int4 b) { return make_int4(a - b.x, a - b.y, a - b.z, a - b.w); }
inline __host__ __device__ void operator-=(int4& a, int4 b) { a = a - b; }
inline __host__ __device__ void operator-=(int4& a, int b) { a = a - b; }
inline __host__ __device__ int4 operator*(int4 a, int4 b) { return make_int4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
inline __host__ __device__ int4 operator*(int4 a, int b) { return make_int4(a.x * b, a.y * b, a.z * b, a.w * b); }
inline __host__ __device__ int4 operator*(int a, int4 b) { return make_int4(a * b.x, a * b.y, a * b.z, a * b.w); }
inline __host__ __device__ void operator*=(int4& a, int4 b) { a = a * b; }
inline __host__ __device__ void operator*=(int4& a, int b) { a = a * b; }
inline __host__ __device__ int4 operator/(int4 a, int4 b) { return make_int4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
inline __host__ __device__ int4 operator/(int4 a, int b) { return make_int4(a.x / b, a.y / b, a.z / b, a.w / b); }
inline __host__ __device__ int4 operator/(int a, int4 b) { return make_int4(a / b.x, a / b.y, a / b.z, a / b.w); }
inline __host__ __device__ void operator/=(int4& a, int4 b) { a = a / b; }
inline __host__ __device__ void operator/=(int4& a, int b) { a = a / b; }
inline __host__ __device__ int4 min(int4 a, int4 b) { return make_int4(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z), min(a.w, b.w)); }
inline __host__ __device__ int4 max(int4 a, int4 b) { return make_int4(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)); }
inline __host__ __device__ int dot(int4 a, int4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline __host__ __device__ int4 clamp(int4 a, int4 low, int4 high) { return max(low, min(a, high)); }
inline __host__ __device__ int4 clamp(int4 a, int low, int high) { return clamp(a, make_int4(low), make_int4(high)); }
inline __host__ __device__ int4 abs(int4 a) { return make_int4(abs(a.x), abs(a.y), abs(a.z), abs(a.w)); }

// uint2
inline __host__ __device__ uint2 make_uint2(unsigned int s) { return make_uint2(s, s); }
inline __host__ __device__ uint2 make_uint2(float2 a) { return make_uint2((unsigned int)a.x, (unsigned int)a.y); }
inline __host__ __device__ uint2 make_uint2(int2 a) { return make_uint2((unsigned int)a.x, (unsigned int)a.y); }
inline __host__ __device__ uint2 make_uint2(uint3 a) { return make_uint2(a.x, a.y); }
inline __host__ __device__ uint2 operator+(uint2 a, uint2 b) { return make_uint2(a.x + b.x, a.y + b.y); }
inline __host__ __device__ uint2 operator+(uint2 a, unsigned int b) { return make_uint2(a.x + b, a.y + b); }
inline __host__ __device__ uint2 operator+(unsigned int a, uint2 b) { return make_uint2(a + b.x, a + b.y); }
inline __host__ __device__ void operator+=(uint2& a, uint2 b) { a = a + b; }
inline __host__ __device__ void operator+=(uint2& a, unsigned int b) { a = a + b; }
inline __host__ __device__ uint2 operator-(uint2 a, uint2 b) { return make_uint2(a.x - b.x, a.y - b.y); }
inline __host__ __device__ uint2 operator-(uint2 a, unsigned int b) { return make_uint2(a.x - b, a.y - b); }
inline __host__ __device__ uint2 operator-(unsigned int a, uint2 b) { return make_uint2(a - b.x, a - b.y); }
inline __host__ __device__ void operator-=(uint2& a, uint2 b) { a = a - b; }
inline __host__ __device__ void operator-=(uint2& a, unsigned int b) { a = a - b; }
inline __host__ __device__ uint2 operator*(uint2 a, uint2 b) { return make_uint2(a.x * b.x, a.y * b.y); }
inline __host__ __device__ uint2 operator*(uint2 a, unsigned int b) { return make_uint2(a.x * b, a.y * b); }
inline __host__ __device__ uint2 operator*(unsigned int a, uint2 b) { return make_uint2(a * b.x, a * b.y); }
inline __host__ __device__ void operator*=(uint2& a, uint2 b) { a = a * b; }
inline __host__ __device__ void operator*=(uint2& a, unsigned int b) { a = a * b; }
inline __host__ __device__ uint2 operator/(uint2 a, uint2 b) { return make_uint2(a.x / b.x, a.y / b.y); }
inline __host__ __device__ uint2 operator/(uint2 a, unsigned int b) { return make_uint2(a.x / b, a.y / b); }
inline __host__ __device__ uint2 operator/(unsigned int a, uint2 b) { return make_uint2(a / b.x, a / b.y); }
inline __host__ __device__ void operator/=(uint2& a, uint2 b) { a = a / b; }
inline __host__ __device__ void operator/=(uint2& a, unsigned int b) { a = a / b; }
inline __host__ __device__ uint2 min(uint2 a, uint2 b) { return make_uint2(min(a.x, b.x), min(a.y, b.y)); }
inline __host__ __device__ uint2 max(uint2 a, uint2 b) { return make_uint2(max(a.x, b.x), max(a.y, b.y)); }
inline __host__ __device__ unsigned int dot(uint2 a, uint2 b) { return a.x * b.x + a.y * b.y; }
inline __host__ __device__ uint2 clamp(uint2 a, uint2 low, uint2 high) { return max(low, min(a, high)); }
inline __host__ __device__ uint2 clamp(uint2 a, unsigned int low, unsigned int high) { return clamp(a, make_uint2(low), make_uint2(high)); }

// uint3
inline __host__ __device__ uint3 make_uint3(unsigned int s) { return make_uint3(s, s, s); }
inline __host__ __device__ uint3 make_uint3(float3 a) { return make_uint3((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z); }
inline __host__ __device__ uint3 make_uint3(int3 a) { return make_uint3((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z); }
inline __host__ __device__ uint3 make_uint3(uint4 a) { return make_uint3(a.x, a.y, a.z); }
inline __host__ __device__ uint3 make_uint3(uint2 a, unsigned int s) { return make_uint3(a.x, a.y, s); }
inline __host__ __device__ uint3 operator+(uint3 a, uint3 b) { return make_uint3(a.x + b.x, a.y + b.y, a.z + b.z); }
inline __host__ __device__ uint3 operator+(uint3 a, unsigned int b) { return make_uint3(a.x + b, a.y + b, a.z + b); }
inline __host__ __device__ uint3 operator+(unsigned int a, uint3 b) { return make_uint3(a + b.x, a + b.y, a + b.z); }
inline __host__ __device__ void operator+=(uint3& a, uint3 b) { a = a + b; }
inline __host__ __device__ void operator+=(uint3& a, unsigned int b) { a = a + b; }
inline __host__ __device__ uint3 operator-(uint3 a, uint3 b) { return make_uint3(a.x - b.x, a.y - b.y, a.z - b.z); }
inline __host__ __device__ uint3 operator-(uint3 a, unsigned int b) { return make_uint3(a.x - b, a.y - b, a.z - b); }
inline __host__ __device__ uint3 operator-(unsigned int a, uint3 b) { return make_uint3(a - b.x, a - b.y, a - b.z); }
inline __host__ __device__ void operator-=(uint3& a, uint3 b) { a = a - b; }
inline __host__ __device__ void operator-=(uint3& a, unsigned int b) { a = a - b; }
inline __host__ __device__ uint3 operator*(uint3 a, uint3 b) { return make_uint3(a.x * b.x, a.y * b.y, a.z * b.z); }
inline __host__ __device__ uint3 operator*(uint3 a, unsigned int b) { return make_uint3(a.x * b, a.y * b, a.z * b); }
inline __host__ __device__ uint3 operator*(unsigned int a, uint3 b) { return make_uint3(a * b.x, a * b.y, a * b.z); }
inline __host__ __device__ void operator*=(uint3& a, uint3 b) { a = a * b; }
inline __host__ __device__ void operator*=(uint3& a, unsigned int b) { a = a * b; }
inline __host__ __device__ uint3 operator/(uint3 a, uint3 b) { return make_uint3(a.x / b.x, a.y / b.y, a.z / b.z); }
inline __host__ __device__ uint3 operator/(uint3 a, unsigned int b) { return make_uint3(a.x / b, a.y / b, a.z / b); }
inline __host__ __device__ uint3 operator/(unsigned int a, uint3 b) { return make_uint3(a / b.x, a / b.y, a / b.z); }
inline __host__ __device__ void operator/=(uint3& a, uint3 b) { a = a / b; }
inline __host__ __device__ void operator/=(uint3& a, unsigned int b) { a = a / b; }
inline __host__ __device__ uint3 min(uint3 a, uint3 b) { return make_uint3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
inline __host__ __device__ uint3 max(uint3 a, uint3 b) { return make_uint3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
inline __host__ __device__ unsigned int dot(uint3 a, uint3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline __host__ __device__ uint3 clamp(uint3 a, uint3 low, uint3 high) { return max(low, min(a, high)); }
inline __host__ __device__ uint3 clamp(uint3 a, unsigned int low, unsigned int high) { return clamp(a, make_uint3(low), make_uint3(high)); }

// uint4
inline __host__ __device__ uint4 make_uint4(unsigned int s) { return make_uint4(s, s, s, s); }
inline __host__ __device__ uint4 make_uint4(float4 a) { return make_uint4((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z, (unsigned int)a.w); }
inline __host__ __device__ uint4 make_uint4(int4 a) { return make_uint4((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z, (unsigned int)a.w); }
inline __host__ __device__ uint4 make_uint4(uint3 a, unsigned int s) { return make_uint4(a.x, a.y, a.z, s); }
inline __host__ __device__ uint4 operator+(uint4 a, uint4 b) { return make_uint4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
inline __host__ __device__ uint4 operator+(uint4 a, unsigned int b) { return make_uint4(a.x + b, a.y + b, a.z + b, a.w + b); }
inline __host__ __device__ uint4 operator+(unsigned int a, uint4 b) { return make_uint4(a + b.x, a + b.y, a + b.z, a + b.w); }
inline __host__ __device__ void operator+=(uint4& a, uint4 b) { a = a + b; }
inline __host__ __device__ void operator+=(uint4& a, unsigned int b) { a = a + b; }
inline __host__ __device__ uint4 operator-(uint4 a, uint4 b) { return make_uint4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
inline __host__ __device__ uint4 operator-(uint4 a, unsigned int b) { return make_uint4(a.x - b, a.y - b, a.z - b, a.w - b); }
inline __host__ __device__ uint4 operator-(unsigned int a, uint4 b) { return make_uint4(a - b.x, a - b.y, a - b.z, a - b.w); }
inline __host__ __device__ void operator-=(uint4& a, uint4 b) { a = a - b; }
inline __host__ __device__ void operator-=(uint4& a, unsigned int b) { a = a - b; }
inline __host__ __device__ uint4 operator*(uint4 a, uint4 b) { return make_uint4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
inline __host__ __device__ uint4 operator*(uint4 a, unsigned int b) { return make_uint4(a.x * b, a.y * b, a.z * b, a.w * b); }
inline __host__ __device__ uint4 operator*(unsigned int a, uint4 b) { return make_uint4(a * b.x, a * b.y, a * b.z, a * b.w); }
inline __host__ __device__ void operator*=(uint4& a, uint4 b) { a = a * b; }
inline __host__ __device__ void operator*=(uint4& a, unsigned int b) { a = a * b; }
inline __host__ __device__ uint4 operator/(uint4 a, uint4 b) { return make_uint4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
inline __host__ __device__ uint4 operator/(uint4 a, unsigned int b) { return make_uint4(a.x / b, a.y / b, a.z / b, a.w / b); }
inline __host__ __device__ uint4 operator/(unsigned int a, uint4 b) { return make_uint4(a / b.x, a / b.y, a / b.z, a / b.w); }
inline __host__ __device__ void operator/=(uint4& a, uint4 b) { a = a / b; }
inline __host__ __device__ void operator/=(uint4& a, unsigned int b) { a = a / b; }
inline __host__ __device__ uint4 min(uint4 a, uint4 b) { return make_uint4(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z), min(a.w, b.w)); }
inline __host__ __device__ uint4 max(uint4 a, uint4 b) { return make_uint4(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)); }
inline __host__ __device__ unsigned int dot(uint4 a, uint4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
inline __host__ __device__ uint4 clamp(uint4 a, uint4 low, uint4 high) { return max(low, min(a, high)); }
inline __host__ __device__ uint4 clamp(uint4 a, unsigned int low, unsigned int high) { return clamp(a, make_uint4(low), make_uint4(high)); }

// Numbers, and float3 only
inline __host__ __device__ float clamp(float a, float low, float high) { return fmaxf(low, fminf(a, high)); }
inline __host__ __device__ int clamp(int a, int low, int high) { return max(low, min(a, high)); }
inline __host__ __device__ unsigned int clamp(unsigned int a, unsigned int low, unsigned int high) { return max(low, min(a, high)); }
inline __host__ __device__ float lerp(float a, float b, float t) { return a + t * (b - a); }
inline __host__ __device__ float fracf(float a) { return a - floorf(a); }
inline __host__ __device__ float3 cross(float3 a, float3 b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
