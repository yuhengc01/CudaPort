#pragma once
// CudaPort's version of the CUDA runtime API, written from NVIDIA's public documentation.
#include <cstddef>
#include "vector_types.h"
#ifdef __CUDACC__  // nvcc gives .cu files these without asking.
#include <cstdio>
#include "host_math.h"
#endif

#define __host__
#define __device__
#define __align__(bytes) __attribute__((aligned(bytes)))
#define __forceinline__ inline __attribute__((always_inline))

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorLaunchFailure = 719,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
};

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int x = 1, unsigned int y = 1, unsigned int z = 1) : x(x), y(y), z(z) {}
};

// Device pointers are GPU addresses: as on NVIDIA hardware, the CPU must not dereference them.
cudaError_t cudaMalloc(void** pointer, size_t size);
cudaError_t cudaFree(void* pointer);
cudaError_t cudaMemcpy(void* to, const void* from, size_t size, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* pointer, int value, size_t size);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceReset();  // Frees all memory.
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t error);

typedef struct CUstream_st* cudaStream_t;  // Only the default stream exists.

// Events measure time between two points in a program.
typedef struct CUevent_st* cudaEvent_t;
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t event);

template <typename T>
cudaError_t cudaMalloc(T** pointer, size_t size) {
    return cudaMalloc(reinterpret_cast<void**>(pointer), size);
}

// Used by translated programs.
namespace cudaport {
struct Module {  // The Metal code of one .cu file.
    const char* source;
    constexpr explicit Module(const char* source) : source(source) {}
};
struct RegisterModule {
    explicit RegisterModule(const Module& module);
};
struct Step {  // One kernel to run. An empty block means that grid counts threads, not blocks.
    const char* kernel;
    const void* arguments;
    size_t size;
    dim3 grid, block;
};
void configure(dim3 grid, dim3 block);
void launch(const Module& module, const char* kernel, const void* arguments, size_t size);
cudaError_t run(const Module& module, const Step* steps, size_t count);  // One after another.
}  // namespace cudaport
