#pragma once
// CudaPort's version of the CUDA runtime API, written from NVIDIA's public documentation.
#include <sys/types.h>
#include <cstddef>
#include "vector_types.h"
#ifdef __CUDACC__  // nvcc gives .cu files these without asking.
#include <cassert>
#include <cstdio>
#include "host_math.h"
typedef unsigned long ulong;  // Linux has uint, ushort and ulong; macOS only has the first two.
#endif

#define __host__
#define __device__
#define __constant__
#define __align__(bytes) __attribute__((aligned(bytes)))
#define __forceinline__ inline __attribute__((always_inline))

enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidSymbol = 13,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorInvalidKernelImage = 200,
    cudaErrorPeerAccessUnsupported = 217,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorNotReady = 600,
    cudaErrorIllegalAddress = 700,
    cudaErrorLaunchOutOfResources = 701,
    cudaErrorLaunchTimeout = 702,
    cudaErrorAssert = 710,
    cudaErrorLaunchFailure = 719,
    cudaErrorNotSupported = 801,
    cudaErrorUnknown = 999,
};
typedef enum cudaError cudaError_t;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,  // Finds out from the addresses.
};

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int x = 1, unsigned int y = 1, unsigned int z = 1) : x(x), y(y), z(z) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    constexpr operator uint3() const { return uint3{x, y, z}; }
};

#ifdef __CUDACC__  // Methods of structs may mention these. Only kernels have them, so using them on the CPU does not link.
extern const uint3 blockIdx, threadIdx;
extern const dim3 blockDim, gridDim;
#endif

// All streams share one queue, in the order of the calls. CUDA allows that order too, so results are the same.
typedef struct CUstream_st* cudaStream_t;
#define cudaStreamLegacy ((cudaStream_t)1)
#define cudaStreamPerThread ((cudaStream_t)2)
#define cudaStreamDefault 0
#define cudaStreamNonBlocking 1
cudaError_t cudaStreamCreate(cudaStream_t* stream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags);
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int flags, int priority);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaStreamQuery(cudaStream_t stream);
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {  // All streams are equal.
    *least = *greatest = 0;
    return cudaSuccess;
}

// Device pointers are GPU addresses: as on NVIDIA hardware, the CPU must not dereference them.
cudaError_t cudaMalloc(void** pointer, size_t size);
cudaError_t cudaFree(void* pointer);
cudaError_t cudaMemcpy(void* to, const void* from, size_t size, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* pointer, int value, size_t size);
cudaError_t cudaMallocPitch(void** pointer, size_t* pitch, size_t width, size_t height);
cudaError_t cudaMemcpy2D(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height,
                         cudaMemcpyKind kind);
cudaError_t cudaMemset2D(void* pointer, size_t pitch, int value, size_t width, size_t height);
cudaError_t cudaMemGetInfo(size_t* free, size_t* total);
inline cudaError_t cudaMallocAsync(void** pointer, size_t size, cudaStream_t) { return cudaMalloc(pointer, size); }
inline cudaError_t cudaFreeAsync(void* pointer, cudaStream_t) { return cudaFree(pointer); }
inline cudaError_t cudaMemcpyAsync(void* to, const void* from, size_t size, cudaMemcpyKind kind, cudaStream_t = nullptr) {
    return cudaMemcpy(to, from, size, kind);
}
inline cudaError_t cudaMemsetAsync(void* pointer, int value, size_t size, cudaStream_t = nullptr) {
    return cudaMemset(pointer, value, size);
}
inline cudaError_t cudaMemcpy2DAsync(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width,
                                     size_t height, cudaMemcpyKind kind, cudaStream_t = nullptr) {
    return cudaMemcpy2D(to, to_pitch, from, from_pitch, width, height, kind);
}

// Memory that the CPU and kernels use at the same address.
#define cudaHostAllocDefault 0
#define cudaHostAllocPortable 1
#define cudaHostAllocMapped 2
#define cudaHostAllocWriteCombined 4
#define cudaMemAttachGlobal 1
#define cudaMemAttachHost 2
#define cudaCpuDeviceId (-1)
#define cudaInvalidDeviceId (-2)
enum cudaMemoryAdvise {
    cudaMemAdviseSetReadMostly = 1,
    cudaMemAdviseUnsetReadMostly = 2,
    cudaMemAdviseSetPreferredLocation = 3,
    cudaMemAdviseUnsetPreferredLocation = 4,
    cudaMemAdviseSetAccessedBy = 5,
    cudaMemAdviseUnsetAccessedBy = 6,
};
cudaError_t cudaMallocManaged(void** pointer, size_t size, unsigned int flags = cudaMemAttachGlobal);
cudaError_t cudaHostAlloc(void** pointer, size_t size, unsigned int flags);
cudaError_t cudaFreeHost(void* pointer);
inline cudaError_t cudaMallocHost(void** pointer, size_t size, unsigned int flags = 0) {
    return cudaHostAlloc(pointer, size, flags);
}
inline cudaError_t cudaHostGetDevicePointer(void** pointer, void* host, unsigned int) {
    *pointer = host;
    return cudaSuccess;
}
// Hints about where memory is used. A Mac has only one memory, so there is nothing to do.
inline cudaError_t cudaMemAdvise(const void*, size_t, cudaMemoryAdvise, int) { return cudaSuccess; }
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, int, cudaStream_t = nullptr) { return cudaSuccess; }
enum cudaMemLocationType { cudaMemLocationTypeInvalid = 0, cudaMemLocationTypeDevice = 1, cudaMemLocationTypeHost = 2 };
struct cudaMemLocation {
    cudaMemLocationType type;
    int id;
};
inline cudaError_t cudaMemAdvise(const void*, size_t, cudaMemoryAdvise, cudaMemLocation) { return cudaSuccess; }
inline cudaError_t cudaMemPrefetchAsync(const void*, size_t, cudaMemLocation, unsigned int, cudaStream_t = nullptr) {
    return cudaSuccess;
}
// Registering makes copies faster on other computers. Only mapping, which gives kernels the memory itself, cannot be done.
#define cudaHostRegisterDefault 0
#define cudaHostRegisterPortable 1
#define cudaHostRegisterMapped 2
#define cudaHostRegisterIoMemory 4
#define cudaHostRegisterReadOnly 8
inline cudaError_t cudaHostRegister(void*, size_t, unsigned int flags) {
    return flags & cudaHostRegisterMapped ? cudaErrorNotSupported : cudaSuccess;
}
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceReset();  // Frees all memory.
inline cudaError_t cudaThreadSynchronize() { return cudaDeviceSynchronize(); }
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
const char* cudaGetErrorString(cudaError_t error);
const char* cudaGetErrorName(cudaError_t error);

// The Mac's GPU is device 0, the only one.
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem, sharedMemPerBlock, sharedMemPerBlockOptin, memPitch, totalConstMem, textureAlignment;
    int regsPerBlock, warpSize, maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], clockRate, memoryClockRate;
    int memoryBusWidth, l2CacheSize, major, minor, multiProcessorCount, maxThreadsPerMultiProcessor, deviceOverlap;
    int kernelExecTimeoutEnabled, integrated, canMapHostMemory, computeMode, concurrentKernels, ECCEnabled;
    int asyncEngineCount, unifiedAddressing, managedMemory, concurrentManagedAccess, pageableMemoryAccess;
    int pciBusID, pciDeviceID, pciDomainID, tccDriver, isMultiGpuBoard, streamPrioritiesSupported;
    int globalL1CacheSupported, localL1CacheSupported, hostNativeAtomicSupported, directManagedMemAccessFromHost;
};
enum cudaDeviceAttr {  // The common ones, with CUDA's numbers.
    cudaDevAttrMaxThreadsPerBlock = 1,
    cudaDevAttrMaxBlockDimX = 2,
    cudaDevAttrMaxBlockDimY = 3,
    cudaDevAttrMaxBlockDimZ = 4,
    cudaDevAttrMaxGridDimX = 5,
    cudaDevAttrMaxGridDimY = 6,
    cudaDevAttrMaxGridDimZ = 7,
    cudaDevAttrMaxSharedMemoryPerBlock = 8,
    cudaDevAttrTotalConstantMemory = 9,
    cudaDevAttrWarpSize = 10,
    cudaDevAttrClockRate = 13,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrIntegrated = 18,
    cudaDevAttrCanMapHostMemory = 19,
    cudaDevAttrComputeMode = 20,
    cudaDevAttrMemoryClockRate = 36,
    cudaDevAttrMaxThreadsPerMultiProcessor = 39,
    cudaDevAttrUnifiedAddressing = 41,
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrManagedMemory = 83,
    cudaDevAttrPageableMemoryAccess = 88,
    cudaDevAttrConcurrentManagedAccess = 89,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};
enum cudaLimit { cudaLimitStackSize = 0, cudaLimitPrintfFifoSize = 1, cudaLimitMallocHeapSize = 2 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 1, cudaFuncAttributePreferredSharedMemoryCarveout = 2 };
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int device);
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device);
inline cudaError_t cudaSetDeviceFlags(unsigned int) { return cudaSuccess; }
inline cudaError_t cudaDeviceSetLimit(cudaLimit limit, size_t) {  // Metal takes care of the stack by itself.
    return limit == cudaLimitStackSize ? cudaSuccess : cudaErrorNotSupported;
}
template <typename Kernel>
cudaError_t cudaFuncSetAttribute(Kernel, cudaFuncAttribute, int) {  // Launches check the real limits.
    return cudaSuccess;
}
struct cudaFuncAttributes {
    int binaryVersion, cacheModeCA, constSizeBytes, localSizeBytes, maxThreadsPerBlock, numRegs, ptxVersion, sharedSizeBytes;
    int preferredShmemCarveout, maxDynamicSharedSizeBytes;
};
template <typename Kernel> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attributes, Kernel) {
    *attributes = {};  // Metal does not tell the sizes, so they stay 0.
    attributes->maxThreadsPerBlock = 1024;
    return cudaSuccess;
}
enum cudaComputeMode {
    cudaComputeModeDefault = 0,
    cudaComputeModeExclusive = 1,
    cudaComputeModeProhibited = 2,
    cudaComputeModeExclusiveProcess = 3,
};
// Metal manages its caches by itself.
enum cudaFuncCache { cudaFuncCachePreferNone = 0, cudaFuncCachePreferShared = 1, cudaFuncCachePreferL1 = 2, cudaFuncCachePreferEqual = 3 };
template <typename Kernel> cudaError_t cudaFuncSetCacheConfig(Kernel, cudaFuncCache) { return cudaSuccess; }
inline cudaError_t cudaDeviceSetCacheConfig(cudaFuncCache) { return cudaSuccess; }
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) {  // There is no second GPU.
    *can = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned int) { return cudaErrorPeerAccessUnsupported; }
inline cudaError_t cudaDeviceDisablePeerAccess(int) { return cudaErrorPeerAccessUnsupported; }

// Events measure time between two points in a program.
typedef struct CUevent_st* cudaEvent_t;
#define cudaEventDefault 0
#define cudaEventBlockingSync 1
#define cudaEventDisableTiming 2
cudaError_t cudaEventCreate(cudaEvent_t* event);
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) { return cudaEventCreate(event); }
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
inline cudaError_t cudaEventQuery(cudaEvent_t event) { return cudaEventSynchronize(event); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t event, unsigned int = 0) { return cudaEventSynchronize(event); }
cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t event);

template <typename T>
cudaError_t cudaMalloc(T** pointer, size_t size) {
    return cudaMalloc(reinterpret_cast<void**>(pointer), size);
}
template <typename T>
cudaError_t cudaMallocAsync(T** pointer, size_t size, cudaStream_t stream) {
    return cudaMallocAsync(reinterpret_cast<void**>(pointer), size, stream);
}
template <typename T>
cudaError_t cudaMallocManaged(T** pointer, size_t size, unsigned int flags = cudaMemAttachGlobal) {
    return cudaMallocManaged(reinterpret_cast<void**>(pointer), size, flags);
}
template <typename T>
cudaError_t cudaHostAlloc(T** pointer, size_t size, unsigned int flags) {
    return cudaHostAlloc(reinterpret_cast<void**>(pointer), size, flags);
}
template <typename T>
cudaError_t cudaMallocHost(T** pointer, size_t size, unsigned int flags = 0) {
    return cudaHostAlloc(reinterpret_cast<void**>(pointer), size, flags);
}

// __device__ and __constant__ variables, by their name in the program.
namespace cudaport {
cudaError_t variable_address(void** address, size_t* size, const void* variable);
}
template <typename T>
cudaError_t cudaGetSymbolAddress(void** address, const T& symbol) {
    return cudaport::variable_address(address, nullptr, &symbol);
}
template <typename T>
cudaError_t cudaGetSymbolSize(size_t* size, const T& symbol) {
    return cudaport::variable_address(nullptr, size, &symbol);
}
template <typename T>
cudaError_t cudaMemcpyToSymbol(T& symbol, const void* from, size_t size, size_t offset = 0,
                               cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    void* address = nullptr;
    const cudaError_t error = cudaport::variable_address(&address, nullptr, &symbol);
    return error ? error : cudaMemcpy(static_cast<char*>(address) + offset, from, size, kind);
}
template <typename T>
cudaError_t cudaMemcpyFromSymbol(void* to, const T& symbol, size_t size, size_t offset = 0,
                                 cudaMemcpyKind kind = cudaMemcpyDeviceToHost) {
    void* address = nullptr;
    const cudaError_t error = cudaport::variable_address(&address, nullptr, &symbol);
    return error ? error : cudaMemcpy(to, static_cast<char*>(address) + offset, size, kind);
}

// Used by translated programs.
namespace cudaport {
struct Module {  // The Metal code of one .cu file.
    const char* source;
    bool whole;  // Its launches cannot be split, because blocks may wait for each other.
    constexpr explicit Module(const char* source, bool whole = false) : source(source), whole(whole) {}
};
struct RegisterModule {
    explicit RegisterModule(const Module& module);
};
struct RegisterVariable {  // A __device__ or __constant__ variable; the CPU's copy has its first value.
    RegisterVariable(const Module& module, const void* variable, size_t size);
};
struct Step {  // One kernel to run. An empty block means that grid counts threads, not blocks.
    const char* kernel;
    const void* arguments;
    size_t size;
    dim3 grid, block;
    size_t shared = 0;  // Bytes of dynamically sized __shared__ memory.
};
void configure(dim3 grid, dim3 block, size_t shared = 0, cudaStream_t stream = nullptr);
void launch(const Module& module, const char* kernel, const void* arguments, size_t size);
cudaError_t run(const Module& module, const Step* steps, size_t count);  // One after another.
template <typename T, int... Sizes> struct row_of { using type = T; };  // T[3][4] for T, 3, 4.
template <typename T, int First, int... Sizes> struct row_of<T, First, Sizes...> {
    using type = typename row_of<T, Sizes...>::type[First];
};
}  // namespace cudaport
template <typename T, int... Sizes> using cudaport_rows = typename cudaport::row_of<T, Sizes...>::type*;
