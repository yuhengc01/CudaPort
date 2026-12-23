// CudaPort runtime: the CUDA runtime API on top of Apple's public Metal API.
#import <Metal/Metal.h>

#include "cuda_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace {

struct State {
    std::mutex lock;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLResidencySet> resident;  // Every allocation, so kernels can follow any pointer.
    std::map<uint64_t, id<MTLBuffer>> buffers;  // By GPU address.
    const char* source = "";
    id<MTLLibrary> library;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;

    State() {
        resident = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        if (resident) [queue addResidencySet:resident];
    }
};

State& state() {
    static State* instance = new State;  // Never destroyed: programs may free memory while exiting.
    return *instance;
}

thread_local cudaError_t last_error = cudaSuccess;
thread_local dim3 grid, block;

cudaError_t report(cudaError_t error) {
    if (error != cudaSuccess) last_error = error;
    return error;
}

// CPU view of `size` bytes at a GPU address, or null unless they lie inside one allocation.
char* host_view(const void* pointer, size_t size) {
    const uint64_t address = reinterpret_cast<uint64_t>(pointer);
    auto next = state().buffers.upper_bound(address);
    if (next == state().buffers.begin()) return nullptr;
    const auto& [start, buffer] = *std::prev(next);
    const uint64_t offset = address - start;
    if (offset > buffer.length || size > buffer.length - offset) return nullptr;
    return static_cast<char*>(buffer.contents) + offset;
}

bool compile() {
    State& s = state();
    if (s.library) return true;
    MTLCompileOptions* options = [MTLCompileOptions new];
    // Metal's defaults trade accuracy for speed; CUDA's do not.
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError* error = nil;
    s.library = [s.device newLibraryWithSource:@(s.source) options:options error:&error];
    if (!s.library) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    return s.library != nil;
}

cudaError_t run(const char* kernel, const void* arguments, size_t size) {
    State& s = state();
    if (!s.resident) return cudaErrorNoDevice;
    if (size > 4096) return cudaErrorInvalidValue;  // Limit for kernel arguments, in CUDA and in setBytes.
    if (!compile()) return cudaErrorInvalidKernelImage;
    __strong id<MTLComputePipelineState>& pipeline = s.pipelines[kernel];
    if (!pipeline) {
        NSError* error = nil;
        pipeline = [s.device newComputePipelineStateWithFunction:[s.library newFunctionWithName:@(kernel)]
                                                           error:&error];
        if (!pipeline) {
            std::fprintf(stderr, "cudaport: %s: %s\n", kernel, error.localizedDescription.UTF8String);
            return cudaErrorInvalidKernelImage;
        }
    }
    const uint64_t threads = uint64_t(block.x) * block.y * block.z;
    if (threads == 0 || threads > pipeline.maxTotalThreadsPerThreadgroup || !grid.x || !grid.y || !grid.z)
        return cudaErrorInvalidConfiguration;

    id<MTLCommandBuffer> commands = [s.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBytes:arguments length:size atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(grid.x, grid.y, grid.z)
            threadsPerThreadgroup:MTLSizeMake(block.x, block.y, block.z)];
    [encoder endEncoding];
    [commands commit];
    // shortcut: every launch waits for the GPU, make it asynchronous when streams are added.
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "cudaport: %s: %s\n", kernel, commands.error.localizedDescription.UTF8String);
        return cudaErrorLaunchFailure;
    }
    if (std::getenv("CUDAPORT_TRACE"))
        std::fprintf(stderr, "cudaport: %s ran on %s in %.1f us\n", kernel, s.device.name.UTF8String,
                     (commands.GPUEndTime - commands.GPUStartTime) * 1e6);
    return cudaSuccess;
}

}  // namespace

cudaError_t cudaMalloc(void** pointer, size_t size) {
    if (!pointer) return report(cudaErrorInvalidValue);
    *pointer = nullptr;
    if (size == 0) return cudaSuccess;
    State& s = state();
    if (!s.resident) return report(cudaErrorNoDevice);
    std::lock_guard<std::mutex> hold(s.lock);
    if (size > s.device.maxBufferLength) return report(cudaErrorMemoryAllocation);
    id<MTLBuffer> buffer = [s.device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!buffer) return report(cudaErrorMemoryAllocation);
    s.buffers[buffer.gpuAddress] = buffer;
    [s.resident addAllocation:buffer];
    [s.resident commit];
    *pointer = reinterpret_cast<void*>(buffer.gpuAddress);
    return cudaSuccess;
}

cudaError_t cudaFree(void* pointer) {
    if (!pointer) return cudaSuccess;
    State& s = state();
    std::lock_guard<std::mutex> hold(s.lock);
    auto found = s.buffers.find(reinterpret_cast<uint64_t>(pointer));
    if (found == s.buffers.end()) return report(cudaErrorInvalidValue);
    [s.resident removeAllocation:found->second];
    [s.resident commit];
    s.buffers.erase(found);
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* to, const void* from, size_t size, cudaMemcpyKind kind) {
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDeviceToDevice)
        return report(cudaErrorInvalidMemcpyDirection);
    if (size == 0) return cudaSuccess;
    std::lock_guard<std::mutex> hold(state().lock);
    if (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) to = host_view(to, size);
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) from = host_view(from, size);
    if (!to || !from) return report(cudaErrorInvalidValue);
    std::memmove(to, from, size);
    return cudaSuccess;
}

cudaError_t cudaMemset(void* pointer, int value, size_t size) {
    if (size == 0) return cudaSuccess;
    std::lock_guard<std::mutex> hold(state().lock);
    char* view = host_view(pointer, size);
    if (!view) return report(cudaErrorInvalidValue);
    std::memset(view, value, size);
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() { return last_error; }  // Launches have already finished.

cudaError_t cudaGetLastError() {
    const cudaError_t error = last_error;
    last_error = cudaSuccess;
    return error;
}

const char* cudaGetErrorString(cudaError_t error) {
    switch (error) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
        case cudaErrorNoDevice: return "no Metal device with residency sets (macOS 15) is available";
        case cudaErrorInvalidKernelImage: return "device kernel image is invalid";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
    }
    return "unrecognized error code";
}

namespace cudaport {

Module::Module(const char* metal_source) {
    state().source = metal_source;
    if (std::getenv("CUDAPORT_CHECK")) std::_Exit(compile() ? 0 : 1);
}

void configure(dim3 new_grid, dim3 new_block) {
    grid = new_grid;
    block = new_block;
}

void launch(const char* kernel, const void* arguments, size_t size) {
    @autoreleasepool {
        std::lock_guard<std::mutex> hold(state().lock);
        report(run(kernel, arguments, size));
    }
}

}  // namespace cudaport
