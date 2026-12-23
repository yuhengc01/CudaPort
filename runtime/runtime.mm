// CudaPort runtime: the CUDA runtime API on top of Apple's public Metal API.
#import <Metal/Metal.h>

#include "cuda_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "generated_kernels.h"

namespace {

struct State {
    std::mutex lock;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    const bool trace = std::getenv("CUDAPORT_TRACE");
    id<MTLResidencySet> resident;  // Every allocation, so kernels can follow any pointer.
    std::map<uint64_t, id<MTLBuffer>> buffers;  // By GPU address.
    std::vector<id<MTLBuffer>> freed;  // The GPU may still be using these.
    size_t freed_size = 0;

    // Launches are added to an open command buffer. Metal does not see which memory they use, so
    // barriers inside a command buffer and an event between them keep everything in order.
    id<MTLCommandBuffer> open;
    id<MTLComputeCommandEncoder> encoder;
    int open_steps = 0;
    std::vector<id<MTLCommandBuffer>> submitted;
    id<MTLSharedEvent> order = [device newSharedEvent];
    uint64_t submissions = 0;

    std::vector<const cudaport::Module*> modules;
    std::map<const cudaport::Module*, std::vector<std::string>> generated;  // Kernels made for Thrust calls.
    std::map<const cudaport::Module*, id<MTLLibrary>> libraries;
    std::map<std::pair<const cudaport::Module*, std::string>, id<MTLComputePipelineState>> pipelines;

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

bool completed(id<MTLCommandBuffer> commands) { return commands.status == MTLCommandBufferStatusCompleted; }

void submit() {
    State& s = state();
    if (!s.open) return;
    [s.encoder endEncoding];
    [s.open encodeSignalEvent:s.order value:++s.submissions];
    [s.open commit];
    s.submitted.push_back(s.open);
    s.open = nil;
    s.encoder = nil;
    s.open_steps = 0;
}

// Waits until the GPU has done everything so far.
cudaError_t finish() {
    @autoreleasepool {
        State& s = state();
        submit();
        cudaError_t error = cudaSuccess;
        for (id<MTLCommandBuffer> commands : s.submitted) {
            [commands waitUntilCompleted];
            if (completed(commands)) continue;
            std::fprintf(stderr, "cudaport: %s\n", commands.error.localizedDescription.UTF8String);
            error = cudaErrorLaunchFailure;
            s.order.signaledValue = s.submissions;  // Whatever still waits for the failed work must not wait forever.
        }
        s.submitted.clear();
        for (id<MTLBuffer> buffer : s.freed) [s.resident removeAllocation:buffer];
        if (!s.freed.empty()) [s.resident commit];
        s.freed.clear();
        s.freed_size = 0;
        return error;
    }
}

bool busy() { return state().open || !state().submitted.empty(); }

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

id<MTLLibrary> library(const cudaport::Module& module) {
    State& s = state();
    __strong id<MTLLibrary>& compiled = s.libraries[&module];
    if (compiled) return compiled;
    std::string source = module.source;
    for (const std::string& kernel : s.generated[&module]) source += kernel;
    MTLCompileOptions* options = [MTLCompileOptions new];
    // Metal's defaults trade accuracy for speed; CUDA's do not.
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError* error = nil;
    compiled = [s.device newLibraryWithSource:@(source.c_str()) options:options error:&error];
    if (!compiled) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    return compiled;
}

id<MTLComputePipelineState> pipeline(const cudaport::Module& module, const char* kernel) {
    State& s = state();
    __strong id<MTLComputePipelineState>& made = s.pipelines[{&module, kernel}];
    if (made || !library(module)) return made;
    NSError* error = nil;
    made = [s.device newComputePipelineStateWithFunction:[library(module) newFunctionWithName:@(kernel)] error:&error];
    if (!made) std::fprintf(stderr, "cudaport: %s: %s\n", kernel, error.localizedDescription.UTF8String);
    return made;
}

// Adds kernels to the GPU's work, to run after everything before them.
cudaError_t add(const cudaport::Module& module, const cudaport::Step* steps, size_t count) {
    @autoreleasepool {
        State& s = state();
        if (!s.resident) return cudaErrorNoDevice;
        std::vector<id<MTLComputePipelineState>> pipelines;
        for (const cudaport::Step* step = steps; step != steps + count; ++step) {
            if (step->size > 4096) return cudaErrorInvalidValue;  // The limit in CUDA and in setBytes.
            pipelines.push_back(pipeline(module, step->kernel));
            if (!pipelines.back()) return cudaErrorInvalidKernelImage;
            const dim3 g = step->grid, b = step->block;
            const uint64_t threads = uint64_t(b.x) * b.y * b.z;
            if ((b.x && threads == 0) || threads > pipelines.back().maxTotalThreadsPerThreadgroup || !g.x || !g.y || !g.z)
                return cudaErrorInvalidConfiguration;
        }

        while (!s.submitted.empty() && completed(s.submitted.front())) s.submitted.erase(s.submitted.begin());
        if (!s.open) {
            s.open = [s.queue commandBuffer];
            if (s.submissions) [s.open encodeWaitForEvent:s.order value:s.submissions];
            s.encoder = [s.open computeCommandEncoder];
        }
        for (size_t i = 0; i < count; ++i) {
            const dim3 g = steps[i].grid, b = steps[i].block;
            [s.encoder setComputePipelineState:pipelines[i]];
            [s.encoder setBytes:steps[i].arguments length:steps[i].size atIndex:0];
            if (b.x) {
                [s.encoder dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z)
                          threadsPerThreadgroup:MTLSizeMake(b.x, b.y, b.z)];
            } else {
                const NSUInteger group = std::min<NSUInteger>(g.x, pipelines[i].maxTotalThreadsPerThreadgroup);
                [s.encoder dispatchThreads:MTLSizeMake(g.x, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            }
            [s.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];  // The next step sees what this one wrote.
        }
        // Start now if the GPU has nothing to do; otherwise collect more, which is faster.
        if ((s.open_steps += count) >= 16 || s.submitted.empty()) submit();
        if (!s.trace) return cudaSuccess;

        const id<MTLCommandBuffer> commands = s.submitted.back();
        if (const cudaError_t error = finish()) return error;
        std::string names;
        for (size_t i = 0; i < count; ++i) names += (i ? ", " : "") + std::string(steps[i].kernel);
        std::fprintf(stderr, "cudaport: %s ran on %s in %.1f us\n", names.c_str(), s.device.name.UTF8String,
                     (commands.GPUEndTime - commands.GPUStartTime) * 1e6);
        return cudaSuccess;
    }
}

// Copying and filling memory in between launches, without waiting for them.
constexpr cudaport::Module memory_kernels(R"(
    struct Copy { device uint* to; device const uint* from; };
    kernel void copy(constant Copy& c [[buffer(0)]], uint i [[thread_position_in_grid]]) { c.to[i] = c.from[i]; }
    struct Fill { device uint* to; uint value; };
    kernel void fill(constant Fill& f [[buffer(0)]], uint i [[thread_position_in_grid]]) { f.to[i] = f.value; }
)");

bool whole_words(uint64_t addresses, size_t size) { return (addresses | size) % 4 == 0 && size / 4 <= UINT32_MAX; }

cudaError_t run_words(const char* kernel, const void* arguments, size_t arguments_size, size_t size) {
    const cudaport::Step step = {kernel, arguments, arguments_size, (unsigned int)(size / 4), 0};
    return add(memory_kernels, &step, 1);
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
    s.freed.push_back(found->second);
    s.freed_size += found->second.length;
    s.buffers.erase(found);
    return busy() && s.freed_size < (256 << 20) ? cudaSuccess : report(finish());
}

cudaError_t cudaMemcpy(void* to, const void* from, size_t size, cudaMemcpyKind kind) {
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDeviceToDevice)
        return report(cudaErrorInvalidMemcpyDirection);
    if (size == 0) return cudaSuccess;
    std::lock_guard<std::mutex> hold(state().lock);
    const uint64_t target = reinterpret_cast<uint64_t>(to), origin = reinterpret_cast<uint64_t>(from);
    if (kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice) to = host_view(to, size);
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice) from = host_view(from, size);
    if (!to || !from) return report(cudaErrorInvalidValue);
    const bool overlap = target < origin + size && origin < target + size;
    if (kind == cudaMemcpyDeviceToDevice && busy() && !overlap && whole_words(target | origin, size)) {
        const uint64_t arguments[] = {target, origin};
        return report(run_words("copy", arguments, sizeof arguments, size));
    }
    if (kind != cudaMemcpyHostToHost)
        if (const cudaError_t error = finish()) return report(error);
    std::memmove(to, from, size);
    return cudaSuccess;
}

cudaError_t cudaMemset(void* pointer, int value, size_t size) {
    if (size == 0) return cudaSuccess;
    std::lock_guard<std::mutex> hold(state().lock);
    char* view = host_view(pointer, size);
    if (!view) return report(cudaErrorInvalidValue);
    const uint64_t target = reinterpret_cast<uint64_t>(pointer);
    if (busy() && whole_words(target, size)) {
        const uint64_t arguments[] = {target, (value & 0xff) * 0x01010101u};
        return report(run_words("fill", arguments, sizeof arguments, size));
    }
    if (const cudaError_t error = finish()) return report(error);
    std::memset(view, value, size);
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
    std::lock_guard<std::mutex> hold(state().lock);
    return report(finish());
}

cudaError_t cudaDeviceReset() {
    State& s = state();
    std::lock_guard<std::mutex> hold(s.lock);
    finish();
    [s.resident removeAllAllocations];
    [s.resident commit];
    s.buffers.clear();
    last_error = cudaSuccess;
    return cudaSuccess;
}

struct CUevent_st {
    std::chrono::steady_clock::time_point when;
    bool recorded = false;
};

cudaError_t cudaEventCreate(cudaEvent_t* event) {
    if (!event) return report(cudaErrorInvalidValue);
    *event = new CUevent_st;
    return cudaSuccess;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (!event || stream) return report(cudaErrorInvalidResourceHandle);
    std::lock_guard<std::mutex> hold(state().lock);
    const cudaError_t error = finish();  // An event happens when everything launched before it is done.
    *event = {std::chrono::steady_clock::now(), true};
    return report(error);
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return event ? cudaSuccess : report(cudaErrorInvalidResourceHandle);
}

cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end) {
    if (!milliseconds) return report(cudaErrorInvalidValue);
    if (!start || !end || !start->recorded || !end->recorded) return report(cudaErrorInvalidResourceHandle);
    *milliseconds = std::chrono::duration<float, std::milli>(end->when - start->when).count();
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    if (!event) return report(cudaErrorInvalidResourceHandle);
    delete event;
    return cudaSuccess;
}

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
        case cudaErrorInvalidResourceHandle: return "invalid resource handle";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
    }
    return "unrecognized error code";
}

namespace cudaport {

RegisterModule::RegisterModule(const Module& module) { state().modules.push_back(&module); }

std::string add_kernel(const Module& module, const std::string& name, const std::string& code) {
    State& s = state();
    std::lock_guard<std::mutex> hold(s.lock);
    std::vector<std::string>& kernels = s.generated[&module];
    const std::string unique = "cudaport_" + name + std::to_string(kernels.size());
    kernels.push_back("\n#define CUDAPORT_KERNEL " + unique + "\n#define CUDAPORT_ARGUMENTS " + unique + "_args\n" +
                      code + "\n#undef CUDAPORT_KERNEL\n#undef CUDAPORT_ARGUMENTS\n");
    s.libraries.erase(&module);
    return unique;
}

void configure(dim3 new_grid, dim3 new_block) {
    grid = new_grid;
    block = new_block;
}

cudaError_t run(const Module& module, const Step* steps, size_t count) {
    std::lock_guard<std::mutex> hold(state().lock);
    return add(module, steps, count);
}

void launch(const Module& module, const char* kernel, const void* arguments, size_t size) {
    if (block.x == 0) {  // Means something else to run().
        report(cudaErrorInvalidConfiguration);
        return;
    }
    const Step step = {kernel, arguments, size, grid, block};
    report(run(module, &step, 1));
}

}  // namespace cudaport

// Programs start here instead of in main, so that a new program can be asked to only compile its kernels.
extern "C" int program_main(int, char**, char**) __asm("_main");
extern "C" int cudaport_main(int count, char** arguments, char** environment) {
    if (!std::getenv("CUDAPORT_CHECK")) return program_main(count, arguments, environment);
    bool compiled = true;
    for (const cudaport::Module* module : state().modules) compiled = library(*module) && compiled;
    return compiled ? 0 : 1;
}
