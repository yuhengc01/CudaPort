// CudaPort runtime: the CUDA runtime API on top of Apple's public Metal API.
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>

#include "cuda_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "generated_kernels.h"

namespace {

struct State {
    std::mutex lock;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    const bool trace = std::getenv("CUDAPORT_TRACE");
    id<MTLResidencySet> resident;  // Every allocation, so kernels can follow any pointer. Virtual Macs have none.
    std::map<uint64_t, id<MTLBuffer>> buffers;  // By GPU address.
    std::vector<id<MTLBuffer>> freed;  // The GPU may still be using these.
    size_t freed_size = 0;
    std::set<uint64_t> shared;  // Allocations that the CPU sees at their GPU address.

    struct Variable {
        const void* first_value;
        size_t size;
        void* address = nullptr;
    };
    std::map<const cudaport::Module*, std::vector<Variable>> variables;

    // Launches are added to an open command buffer. Metal does not see which memory they use, so
    // barriers inside a command buffer and an event between them keep everything in order.
    id<MTLCommandBuffer> open;
    id<MTLComputeCommandEncoder> encoder;
    std::vector<std::pair<const void*, uint64_t>> open_kernels;  // Their pipelines and numbers of threads.
    struct Submitted {
        id<MTLCommandBuffer> commands;
        std::vector<std::pair<const void*, uint64_t>> kernels;
    };
    std::vector<Submitted> submitted;
    // With how many threads a kernel is known to be quick. macOS stops a command buffer after some seconds, so all
    // other launches get their own.
    // shortcut: ignores that arguments can make a kernel slower; split bundles by time when somebody runs into it.
    std::map<const void*, uint64_t> quick;
    std::map<const void*, uint64_t> part;  // How many threads of a kernel can run in about a quarter of a second.
    double seconds = 0;  // That the GPU has worked.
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
thread_local size_t shared_size;

cudaError_t report(cudaError_t error) {
    if (error != cudaSuccess) last_error = error;
    return error;
}

bool completed(const State::Submitted& work) {
    if (work.commands.status != MTLCommandBufferStatusCompleted) return false;
    const double seconds = work.commands.GPUEndTime - work.commands.GPUStartTime;
    const bool quick = seconds < 0.05;
    state().seconds += seconds;
    if (work.kernels.size() == 1)  // Other parts may have more to do, so go up in steps.
        state().part[work.kernels[0].first] = work.kernels[0].second * std::clamp(0.25 / std::max(seconds, 1e-9), 1e-9, 8.0);
    for (const auto& [kernel, threads] : work.kernels) {
        uint64_t& most = state().quick[kernel];
        most = quick ? std::max(most, threads) : std::min(most, (threads - 1) / 2);  // Twice as many also count as quick.
    }
    return true;
}

void submit() {
    State& s = state();
    if (!s.open) return;
    [s.encoder endEncoding];
    [s.open encodeSignalEvent:s.order value:++s.submissions];
    [s.open commit];
    s.submitted.push_back({s.open, std::move(s.open_kernels)});
    s.open = nil;
    s.encoder = nil;
    s.open_kernels.clear();
}

// Waits until the GPU has done everything so far.
cudaError_t finish() {
    @autoreleasepool {
        State& s = state();
        submit();
        cudaError_t error = cudaSuccess;
        for (const State::Submitted& work : s.submitted) {
            [work.commands waitUntilCompleted];
            if (completed(work)) continue;
            std::fprintf(stderr, "cudaport: %s\n", work.commands.error.localizedDescription.UTF8String);
            error = cudaErrorLaunchFailure;
            for (const auto& [kernel, threads] : work.kernels) s.quick[kernel] = 0;
            s.order.signaledValue = s.submissions;  // Whatever still waits for the failed work must not wait forever.
        }
        s.submitted.clear();
        for (id<MTLBuffer> buffer : s.freed) {
            if (s.shared.erase(buffer.gpuAddress)) mach_vm_deallocate(mach_task_self(), buffer.gpuAddress, buffer.length);
            [s.resident removeAllocation:buffer];
        }
        if (!s.freed.empty()) [s.resident commit];
        s.freed.clear();
        s.freed_size = 0;
        return error;
    }
}

bool busy() { return state().open || !state().submitted.empty(); }

cudaError_t no_device() {
    static const int told = std::fprintf(stderr, "cudaport: no Metal device is available\n");
    return told ? cudaErrorNoDevice : cudaErrorUnknown;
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

id<MTLLibrary> library(const cudaport::Module& module) {
    State& s = state();
    __strong id<MTLLibrary>& compiled = s.libraries[&module];
    if (compiled) return compiled;
    // Types that only launches mention are left out of the module unless its generated kernels use them.
    std::string source, kernels, word;
    for (const std::string& kernel : s.generated[&module]) kernels += kernel;
    std::set<std::string> words;
    for (char c : kernels) {
        if (std::isalnum((unsigned char)c) || c == '_') {
            word += c;
        } else if (!word.empty()) {
            if (words.insert(word).second && std::strstr(module.source, ("CUDAPORT_USES_" + word + ")").c_str()))
                source += "#define CUDAPORT_USES_" + word + "\n";
            word.clear();
        }
    }
    source += module.source + kernels;
    MTLCompileOptions* options = [MTLCompileOptions new];
    // Metal's defaults trade accuracy for speed; CUDA's do not.
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError* error = nil;
    compiled = [s.device newLibraryWithSource:@(source.c_str()) options:options error:&error];
    if (!compiled) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    return compiled;
}

id<MTLComputePipelineState> pipeline(const cudaport::Module& module, const char* kernel, uint64_t threads) {
    State& s = state();
    __strong id<MTLComputePipelineState>& made = s.pipelines[{&module, kernel}];
    if ((made && threads <= made.maxTotalThreadsPerThreadgroup) || !library(module)) return made;
    NSError* error = nil;
    MTLComputePipelineDescriptor* wanted = [MTLComputePipelineDescriptor new];
    wanted.computeFunction = [library(module) newFunctionWithName:@(kernel)];
    if (!made) {
        made = [s.device newComputePipelineStateWithDescriptor:wanted options:0 reflection:nil error:&error];
        if (!made) std::fprintf(stderr, "cudaport: %s: %s\n", kernel, error.localizedDescription.UTF8String);
    }
    // A complicated kernel may get too few threads for this block, unless we ask for them.
    if (made && threads > made.maxTotalThreadsPerThreadgroup && threads <= s.device.maxThreadsPerThreadgroup.width) {
        wanted.maxTotalThreadsPerThreadgroup = threads;
        if (id larger = [s.device newComputePipelineStateWithDescriptor:wanted options:0 reflection:nil error:&error]) {
            s.quick.erase((__bridge const void*)made);
            made = larger;
        }
    }
    return made;
}

// Memory for the GPU. If shared, the CPU can use it too, at the same address: Metal gives a buffer different
// addresses on both sides, so the same memory is mapped a second time, where the GPU sees it.
void* allocate(size_t size, bool shared) {
    State& s = state();
    if (size > s.device.maxBufferLength) return nullptr;
    if (shared) size = (size + vm_page_size - 1) / vm_page_size * vm_page_size;
    std::vector<id<MTLBuffer>> misplaced;  // Kept until the end, so that the next try gets another address.
    for (int tries = 0; tries < 8; ++tries) {
        id<MTLBuffer> buffer = [s.device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!buffer) return nullptr;
        if (shared) {
            mach_vm_address_t address = buffer.gpuAddress;
            vm_prot_t now, most;
            if (mach_vm_remap(mach_task_self(), &address, size, 0, VM_FLAGS_FIXED, mach_task_self(),
                              reinterpret_cast<mach_vm_address_t>(buffer.contents), false, &now, &most,
                              VM_INHERIT_NONE) != KERN_SUCCESS) {
                misplaced.push_back(buffer);
                continue;
            }
            s.shared.insert(buffer.gpuAddress);
        }
        s.buffers[buffer.gpuAddress] = buffer;
        [s.resident addAllocation:buffer];
        [s.resident commit];
        return reinterpret_cast<void*>(buffer.gpuAddress);
    }
    static bool told = false;
    if (!told) std::fprintf(stderr, "cudaport: this Mac does not let the CPU use the GPU's addresses, as virtual Macs do "
                                    "not, so memory that both share is not available\n");
    told = true;
    return nullptr;
}

// The GPU addresses of a module's variables, which get their first values when they are first needed.
bool variable_addresses(const cudaport::Module& module, std::vector<void*>& addresses) {
    for (State::Variable& v : state().variables[&module]) {
        if (!v.address) {
            if (!(v.address = allocate(v.size, false))) return false;
            std::memcpy(host_view(v.address, v.size), v.first_value, v.size);
        }
        addresses.push_back(v.address);
    }
    return addresses.size() <= 512;  // As many as setBytes can pass.
}

// Adds kernels to the GPU's work, to run after everything before them.
cudaError_t add(const cudaport::Module& module, const cudaport::Step* steps, size_t count) {
    @autoreleasepool {
        State& s = state();
        if (!s.device) return no_device();
        std::vector<void*> variables;
        if (!variable_addresses(module, variables)) return cudaErrorMemoryAllocation;
        std::vector<id<MTLComputePipelineState>> pipelines;
        for (const cudaport::Step* step = steps; step != steps + count; ++step) {
            if (step->size > 4096) return cudaErrorInvalidValue;  // The limit in CUDA and in setBytes.
            const dim3 g = step->grid, b = step->block;
            const uint64_t threads = uint64_t(b.x) * b.y * b.z;
            pipelines.push_back(pipeline(module, step->kernel, threads));
            if (!pipelines.back()) return cudaErrorInvalidKernelImage;
            if ((b.x && threads == 0) || threads > pipelines.back().maxTotalThreadsPerThreadgroup || !g.x || !g.y || !g.z)
                return cudaErrorInvalidConfiguration;
            if (step->shared + pipelines.back().staticThreadgroupMemoryLength > s.device.maxThreadgroupMemoryLength)
                return cudaErrorInvalidConfiguration;
        }

        while (!s.submitted.empty() && completed(s.submitted.front())) s.submitted.erase(s.submitted.begin());
        const double seconds_before = s.seconds;
        size_t i = 0;
        unsigned int done = 0;  // Of the longest side of the step's grid.
        while (i < count) {
            const dim3 g = steps[i].grid, b = steps[i].block;
            const void* const kernel = (__bridge const void*)pipelines[i];
            const int side = g.x >= g.y && g.x >= g.z ? 0 : g.y >= g.z ? 1 : 2;
            unsigned int size[3] = {g.x, g.y, g.z};
            const unsigned int length = size[side];
            const uint64_t slice = uint64_t(g.x) * g.y * g.z / length * (b.x ? uint64_t(b.x) * b.y * b.z : 1);
            const auto known = s.quick.find(kernel);
            const bool quick = known != s.quick.end() && slice * (length - done) <= known->second * 2;
            if (!quick) submit();
            // CUDA may run blocks in any order, so a launch that takes long is split before macOS stops it. The first
            // part of a new kernel only shows how long it takes. This many threads fit on every Apple GPU at the same
            // time, and the blocks of such a launch may wait for each other, so it stays whole.
            constexpr uint64_t together = 8192;
            size[side] = length - done;
            if (!quick && !module.whole && slice * length > together) {
                const auto part = s.part.find(kernel);
                size[side] = std::clamp<uint64_t>((part != s.part.end() ? part->second : together) / slice, 1, size[side]);
            }
            const uint64_t threads = slice * size[side];
            unsigned int position[8] = {0, 0, 0, 0, g.x, g.y, g.z, 0};  // Two uint3 in Metal.
            position[side] = done;
            if (!s.open) {
                s.open = [s.queue commandBuffer];
                if (s.submissions) [s.open encodeWaitForEvent:s.order value:s.submissions];
                s.encoder = [s.open computeCommandEncoder];
            }
            if (!s.resident && (i == 0 || s.open_kernels.empty()))
                for (const auto& [address, buffer] : s.buffers)
                    [s.encoder useResource:buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [s.encoder setComputePipelineState:pipelines[i]];
            [s.encoder setBytes:steps[i].arguments length:steps[i].size atIndex:0];
            if (!variables.empty()) [s.encoder setBytes:variables.data() length:variables.size() * 8 atIndex:1];
            [s.encoder setBytes:position length:sizeof position atIndex:2];
            if (steps[i].shared) [s.encoder setThreadgroupMemoryLength:(steps[i].shared + 15) / 16 * 16 atIndex:0];
            if (b.x) {
                [s.encoder dispatchThreadgroups:MTLSizeMake(size[0], size[1], size[2])
                          threadsPerThreadgroup:MTLSizeMake(b.x, b.y, b.z)];
            } else {
                const NSUInteger group = std::min<NSUInteger>(size[0], pipelines[i].maxTotalThreadsPerThreadgroup);
                [s.encoder dispatchThreads:MTLSizeMake(size[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
            }
            [s.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];  // The next step sees what this one wrote.
            s.open_kernels.push_back({kernel, threads});
            if (!quick || s.open_kernels.size() >= 16) submit();
            done += size[side];
            if (done == length) {
                done = 0;
                ++i;
            } else if (const cudaError_t error = finish()) {
                return error;
            }
        }
        if (s.submitted.empty()) submit();  // The GPU has nothing to do, so start now; otherwise collect more, which is faster.
        if (!s.trace) return cudaSuccess;

        if (const cudaError_t error = finish()) return error;
        std::string names;
        for (size_t n = 0; n < count; ++n) names += (n ? ", " : "") + std::string(steps[n].kernel);
        std::fprintf(stderr, "cudaport: %s ran on %s in %.1f us\n", names.c_str(), s.device.name.UTF8String,
                     (s.seconds - seconds_before) * 1e6);
        return cudaSuccess;
    }
}

// Copying and filling memory in between launches, without waiting for them.
constexpr cudaport::Module memory_kernels(R"(
    struct Copy { device uint* to; device const uint* from; };
    kernel void copy(constant Copy& c [[buffer(0)]], uint i [[thread_position_in_grid]], constant uint* part [[buffer(2)]]) {
        c.to[part[0] + i] = c.from[part[0] + i];
    }
    struct Fill { device uint* to; uint value; };
    kernel void fill(constant Fill& f [[buffer(0)]], uint i [[thread_position_in_grid]], constant uint* part [[buffer(2)]]) {
        f.to[part[0] + i] = f.value;
    }
)");

bool whole_words(uint64_t addresses, size_t size) { return (addresses | size) % 4 == 0 && size / 4 <= UINT32_MAX; }

cudaError_t run_words(const char* kernel, const void* arguments, size_t arguments_size, size_t size) {
    const cudaport::Step step = {kernel, arguments, arguments_size, (unsigned int)(size / 4), 0};
    return add(memory_kernels, &step, 1);
}

}  // namespace

static cudaError_t give_memory(void** pointer, size_t size, bool shared) {
    if (!pointer) return report(cudaErrorInvalidValue);
    *pointer = nullptr;
    if (size == 0) return cudaSuccess;
    if (!state().device) return report(no_device());
    std::lock_guard<std::mutex> hold(state().lock);
    *pointer = allocate(size, shared);
    return *pointer ? cudaSuccess : report(cudaErrorMemoryAllocation);
}

cudaError_t cudaMalloc(void** pointer, size_t size) { return give_memory(pointer, size, false); }
cudaError_t cudaMallocManaged(void** pointer, size_t size, unsigned int) { return give_memory(pointer, size, true); }
cudaError_t cudaHostAlloc(void** pointer, size_t size, unsigned int) { return give_memory(pointer, size, true); }
cudaError_t cudaFreeHost(void* pointer) { return cudaFree(pointer); }

cudaError_t cudaMallocPitch(void** pointer, size_t* pitch, size_t width, size_t height) {
    if (!pitch) return report(cudaErrorInvalidValue);
    *pitch = (width + 255) / 256 * 256;
    return cudaMalloc(pointer, *pitch * height);
}

cudaError_t cudaMemGetInfo(size_t* free, size_t* total) {
    if (!free || !total) return report(cudaErrorInvalidValue);
    State& s = state();
    *total = s.device.recommendedMaxWorkingSetSize;
    *free = *total - std::min<size_t>(*total, s.device.currentAllocatedSize);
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
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault) return report(cudaErrorInvalidMemcpyDirection);
    if (size == 0) return cudaSuccess;
    std::lock_guard<std::mutex> hold(state().lock);
    // Shared memory may be given as either side, so go by where the addresses really are.
    const bool to_gpu = host_view(to, size), from_gpu = host_view(from, size);
    if (kind == cudaMemcpyDefault || to_gpu || from_gpu)
        kind = cudaMemcpyKind((to_gpu || (kind != cudaMemcpyDefault && kind & 1)) |
                              (from_gpu || (kind != cudaMemcpyDefault && kind & 2)) << 1);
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
    for (uint64_t address : s.shared) mach_vm_deallocate(mach_task_self(), address, s.buffers[address].length);
    s.shared.clear();
    s.buffers.clear();
    for (auto& [module, variables] : s.variables)
        for (State::Variable& v : variables) v.address = nullptr;
    last_error = cudaSuccess;
    return cudaSuccess;
}

cudaError_t cudaMemcpy2D(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height,
                         cudaMemcpyKind kind) {
    if (width > to_pitch || width > from_pitch) return report(cudaErrorInvalidValue);
    for (size_t row = 0; row < height; ++row)
        if (const cudaError_t error = cudaMemcpy(static_cast<char*>(to) + row * to_pitch,
                                                 static_cast<const char*>(from) + row * from_pitch, width, kind))
            return error;
    return cudaSuccess;
}

cudaError_t cudaMemset2D(void* pointer, size_t pitch, int value, size_t width, size_t height) {
    if (width > pitch) return report(cudaErrorInvalidValue);
    for (size_t row = 0; row < height; ++row)
        if (const cudaError_t error = cudaMemset(static_cast<char*>(pointer) + row * pitch, value, width)) return error;
    return cudaSuccess;
}

struct CUstream_st {};

cudaError_t cudaStreamCreate(cudaStream_t* stream) {
    if (!stream) return report(cudaErrorInvalidValue);
    *stream = new CUstream_st;
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int) { return cudaStreamCreate(stream); }
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned int, int) { return cudaStreamCreate(stream); }
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    if (stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread)
        return report(cudaErrorInvalidResourceHandle);
    delete stream;
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaDeviceSynchronize(); }
cudaError_t cudaStreamQuery(cudaStream_t) { return cudaDeviceSynchronize(); }

cudaError_t cudaGetDeviceCount(int* count) {
    if (!count) return report(cudaErrorInvalidValue);
    *count = state().device ? 1 : 0;
    return *count ? cudaSuccess : report(cudaErrorNoDevice);
}
cudaError_t cudaGetDevice(int* device) {
    if (!device) return report(cudaErrorInvalidValue);
    *device = 0;
    return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) { return device == 0 ? cudaSuccess : report(cudaErrorInvalidDevice); }

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int device) {
    if (!p) return report(cudaErrorInvalidValue);
    if (device != 0) return report(cudaErrorInvalidDevice);
    State& s = state();
    *p = {};
    std::snprintf(p->name, sizeof p->name, "%s", s.device.name.UTF8String);
    p->totalGlobalMem = s.device.recommendedMaxWorkingSetSize;
    p->sharedMemPerBlock = p->sharedMemPerBlockOptin = s.device.maxThreadgroupMemoryLength;
    p->memPitch = p->totalConstMem = INT32_MAX;
    p->warpSize = 32;
    p->maxThreadsPerBlock = p->maxThreadsPerMultiProcessor = 1024;
    for (int i = 0; i < 3; ++i) p->maxThreadsDim[i] = 1024, p->maxGridSize[i] = INT32_MAX;
    p->major = 3;  // As in __CUDA_ARCH__.
    p->multiProcessorCount = 1;  // Metal does not tell how many there are.
    p->integrated = p->canMapHostMemory = p->concurrentKernels = p->asyncEngineCount = 1;
    p->unifiedAddressing = p->managedMemory = 1;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
    if (!value) return report(cudaErrorInvalidValue);
    cudaDeviceProp p;
    if (const cudaError_t error = cudaGetDeviceProperties(&p, device)) return error;
    switch (attribute) {
        case cudaDevAttrMaxThreadsPerBlock:
        case cudaDevAttrMaxThreadsPerMultiProcessor: *value = p.maxThreadsPerBlock; break;
        case cudaDevAttrMaxBlockDimX:
        case cudaDevAttrMaxBlockDimY:
        case cudaDevAttrMaxBlockDimZ: *value = p.maxThreadsDim[0]; break;
        case cudaDevAttrMaxGridDimX:
        case cudaDevAttrMaxGridDimY:
        case cudaDevAttrMaxGridDimZ: *value = p.maxGridSize[0]; break;
        case cudaDevAttrMaxSharedMemoryPerBlock:
        case cudaDevAttrMaxSharedMemoryPerBlockOptin: *value = (int)p.sharedMemPerBlock; break;
        case cudaDevAttrTotalConstantMemory: *value = (int)p.totalConstMem; break;
        case cudaDevAttrWarpSize: *value = p.warpSize; break;
        case cudaDevAttrComputeCapabilityMajor: *value = p.major; break;
        case cudaDevAttrIntegrated:
        case cudaDevAttrCanMapHostMemory:
        case cudaDevAttrUnifiedAddressing:
        case cudaDevAttrManagedMemory:
        case cudaDevAttrMultiProcessorCount: *value = 1; break;
        case cudaDevAttrClockRate:
        case cudaDevAttrMemoryClockRate:
        case cudaDevAttrComputeCapabilityMinor:
        case cudaDevAttrPageableMemoryAccess:
        case cudaDevAttrConcurrentManagedAccess: *value = 0; break;
        default: return report(cudaErrorInvalidValue);
    }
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
    (void)stream;
    if (!event) return report(cudaErrorInvalidResourceHandle);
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

cudaError_t cudaPeekAtLastError() { return last_error; }

const char* cudaGetErrorName(cudaError_t error) {
    switch (error) {
#define NAME(error) case error: return #error;
        NAME(cudaSuccess) NAME(cudaErrorInvalidValue) NAME(cudaErrorMemoryAllocation) NAME(cudaErrorInvalidConfiguration)
        NAME(cudaErrorInvalidSymbol) NAME(cudaErrorInvalidMemcpyDirection) NAME(cudaErrorNoDevice)
        NAME(cudaErrorInvalidDevice) NAME(cudaErrorInvalidKernelImage) NAME(cudaErrorInvalidResourceHandle)
        NAME(cudaErrorNotReady) NAME(cudaErrorLaunchFailure) NAME(cudaErrorInitializationError)
        NAME(cudaErrorPeerAccessUnsupported) NAME(cudaErrorIllegalAddress) NAME(cudaErrorLaunchOutOfResources)
        NAME(cudaErrorLaunchTimeout) NAME(cudaErrorAssert) NAME(cudaErrorNotSupported) NAME(cudaErrorUnknown)
#undef NAME
    }
    return "unrecognized error code";
}

const char* cudaGetErrorString(cudaError_t error) {
    switch (error) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
        case cudaErrorInvalidSymbol: return "invalid device symbol";
        case cudaErrorInvalidDevice: return "invalid device ordinal";
        case cudaErrorNotReady: return "device not ready";
        case cudaErrorNotSupported: return "operation not supported";
        case cudaErrorUnknown: return "unknown error";
        case cudaErrorNoDevice: return "no Metal device is available";
        case cudaErrorInvalidKernelImage: return "device kernel image is invalid";
        case cudaErrorInvalidResourceHandle: return "invalid resource handle";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
        case cudaErrorInitializationError: return "initialization error";
        case cudaErrorPeerAccessUnsupported: return "peer access is not supported between these two devices";
        case cudaErrorIllegalAddress: return "an illegal memory access was encountered";
        case cudaErrorLaunchOutOfResources: return "launch out of resources";
        case cudaErrorLaunchTimeout: return "the launch timed out and was terminated";
        case cudaErrorAssert: return "device-side assert triggered";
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
    std::string named = code;  // Macros do not reach into strings.
    if (const size_t at = named.find("CUDAPORT_NAME"); at != std::string::npos) named.replace(at, 13, unique);
    kernels.push_back("\n#define CUDAPORT_KERNEL " + unique + "\n#define CUDAPORT_ARGUMENTS " + unique + "_args\n" +
                      named + "\n#undef CUDAPORT_KERNEL\n#undef CUDAPORT_ARGUMENTS\n");
    s.libraries.erase(&module);
    return unique;
}

RegisterVariable::RegisterVariable(const Module& module, const void* variable, size_t size) {
    state().variables[&module].push_back({variable, size});
}

cudaError_t variable_address(void** address, size_t* size, const void* variable) {
    std::lock_guard<std::mutex> hold(state().lock);
    for (auto& [module, variables] : state().variables)
        for (State::Variable& v : variables)
            if (v.first_value == variable) {
                std::vector<void*> addresses;
                if (address && !variable_addresses(*module, addresses)) return report(cudaErrorMemoryAllocation);
                if (address) *address = v.address;
                if (size) *size = v.size;
                return cudaSuccess;
            }
    return report(cudaErrorInvalidSymbol);
}

void configure(dim3 new_grid, dim3 new_block, size_t new_shared, cudaStream_t) {
    shared_size = new_shared;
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
    const Step step = {kernel, arguments, size, grid, block, shared_size};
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
