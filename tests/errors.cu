// Mistakes must be reported the way CUDA reports them, never ignored.
#include <cuda_runtime.h>
#include <cstdio>

// 'kernel' and 'device' are ordinary names here but keywords in Metal.
__global__ void kernel(int* device, int value) { device[threadIdx.x] = value; }

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL: %s\n", what), ++failures;
}

int main() {
    int host[4] = {1, 2, 3, 4};
    int* gpu;
    check(cudaMalloc(&gpu, sizeof host) == cudaSuccess, "cudaMalloc");
    check(cudaMemcpy(gpu, host, sizeof host + 4, cudaMemcpyHostToDevice) == cudaErrorInvalidValue, "copy past the end");
    check(cudaMemcpy(host, host, sizeof host, cudaMemcpyDeviceToHost) == cudaErrorInvalidValue, "copy from a CPU pointer");
    check(cudaMemset(gpu + 2, 0, 12) == cudaErrorInvalidValue, "memset past the end");
    check(cudaFree(gpu + 1) == cudaErrorInvalidValue, "free of an inner pointer");
    check(cudaGetLastError() == cudaErrorInvalidValue && cudaGetLastError() == cudaSuccess, "last error clears when read");
    kernel<<<1, 4096>>>(gpu, 7);
    check(cudaGetLastError() == cudaErrorInvalidConfiguration, "block too large");
    kernel<<<0, 4>>>(gpu, 7);
    check(cudaGetLastError() == cudaErrorInvalidConfiguration, "empty grid");
    kernel<<<1, 2>>>(gpu + 2, 7);  // A pointer into the middle of the allocation.
    check(cudaMemset(gpu, 0, 4) == cudaSuccess, "memset");
    check(cudaMemcpy(host, gpu, sizeof host, cudaMemcpyDeviceToHost) == cudaSuccess && host[0] == 0 && host[2] == 7 &&
              host[3] == 7, "kernel writes through an inner pointer");
    check(cudaFree(gpu) == cudaSuccess && cudaFree(gpu) == cudaErrorInvalidValue, "double free");
    std::printf("errors: %d failures\n", failures);
    return failures;
}
