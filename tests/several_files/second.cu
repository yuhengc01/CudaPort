#include "shared.h"
#include <thrust/transform.h>
#undef STEP
#define STEP 1000

#if SCALE == 7 && defined(__CUDACC__)
#define FACTOR 2
#else
#define FACTOR 5
#endif

extern "C" {
__device__ int factor() { return FACTOR; }
}

// Same names as in the first file, on purpose.
__global__ void multiply(int* out, Guarded by) { out[threadIdx.x] *= by.value * factor(); }

int second_file(int* gpu) {
    const int add = 100;
    number << <1, 4 >> >(gpu);
    multiply<<<1, 4>>>(gpu, Guarded{3});
    thrust::transform(thrust::device, gpu, gpu + 4, gpu, [add] __device__(int x) { return x - add; });
    int out[4];
    cudaMemcpy(out, gpu, sizeof out, cudaMemcpyDeviceToHost);
    return out[3];  // 3 * SCALE * 3 * 2 - 100
}
