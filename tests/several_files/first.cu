#include "shared.h"
#include <thrust/transform.h>

__global__ void work(int* out, shared::Pair pair) { out[threadIdx.x] += shared::total(pair); }

int first_file(int* gpu) {
    const int add = 1;
    number<<<1, 4>>>(gpu);
    work<<<1, 4>>>(gpu, shared::Pair{2, 3});
    thrust::transform(thrust::device, gpu, gpu + 4, gpu, [add] __device__(int x) { return x + add; });
    int out[4];
    cudaMemcpy(out, gpu, sizeof out, cudaMemcpyDeviceToHost);
    return out[3];  // 3 * SCALE + 32 + 1
}
