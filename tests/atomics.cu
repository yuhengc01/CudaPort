// Many threads change the same numbers at once; no change may be lost.
#include <cuda_runtime.h>

struct Counters { int added, subtracted, smallest, largest; unsigned int ored, xored, slots, by_cas, shared_total; float real; };

__global__ void count(Counters* c, unsigned int* slot_owner) {
    __shared__ unsigned int in_block;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0) in_block = 0;
    __syncthreads();
    atomicAdd(&c->added, i % 7);
    atomicSub(&c->subtracted, 2);
    atomicMin(&c->smallest, -i);
    atomicMax(&c->largest, i);
    atomicOr(&c->ored, 1u << (i % 32));
    atomicXor(&c->xored, (unsigned int)i);
    atomicAdd(&c->real, 0.5f);
    slot_owner[atomicAdd(&c->slots, 1u)] = i;  // The old value is a slot that no other thread gets.
    unsigned int seen = c->by_cas, old;
    while ((old = atomicCAS(&c->by_cas, seen, seen + 3)) != seen) seen = old;
    atomicAdd(&in_block, 1u);
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(&c->shared_total, in_block);
}

int main() {
    const int blocks = 300, threads = 128, total = blocks * threads;
    Counters expected = {}, start = {}, got;
    for (int i = 0; i < total; i++) {
        expected.added += i % 7;
        expected.ored |= 1u << (i % 32);
        expected.xored ^= i;
    }
    Counters* gpu;
    unsigned int *gpu_owner, *owner = new unsigned int[total];
    cudaMalloc(&gpu, sizeof(Counters));
    cudaMalloc(&gpu_owner, total * sizeof(unsigned int));
    cudaMemcpy(gpu, &start, sizeof start, cudaMemcpyHostToDevice);
    count<<<blocks, threads>>>(gpu, gpu_owner);
    cudaMemcpy(&got, gpu, sizeof got, cudaMemcpyDeviceToHost);
    cudaMemcpy(owner, gpu_owner, total * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    int wrong = (got.added != expected.added) + (got.subtracted != -2 * total) + (got.smallest != 1 - total) +
                (got.largest != total - 1) + (got.ored != expected.ored) + (got.xored != expected.xored) +
                (got.slots != unsigned(total)) + (got.by_cas != 3u * total) + (got.shared_total != unsigned(total)) +
                (got.real != total * 0.5f);
    bool* seen = new bool[total]();
    for (int i = 0; i < total; i++) {
        wrong += owner[i] >= unsigned(total) || seen[owner[i]];
        if (owner[i] < unsigned(total)) seen[owner[i]] = true;
    }
    const cudaError_t error = cudaGetLastError();
    std::printf("atomics: %d threads, %d wrong, %s\n", total, wrong, cudaGetErrorString(error));
    return wrong || error;
}
