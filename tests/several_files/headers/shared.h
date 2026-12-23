#pragma once
#include <cuda_runtime.h>
#include "guarded.h"
#include "guarded.h"
#define STEP 10

namespace shared {
struct Pair { int first, second; };
inline __host__ __device__ int total(Pair p) { return p.first + p.second * STEP; }
}

// Every file that includes this gets its own copy of this kernel.
static __global__ void number(int* out) { out[threadIdx.x] = threadIdx.x * SCALE; }
