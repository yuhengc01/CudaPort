# CudaPort

Run CUDA programs on a Mac's own GPU.

Many science programs are written in CUDA, which only runs on NVIDIA graphics
cards. CudaPort translates a CUDA file into Apple's GPU language, Metal, and
builds a normal Mac program from it.

**This is an early version.** It runs small, single-file programs. It does not run
large CUDA applications yet.

## Try it

You need an Apple Silicon Mac with macOS 15 or newer and Apple's Command Line
Tools (`xcode-select --install`). Full Xcode is not needed.

```bash
./cudaport examples/nbody.cu -o nbody
./nbody
```

Add `CUDAPORT_TRACE=1` before a program to see each kernel run on the GPU.

## What works

- Kernels in one `.cu` file, launched with `kernel<<<grid, block>>>(...)`
- `blockIdx`, `threadIdx`, `blockDim`, `gridDim`, `__syncthreads()`
- Fixed-size `__shared__` arrays, structs, constants and `__device__` functions
- `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemset` and CUDA's error reporting

## What does not work yet

- `double`: Apple GPUs have no 64-bit floating point
- Vector types such as `float3` and `int3`
- Templates, streams, atomics and dynamically sized `__shared__` memory
- CUDA libraries such as Thrust, cuBLAS and cuFFT

CudaPort should refuse code it cannot translate faithfully instead of guessing.
If it ever gives a wrong answer silently, that is a bug: please report it.

## How it works

1. `cudaport` splits the file into CPU code and GPU code.
2. It rewrites the GPU code as Metal and embeds it in the program.
3. `runtime/` provides the CUDA functions on top of Apple's public Metal API.

## Tests

```bash
tests/run.sh
```

This builds and runs every example, checks the answers against the CPU, confirms
that each kernel ran on the GPU, and checks that unsupported code is refused.
