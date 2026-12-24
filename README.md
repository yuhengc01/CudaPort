# CudaPort

Run CUDA programs on a Mac's own GPU.

Many science programs are written in CUDA, which only runs on NVIDIA graphics
cards. CudaPort translates a CUDA file into Apple's GPU language, Metal, and
builds a normal Mac program from it.

![Water simulated and drawn on an Apple M4 by a CUDA program](docs/water.gif)

**This is an early version.** It runs small and medium programs that stay within the
features below. Most large CUDA applications need more than that.

## A real program

[CPP-Fluid-Particles](https://github.com/zhai-xiao/CPP-Fluid-Particles) by Xiao Zhai
simulates water in three different ways, with 20 kernels and Thrust. CudaPort runs its
CUDA files unchanged. Its window uses OpenGL, which CudaPort does not support, so a small
main program without a window replaces that part.

The same files were also built as plain CPU loops, with separately written helpers, to
check the answers. After 10 steps from the same start, no particle was more than 0.0000006
(of a box of size 1) away from its place on the CPU, and for two of the three methods every
position was exactly equal. Later on, single particles drift apart, as they also do between
two CPU builds that round differently, but averages such as density stay the same.

Time per step for 20,736 particles on an Apple M4, average of the first 40 steps:

| Method | GPU | All 10 CPU cores | One CPU core |
| --- | --- | --- | --- |
| Basic SPH | 4.2 ms | 11.5 ms | 62 ms |
| DFSPH | 9.0 ms | 25 ms | 130 ms |
| Position based | 25 ms | 102 ms | 544 ms |

## How much works

**[All benchmark results](BENCHMARKS.md)**: 578 real CUDA programs that other people wrote, with every failure
listed, and 200 random programs whose answers are compared with the CPU's. The page shows how this changes over time.

## Try it

You need an Apple Silicon Mac with macOS 15 or newer and Apple's Command Line
Tools (`xcode-select --install`). Full Xcode is not needed.

```bash
./cudaport examples/nbody.cu -o nbody
./nbody
```

Programs can have several files, and options for `clang++` are passed on:

```bash
./cudaport solver.cu main.cpp -I include -DSIZE=100 -o program
```

Add `CUDAPORT_TRACE=1` before a program to see each kernel run on the GPU.

## What works

- Kernels launched with `kernel<<<grid, block>>>(...)`, in one or several `.cu` files, also
  template kernels and kernels in namespaces
- `blockIdx`, `threadIdx`, `blockDim`, `gridDim`, `__syncthreads()`, also in `__device__` functions and methods
- `__shared__` arrays of fixed and dynamic size, also in `__device__` functions, `__device__` and `__constant__` variables
- `double`, calculated with whole numbers because Apple GPUs do not have it. `+ - * /`,
  `sqrt`, `fma` and conversions give the same bits as real hardware; functions such as `exp`
  are very close. It is much slower than `float`.
- 16-bit numbers: `half`, `bfloat16` and their pairs
- Warp functions such as `__shfl_sync` and `__ballot_sync`, with warps of 32 threads as on NVIDIA,
  and cooperative groups: blocks, tiles and `coalesced_threads`
- `atomicAdd`, `atomicMin`, `atomicCAS` and the other basic atomics on 32-bit numbers, and
  `atomicAdd` on 64-bit ones
- Vectors such as `float3`, `int3` and `uchar4`, with CUDA's sizes and `helper_math.h`
- The basic functions of cuBLAS, such as `axpy`, `dot`, `gemv` and `gemm`, for `float` and `double`, and `gemm` for `half`
- The complex numbers of `cuComplex.h`
- Thrust's `device_vector` and `host_vector`, and algorithms such as `transform`, `reduce`, `sort`,
  `copy_if` and both scans, with functions, functors and `__device__` lambdas such as `[=]`
- CUB's `BlockReduce`, `BlockScan`, `WarpReduce`, `DeviceReduce` and `DeviceScan`
- Memory that the CPU and GPU share (`cudaMallocManaged`, `cudaMallocHost`), linked lists included
- Streams, events for timing, and CUDA's error reporting. Streams run in the order of the
  calls, not at the same time.

## What does not work yet

- Textures, kernels inside a class, `threadIdx` in constructors, operators and lambdas
- Thrust's special iterators, cuFFT, OpenGL sharing, and functions of cuBLAS and CUB other than the ones above

Two differences that CudaPort cannot report: Apple GPUs ignore a kernel's access outside
its memory, where NVIDIA's stop with an error, and math functions given an integer, like
`sqrt(2)`, work in `float`, where CUDA uses `double`.

It is tested on GitHub's virtual Macs (Apple M1, macOS 15 and 26) after every change. Those cannot test memory that the
CPU and GPU share, which is only tested now and then on an Apple M4.

macOS stops GPU work that takes longer than a few seconds, so CudaPort splits long launches into parts that run one
after the other. A kernel whose blocks wait for each other can therefore hang when it has more than 8192 threads, unless
its file uses `volatile` pointers: those launches are never split.

CudaPort should refuse code it cannot translate faithfully instead of guessing.
If it ever gives a wrong answer silently, that is a bug: please report it.

## How it works

1. `cudaport` splits each file into CPU code and GPU code.
2. It rewrites the GPU code as Metal and embeds it in the program.
3. `runtime/` provides the CUDA functions on top of Apple's public Metal API. Thrust calls
   become small Metal kernels made for the types they are used with.

## Tests

```bash
tests/run.sh
```

This builds and runs every example, checks the answers against the CPU, confirms
that each kernel ran on the GPU, and checks that unsupported code is refused.

The benchmark is much larger, and takes a long time:

```bash
benchmark/run.py random --count 100
benchmark/run.py real
```

`random` makes new CUDA programs, runs the same functions on the GPU and on the CPU, and
compares every result. `real` downloads the more than 500 CUDA programs of
[HeCBench](https://github.com/ORNL/HeCBench) (650 MB on disk), builds and runs each one, and counts
how many give the right answers. Other people wrote those programs, so they run in a sandbox
without network access. Each one is stopped when it uses more than 1 GB of memory.
