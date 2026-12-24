# Benchmark results

How much real CUDA code CudaPort handles, measured on GitHub's Macs with
[`benchmark/run.py`](https://github.com/yuhengc01/CudaPort/blob/main/benchmark/run.py). Every result is listed, including the bad ones.

**Real programs** are the 578 CUDA programs of [HeCBench](https://github.com/ORNL/HeCBench), unchanged, at a fixed version.
**Random programs** are generated: each compares thousands of GPU answers with the CPU's, bit by bit.

New work is tried first on the [`test`](https://github.com/yuhengc01/CudaPort/tree/test) branch, where these versions are from.
[Release 0.3.0](https://github.com/yuhengc01/CudaPort/releases/tag/v0.3.0) has the same code as the last one below.

## Progress

| Date | Version | Random programs right | Real programs that build | Pass their own check | Finish, but have no check |
| --- | --- | --- | --- | --- | --- |
| 2026-12-24 | [`d8540aa`](https://github.com/yuhengc01/CudaPort/commit/d8540aa) | 199 of 200 | 184 of 578 | 27 | 14 |
| 2026-12-24 | [`a503b86`](https://github.com/yuhengc01/CudaPort/commit/a503b86) | 200 of 200 | 325 of 578 | 104 | 43 |
| 2026-12-24 | [`72817f1`](https://github.com/yuhengc01/CudaPort/commit/72817f1) | 200 of 200 | 329 of 578 | 93 | 34 |
| 2026-12-24 | [`a3c060a`](https://github.com/yuhengc01/CudaPort/commit/a3c060a) | 200 of 200 | 366 of 578 | 126 | 48 |

`72817f1` adds cuBLAS and CUB, which made more programs build and pass. Fewer passed in total, mostly because programs that
hung the GPU of a Mac also took it away from the ones after them, which are listed as "could not be tested".

`a3c060a` splits launches that take so long that macOS would stop them, lets blocks that run at the same time see each
other's `volatile` values, and changes how threads add to one double: that froze the GPU in 17 of 800 test runs, and now in
none of 800. Two runs before it are not in the table: each had a mistake in the new splitting that hung the GPU, so many
programs after it could not be tested.

## What happened to all 578 programs

| Result | `d8540aa` | `a503b86` | `72817f1` | `a3c060a` |
| --- | --- | --- | --- | --- |
| Gave the right answers, by the program's own check | 27 | 104 | 93 | 126 |
| Finished, but the program does not check itself | 14 | 43 | 34 | 48 |
| Reported something wrong | 9 | 0 | 0 | 0 |
| Crashed or stopped with an error | 3 | 3 | 2 | 2 |
| The GPU reported an error | 4 | 15 | 13 | 2 |
| Stopped for taking too long: 20 seconds in the first run, 45 seconds since | 79 | 52 | 63 | 87 |
| Stopped for using too much memory: more than 3 GB, or 4.5 GB in the last run | 21 | 52 | 52 | 39 |
| Needs a data file that is not included | 23 | 42 | 43 | 49 |
| Could not be tested: needs memory that the CPU and GPU share, which virtual Macs do not have | 4 | 9 | 10 | 13 |
| Could not be tested: the GPU of that Mac was gone | 0 | 7 | 36 | 0 |
| Does not build yet | 394 | 251 | 232 | 212 |

How to read this:

- These are virtual Macs with a slow GPU, and the programs were written for large NVIDIA cards. A program that was stopped
  for time or memory says nothing about whether its answers would have been right.
- "The GPU reported an error" is mostly macOS stopping work that takes too long on that slow GPU.
- In the first run the GPU of one Mac crashed partway, so some of the 9 programs that reported something wrong had no GPU.
- All runs are judged by the same rules, from what the programs print.

## Every program

<details>
<summary>Gave the right answers, by the program's own check (126)</summary>

accuracy, adam, adamw, aligned-types, asmooth, asta, atomicReduction, attentionMergeState, attentionMultiHead, background-subtract, backprop, bezier-surface, bgmv, bha, bincount, binomial, bitonic-sort, blas-dot, blas-gemm, bscan, bwt, cbsfil, ccsd-trpdrv, chemv, colorwheel, compute-score, convolution3D, convolutionSeparable, crc64, cross, dct8x8, eigenvalue, entropy, f16atomic, fdtd3d, filter, floydwarshall, fpc, fwt, ga, gaussian, gc, gelu, gis, groupnorm, haccmk, heat2d, hellinger, histogram, hmm, hwt1d, hybridsort, is, iso2dfd, jacobi, jacobian, jenkins-hash, kclique, keccaktreehash, keogh, laplace3d, layout, libor, lif, logprob, lombscargle, marchingCubes, mask, matrix-rotate, md5hash, merge, mixbench, moe, moe-sum, morphology, mr, mrc, msm, multinomial, murmurhash3, nbody, nlll, ntt, overlay, p4, pad, pathfinder, perplexity, pointwise, popcount, present, pso, quant3MatMul, quantVLLM, radixsort, randomAccess, reverse, rfs, ring, rmsnorm-rope, rng-wallace, romberg, rsc, rtm8, sc, scan2, scatterThrust, scel, score, silu, softmax, split, stencil1d, surfel, svt, tissue, tqs, tsa, tsp, upsample, vadd, wenofv, winograd, wyllie, zeropoint, zoom

</details>

<details>
<summary>Finished, but the program does not check itself (48)</summary>

amgmk, atan2, black-scholes, clenergy, cobahh, conversion, crs, depixel, distort, doh, dslash, extend2, extrema, fhd, flame, fpdc, heat, hexciton, interleave, lavaMD, lda, log2, lud, md, memcpy, minimap2, mis, ne, p2p, particlefilter, particles, phmm, pointerchase, prefetch, putget, quantAQLM, quicksort, rmsnorm, rodrigues, rushlarsen, simplemoc, spm, srad, streamCreateCopyDestroy, su3, thomas, vmc, vote

</details>

<details>
<summary>Crashed or stopped with an error (2)</summary>

assert, perlin

</details>

<details>
<summary>The GPU reported an error (2)</summary>

grrt, kda

</details>

<details>
<summary>Stopped for taking too long (87)</summary>

abacus, ace, affine, aidw, all-pairs-distance, atomicAggregate, atomicCost, atomicIntrinsics, attention, bh, bilateral, bitpacking, blas-gemmBatched, bn, bsearch, burger, channelShuffle, channelSum, che, chi2, collision, complex, condor, contract, cooling, degrid, dense-embedding, dispatch, divergence, dp4a, ecdh, feynman-kac, fft, gabor, geam, gru2, hausdorff, idivide, inversek2j, ising, jaccard, kalman, kernelLaunch, laghos-force, laplace, layernorm, ldpc, linearprobing, loopback, lulesh, match, matern, maxFlops, maxpool3d, mdh, memtest, metropolis, minisweep, minkowski, muon, nqueen, nw, pnpoly, qrg, rayleighBenardConvection, reaction, relu, rsbench, s8n, scan, scan3, scatterAdd, schur-complement, sheath, shmembench, shuffle, simpleSpmv, sobol, sort, stddev, streamPriority, threadfence, vanGenuchten, vol2col, voxelization, wlcpow, zmddft

</details>

<details>
<summary>Stopped for using too much memory (39)</summary>

adv, blas-gemmStridedBatched, bspline-vgh, car, concat, ddbp, eikonal, epistasis, f16max, flip, glu, goulash, gru, hypterm, knn, langevin, lfib4, lrn, matrixT, mergeVS, michalewicz, minmax, mxfp4, norm2, page-rank, particle-diffusion, pcc, rainflow, resize, sampling, sdma, softmax-online, stencil3d, storeKVCache, tbe, tensorT, threadcpy, tridiagonal, wedford

</details>

<details>
<summary>Needs a data file that is not included (49)</summary>

aes, b+tree, bfs, bsw, cc, ccs, ced, cfd, clink, cmp, columnarSolver, d2q9-bgk, deredundancy, easyWave, face, floydwarshall2, gd, geodesic, gmm, haversine, heartwall, henry, hogbom, hotspot, hotspot3D, kmc, lsqt, lzss, mace, mcmd, mcpr, meanshift, minibude, mnist, mpc, mt, nn, permutate, resnet-kernels, sa, snake, sobel, sptrsv, ss, sssp, svd3x3, tonemapping, urng, word2vec

</details>

<details>
<summary>Could not be tested (13)</summary>

base64e, bitcracker, blas-gemmEx, concurrentKernels, lut-gemm, mallocFree, minimod, overlap, qem, simpleMultiDevice, tpacf, triad, zerocopy

</details>

<details>
<summary>Does not build yet (212), with the first error</summary>

| First error | Programs |
| --- | --- |
| `'cusparse.h' file not found` | bicgstab, sddmm-batch, spaxpby, spd2s, spgeam, spgemm, spmm, spmv, spnnz, sps2d, spsm, spsort |
| `cannot read its Makefile` | braycurtis, convolutionDeformable, daphne, dwconv1d, hpl, logic-resim, seam-carving, slu, snicit, tgvnn, xlqc |
| `'cublasLt.h' file not found` | blas-fp4gemm, blas-fp8gemm, blas-gemmEx2, blas-mxfp6gemm, blas-mxfp8gemm, mlaDecode, mlp, permute |
| `'mpi.h' file not found` | allreduce, halo-finder, miniDGS, miniWeather, moe-combine, pingpong, sparkler |
| `'omp.h' file not found` | bmf, logan, openmp, qkv, saxpy-ompt, streamUM |
| `pointer type must have explicit address space qualifier` | ans, bitpermute, frna, geglu, grep, pool |
| `'cuda_fp8.h' file not found` | addBiasQKV, f8cast, reshapeKVCache, swiglu-oai |
| `PrivateStorage() needs to know its thread, so constructors and operators cannot call it yet` | blockAccess, blockexchange, quantBnB, warpexchange |
| `member reference base type 'time_t' (aka 'long') is not a structure or union` | boxfilter, dxtc2, medianfilter, recursiveGaussian |
| `'cusolverDn.h' file not found` | determinant, shampoo, vdi |
| `'mma.h' file not found` | ssm2, stencil-tc, wmma |
| `derived classes are not supported in Metal` | coordinates, dwconv, tensorAccessor |
| `linker command failed with exit code 1 (use -v to see invocation)` | axhelm, diamond, multimaterial |
| `no matching function for call to 'atomicAdd'` | aop, atomicPerf, moe-align |
| `no matching function for call to 'atomicCAS'` | atomicCAS, lebesgue, sundials |
| `'curand_kernel.h' file not found` | dropout, gibbs |
| `'thrust/tuple.h' file not found` | rotary, rowwiseMoments |
| `no such file or directory: 'main.cpp'` | mf-sgd, miniFE |
| `specialized template kernels are not supported yet` | crossEntropy, fma |
| `symbol(s) not found for target 'air64-apple-macosx15.8.0'` | fresnel, merkle |
| `use of undeclared identifier 'cublasGemmGroupedBatchedEx'` | blas-groupgemm, megablocks |
| `'bitmap_image.hpp' file not found` | sad |
| `'boost/algorithm/string.hpp' file not found` | hbc |
| `'boost/numeric/interval.hpp' file not found with <angled> include; use "quotes" instead` | interval |
| `'boost/program_options.hpp' file not found` | ge-spmm |
| `'boost/sort/sort.hpp' file not found` | mmcsf |
| `'constants.h' file not found` | wsm5 |
| `'cub/block/block_load.cuh' file not found` | blockScan |
| `'cub/util_debug.cuh' file not found` | rle |
| `'cuda/barrier' file not found` | awbarrier |
| `'cuda_pipeline.h' file not found` | trimul |
| `'cudnn.h' file not found` | heun |
| `'cufft.h' file not found` | slit |
| `'curand.h' file not found` | mrg32k3a |
| `'cxxopts.hpp' file not found` | si |
| `'endian.h' file not found` | mriQ |
| `'gdal/gdal_priv.h' file not found` | stsg |
| `'hip/hip_runtime.h' file not found` | lr |
| `'math_constants.h' file not found` | warpsort |
| `'nccl.h' file not found` | ccl |
| `'noexcept' is not supported in Metal` | kiss |
| `'refdata_2J14_W.h' file not found` | testSNAP |
| `'this' argument to member function 'ScaleRow' has type 'const device MandelParameters', but function is not ma` | mandelbrot |
| `'thrust/complex.h' file not found` | tsne |
| `'thrust/detail/type_traits.h' file not found` | radixsort2 |
| `'thrust/find.h' file not found` | mtf |
| `'thrust/inner_product.h' file not found` | wordcount |
| `'thrust/iterator/counting_iterator.h' file not found` | f16sp |
| `'thrust/shuffle.h' file not found` | sortKV |
| `'thrust/unique.h' file not found` | remap |
| `No such file or directory` | local-ht |
| `a __global__ function must return void` | twell |
| `a type specifier is required for all declarations` | ssim |
| `assigning 'threadgroup unsigned char *' to 'device unsigned char *' changes address space of pointer` | fsm |
| `assigning to 'bfloat' from incompatible type 'float'` | softmax-fused |
| `assigning to 'device couponStruct *' from incompatible type 'couponStruct[9]'` | bonds |
| `call to 'pow' is ambiguous` | myocyte |
| `cannot have global constructors (llvm.global_ctors) in program_source` | lid-driven-cavity |
| `cannot initialize a parameter of type 'const void *' with an rvalue of type 'const long long *__restrict const` | unfold |
| `cannot initialize a variable of type 'const device uint8_t *' (aka 'const device unsigned char *') with an rva` | chacha20 |
| `cannot initialize a variable of type 'int64_t' (aka 'long') with an rvalue of type 'void'` | langford |
| `cannot initialize object parameter of type 'ImgPixel' with an expression of type 'device ImgPixel'` | gamma-correction |
| `cannot read its Makefile: ValueError` | logic-rewrite |
| `conditional expression is ambiguous; 'bool' can be converted to 'double_cuda' and vice versa` | sph |
| `conditional expression is ambiguous; 'device double_cuda' can be converted to 'threadgroup double_cuda' and vi` | sosfil |
| `declare one reference variable at a time in device code` | bm3d |
| `definition of type 'stack_t' conflicts with typedef of the same name` | egs |
| `expected unqualified-id` | s3d |
| `explicit specialization of undeclared template struct 'TypeConverter'` | addBiasResidualLayerNorm |
| `implicit instantiation of undefined template 'cudaport::pointee<int>'` | secp256k1 |
| `implicit instantiation of undefined template 'cudaport::pointee<metal::nullptr_t>'` | qtclustering |
| `implicit instantiation of undefined template 'std::basic_stringstream<char>'` | babelstream |
| `incompatible operand types ('threadgroup float *' and 'device float *')` | gsplat4d |
| `invalid input constraint 'l' in asm` | hisparse |
| `invalid operands to binary expression ('std::istringstream' (aka 'basic_istringstream<char>') and 'std::string` | sw4ck |
| `long double is not supported in device code` | prna |
| `no matching constructor for initialization of 'double_cuda'` | oziMMU |
| `no matching function for call to 'LCG_random_double'` | damage |
| `no matching function for call to 'add_vector'` | cmembench |
| `no matching function for call to 'atomicMax'` | graphB+ |
| `no matching function for call to 'pick_mat'` | xsbench |
| `no matching function for call to object of type 'device RNG'` | aobench |
| `no member named 'DeviceSegmentedReduce' in namespace 'cub'` | segment-reduce2 |
| `no member named 'TransformInputIterator' in namespace 'cub'` | nonzero |
| `no member named 'par_unseq' in namespace 'std::execution'` | dp |
| `no member named 'ptx_rcp' in namespace 'flashinfer::math'` | attentionMultiHeadKVCache |
| `no member named 'reduce_by_key' in namespace 'thrust'` | segment-reduce |
| `no template named 'BlockAdjacentDifference' in namespace 'cub'` | adjacent |
| `no type named 'Traits' in namespace 'cub'` | topk |
| `no type named 'ostream' in namespace 'metal'` | gpp |
| `no viable overloaded '='` | lanczos |
| `only single __device__ and __constant__ variables that are defined in this file are supported yet` | hungarian |
| `program scope variable must reside in constant address space` | ssm |
| `redefinition of 'IOType<unsigned long long, 1>'` | reverse2D |
| `redefinition of '__half4'` | gemv |
| `reference type must have explicit address space qualifier` | nbnxm |
| `reinterpret_cast from 'const float **' to 'void **' casts away qualifiers` | opticalFlow |
| `the size of the __shared__ variable q_vecs depends on a template's number, which is only supported in kernels ` | attention-paged |
| `the size of the __shared__ variable sh_A depends on a template's number, which is only supported in kernels ye` | expdist |
| `the size of the __shared__ variable source depends on a template's number, which is only supported in kernels ` | rsmt |
| `this kind of template parameter is not supported yet for kernels` | axpby |
| `too big` | segsort |
| `type 'const constant make_flag_args &' is not valid for attribute 'buffer'` | d3q19-bgk |
| `typedef redefinition with different types ('struct double8' vs 'struct __Reserved_Name__Do_not_use_double8')` | fluidSim |
| `unknown type name '__global__'` | leukocyte |
| `unknown type name '__half_raw'` | hadamard-fp4 |
| `unknown type name '__shared__'` | pns |
| `unknown type name '__syscall_slong_t'` | gerbil |
| `unknown type name 'cuComplex'; did you mean '_Complex'?` | gels |
| `unknown type name 'cuDoubleComplex'` | blas-zgemm |
| `unknown type name 'cudaGraph_t'` | graphExecution |
| `unknown type name 'cudaLaunchAttribute'; did you mean 'cudaFuncAttribute'?` | bsc |
| `unknown type name 'cudaMemPool_t'` | streamOrderedAllocation |
| `unknown type name 'cudaPitchedPtr'` | pitch |
| `unknown type name 'ostream'` | projectile |
| `unknown type name 'pthread_barrier_t'` | streamcluster |
| `unknown type name 'storeElement'` | kurtosis |
| `unterminated conditional directive` | lci |
| `use of undeclared identifier 'THRUST_VERSION'` | nosync |
| `use of undeclared identifier '__double2int_rd'` | intrinsics-cast |
| `use of undeclared identifier '__syncthreads_and'` | nms |
| `use of undeclared identifier '__syncthreads_count'` | gsplat3d |
| `use of undeclared identifier '__vabs2'` | intrinsics-simd |
| `use of undeclared identifier 'atomicAdd'` | btree |
| `use of undeclared identifier 'atomicAdd'; did you mean 'atomAdd'?` | scatter |
| `use of undeclared identifier 'atomicAdd_system'` | atomicSystemWide |
| `use of undeclared identifier 'blockIdx'` | dpid |
| `use of undeclared identifier 'chdir'` | cm |
| `use of undeclared identifier 'chr'; did you mean 'char'?` | kmeans |
| `use of undeclared identifier 'clock'` | clock |
| `use of undeclared identifier 'convert_uchar_sat'` | debayer |
| `use of undeclared identifier 'cublasDgemmBatched_64'; did you mean 'cublasDgemmBatched'?` | curlcurl |
| `use of undeclared identifier 'cublasSgetrfBatched'` | ludb |
| `use of undeclared identifier 'cudaDevAttrMemoryPoolsSupported'; did you mean 'cudaDevAttrMemoryClockRate'?` | asyncAllocation |
| `use of undeclared identifier 'cudaLaunchCooperativeKernel'` | index-shuffle |
| `use of undeclared identifier 'cudaLaunchKernel'` | stiff-ode |
| `use of undeclared identifier 'cudaOccupancyMaxActiveBlocksPerMultiprocessor'` | rmsnorm-quant |
| `use of undeclared identifier 'fast_hadamard_transform_kernel_traits'` | hadamard |
| `use of undeclared identifier 'lgammaf_r'` | sss |
| `use of undeclared identifier 'type'` | ert |
| `use of variable template 'mask' requires template arguments` | convolution1D |

</details>

## Run it yourself

```bash
benchmark/run.py random --count 20
benchmark/run.py real nn bitonic-sort
```
