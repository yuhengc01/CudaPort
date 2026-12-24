# Benchmark results

How much real CUDA code CudaPort handles, measured on GitHub's Macs with
[`benchmark/run.py`](https://github.com/yuhengc01/CudaPort/blob/test/benchmark/run.py). Every result is listed, including the bad ones.

**Real programs** are the 578 CUDA programs of [HeCBench](https://github.com/ORNL/HeCBench), unchanged, at a fixed version.
**Random programs** are generated: each compares thousands of GPU answers with the CPU's, bit by bit.

The versions below are from the [`test`](https://github.com/yuhengc01/CudaPort/tree/test) branch, where new work is tried first.
The newest release does not have all of it yet.

## Progress

| Date | Version | Random programs right | Real programs that build | Pass their own check | Finish, but have no check |
| --- | --- | --- | --- | --- | --- |
| 2026-12-24 | [`d8540aa`](https://github.com/yuhengc01/CudaPort/commit/d8540aa) | 199 of 200 | 184 of 578 | 27 | 14 |
| 2026-12-24 | [`a503b86`](https://github.com/yuhengc01/CudaPort/commit/a503b86) | 200 of 200 | 325 of 578 | 104 | 43 |

## What happened to all 578 programs

| Result | `d8540aa` | `a503b86` |
| --- | --- | --- |
| Gave the right answers, by the program's own check | 27 | 104 |
| Finished, but the program does not check itself | 14 | 43 |
| Reported something wrong | 9 | 0 |
| Crashed or stopped with an error | 3 | 3 |
| The GPU reported an error | 4 | 15 |
| Stopped for taking too long: 20 seconds in the first run, 45 seconds since | 79 | 52 |
| Stopped for using more than 3 GB | 21 | 52 |
| Needs a data file that is not included | 23 | 42 |
| Could not be tested: needs memory that the CPU and GPU share, which virtual Macs do not have | 4 | 9 |
| Could not be tested: the GPU of that Mac had crashed | 0 | 5 |
| Does not build yet | 394 | 253 |

How to read this:

- These are virtual Macs with a slow GPU, and the programs were written for large NVIDIA cards. A program that was stopped
  for time or memory says nothing about whether its answers would have been right.
- "The GPU reported an error" is mostly macOS stopping work that takes too long on that slow GPU.
- In the first run the GPU of one Mac crashed partway, so some of the 9 programs that reported something wrong had no GPU.
- Both runs are judged by the same rules, from what the programs print.

## Every program

<details>
<summary>Gave the right answers, by the program's own check (104)</summary>

adam, aligned-types, asmooth, asta, atomicReduction, attentionMergeState, background-subtract, backprop, bezier-surface, bha, binomial, bitonic-sort, bscan, bwt, cbsfil, chemv, colorwheel, compute-score, convolution3D, convolutionSeparable, cross, dct8x8, eigenvalue, entropy, f16atomic, fdtd3d, filter, floydwarshall, fwt, ga, gaussian, gc, gelu, gis, groupnorm, haccmk, heat2d, hellinger, hmm, hwt1d, is, iso2dfd, jacobi, jenkins-hash, kclique, keccaktreehash, keogh, laplace3d, layout, libor, lif, lombscargle, marchingCubes, mask, matrix-rotate, md5hash, merge, mixbench, moe-sum, morphology, mr, mrc, msm, murmurhash3, nbody, nlll, ntt, overlay, p4, pad, pathfinder, perplexity, popcount, present, pso, quant3MatMul, radixsort, randomAccess, reverse, ring, rng-wallace, romberg, rsc, rtm8, sc, scan2, scatterAdd, scatterThrust, silu, softmax, split, stencil1d, surfel, svt, tissue, tqs, tsa, tsp, upsample, vadd, wenofv, winograd, zeropoint, zoom

</details>

<details>
<summary>Finished, but the program does not check itself (43)</summary>

amgmk, clenergy, cobahh, conversion, crs, depixel, dispatch, distort, doh, dslash, extend2, extrema, fhd, flame, fpdc, heat, hexciton, interleave, lavaMD, lda, log2, lud, md, memcpy, minimap2, p2p, particlefilter, particles, phmm, pointerchase, prefetch, putget, quantAQLM, quicksort, rodrigues, simplemoc, spm, srad, streamCreateCopyDestroy, su3, thomas, vmc, vote

</details>

<details>
<summary>Crashed or stopped with an error (3)</summary>

assert, perlin, rmsnorm-rope

</details>

<details>
<summary>The GPU reported an error (15)</summary>

abacus, atomicCost, bn, contract, ecdh, gabor, grrt, laghos-force, loopback, match, nqueen, pnpoly, scan, sobol, vanGenuchten

</details>

<details>
<summary>Stopped for taking too long (52)</summary>

affine, aidw, atomicAggregate, atomicIntrinsics, base64e, bilateral, bitpacking, bsearch, che, collision, condor, cooling, degrid, dense-embedding, feynman-kac, fft, gru2, hausdorff, henry, histogram, hotspot3D, hybridsort, idivide, inversek2j, ising, jaccard, kalman, kernelLaunch, ldpc, lulesh, matern, maxFlops, mdh, memtest, metropolis, minisweep, minkowski, mis, qrg, reaction, rsbench, s8n, schur-complement, sheath, shmembench, shuffle, sort, streamPriority, threadfence, vol2col, voxelization, zmddft

</details>

<details>
<summary>Stopped for using more than 3 GB (52)</summary>

ace, adv, black-scholes, bspline-vgh, burger, car, channelShuffle, chi2, concat, ddbp, eikonal, epistasis, f16max, flip, fpc, glu, goulash, gru, hypterm, kda, knn, langevin, lfib4, linearprobing, logprob, lrn, matrixT, maxpool3d, mergeVS, michalewicz, minmax, mxfp4, ne, nw, page-rank, particle-diffusion, pointwise, rainflow, resize, rfs, sampling, score, sdma, simpleSpmv, stddev, stencil3d, storeKVCache, tbe, tensorT, threadcpy, tridiagonal, wedford

</details>

<details>
<summary>Needs a data file that is not included (42)</summary>

aes, b+tree, bfs, bsw, cc, ccs, ced, cfd, clink, cmp, columnarSolver, d2q9-bgk, deredundancy, easyWave, floydwarshall2, geodesic, gmm, haversine, heartwall, hogbom, hotspot, lsqt, mcmd, mcpr, meanshift, minibude, mnist, mpc, mt, nn, permutate, resnet-kernels, sa, snake, sobel, sptrsv, ss, sssp, svd3x3, tonemapping, urng, word2vec

</details>

<details>
<summary>Could not be tested (9)</summary>

bitcracker, concurrentKernels, mallocFree, minimod, overlap, qem, simpleMultiDevice, triad, zerocopy

</details>

<details>
<summary>Could not be tested (5)</summary>

bh, bincount, crc64, divergence, rushlarsen

</details>

<details>
<summary>Does not build yet (253), with the first error</summary>

| First error | Programs |
| --- | --- |
| `'cublas_v2.h' file not found` | bicgstab, blas-dot, blas-gemm, blas-gemmBatched, blas-gemmEx, blas-gemmStridedBatched, blas-groupgemm, blas-zgemm, curlcurl, geam, gels, kmc, ludb, lut-gemm, mace, megablocks, mlaDecode, muon, norm2, oziMMU, pcc, permute, rayleighBenardConvection, shampoo, trimul, vdi |
| `'cub/cub.cuh' file not found` | adjacent, all-pairs-distance, attention, attentionMultiHead, bgmv, ccsd-trpdrv, damage, dp, dp4a, f16sp, gd, laplace, lzss, moe, multinomial, nonzero, rle, scan3, scel, segment-reduce2, softmax-online, ssm |
| `'cusparse.h' file not found` | sddmm-batch, spaxpby, spd2s, spgeam, spgemm, spmm, spmv, spnnz, sps2d, spsm, spsort |
| `cannot read its Makefile` | braycurtis, convolutionDeformable, daphne, dwconv1d, hpl, logic-resim, seam-carving, slu, snicit, tgvnn, xlqc |
| `'mpi.h' file not found` | allreduce, halo-finder, miniDGS, miniWeather, moe-combine, pingpong, sparkler |
| `'cublasLt.h' file not found` | blas-fp4gemm, blas-fp8gemm, blas-gemmEx2, blas-mxfp6gemm, blas-mxfp8gemm, mlp |
| `'omp.h' file not found` | bmf, logan, openmp, qkv, saxpy-ompt, streamUM |
| `pointer type must have explicit address space qualifier` | ans, bitpermute, frna, geglu, grep, pool |
| `'cuda_fp8.h' file not found` | addBiasQKV, f8cast, reshapeKVCache, swiglu-oai |
| `RowMajorTid() needs to know its thread, so structs cannot call it yet` | blockAccess, blockexchange, quantBnB, warpexchange |
| `member reference base type 'time_t' (aka 'long') is not a structure or union` | boxfilter, dxtc2, medianfilter, recursiveGaussian |
| `symbol(s) not found for target 'air64-apple-macosx15.8.0'` | atan2, fresnel, jacobian, merkle |
| `'mma.h' file not found` | ssm2, stencil-tc, wmma |
| `derived classes are not supported in Metal` | coordinates, dwconv, tensorAccessor |
| `linker command failed with exit code 1 (use -v to see invocation)` | axhelm, diamond, multimaterial |
| `no matching function for call to 'atomicCAS'` | atomicCAS, lebesgue, sundials |
| `'curand_kernel.h' file not found` | dropout, gibbs |
| `no matching function for call to 'atomicAdd'` | aop, atomicPerf |
| `no such file or directory: 'main.cpp'` | mf-sgd, miniFE |
| `no viable overloaded '='` | lanczos, tpacf |
| `reference type must have explicit address space qualifier` | attention-paged, nbnxm |
| `specialized template kernels are not supported yet` | crossEntropy, fma |
| `the GPU side did not compile` | hisparse, wyllie |
| `the size of the __shared__ variable temp_storage depends on a template's number, which is only supported in ke` | accuracy, moe-align |
| `the size of the __shared__ variable temp_storage1 depends on a template's number, which is only supported in k` | adamw, channelSum |
| `threadIdx can only be used in kernels and __device__ functions for now, not in structs or lambdas; pass it as ` | rotary, rowwiseMoments |
| `use of undeclared identifier 'MAX_NUM_WARPS'` | layernorm, rmsnorm |
| `'bitmap_image.hpp' file not found` | sad |
| `'boost/algorithm/string.hpp' file not found` | hbc |
| `'boost/numeric/interval.hpp' file not found with <angled> include; use "quotes" instead` | interval |
| `'boost/program_options.hpp' file not found` | ge-spmm |
| `'boost/sort/sort.hpp' file not found` | mmcsf |
| `'constants.h' file not found` | wsm5 |
| `'cuComplex.h' file not found` | complex |
| `'cub/block/block_load.cuh' file not found` | blockScan |
| `'cub/util_type.cuh' file not found` | quantVLLM |
| `'cub/warp/warp_reduce.cuh' file not found` | gsplat3d |
| `'cuda/barrier' file not found` | awbarrier |
| `'cudnn.h' file not found` | heun |
| `'cufft.h' file not found` | slit |
| `'curand.h' file not found` | mrg32k3a |
| `'cusolverDn.h' file not found` | determinant |
| `'cxxopts.hpp' file not found` | si |
| `'endian.h' file not found` | mriQ |
| `'gdal/gdal_priv.h' file not found` | stsg |
| `'hip/hip_runtime.h' file not found` | lr |
| `'nccl.h' file not found` | ccl |
| `'refdata_2J14_W.h' file not found` | testSNAP |
| `'this' argument to member function 'ScaleRow' has type 'const device MandelParameters', but function is not ma` | mandelbrot |
| `'thrust/complex.h' file not found` | tsne |
| `'thrust/detail/type_traits.h' file not found` | radixsort2 |
| `'thrust/find.h' file not found` | mtf |
| `'thrust/inner_product.h' file not found` | wordcount |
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
| `expected '(' for function-style cast or type construction` | kiss |
| `expected unqualified-id` | s3d |
| `explicit specialization of undeclared template struct 'TypeConverter'` | addBiasResidualLayerNorm |
| `implicit instantiation of undefined template 'cudaport::pointee<int>'` | secp256k1 |
| `implicit instantiation of undefined template 'cudaport::pointee<metal::nullptr_t>'` | qtclustering |
| `implicit instantiation of undefined template 'std::basic_stringstream<char>'` | babelstream |
| `incompatible operand types ('threadgroup float *' and 'device float *')` | gsplat4d |
| `invalid operands to binary expression ('std::istringstream' (aka 'basic_istringstream<char>') and 'std::string` | sw4ck |
| `long double is not supported in device code` | prna |
| `no matching function for call to 'add_vector'` | cmembench |
| `no matching function for call to 'atomicMax'` | graphB+ |
| `no matching function for call to 'pick_mat'` | xsbench |
| `no matching function for call to object of type 'device RNG'` | aobench |
| `no member named 'ptx_rcp' in namespace 'flashinfer::math'` | attentionMultiHeadKVCache |
| `no member named 'reduce_by_key' in namespace 'thrust'` | segment-reduce |
| `no type named 'ostream' in namespace 'metal'` | gpp |
| `only single __device__ and __constant__ variables that are defined in this file are supported yet` | hungarian |
| `recursive template instantiation exceeded maximum depth of 1024` | wlcpow |
| `redefinition of 'IOType<unsigned long long, 1>'` | reverse2D |
| `redefinition of '__half4'` | gemv |
| `reinterpret_cast from 'const float **' to 'void **' casts away qualifiers` | opticalFlow |
| `shfl() needs to know its thread, so structs cannot call it yet` | warpsort |
| `the size of the __shared__ variable load depends on a template's number, which is only supported in kernels ye` | topk |
| `the size of the __shared__ variable sh_A depends on a template's number, which is only supported in kernels ye` | expdist |
| `the size of the __shared__ variable source depends on a template's number, which is only supported in kernels ` | rsmt |
| `this kind of template parameter is not supported yet for kernels` | axpby |
| `too big` | segsort |
| `type 'const constant filter_kernel_args &' is not valid for attribute 'buffer'` | face |
| `type 'const constant make_flag_args &' is not valid for attribute 'buffer'` | d3q19-bgk |
| `typedef redefinition with different types ('struct double8' vs 'struct __Reserved_Name__Do_not_use_double8')` | fluidSim |
| `unknown type name '__global__'` | leukocyte |
| `unknown type name '__half_raw'` | hadamard-fp4 |
| `unknown type name '__shared__'` | pns |
| `unknown type name '__syscall_slong_t'` | gerbil |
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
| `use of undeclared identifier '__vabs2'` | intrinsics-simd |
| `use of undeclared identifier '__vmaxs4'` | relu |
| `use of undeclared identifier 'atomicAdd'` | btree |
| `use of undeclared identifier 'atomicAdd'; did you mean 'atomAdd'?` | scatter |
| `use of undeclared identifier 'atomicAdd_system'` | atomicSystemWide |
| `use of undeclared identifier 'blockIdx'` | dpid |
| `use of undeclared identifier 'chdir'` | cm |
| `use of undeclared identifier 'chr'; did you mean 'char'?` | kmeans |
| `use of undeclared identifier 'clock'` | clock |
| `use of undeclared identifier 'convert_uchar_sat'` | debayer |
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

On the `test` branch:

```bash
benchmark/run.py random --count 20
benchmark/run.py real nn bitonic-sort
```
