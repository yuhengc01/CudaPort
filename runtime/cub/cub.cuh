#pragma once
// CUB's reductions and scans of whole arrays. Its parts for use inside kernels are in cub.metal.
#include <limits>
#include "../thrust/algorithms.h"

namespace cub {
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING, BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_WARP_REDUCTIONS };
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };
template <typename T, int Threads = 32> struct WarpReduce { struct TempStorage { char unused; }; };
template <typename T, int X, BlockReduceAlgorithm = BLOCK_REDUCE_RAKING, int Y = 1, int Z = 1>
struct BlockReduce { struct TempStorage { char unused; }; };
template <typename T, int X, BlockScanAlgorithm = BLOCK_SCAN_RAKING, int Y = 1, int Z = 1>
struct BlockScan { struct TempStorage { char unused; }; };
template <typename K, typename V> struct KeyValuePair {
    typedef K Key;
    typedef V Value;
    K key;
    V value;
};
struct Sum { template <typename T> T operator()(const T& a, const T& b) const { return a + b; } };
struct Min { template <typename T> T operator()(const T& a, const T& b) const { return b < a ? b : a; } };
struct Max { template <typename T> T operator()(const T& a, const T& b) const { return a < b ? b : a; } };

namespace {  // Each file has its own copy, which uses that file's Metal code.
// The first call, without memory, only asks how much memory the second one needs. These bring their own.
template <typename F> cudaError_t in_two_calls(void* memory, size_t& bytes, F work) {
    if (!memory) {
        bytes = 1;
        return cudaSuccess;
    }
    try {
        return work();
    } catch (const std::length_error&) {
        return cudaErrorInvalidValue;
    } catch (const std::exception&) {
        return cudaErrorLaunchFailure;
    }
}
template <typename To> using Element = std::remove_cv_t<std::remove_pointer_t<To>>;

struct DeviceReduce {
    template <typename From, typename To, typename F, typename T>
    static cudaError_t Reduce(void* memory, size_t& bytes, From from, To to, long long count, F f, T init, cudaStream_t = nullptr) {
        return in_two_calls(memory, bytes, [&] {
            const T result = thrust::reduce(thrust::device, from, from + count, init, f);
            const Element<To> converted = result;
            return cudaMemcpy(to, &converted, sizeof converted, cudaMemcpyHostToDevice);
        });
    }
    template <typename From, typename To>
    static cudaError_t Sum(void* memory, size_t& bytes, From from, To to, long long count, cudaStream_t = nullptr) {
        return Reduce(memory, bytes, from, to, count, thrust::plus<Element<To>>(), Element<To>());
    }
    template <typename From, typename To>
    static cudaError_t Min(void* memory, size_t& bytes, From from, To to, long long count, cudaStream_t = nullptr) {
        typedef Element<From> T;
        return Reduce(memory, bytes, from, to, count, thrust::minimum<T>(), std::numeric_limits<T>::max());
    }
    template <typename From, typename To>
    static cudaError_t Max(void* memory, size_t& bytes, From from, To to, long long count, cudaStream_t = nullptr) {
        typedef Element<From> T;
        return Reduce(memory, bytes, from, to, count, thrust::maximum<T>(), std::numeric_limits<T>::lowest());
    }
};
struct DeviceScan {
    template <typename From, typename To, typename F, typename T>
    static cudaError_t ExclusiveScan(void* memory, size_t& bytes, From from, To to, F f, T init, long long count, cudaStream_t = nullptr) {
        return in_two_calls(memory, bytes, [&] {
            thrust::exclusive_scan(thrust::device, from, from + count, to, init, f);
            return cudaSuccess;
        });
    }
    template <typename From, typename To, typename F>
    static cudaError_t InclusiveScan(void* memory, size_t& bytes, From from, To to, F f, long long count, cudaStream_t = nullptr) {
        return in_two_calls(memory, bytes, [&] {
            thrust::inclusive_scan(thrust::device, from, from + count, to, f);
            return cudaSuccess;
        });
    }
    template <typename From, typename To>
    static cudaError_t ExclusiveSum(void* memory, size_t& bytes, From from, To to, long long count, cudaStream_t = nullptr) {
        return ExclusiveScan(memory, bytes, from, to, thrust::plus<Element<From>>(), Element<From>(), count);
    }
    template <typename From, typename To>
    static cudaError_t InclusiveSum(void* memory, size_t& bytes, From from, To to, long long count, cudaStream_t = nullptr) {
        return InclusiveScan(memory, bytes, from, to, thrust::plus<Element<From>>(), count);
    }
};
}  // namespace
}  // namespace cub
