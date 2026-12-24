// CUB inside kernels, with blocks that do not fill their last warp, and for whole arrays.
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

struct Largest { template <typename T> __device__ T operator()(const T& a, const T& b) const { return a > b ? a : b; } };
struct After { __device__ int2 operator()(const int2& a, const int2& b) const { return make_int2(a.x, b.y); } };  // The order matters.
using namespace cub;
typedef KeyValuePair<int, float> Pair;

template <typename T, int THREADS> __device__ void block_sum(T& value) {
    typedef cub::BlockReduce<T, THREADS> BlockReduce;
    __shared__ typename BlockReduce::TempStorage memory;
    value = BlockReduce(memory).Sum(value);
}

struct Results { long long sum; double precise; float most, few; int key, first, last; };

template <int THREADS> __global__ void blocks(const float* in, Results* results, int* before, int* until, int* warps) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    using BlockReduce = cub::BlockReduce<float, THREADS>;
    __shared__ typename BlockReduce::TempStorage memory;
    long long sum = (long long)i << 30;
    double precise = i * 0.25;
    block_sum<long long, THREADS>(sum);
    block_sum<double, THREADS>(precise);
    const float most = BlockReduce(memory).Reduce(in[i], Largest());
    const float few = BlockReduce(memory).Reduce(in[i], cub::Min(), 5);
    __shared__ typename cub::BlockReduce<Pair, THREADS>::TempStorage pairs;
    Pair pair = {i, in[i]};
    pair = cub::BlockReduce<Pair, THREADS>(pairs).Reduce(pair, cub::ArgMax());
    __shared__ typename cub::BlockReduce<int2, THREADS>::TempStorage ends;
    const int2 end = cub::BlockReduce<int2, THREADS>(ends).Reduce(make_int2(i, i), After());
    const Results result = {sum, precise, most, few, pair.key, end.x, end.y};
    if (threadIdx.x == 0) results[blockIdx.x] = result;

    using BlockScan = cub::BlockScan<int, THREADS>;
    __shared__ typename BlockScan::TempStorage scans;
    int total = 0, so_far = 0, number = int(in[i]);
    BlockScan(scans).ExclusiveSum(number, so_far, total);
    before[i] = so_far + 100000 * total;
    BlockScan(scans).InclusiveScan(number, so_far, Largest());
    until[i] = so_far;

    __shared__ typename cub::WarpReduce<int, 8>::TempStorage eights[THREADS / 8 + 1];
    warps[i] = cub::WarpReduce<int, 8>(eights[threadIdx.x / 8]).Sum(number);
}

static int wrong = 0;
static void expect(bool right, const char* what, int n) { if (!right) std::printf("FAIL: %s, %d\n", what, n), wrong++; }

template <int THREADS> static void test_blocks() {
    const int count = 3, all = count * THREADS;
    std::vector<float> in(all);
    std::vector<int> before(all), until(all), warps(all);
    for (int i = 0; i < all; i++) in[i] = i * 7919 % 101 - 50;
    Results results[count], *gpu_results;
    float* gpu_in;
    int *gpu_before, *gpu_until, *gpu_warps;
    cudaMalloc(&gpu_in, all * sizeof(float)); cudaMalloc(&gpu_results, sizeof results);
    cudaMalloc(&gpu_before, all * sizeof(int)); cudaMalloc(&gpu_until, all * sizeof(int)); cudaMalloc(&gpu_warps, all * sizeof(int));
    cudaMemcpy(gpu_in, in.data(), all * sizeof(float), cudaMemcpyHostToDevice);
    blocks<THREADS><<<count, THREADS>>>(gpu_in, gpu_results, gpu_before, gpu_until, gpu_warps);
    cudaMemcpy(results, gpu_results, sizeof results, cudaMemcpyDeviceToHost);
    cudaMemcpy(before.data(), gpu_before, all * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(until.data(), gpu_until, all * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(warps.data(), gpu_warps, all * sizeof(int), cudaMemcpyDeviceToHost);
    for (int block = 0; block < count; block++) {
        const int start = block * THREADS, end = start + THREADS;
        const Results& r = results[block];
        long long sum = 0; double precise = 0; int total = 0, most = -100, at = start;
        for (int i = start; i < end; i++) {
            sum += (long long)i << 30, precise += i * 0.25, total += int(in[i]);
            if (in[i] > in[at]) at = i;
        }
        expect(r.sum == sum && r.precise == precise, "sums of a block", THREADS);
        expect(r.most == in[at] && r.key == at, "largest of a block", THREADS);
        expect(r.few == *std::min_element(&in[start], &in[start] + 5), "smallest of the first 5", THREADS);
        expect(r.first == start && r.last == end - 1, "order of a block", THREADS);
        int so_far = 0;
        for (int i = start; i < end; i++) {
            expect(before[i] == so_far + 100000 * total, "exclusive sum", i);
            so_far += int(in[i]), most = std::max(most, int(in[i]));
            expect(until[i] == most, "inclusive scan", i);
            if ((i - start) % 8 == 0 && i + 8 <= end) {
                int eight = 0;
                for (int j = i; j < i + 8; j++) eight += int(in[j]);
                expect(warps[i] == eight, "sum of 8 threads", i);
            }
        }
    }
    cudaFree(gpu_in); cudaFree(gpu_results); cudaFree(gpu_before); cudaFree(gpu_until); cudaFree(gpu_warps);
}

static void test_arrays(int count) {
    std::vector<int> in(count), out(count);
    long long sum = 0;
    for (int i = 0; i < count; i++) sum += in[i] = i * 7919 % 10007 - 5000;
    int *gpu, *to, least, most;
    long long *result, got;
    cudaMalloc(&gpu, count * sizeof(int)); cudaMalloc(&to, count * sizeof(int)); cudaMalloc(&result, sizeof *result);
    cudaMemcpy(gpu, in.data(), count * sizeof(int), cudaMemcpyHostToDevice);
    size_t bytes = 0;
    void* memory;
    cub::DeviceReduce::Sum(nullptr, bytes, gpu, result, count);
    cudaMalloc(&memory, bytes);
    expect(cub::DeviceReduce::Sum(memory, bytes, gpu, result, count) == cudaSuccess, "no error", count);
    cudaMemcpy(&got, result, sizeof got, cudaMemcpyDeviceToHost);
    expect(got == sum, "sum", count);
    cub::DeviceReduce::Min(memory, bytes, gpu, to, count); cudaMemcpy(&least, to, 4, cudaMemcpyDeviceToHost);
    cub::DeviceReduce::Reduce(memory, bytes, gpu, to, count, Largest(), -9999); cudaMemcpy(&most, to, 4, cudaMemcpyDeviceToHost);
    expect(least == *std::min_element(in.begin(), in.end()) && most == *std::max_element(in.begin(), in.end()), "smallest and largest", count);
    cub::DeviceScan::ExclusiveSum(memory, bytes, gpu, to, count);
    cudaMemcpy(out.data(), to, count * sizeof(int), cudaMemcpyDeviceToHost);
    for (int i = 0, so_far = 0; i < count; so_far += in[i++]) expect(out[i] == so_far, "exclusive sum of an array", i);
    cub::DeviceScan::InclusiveSum(memory, bytes, gpu, gpu, count);
    cudaMemcpy(out.data(), gpu, count * sizeof(int), cudaMemcpyDeviceToHost);
    for (int i = 0, so_far = 0; i < count; i++) expect(out[i] == (so_far += in[i]), "inclusive sum in place", i);
    cudaFree(gpu); cudaFree(to); cudaFree(result); cudaFree(memory);
}

int main() {
    test_blocks<256>();
    test_blocks<100>();
    test_blocks<16>();
    test_arrays(1);
    test_arrays(100000);
    std::printf("cub: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong != 0;
}
