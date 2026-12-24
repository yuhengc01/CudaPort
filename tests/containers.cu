// Thrust's vectors, and the algorithms on them, must match the C++ standard library.
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/gather.h>
#include <thrust/host_vector.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/system/cuda/execution_policy.h>
#include <algorithm>
#include <numeric>
#include <vector>

static int wrong = 0;
static void expect(bool right, const char* what, int count) {
    if (!right) std::printf("FAIL: %s of %d\n", what, count), wrong++;
}
struct Odd { __host__ __device__ bool operator()(int x) const { return x & 1; } };
struct Square { __host__ __device__ long long operator()(int x) const { return (long long)x * x; } };
__global__ void twice(int* x, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] *= 2;
}

static void test(int count) {
    thrust::host_vector<int> numbers(count);
    for (int i = 0; i < count; i++) numbers[i] = int(i * 2654435761u >> 12) % 5003 - 2500;
    const std::vector<int> plain(numbers);
    thrust::device_vector<int> gpu = numbers, other(count), empty;
    expect(thrust::host_vector<int>(gpu) == plain && gpu.size() == size_t(count) && empty.empty(), "device_vector", count);
    expect(thrust::host_vector<int>(other) == std::vector<int>(count, 0), "device_vector of zeros", count);

    std::vector<int> want(count);
    std::partial_sum(plain.begin(), plain.end(), want.begin());
    expect(thrust::inclusive_scan(gpu.begin(), gpu.end(), other.begin()) == other.end(), "inclusive_scan's end", count);
    expect(thrust::host_vector<int>(other) == want, "inclusive_scan", count);
    std::partial_sum(plain.begin(), plain.end(), want.begin(), [](int a, int b) { return std::max(a, b); });
    other = gpu;
    thrust::inclusive_scan(thrust::cuda::par.on(0), other.begin(), other.end(), other.begin(), thrust::maximum<int>());
    expect(thrust::host_vector<int>(other) == want, "inclusive_scan of the maximum in place", count);

    long long squares = 7;
    for (int x : plain) squares += (long long)x * x;
    expect(thrust::transform_reduce(gpu.begin(), gpu.end(), Square(), 7ll, thrust::plus<long long>()) == squares,
           "transform_reduce", count);
    expect(thrust::reduce(gpu.cbegin(), gpu.cend()) == std::accumulate(plain.begin(), plain.end(), 0), "reduce", count);
    const auto odd = std::count_if(plain.begin(), plain.end(), Odd());
    expect(thrust::count_if(gpu.begin(), gpu.end(), Odd()) == odd, "count_if", count);
    expect(thrust::count(gpu.begin(), gpu.end(), -2500) == std::count(plain.begin(), plain.end(), -2500), "count", count);
    expect(thrust::min_element(gpu.begin(), gpu.end()) - gpu.begin() ==
           std::min_element(plain.begin(), plain.end()) - plain.begin(), "min_element", count);
    expect(thrust::max_element(gpu.begin(), gpu.end()) - gpu.begin() ==
           std::max_element(plain.begin(), plain.end()) - plain.begin(), "max_element", count);

    want.clear();
    std::copy_if(plain.begin(), plain.end(), std::back_inserter(want), Odd());
    thrust::device_vector<int> kept(count, -1);
    kept.resize(thrust::copy_if(gpu.begin(), gpu.end(), kept.begin(), Odd()) - kept.begin());
    expect(thrust::host_vector<int>(kept) == want, "copy_if", count);
    want = plain;
    want.erase(std::remove_if(want.begin(), want.end(), Odd()), want.end());
    other = gpu;
    other.erase(thrust::remove_if(other.begin(), other.end(), Odd()), other.end());
    expect(thrust::host_vector<int>(other) == want, "remove_if", count);

    thrust::device_vector<int> order(count);
    thrust::sequence(order.begin(), order.end());
    other = gpu;
    thrust::sort_by_key(other.begin(), other.end(), order.begin());
    thrust::device_vector<int> gathered(count), back(count);
    thrust::gather(order.begin(), order.end(), gpu.begin(), gathered.begin());
    expect(thrust::host_vector<int>(gathered) == thrust::host_vector<int>(other), "gather", count);
    thrust::scatter(gathered.begin(), gathered.end(), order.begin(), back.begin());
    expect(thrust::host_vector<int>(back) == plain, "scatter", count);

    twice<<<4, 64>>>(thrust::raw_pointer_cast(back.data()), count);
    thrust::copy(back.begin(), back.end(), numbers.begin());
    for (int i = 0; i < count; i++) expect(numbers[i] == 2 * plain[i], "copy after a kernel", count);
    if (count) {
        back[0] = 5;
        back[count - 1] += 3;
        expect(back.back() == (count > 1 ? 2 * plain[count - 1] : 5) + 3 && back.front() == (count > 1 ? 5 : 8),
               "single elements", count);
    }
}

int main() {
    for (int count : {0, 1, 2, 255, 256, 257, 5000, 65536, 65537, 70001}) test(count);
    thrust::device_vector<float> grown;
    for (int i = 0; i < 40; i++) grown.push_back(float(i));
    expect(thrust::reduce(grown.begin(), grown.end(), 0.5f) == 780.5f, "push_back", 40);
    std::printf("containers: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong != 0;
}
