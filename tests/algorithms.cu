// The Thrust algorithms must match the C++ standard library, at sizes around every internal boundary.
#include <cuda_runtime.h>
#include <helper_math.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

struct Item { float key; int id; };
struct ByKey {
    __host__ __device__ bool operator()(const Item& a, const Item& b) const { return a.key < b.key; }
};
template <typename T>
struct AbsPlus {
    __host__ __device__ T operator()(const T& a, const T& b) const { return abs(a) + abs(b); }
};
struct Offset {
    float3 by;
    Offset(float3 by) : by(by) {}
    __host__ __device__ float3 operator()(float3 v) const { return v + by; }
};

static int wrong = 0;
template <typename T>
static T* upload(const std::vector<T>& values) {
    T* gpu;
    cudaMalloc(&gpu, (values.size() + 1) * sizeof(T));
    if (cudaMemcpy(gpu, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice)) wrong++;
    return gpu;
}
template <typename T>
static void expect(const char* what, size_t count, const T* gpu, const std::vector<T>& expected) {
    std::vector<T> got(expected.size());
    cudaMemcpy(got.data(), gpu, got.size() * sizeof(T), cudaMemcpyDeviceToHost);
    if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(T)))
        std::printf("FAIL: %s of %zu\n", what, count), wrong++;
}

static void test(int count) {
    std::vector<int> numbers(count), keys(count), order(count), totals(count);
    std::vector<Item> items(count);
    std::vector<float3> points(count), moved(count);
    unsigned int random = 12345 + count;
    for (int i = 0; i < count; i++) {
        random = random * 1664525u + 1013904223u;
        numbers[i] = int(random >> 8) % 2001 - 1000;
        keys[i] = int(random >> 16) % (count / 4 + 1);  // Many equal keys, to see whether sorting is stable.
        items[i] = {float((random >> 12) % 50), i};
        points[i] = make_float3(float(i), numbers[i] * 0.5f, 1.0f);
        order[i] = i;
    }
    const auto on_gpu = thrust::device;

    int* gpu_numbers = upload(numbers);
    const int start = 17;
    if (thrust::reduce(on_gpu, gpu_numbers, gpu_numbers + count, start) !=
        std::accumulate(numbers.begin(), numbers.end(), start)) std::printf("FAIL: reduce of %d\n", count), wrong++;
    int absolute = 0;
    for (int n : numbers) absolute += abs(n);
    if (thrust::reduce(on_gpu, gpu_numbers, gpu_numbers + count, 0, AbsPlus<int>()) != absolute)
        std::printf("FAIL: reduce with a function, of %d\n", count), wrong++;
    if (count && thrust::reduce(on_gpu, gpu_numbers, gpu_numbers + count, -5000, thrust::maximum<int>()) !=
        *std::max_element(numbers.begin(), numbers.end())) std::printf("FAIL: maximum of %d\n", count), wrong++;

    std::exclusive_scan(numbers.begin(), numbers.end(), totals.begin(), 5);
    int* gpu_totals = upload(order);
    if (thrust::exclusive_scan(on_gpu, gpu_numbers, gpu_numbers + count, gpu_totals, 5) != gpu_totals + count) wrong++;
    expect("exclusive_scan", count, gpu_totals, totals);
    thrust::exclusive_scan(on_gpu, gpu_numbers, gpu_numbers + count, gpu_numbers);  // In place.
    for (int& total : totals) total -= 5;
    expect("exclusive_scan in place", count, gpu_numbers, totals);

    int *gpu_keys = upload(keys), *gpu_order = upload(order);
    thrust::sort_by_key(on_gpu, gpu_keys, gpu_keys + count, gpu_order);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] < keys[b]; });
    expect("sort_by_key values", count, gpu_order, order);
    std::sort(keys.begin(), keys.end());
    expect("sort_by_key keys", count, gpu_keys, keys);
    thrust::sort(on_gpu, gpu_keys, gpu_keys + count, thrust::greater<int>());
    std::sort(keys.begin(), keys.end(), std::greater<int>());
    expect("sort downwards", count, gpu_keys, keys);
    Item* gpu_items = upload(items);
    thrust::sort(on_gpu, gpu_items, gpu_items + count, ByKey());
    std::stable_sort(items.begin(), items.end(), ByKey());
    expect("sort of structs", count, gpu_items, items);

    float3 *gpu_points = upload(points), *gpu_moved = upload(moved);
    const float dt = 0.25f;
    const int sign = -1;
    thrust::transform(on_gpu, gpu_points, gpu_points + count, gpu_moved, Offset(make_float3(1.0f, 2.0f, 3.0f)));
    thrust::transform(on_gpu, gpu_points, gpu_points + count, gpu_moved, gpu_moved,
        [dt, sign] __host__ __device__(const float3& a, const float3& b) { return sign * a * dt + b; });
    thrust::transform(on_gpu, gpu_moved, gpu_moved + count, gpu_points, gpu_moved, thrust::plus<float3>());
    for (int i = 0; i < count; i++)
        moved[i] = sign * points[i] * dt + (points[i] + make_float3(1.0f, 2.0f, 3.0f)) + points[i];
    expect("transform", count, gpu_moved, moved);
    float* gpu_x = upload(std::vector<float>(count));
    thrust::transform(on_gpu, gpu_moved, gpu_moved + count, gpu_x, [] __device__(float3 v) -> float { return v.x; });
    std::vector<float> x(count);
    for (int i = 0; i < count; i++) x[i] = moved[i].x;
    expect("transform to another type", count, gpu_x, x);
    thrust::fill(on_gpu, gpu_x, gpu_x + count, 3);  // An int into floats.
    expect("fill", count, gpu_x, std::vector<float>(count, 3.0f));

    // Nothing may have been written past the end.
    for (void* memory : {(void*)gpu_numbers, (void*)gpu_totals, (void*)gpu_keys, (void*)gpu_order, (void*)gpu_items,
                         (void*)gpu_points, (void*)gpu_moved, (void*)gpu_x}) {
        int after = 1;
        const size_t size = memory == gpu_items ? sizeof(Item) : memory == gpu_points || memory == gpu_moved ? 12 : 4;
        cudaMemcpy(&after, static_cast<char*>(memory) + count * size, 4, cudaMemcpyDeviceToHost);
        if (after) std::printf("FAIL: wrote past the end of %d\n", count), wrong++;
        cudaFree(memory);
    }
}

int main() {
    const int sizes[] = {0, 1, 2, 31, 32, 33, 64, 65, 255, 256, 257, 1000, 4097, 65535, 65536, 65537, 300007};
    for (int count : sizes) test(count);
    bool refused = false;
    int on_cpu[4] = {4, 3, 2, 1};
    try { thrust::reduce(thrust::device, on_cpu, on_cpu - 1); } catch (const std::length_error&) { refused = true; }
    if (!refused) std::printf("FAIL: accepted a backwards range\n"), wrong++;
    const cudaError_t error = cudaGetLastError();
    std::printf("algorithms: %zu sizes, %d wrong, %s\n", std::size(sizes), wrong, cudaGetErrorString(error));
    return wrong || error;
}
