#pragma once
// Thrust algorithms that run on the GPU, for plain pointers and the thrust::device policy.
#ifndef __CUDACC__
#error "CudaPort's Thrust algorithms can only be used in .cu files"
#endif
#include <iostream>  // Programs count on Thrust including it.
#include "../generated_kernels.h"

namespace thrust {

struct device_policy {};
inline constexpr device_policy device{};

// These also exist in kernel_prelude.metal.
template <typename T> struct plus { T operator()(const T& a, const T& b) const { return a + b; } };
template <typename T> struct minus { T operator()(const T& a, const T& b) const { return a - b; } };
template <typename T> struct multiplies { T operator()(const T& a, const T& b) const { return a * b; } };
template <typename T> struct minimum { T operator()(const T& a, const T& b) const { return b < a ? b : a; } };
template <typename T> struct maximum { T operator()(const T& a, const T& b) const { return a < b ? b : a; } };
template <typename T> struct less { bool operator()(const T& a, const T& b) const { return a < b; } };
template <typename T> struct greater { bool operator()(const T& a, const T& b) const { return a > b; } };

namespace {  // Each file has its own copy, which uses that file's Metal code.

using Batch = cudaport::Batch<cudaport_module>;
constexpr unsigned int tile = 256;  // Elements per thread in reduce and scan; also in the code below.
constexpr unsigned int run_length = 32;  // The same for sort.

inline unsigned int length(ptrdiff_t count) {
    // shortcut: 2^31 elements at most, use 64-bit positions in the kernels when somebody needs more.
    if (count < 0 || count > 0x7fffffff) throw std::length_error("CudaPort's algorithms take 0 to 2^31 - 1 elements");
    return (unsigned int)count;
}
constexpr unsigned int divide_up(unsigned int a, unsigned int b) { return a / b + (a % b != 0); }

struct Fill {
    static constexpr const char* name = "fill";
    static constexpr const char* arguments[] = {"to", "value"};
    static constexpr const char* code = "to[i] = to_t(value);";
};
struct Copy {
    static constexpr const char* name = "copy";
    static constexpr const char* arguments[] = {"from", "to"};
    static constexpr const char* code = "to[i] = from[i];";
};
struct Gather {
    static constexpr const char* name = "gather";
    static constexpr const char* arguments[] = {"from", "order", "to"};
    static constexpr const char* code = "to[i] = from[order[i]];";
};
struct Transform {
    static constexpr const char* name = "transform";
    static constexpr const char* arguments[] = {"from", "to", "f"};
    static constexpr const char* code = "from_t a = from[i]; to[i] = to_t(f(a));";
};
struct Transform2 {
    static constexpr const char* name = "transform";
    static constexpr const char* arguments[] = {"from", "from2", "to", "f"};
    static constexpr const char* code = "from_t a = from[i]; from2_t b = from2[i]; to[i] = to_t(f(a, b));";
};
struct Reduce {  // Combines each 256 elements into one, and the last 256 also with init.
    static constexpr const char* name = "reduce";
    static constexpr const char* arguments[] = {"from", "to", "count", "init", "f"};
    static constexpr const char* code = R"(
        const uint start = i * 256, end = metal::min(start + 256, count);
        init_t total = init_t(from[start]);
        for (uint j = start + 1; j < end; j++) total = init_t(f(total, init_t(from[j])));
        to[i] = count <= 256 ? init_t(f(init, total)) : total;
    )";
};
struct Scan {  // Running totals inside each 256 elements, starting from the total of everything before them.
    static constexpr const char* name = "scan";
    static constexpr const char* arguments[] = {"from", "to", "before", "count", "init", "f"};
    static constexpr const char* code = R"(
        const uint start = i * 256, end = metal::min(start + 256, count);
        init_t total = init;
        if (before) total = before[i];
        for (uint j = start; j < end; j++) {
            const init_t value = init_t(from[j]);  // Read first: from and to may be the same.
            to[j] = to_t(total);
            total = init_t(f(total, value));
        }
    )";
};
struct SortRuns {  // Insertion sort of each 32 elements. order says where each one came from.
    static constexpr const char* name = "sort_runs";
    static constexpr const char* arguments[] = {"keys", "to_keys", "to_order", "count", "before"};
    static constexpr const char* code = R"(
        const uint start = i * 32, size = metal::min(32u, count - start);
        keys_t run[32];
        uint order[32];
        for (uint j = 0; j < size; j++) {
            const keys_t key = keys[start + j];
            uint at = j;
            for (; at > 0 && before(key, run[at - 1]); at--) {
                run[at] = run[at - 1];
                order[at] = order[at - 1];
            }
            run[at] = key;
            order[at] = start + j;
        }
        for (uint j = 0; j < size; j++) {
            to_keys[start + j] = run[j];
            to_order[start + j] = order[j];
        }
    )";
};
struct Merge {  // Merges pairs of sorted runs. Each thread finds where its 32 results start by binary search.
    static constexpr const char* name = "merge";
    static constexpr const char* arguments[] = {"keys", "order", "to_keys", "to_order", "count", "width", "before"};
    static constexpr const char* code = R"(
        const uint start = i * 32, end = metal::min(start + 32, count);
        const uint left = start / (2 * width) * (2 * width);
        const uint right = metal::min(left + width, count), stop = metal::min(right + width, count);
        const uint taken = start - left;
        uint low = taken > stop - right ? taken - (stop - right) : 0, high = metal::min(taken, right - left);
        while (low < high) {
            const uint middle = (low + high) / 2;
            const keys_t a = keys[left + middle], b = keys[right + taken - 1 - middle];
            if (before(b, a)) high = middle; else low = middle + 1;
        }
        uint a = left + low, b = right + taken - low;
        for (uint j = start; j < end; j++) {
            bool use_b = a == right;
            if (!use_b && b < stop) {
                const keys_t key_a = keys[a], key_b = keys[b];
                use_b = before(key_b, key_a);
            }
            const uint from = use_b ? b++ : a++;
            to_keys[j] = keys[from];
            to_order[j] = order[from];
        }
    )";
};

template <typename From, typename To, typename T, typename F>
void add_scan(Batch& batch, From* from, To* to, unsigned int count, T init, F f) {
    const unsigned int tiles = divide_up(count, tile);
    T* before = nullptr;
    if (tiles > 1) {
        before = batch.scratch<T>(tiles);
        batch.add<Reduce>(tiles, from, before, count, init, f);
        add_scan(batch, before, before, tiles, init, f);
    }
    batch.add<Scan>(tiles, from, to, before, count, init, f);
}

// Sorts keys and returns, for each position, where its element was before.
template <typename Key, typename Before>
unsigned int* add_sort(Batch& batch, Key* keys, unsigned int count, Before before) {
    unsigned int *order = batch.scratch<unsigned int>(count), *other_order = batch.scratch<unsigned int>(count);
    Key* other = batch.scratch<Key>(count);
    unsigned int passes = 0;
    for (size_t width = run_length; width < count; width *= 2) ++passes;
    // Every pass moves the keys to the other array; start so that they end up where they belong.
    Key *from = passes % 2 ? other : keys, *to = passes % 2 ? keys : other;
    const unsigned int threads = divide_up(count, run_length);
    batch.add<SortRuns>(threads, keys, from, order, count, before);
    for (unsigned int width = run_length; passes--; width *= 2) {
        batch.add<Merge>(threads, from, order, to, other_order, count, width, before);
        std::swap(from, to);
        std::swap(order, other_order);
    }
    return order;
}

template <typename T, typename Value>
void fill(device_policy, T* first, T* last, const Value& value) {
    if (first == last) return;
    Batch batch;
    batch.add<Fill>(length(last - first), first, value);
    batch.run();
}

template <typename From, typename To, typename F>
To* transform(device_policy, From* first, From* last, To* result, F f) {
    if (first == last) return result;
    Batch batch;
    batch.add<Transform>(length(last - first), first, result, f);
    batch.run();
    return result + (last - first);
}

template <typename From, typename From2, typename To, typename F>
To* transform(device_policy, From* first, From* last, From2* first2, To* result, F f) {
    if (first == last) return result;
    Batch batch;
    batch.add<Transform2>(length(last - first), first, first2, result, f);
    batch.run();
    return result + (last - first);
}

template <typename From, typename T, typename F>
T reduce(device_policy, From* first, From* last, T init, F f) {
    unsigned int count = length(last - first);
    if (count == 0) return init;
    Batch batch;
    T* totals = batch.scratch<T>(divide_up(count, tile));
    batch.add<Reduce>(divide_up(count, tile), first, totals, count, init, f);
    while (count > tile) {
        count = divide_up(count, tile);
        T* next = batch.scratch<T>(divide_up(count, tile));
        batch.add<Reduce>(divide_up(count, tile), totals, next, count, init, f);
        totals = next;
    }
    batch.run();
    if (cudaMemcpy(&init, totals, sizeof init, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("cannot read the result of thrust::reduce");
    return init;
}
template <typename From, typename T>
T reduce(device_policy policy, From* first, From* last, T init) {
    return reduce(policy, first, last, init, plus<T>());
}
template <typename From>
std::remove_cv_t<From> reduce(device_policy policy, From* first, From* last) {
    return reduce(policy, first, last, std::remove_cv_t<From>{});
}

template <typename From, typename To, typename T, typename F>
To* exclusive_scan(device_policy, From* first, From* last, To* result, T init, F f) {
    if (first == last) return result;
    Batch batch;
    add_scan(batch, first, result, length(last - first), init, f);
    batch.run();
    return result + (last - first);
}
template <typename From, typename To, typename T>
To* exclusive_scan(device_policy policy, From* first, From* last, To* result, T init) {
    return exclusive_scan(policy, first, last, result, init, plus<T>());
}
template <typename From, typename To>
To* exclusive_scan(device_policy policy, From* first, From* last, To* result) {
    return exclusive_scan(policy, first, last, result, std::remove_cv_t<From>{});
}

template <typename Key, typename Before>
void sort(device_policy, Key* first, Key* last, Before before) {
    if (last - first < 2) return;
    Batch batch;
    add_sort(batch, first, length(last - first), before);
    batch.run();
}
template <typename Key>
void sort(device_policy policy, Key* first, Key* last) {
    sort(policy, first, last, less<Key>());
}

template <typename Key, typename Value, typename Before>
void sort_by_key(device_policy, Key* first, Key* last, Value* values, Before before) {
    if (last - first < 2) return;
    const unsigned int count = length(last - first);
    Batch batch;
    unsigned int* order = add_sort(batch, first, count, before);
    Value* sorted = batch.scratch<Value>(count);
    batch.add<Gather>(count, values, order, sorted);
    batch.add<Copy>(count, sorted, values);
    batch.run();
}
template <typename Key, typename Value>
void sort_by_key(device_policy policy, Key* first, Key* last, Value* values) {
    sort_by_key(policy, first, last, values, less<Key>());
}

}  // namespace
}  // namespace thrust
