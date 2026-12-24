#pragma once
// Thrust algorithms that run on the GPU, for vectors, and for plain pointers with a policy such as thrust::device.
#ifndef __CUDACC__
#error "CudaPort's Thrust algorithms can only be used in .cu files"
#endif
#include <iostream>  // Programs count on Thrust including it.
#include <numeric>
#include "../generated_kernels.h"
#include "vectors.h"

namespace thrust {

struct device_policy {
    device_policy on(cudaStream_t) const { return {}; }  // All streams share one queue.
};
inline constexpr device_policy device{};
namespace cuda {
inline constexpr device_policy par{}, par_nosync{};
}

// These also exist in kernel_prelude.metal.
template <typename T> struct plus { T operator()(const T& a, const T& b) const { return a + b; } };
template <typename T> struct minus { T operator()(const T& a, const T& b) const { return a - b; } };
template <typename T> struct multiplies { T operator()(const T& a, const T& b) const { return a * b; } };
template <typename T> struct divides { T operator()(const T& a, const T& b) const { return a / b; } };
template <typename T> struct identity { T operator()(const T& a) const { return a; } };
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

struct Sequence {
    static constexpr const char* name = "sequence";
    static constexpr const char* arguments[] = {"to", "init", "step"};
    static constexpr const char* code = "to[i] = to_t(init + init_t(i) * step);";
};
struct Scatter {
    static constexpr const char* name = "scatter";
    static constexpr const char* arguments[] = {"from", "order", "to"};
    static constexpr const char* code = "to[order[i]] = from[i];";
};
struct ForEach {
    static constexpr const char* name = "for_each";
    static constexpr const char* arguments[] = {"from", "f"};
    static constexpr const char* code = "from_t a = from[i]; f(a); from[i] = a;";
};
struct TransformReduce {  // Reduce for the results of g.
    static constexpr const char* name = "transform_reduce";
    static constexpr const char* arguments[] = {"from", "to", "count", "init", "g", "f"};
    static constexpr const char* code = R"(
        const uint start = i * 256, end = metal::min(start + 256, count);
        from_t first = from[start];
        init_t total = init_t(g(first));
        for (uint j = start + 1; j < end; j++) {
            from_t element = from[j];
            const init_t value = init_t(g(element));
            total = init_t(f(total, value));
        }
        to[i] = count <= 256 ? init_t(f(init, total)) : total;
    )";
};
struct InclusiveScan {  // before has the totals of each 256 elements and everything before them.
    static constexpr const char* name = "inclusive_scan";
    static constexpr const char* arguments[] = {"from", "to", "before", "count", "f"};
    static constexpr const char* code = R"(
        const uint start = i * 256, end = metal::min(start + 256, count);
        before_t total = before_t(from[start]);
        if (i > 0) {
            const before_t earlier = before[i - 1];
            total = before_t(f(earlier, total));
        }
        to[start] = to_t(total);
        for (uint j = start + 1; j < end; j++) {
            const before_t value = before_t(from[j]);
            total = before_t(f(total, value));
            to[j] = to_t(total);
        }
    )";
};
struct Best {  // The position of the smallest or largest of each 256 elements, and then of each 256 of those.
    static constexpr const char* name = "best";
    static constexpr const char* arguments[] = {"from", "candidates", "to", "count", "largest", "before"};
    static constexpr const char* code = R"(
        const uint start = i * 256, end = metal::min(start + 256, count);
        uint best = candidates ? candidates[start] : start;
        for (uint j = start + 1; j < end; j++) {
            const uint other = candidates ? candidates[j] : j;
            const from_t a = from[other], b = from[best];
            if (largest ? before(b, a) : before(a, b)) best = other;
        }
        to[i] = best;
    )";
};
struct Flag {
    static constexpr const char* name = "flag";
    static constexpr const char* arguments[] = {"from", "flags", "wanted", "f"};
    static constexpr const char* code = "from_t a = from[i]; flags[i] = bool(f(a)) == bool(wanted);";
};
struct FlagEqual {
    static constexpr const char* name = "flag_equal";
    static constexpr const char* arguments[] = {"from", "flags", "value"};
    static constexpr const char* code = "from_t a = from[i]; flags[i] = a == value;";
};
struct Compact {
    static constexpr const char* name = "compact";
    static constexpr const char* arguments[] = {"from", "flags", "at", "to"};
    static constexpr const char* code = "if (flags[i]) to[at[i]] = from[i];";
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

template <typename T, typename F>
T finish_reduce(Batch& batch, T* totals, unsigned int count, T init, F f) {
    while (count > tile) {
        count = divide_up(count, tile);
        T* next = batch.scratch<T>(divide_up(count, tile));
        batch.add<Reduce>(divide_up(count, tile), totals, next, count, init, f);
        totals = next;
    }
    batch.run();
    detail::transfer(&init, totals, 1, cudaMemcpyDeviceToHost);
    return init;
}
template <typename From, typename T, typename F>
T reduce(device_policy, From* first, From* last, T init, F f) {
    unsigned int count = length(last - first);
    if (count == 0) return init;
    Batch batch;
    T* totals = batch.scratch<T>(divide_up(count, tile));
    batch.add<Reduce>(divide_up(count, tile), first, totals, count, init, f);
    return finish_reduce(batch, totals, count, init, f);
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

template <typename From, typename G, typename T, typename F>
T transform_reduce(device_policy, From* first, From* last, G g, T init, F f) {
    const unsigned int count = length(last - first);
    if (count == 0) return init;
    Batch batch;
    T* totals = batch.scratch<T>(divide_up(count, tile));
    batch.add<TransformReduce>(divide_up(count, tile), first, totals, count, init, g, f);
    return finish_reduce(batch, totals, count, init, f);
}

template <typename From, typename To, typename T, typename F>
void add_inclusive_scan(Batch& batch, From* from, To* to, unsigned int count, T unused, F f) {
    const unsigned int tiles = divide_up(count, tile);
    T* before = nullptr;
    if (tiles > 1) {
        before = batch.scratch<T>(tiles);
        batch.add<Reduce>(tiles, from, before, count, unused, f);  // Uses its init only for a single tile.
        add_inclusive_scan(batch, before, before, tiles, unused, f);
    }
    batch.add<InclusiveScan>(tiles, from, to, before, count, f);
}
template <typename From, typename To, typename F>
To* inclusive_scan(device_policy, From* first, From* last, To* result, F f) {
    if (first == last) return result;
    Batch batch;
    add_inclusive_scan(batch, first, result, length(last - first), std::remove_cv_t<From>{}, f);
    batch.run();
    return result + (last - first);
}
template <typename From, typename To>
To* inclusive_scan(device_policy policy, From* first, From* last, To* result) {
    return inclusive_scan(policy, first, last, result, plus<std::remove_cv_t<From>>());
}

template <typename T, typename Init, typename Step>
void sequence(device_policy, T* first, T* last, Init init, Step step) {
    if (first == last) return;
    Batch batch;
    batch.add<Sequence>(length(last - first), first, T(init), T(step));
    batch.run();
}
template <typename T, typename Init>
void sequence(device_policy policy, T* first, T* last, Init init) { sequence(policy, first, last, init, 1); }
template <typename T>
void sequence(device_policy policy, T* first, T* last) { sequence(policy, first, last, 0, 1); }

template <typename From, typename To>
To* copy(device_policy, From* first, From* last, To* result) {
    if (first == last) return result;
    Batch batch;
    batch.add<Copy>(length(last - first), first, result);
    batch.run();
    return result + (last - first);
}
template <typename From, typename Map, typename To>
void scatter(device_policy, From* first, From* last, Map* map, To* result) {
    if (first == last) return;
    Batch batch;
    batch.add<Scatter>(length(last - first), first, map, result);
    batch.run();
}
template <typename Map, typename From, typename To>
To* gather(device_policy, Map* first, Map* last, From* from, To* result) {
    if (first == last) return result;
    Batch batch;
    batch.add<Gather>(length(last - first), from, first, result);
    batch.run();
    return result + (last - first);
}
template <typename T, typename F>
T* for_each(device_policy, T* first, T* last, F f) {
    if (first == last) return last;
    Batch batch;
    batch.add<ForEach>(length(last - first), first, f);
    batch.run();
    return last;
}

// Copies the elements for which f(stencil) is what is wanted, in order. result may be first.
template <typename From, typename Stencil, typename To, typename F>
To* compact(From* first, unsigned int count, Stencil* stencil, To* result, F f, bool wanted) {
    if (count == 0) return result;
    Batch batch;
    unsigned int *flags = batch.scratch<unsigned int>(count), *at = batch.scratch<unsigned int>(count);
    To* found = batch.scratch<To>(count);
    batch.add<Flag>(count, stencil, flags, int(wanted), f);
    add_scan(batch, flags, at, count, 0u, plus<unsigned int>());
    batch.add<Compact>(count, first, flags, at, found);
    batch.run();
    unsigned int flag, position;
    detail::transfer(&flag, flags + count - 1, 1, cudaMemcpyDeviceToHost);
    detail::transfer(&position, at + count - 1, 1, cudaMemcpyDeviceToHost);
    detail::transfer(result, found, position + flag, cudaMemcpyDeviceToDevice);
    return result + position + flag;
}
template <typename From, typename To, typename F>
To* copy_if(device_policy, From* first, From* last, To* result, F f) {
    return compact(first, length(last - first), first, result, f, true);
}
template <typename From, typename Stencil, typename To, typename F>
To* copy_if(device_policy, From* first, From* last, Stencil* stencil, To* result, F f) {
    return compact(first, length(last - first), stencil, result, f, true);
}
template <typename T, typename F>
T* remove_if(device_policy, T* first, T* last, F f) {
    return compact(first, length(last - first), first, first, f, false);
}
template <typename T, typename F>
ptrdiff_t count_if(device_policy policy, T* first, T* last, F f) {
    return transform_reduce(policy, first, last, f, 0u, plus<unsigned int>());
}
template <typename T, typename Value>
ptrdiff_t count(device_policy, T* first, T* last, const Value& value) {
    const unsigned int size = length(last - first);
    if (size == 0) return 0;
    Batch batch;
    unsigned int *flags = batch.scratch<unsigned int>(size), *totals = batch.scratch<unsigned int>(divide_up(size, tile));
    batch.add<FlagEqual>(size, first, flags, std::remove_cv_t<T>(value));
    batch.add<Reduce>(divide_up(size, tile), flags, totals, size, 0u, plus<unsigned int>());
    return finish_reduce(batch, totals, size, 0u, plus<unsigned int>());
}

template <typename T, typename Before>
T* best(T* first, T* last, bool largest, Before before) {
    unsigned int size = length(last - first), position;
    if (size == 0) return last;
    Batch batch;
    unsigned int* candidates = nullptr;
    do {
        unsigned int* next = batch.scratch<unsigned int>(divide_up(size, tile));
        batch.add<Best>(divide_up(size, tile), first, candidates, next, size, int(largest), before);
        candidates = next;
        size = divide_up(size, tile);
    } while (size > 1);
    batch.run();
    detail::transfer(&position, candidates, 1, cudaMemcpyDeviceToHost);
    return first + position;
}
template <typename T, typename Before>
T* min_element(device_policy, T* first, T* last, Before before) { return best(first, last, false, before); }
template <typename T>
T* min_element(device_policy, T* first, T* last) { return best(first, last, false, less<std::remove_cv_t<T>>()); }
template <typename T, typename Before>
T* max_element(device_policy, T* first, T* last, Before before) { return best(first, last, true, before); }
template <typename T>
T* max_element(device_policy, T* first, T* last) { return best(first, last, true, less<std::remove_cv_t<T>>()); }
template <typename T, typename Before>
pair<T*, T*> minmax_element(device_policy, T* first, T* last, Before before) {
    return {best(first, last, false, before), best(first, last, true, before)};
}
template <typename T>
pair<T*, T*> minmax_element(device_policy policy, T* first, T* last) {
    return minmax_element(policy, first, last, less<std::remove_cv_t<T>>());
}

// The same for the iterators of vectors, for which a policy is not needed.
template <typename T> T* raw(device_ptr<T> pointer) { return pointer.get(); }
template <typename T> T raw(T value) { return value; }
template <typename T> device_ptr<T> wrapped(T* pointer) { return device_ptr<T>(pointer); }
template <typename T> pair<device_ptr<T>, device_ptr<T>> wrapped(pair<T*, T*> pointers) {
    return {device_ptr<T>(pointers.first), device_ptr<T>(pointers.second)};
}
template <typename T> T wrapped(T value) { return value; }
#define CUDAPORT_FOR_VECTORS(name) \
    template <typename T, typename... Rest> \
    auto name(device_policy policy, device_ptr<T> first, Rest... rest) { \
        if constexpr (std::is_void_v<decltype(name(policy, first.get(), raw(rest)...))>) \
            name(policy, first.get(), raw(rest)...); \
        else \
            return wrapped(name(policy, first.get(), raw(rest)...)); \
    } \
    template <typename T, typename... Rest> \
    auto name(device_ptr<T> first, Rest... rest) { return name(device, first, rest...); }
CUDAPORT_FOR_VECTORS(fill)
CUDAPORT_FOR_VECTORS(sequence)
CUDAPORT_FOR_VECTORS(transform)
CUDAPORT_FOR_VECTORS(for_each)
CUDAPORT_FOR_VECTORS(reduce)
CUDAPORT_FOR_VECTORS(transform_reduce)
CUDAPORT_FOR_VECTORS(exclusive_scan)
CUDAPORT_FOR_VECTORS(inclusive_scan)
CUDAPORT_FOR_VECTORS(sort)
CUDAPORT_FOR_VECTORS(sort_by_key)
CUDAPORT_FOR_VECTORS(scatter)
CUDAPORT_FOR_VECTORS(gather)
CUDAPORT_FOR_VECTORS(copy_if)
CUDAPORT_FOR_VECTORS(remove_if)
CUDAPORT_FOR_VECTORS(count_if)
CUDAPORT_FOR_VECTORS(count)
CUDAPORT_FOR_VECTORS(min_element)
CUDAPORT_FOR_VECTORS(max_element)
CUDAPORT_FOR_VECTORS(minmax_element)
#undef CUDAPORT_FOR_VECTORS

// copy can also go between the CPU and the GPU.
template <typename T, typename Out>
Out copy(device_ptr<T> first, device_ptr<T> last, Out out) {
    typedef std::remove_cv_t<T> Value;
    const size_t count = last - first;
    const std::unique_ptr<Value[]> values(new Value[count]);
    detail::transfer(values.get(), first.get(), count, cudaMemcpyDeviceToHost);
    return std::copy_n(values.get(), count, out);
}
template <typename T, typename To>
device_ptr<To> copy(device_ptr<T> first, device_ptr<T> last, device_ptr<To> out) {
    return device_ptr<To>(copy(device, first.get(), last.get(), out.get()));
}
template <typename T, typename Out>
Out copy(device_policy, device_ptr<T> first, device_ptr<T> last, Out out) { return copy(first, last, out); }

// And without a policy, algorithms for the CPU's memory run on the CPU.
template <typename It> struct is_device_ptr : std::false_type {};
template <typename T> struct is_device_ptr<device_ptr<T>> : std::true_type {};
template <typename It> using on_cpu = std::enable_if_t<!is_device_ptr<It>::value>;
template <typename It, typename Out, typename = on_cpu<It>>
Out copy(It first, It last, Out out) { return std::copy(first, last, out); }
template <typename It, typename To, typename = on_cpu<It>>
device_ptr<To> copy(It first, It last, device_ptr<To> out) {
    const device_vector<To> values(first, last);
    detail::transfer(out.get(), values.data().get(), values.size(), cudaMemcpyDeviceToDevice);
    return out + values.size();
}
template <typename It, typename T, typename = on_cpu<It>>
void fill(It first, It last, const T& value) { std::fill(first, last, value); }
template <typename It, typename = on_cpu<It>>
void sequence(It first, It last) { std::iota(first, last, 0); }
template <typename It, typename Out, typename F, typename = on_cpu<It>>
Out transform(It first, It last, Out out, F f) { return std::transform(first, last, out, f); }
template <typename It, typename T, typename = on_cpu<It>>
T reduce(It first, It last, T init) { return std::accumulate(first, last, init); }
template <typename It, typename = on_cpu<It>>
void sort(It first, It last) { std::sort(first, last); }
template <typename It, typename Before, typename = on_cpu<It>>
void sort(It first, It last, Before before) { std::sort(first, last, before); }

}  // namespace
}  // namespace thrust
