// The parts of CUB for use inside kernels. BlockReduce and BlockScan share memory that the kernel declares: pools[0]
// has a value for each of up to 32 warps. So a TempStorage has nothing in it.
namespace cub {
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING, BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_WARP_REDUCTIONS };
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };
struct Sum { template <typename T> T operator()(const T a, const T b) const { return a + b; } };
struct Min { template <typename T> T operator()(const T a, const T b) const { return b < a ? b : a; } };
struct Max { template <typename T> T operator()(const T a, const T b) const { return a < b ? b : a; } };
template <typename K, typename V> struct KeyValuePair {
    typedef K Key;
    typedef V Value;
    K key;
    V value;
};
struct ArgMin {
    template <typename T> T operator()(const T a, const T b) const {
        return b.value < a.value || (a.value == b.value && b.key < a.key) ? b : a;
    }
};
struct ArgMax {
    template <typename T> T operator()(const T a, const T b) const {
        return a.value < b.value || (a.value == b.value && b.key < a.key) ? b : a;
    }
};

inline uint rank(cudaport_context here) {
    return (here.thread_.z * here.threads.y + here.thread_.y) * here.threads.x + here.thread_.x;
}

// As in CUB, only the first thread gets the whole result of a reduction.
template <typename T, int Threads = 32> struct WarpReduce {
    static_assert(Threads <= 32 && (Threads & (Threads - 1)) == 0, "a warp has 1, 2, 4, 8, 16 or 32 threads");
    struct TempStorage { char unused; };
    WarpReduce(threadgroup TempStorage&) {}
    WarpReduce(cudaport_context, threadgroup TempStorage&) {}  // For a program with a function of this name.
    WarpReduce() {}
    template <typename F> T Reduce(cudaport_context here, T value, F f, int valid = Threads) const {
        const int lane = here.lane % Threads;
        for (int by = 1; by < Threads; by *= 2) {
            const T other = __shfl_down(here, value, by, Threads);
            if (lane % (2 * by) == 0 && lane + by < valid) value = f(value, other);
        }
        return value;
    }
    T Sum(cudaport_context here, T value, int valid = Threads) const { return Reduce(here, value, cub::Sum(), valid); }
};

template <typename T, int X, BlockReduceAlgorithm = BLOCK_REDUCE_RAKING, int Y = 1, int Z = 1> struct BlockReduce {
    static_assert(sizeof(T) <= 16, "CudaPort's BlockReduce takes values of up to 16 bytes");
    struct TempStorage { char unused; };
    BlockReduce(threadgroup TempStorage&) {}
    BlockReduce(cudaport_context, threadgroup TempStorage&) {}  // For a program with a function of this name.
    BlockReduce() {}
    template <typename F> T Reduce(cudaport_context here, T value, F f, int valid = X * Y * Z) const {
        threadgroup T* const totals = (threadgroup T*)here.pools[0];
        const int warp = rank(here) / 32;
        value = WarpReduce<T>().Reduce(here, value, f, valid - warp * 32);
        if (here.lane == 0) totals[warp] = value;
        __syncthreads();
        if (rank(here) == 0) {
            for (int i = 1; i * 32 < valid; i++) {
                const T other = totals[i];
                value = f(value, other);
            }
        }
        __syncthreads();  // The next one uses the same memory.
        return value;
    }
    T Sum(cudaport_context here, T value, int valid = X * Y * Z) const { return Reduce(here, value, cub::Sum(), valid); }
};

template <typename T, int X, BlockScanAlgorithm = BLOCK_SCAN_RAKING, int Y = 1, int Z = 1> struct BlockScan {
    static_assert(sizeof(T) <= 16, "CudaPort's BlockScan takes values of up to 16 bytes");
    struct TempStorage { char unused; };
    BlockScan(threadgroup TempStorage&) {}
    BlockScan(cudaport_context, threadgroup TempStorage&) {}  // For a program with a function of this name.
    BlockScan() {}
    // Returns the total of all threads before this one, which means nothing for the first thread.
    template <typename F> T before(cudaport_context here, T value, thread T& including, thread T& total, F f) const {
        threadgroup T* const totals = (threadgroup T*)here.pools[0];
        const uint warp = rank(here) / 32, threads = X * Y * Z;
        for (uint by = 1; by < 32; by *= 2) {
            const T other = __shfl_up(here, value, by);
            if (here.lane >= by) value = f(other, value);
        }
        const T left = __shfl_up(here, value, 1);
        if (here.lane == 31 || rank(here) + 1 == threads) totals[warp] = value;
        __syncthreads();
        T all = totals[0], earlier = all;
        for (uint i = 1; i * 32 < threads; i++) {
            if (i == warp) earlier = all;
            const T next = totals[i];
            all = f(all, next);
        }
        __syncthreads();  // The next one uses the same memory.
        total = all;
        including = warp ? f(earlier, value) : value;
        return here.lane == 0 ? earlier : warp ? f(earlier, left) : left;
    }
    template <typename F> void ExclusiveScan(cudaport_context here, T in, thread T& out, T init, F f, thread T& total) const {
        T including;
        const T earlier = before(here, in, including, total, f);
        out = rank(here) ? f(init, earlier) : init;
    }
    template <typename F> void ExclusiveScan(cudaport_context here, T in, thread T& out, T init, F f) const {
        T total;
        ExclusiveScan(here, in, out, init, f, total);
    }
    template <typename F> void InclusiveScan(cudaport_context here, T in, thread T& out, F f, thread T& total) const {
        T including;
        before(here, in, including, total, f);
        out = including;
    }
    template <typename F> void InclusiveScan(cudaport_context here, T in, thread T& out, F f) const {
        T total;
        InclusiveScan(here, in, out, f, total);
    }
    void ExclusiveSum(cudaport_context here, T in, thread T& out, thread T& total) const {
        ExclusiveScan(here, in, out, T(0), cub::Sum(), total);
    }
    void ExclusiveSum(cudaport_context here, T in, thread T& out) const { ExclusiveScan(here, in, out, T(0), cub::Sum()); }
    void InclusiveSum(cudaport_context here, T in, thread T& out, thread T& total) const {
        InclusiveScan(here, in, out, cub::Sum(), total);
    }
    void InclusiveSum(cudaport_context here, T in, thread T& out) const { InclusiveScan(here, in, out, cub::Sum()); }
};
}  // namespace cub
