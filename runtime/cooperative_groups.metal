// CUDA's cooperative groups: a block, a warp or a part of one, and the threads of a warp that are here together.
namespace cooperative_groups {
struct thread_block {
    cudaport_context here;
    uint size() const { return here.threads.x * here.threads.y * here.threads.z; }
    uint num_threads() const { return size(); }
    uint thread_rank() const { return (here.thread_.z * here.threads.y + here.thread_.y) * here.threads.x + here.thread_.x; }
    uint3 thread_index() const { return here.thread_; }
    uint3 group_index() const { return here.block; }
    uint3 group_dim() const { return here.threads; }
    void sync() const { __syncthreads(); }
};

template <uint Size> struct thread_block_tile {
    cudaport_context here;
    uint size() const { return Size; }
    uint num_threads() const { return Size; }
    uint thread_rank() const { return here.lane % Size; }
    uint meta_group_rank() const { return thread_block{here}.thread_rank() / Size; }
    uint meta_group_size() const { return (thread_block{here}.size() + Size - 1) / Size; }
    void sync() const { metal::simdgroup_barrier(metal::mem_flags::mem_device | metal::mem_flags::mem_threadgroup); }
    template <typename T> T shfl(T value, uint lane) const { return __shfl(here, value, lane, Size); }
    template <typename T> T shfl_up(T value, uint by) const { return __shfl_up(here, value, by, Size); }
    template <typename T> T shfl_down(T value, uint by) const { return __shfl_down(here, value, by, Size); }
    template <typename T> T shfl_xor(T value, uint mask) const { return __shfl_xor(here, value, mask, Size); }
    uint ballot(bool vote) const { return (__ballot(vote) >> (here.lane / Size * Size)) & (~0u >> (32 - Size)); }
    int any(bool vote) const { return ballot(vote) != 0; }
    int all(bool vote) const { return ballot(!vote) == 0; }
};

struct coalesced_group {
    cudaport_context here;
    uint members;  // One bit for each lane of the warp.
    uint size() const { return metal::popcount(members); }
    uint num_threads() const { return size(); }
    uint thread_rank() const { return metal::popcount(members & ((1u << here.lane) - 1)); }
    template <typename T> T shfl(T value, uint rank) const {
        uint left = members;
        for (; rank > 0; --rank) left &= left - 1;
        return __shfl(here, value, metal::ctz(left));
    }
};

inline thread_block this_thread_block(cudaport_context here) { return thread_block{here}; }
inline coalesced_group coalesced_threads(cudaport_context here) { return coalesced_group{here, __ballot(true)}; }
template <uint Size, typename Group> inline thread_block_tile<Size> tiled_partition(Group group) {
    static_assert(Size <= 32 && (Size & (Size - 1)) == 0, "a tile has 1, 2, 4, 8, 16 or 32 threads");
    return thread_block_tile<Size>{group.here};
}
template <typename Group> inline void sync(Group group) { group.sync(); }

template <typename T> struct plus { T operator()(T a, T b) const { return a + b; } };
template <typename T> struct less { T operator()(T a, T b) const { return b < a ? b : a; } };
template <typename T> struct greater { T operator()(T a, T b) const { return a < b ? b : a; } };
template <typename T> struct bit_and { T operator()(T a, T b) const { return a & b; } };
template <typename T> struct bit_or { T operator()(T a, T b) const { return a | b; } };
template <typename T> struct bit_xor { T operator()(T a, T b) const { return a ^ b; } };
template <uint Size, typename T, typename Op> inline T reduce(thread_block_tile<Size> tile, T value, Op op) {
    for (uint by = Size / 2; by > 0; by /= 2) value = op(value, tile.shfl_down(value, by));
    return tile.shfl(value, 0);
}
}  // namespace cooperative_groups
