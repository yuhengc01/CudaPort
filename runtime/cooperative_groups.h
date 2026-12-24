#pragma once
// Groups of threads only exist in kernels, so the CPU side needs no more than their names. See cooperative_groups.metal.
namespace cooperative_groups {
struct thread_block;
struct coalesced_group;
template <unsigned int Size> struct thread_block_tile;
}  // namespace cooperative_groups
