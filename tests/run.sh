#!/bin/bash
# Builds and runs every example on the GPU, then checks that untranslatable code is refused.
cd "$(dirname "$0")/.." || exit 1
work=$(mktemp -d) && trap 'rm -rf "$work"' EXIT

few() { while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 0.1; done; }  # Compiling everything at once takes a lot of memory.

run() {  # run <name> <arguments for cudaport>. The trace line proves the kernel completed on the GPU.
    name=$1; shift
    if ./cudaport "$@" -o "$work/$name" && CUDAPORT_TRACE=1 "$work/$name" >"$work/$name.out" 2>"$work/$name.trace"; then
        grep -q "not tested" "$work/$name.out" && echo "SKIP $(cat "$work/$name.out")" && return
        grep -q '^cudaport: .* ran on Apple' "$work/$name.trace" && echo "PASS $(cat "$work/$name.out")" && return
    fi
    echo "FAIL $name"; cat "$work/$name.out" 2>/dev/null; tail -n 40 "$work/$name.trace" 2>/dev/null; touch "$work/failed"
}

refuse() {  # refuse <case> <expected message> <device code>
    printf '#include <cuda_runtime.h>\n%s\nint main() {}\n' "$3" >"$work/$1.cu"
    message=$(./cudaport "$work/$1.cu" -o "$work/$1" 2>&1)
    if [ $? -ne 0 ] && [ ! -e "$work/$1" ] && grep -qF "$2" <<<"$message"; then
        echo "PASS refuses $1"
    else
        echo "FAIL refuses $1: $message"; touch "$work/failed"
    fi
}

for program in examples/*.cu tests/*.cu; do few; run "$(basename "$program" .cu)" "$program" & done
few; run several_files tests/several_files/*.c* -I tests/several_files/headers -DSCALE=7 &
few; refuse capture_reference "can only capture with [=]" 'int main2(int a) { auto f = [&] __device__(int x) { return x + a; }; return 0; }' &
few; refuse wrong_pointer "points to the wrong type" \
    '__device__ int f(int* p) { return *p; } __global__ void k(float* x) { x[0] = f((int*)x) + f(x); }' &
few; refuse long_double "long double is not supported" '__global__ void k(float* x) { x[0] = 0.1L; }' &
few; refuse class_kernel "inside a class" 'struct A { __global__ void k(int* x) {} };' &
few; refuse thread_in_constructor "not in constructors" 'struct A { int i; __device__ A() { i = threadIdx.x; } }; __global__ void k(int* x) { A a; x[0] = a.i; }' &
few; refuse unknown_function "the GPU side did not compile" '__global__ void k(int* x) { x[0] = missing(1); }' &
wait
[ ! -e "$work/failed" ] && echo "All tests passed." || { echo "Some tests failed."; exit 1; }
