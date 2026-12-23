#!/bin/bash
# Builds and runs every example on the GPU, then checks that untranslatable code is refused.
cd "$(dirname "$0")/.." || exit 1
work=$(mktemp -d) && trap 'rm -rf "$work"' EXIT

run() {  # The trace line proves the kernel completed on the GPU.
    name=$(basename "$1" .cu)
    if ./cudaport "$1" -o "$work/$name" && CUDAPORT_TRACE=1 "$work/$name" >"$work/$name.out" 2>"$work/$name.trace" &&
        grep -q '^cudaport: .* ran on Apple' "$work/$name.trace"; then
        echo "PASS $(cat "$work/$name.out")"
    else
        echo "FAIL $name"; cat "$work/$name.out" "$work/$name.trace" 2>/dev/null; touch "$work/failed"
    fi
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

for program in examples/*.cu tests/*.cu; do run "$program" & done
refuse double "2: error: double is not supported" '__global__ void k(double* x) { x[0] = 1; }' &
refuse double_literal "0.1 is a double" '__global__ void k(float* x) { x[0] *= 0.1; }' &
refuse double_in_macro "0.5 is a double" $'#define HALF 0.5\n__global__ void k(float* x) { x[0] *= HALF; }' &
refuse vector_type "float3 is not supported yet" '__global__ void k(float3* x) {}' &
refuse template "template kernels" 'template <typename T> __global__ void k(T* x) {}' &
refuse namespace "inside a namespace" 'namespace a { __global__ void k(int* x) {} }' &
refuse unknown_function "the GPU side did not compile" '__global__ void k(int* x) { x[0] = missing(1); }' &
wait
[ ! -e "$work/failed" ] && echo "All tests passed." || { echo "Some tests failed."; exit 1; }
