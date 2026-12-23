#!/bin/bash
# Builds and runs every example on the GPU, then checks that untranslatable code is refused.
cd "$(dirname "$0")/.." || exit 1
work=$(mktemp -d) && trap 'rm -rf "$work"' EXIT

run() {  # run <name> <arguments for cudaport>. The trace line proves the kernel completed on the GPU.
    name=$1; shift
    if ./cudaport "$@" -o "$work/$name" && CUDAPORT_TRACE=1 "$work/$name" >"$work/$name.out" 2>"$work/$name.trace" &&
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

for program in examples/*.cu tests/*.cu; do run "$(basename "$program" .cu)" "$program" & done
run several_files tests/several_files/*.c* -I tests/several_files/headers -DSCALE=7 &
refuse double "2: error: double is not supported" '__global__ void k(double* x) { x[0] = 1; }' &
refuse double_literal "0.1 is a double" '__global__ void k(float* x) { x[0] *= 0.1; }' &
refuse double_in_macro "0.5 is a double" $'#define HALF 0.5\n__global__ void k(float* x) { x[0] *= HALF; }' &
refuse double_vector "double3 is not supported" '__global__ void k(double3* x) {}' &
refuse capture_all "must name each variable" 'int main2(int a) { auto f = [=] __device__(int x) { return x + a; }; return 0; }' &
refuse wrong_pointer "points to the wrong type" \
    '__device__ int f(int* p) { return *p; } __global__ void k(float* x) { x[0] = f((int*)x) + f(x); }' &
refuse template_double "double is not supported" \
    'template <typename T> __global__ void k(T* x) { x[0] = 1; } void f(double* x) { k<<<1, 1>>>(x); }' &
refuse class_kernel "inside a class" 'struct A { __global__ void k(int* x) {} };' &
refuse thread_in_struct "not in structs" 'struct A { __device__ int f() { return threadIdx.x; } }; __global__ void k(int* x) { A a; x[0] = a.f(); }' &
refuse unknown_function "the GPU side did not compile" '__global__ void k(int* x) { x[0] = missing(1); }' &
wait
[ ! -e "$work/failed" ] && echo "All tests passed." || { echo "Some tests failed."; exit 1; }
