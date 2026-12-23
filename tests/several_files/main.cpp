#include <cuda_runtime.h>
#include <cstdio>
#include "headers/guarded.h"

int main(int count, char** arguments) {
    int* gpu;
    cudaMalloc(&gpu, 4 * sizeof(int));
    const int first = first_file(gpu), second = second_file(gpu), wrong = (first != 54) + (second != 26) + (count != 1);
    printf("several_files: %d and %d, expected 54 and 26, %s\n", first, second, cudaGetErrorString(cudaGetLastError()));
    return wrong;
}
