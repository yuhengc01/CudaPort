#pragma once
// The basic functions of cuBLAS on the GPU, for float, double and half, and gemm and dot for types that are named by a number. Matrices are stored column by column.
#ifndef __CUDACC__
#error "CudaPort's cuBLAS can only be used in .cu files"
#endif
#include <cmath>
#include "cuda_fp16.h"
#include "generated_kernels.h"

enum cublasStatus_t {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 16,
};
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 };
enum cublasPointerMode_t { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 };
enum cublasComputeType_t {
    CUBLAS_COMPUTE_16F = 173,
    CUBLAS_COMPUTE_32F = 174,
    CUBLAS_COMPUTE_64F = 175,
    CUBLAS_COMPUTE_32I = 176,
    CUBLAS_COMPUTE_32F_FAST_16F = 177,  // CUDA may calculate these three with fewer digits. Here they are like 32F.
    CUBLAS_COMPUTE_32F_FAST_16BF = 178,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 179,
};
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
enum cudaDataType_t {
    CUDA_R_32F = 0,
    CUDA_R_64F = 1,
    CUDA_R_16F = 2,
    CUDA_R_8I = 3,
    CUDA_R_8U = 8,
    CUDA_R_32I = 10,
    CUDA_R_16BF = 14,
};
typedef cudaDataType_t cudaDataType;
struct cublasContext {
    cublasPointerMode_t mode = CUBLAS_POINTER_MODE_HOST;
    cudaStream_t stream = nullptr;  // All streams share one queue.
};
typedef cublasContext* cublasHandle_t;

inline const char* cublasGetStatusString(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return "success";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "not initialized";
        case CUBLAS_STATUS_INVALID_VALUE: return "invalid value";
        default: return "the operation failed";
    }
}
inline cublasStatus_t cublasCreate(cublasHandle_t* handle) { *handle = new cublasContext; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) { delete handle; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode) {
    handle->mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, cublasPointerMode_t* mode) {
    *mode = handle->mode;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) {
    handle->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetStream(cublasHandle_t handle, cudaStream_t* stream) {
    *stream = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

namespace {
namespace cudaport_blas {  // Each file has its own copy, which uses that file's Metal code.
using Batch = cudaport::Batch<cudaport_module>;
constexpr unsigned int tile = 256;  // Elements that one thread adds up; also in the code below.

// The index of a vector's element i: with a negative inc, a vector starts at its end.
#define CUDAPORT_AT(i, inc, n) "[(long(" #i ") + (" #inc " < 0 ? 1 - long(" #n ") : 0)) * " #inc "]"
struct Axpy {
    static constexpr const char* name = "axpy";
    static constexpr const char* arguments[] = {"n", "alpha", "x", "incx", "y", "incy"};
    static constexpr const char* code = "const x_t by = x" CUDAPORT_AT(i, incx, n) "; const y_t old = y" CUDAPORT_AT(i, incy, n)
        "; y" CUDAPORT_AT(i, incy, n) " = y_t(alpha * by + old);";
};
struct Scal {
    static constexpr const char* name = "scal";
    static constexpr const char* arguments[] = {"alpha", "x", "incx"};
    static constexpr const char* code = "const x_t old = x[long(i) * incx]; x[long(i) * incx] = x_t(alpha * old);";
};
struct Swap {  // Or, without both, only a copy from x to y.
    static constexpr const char* name = "swap";
    static constexpr const char* arguments[] = {"n", "x", "incx", "y", "incy", "both"};
    static constexpr const char* code = "const x_t a = x" CUDAPORT_AT(i, incx, n) "; const y_t b = y" CUDAPORT_AT(i, incy, n)
        "; y" CUDAPORT_AT(i, incy, n) " = a; if (both) x" CUDAPORT_AT(i, incx, n) " = b;";
};
struct Dot {  // The sum of x * y, or of the sizes of x if absolute, for each 256 elements.
    static constexpr const char* name = "dot";
    static constexpr const char* arguments[] = {"n", "x", "incx", "y", "incy", "to", "absolute"};
    static constexpr const char* code = R"(
        to_t total = to_t(0);
        for (uint j = i * 256; j < metal::min(i * 256 + 256, n); j++) {
            const to_t a = to_t(x)" CUDAPORT_AT(j, incx, n) R"();
            if (absolute) {
                total = total + (a < to_t(0) ? -a : a);
            } else {
                const to_t b = to_t(y)" CUDAPORT_AT(j, incy, n) R"();
                total = total + a * b;
            }
        }
        to[i] = total;
    )";
};
struct Add {
    static constexpr const char* name = "add";
    static constexpr const char* arguments[] = {"from", "to", "n"};
    static constexpr const char* code = R"(
        to_t total = to_t(0);
        for (uint j = i * 256; j < metal::min(i * 256 + 256, n); j++) { const to_t a = from[j]; total = total + a; }
        to[i] = total;
    )";
};
struct Farthest {  // The position of the number farthest from 0, or nearest to it, among each 256.
    static constexpr const char* name = "farthest";
    static constexpr const char* arguments[] = {"n", "x", "incx", "candidates", "to", "count", "nearest"};
    static constexpr const char* code = R"(
        uint best = 0;
        x_t most = x_t(0);
        for (uint j = i * 256; j < metal::min(i * 256 + 256, count); j++) {
            const uint at = candidates ? candidates[j] : j;
            x_t a = x[long(at) * incx];
            if (a < x_t(0)) a = -a;
            if (j == i * 256 || (nearest ? a < most : most < a)) { best = at; most = a; }
        }
        to[i] = best;
    )";
};
struct Gemv {
    static constexpr const char* name = "gemv";
    static constexpr const char* arguments[] = {"rows", "columns", "turned", "alpha", "a", "lda", "x", "incx", "beta", "y", "incy"};
    static constexpr const char* code = R"(
        const uint length = turned ? rows : columns, results = turned ? columns : rows;
        a_t total = a_t(0);
        for (uint j = 0; j < length; j++) {
            const a_t left = a[turned ? j + ulong(i) * lda : i + ulong(j) * lda], right = x)" CUDAPORT_AT(j, incx, length) R"(;
            total = total + left * right;
        }
        total = alpha * total;
        if (beta != a_t(0)) { const a_t old = y)" CUDAPORT_AT(i, incy, results) R"(; total = total + beta * old; }
        y)" CUDAPORT_AT(i, incy, results) R"( = total;
    )";
};
struct Ger {
    static constexpr const char* name = "ger";
    static constexpr const char* arguments[] = {"m", "n", "alpha", "x", "incx", "y", "incy", "a", "lda"};
    static constexpr const char* code = R"(
        const uint row = i % m, column = i / m;
        const a_t left = x)" CUDAPORT_AT(row, incx, m) ", right = y" CUDAPORT_AT(column, incy, n) R"(;
        const a_t old = a[row + ulong(column) * lda];
        a[row + ulong(column) * lda] = old + alpha * left * right;
    )";
};
struct Geam {
    static constexpr const char* name = "geam";
    static constexpr const char* arguments[] = {"m", "alpha", "a", "lda", "turn_a", "beta", "b", "ldb", "turn_b", "c", "ldc"};
    static constexpr const char* code = R"(
        const uint row = i % m, column = i / m;
        const a_t left = a[turn_a ? column + ulong(row) * lda : row + ulong(column) * lda];
        const a_t right = b[turn_b ? column + ulong(row) * ldb : row + ulong(column) * ldb];
        c[row + ulong(column) * ldc] = alpha * left + beta * right;
    )";
};
struct Gemm {  // Calculates with alpha's type. a, b and c are lists of matrices, or their matrices are far_... apart.
    static constexpr const char* name = "gemm";
    static constexpr const char* arguments[] = {"m", "n", "k", "alpha", "a", "lda", "far_a", "turn_a", "b", "ldb", "far_b", "turn_b",
                                                "beta", "c", "ldc", "far_c"};
    static constexpr const char* code = R"(
        const uint row = i % m, column = i / m % n, number = i / m / n;
        const auto left = cudaport::matrix(a, number, far_a);
        const auto right = cudaport::matrix(b, number, far_b);
        const auto result = cudaport::matrix(c, number, far_c) + row + ulong(column) * ldc;
        alpha_t total = alpha_t(0);
        for (uint j = 0; j < k; j++) {
            const alpha_t x = alpha_t(left[turn_a ? j + ulong(row) * lda : row + ulong(j) * lda]);
            const alpha_t y = alpha_t(right[turn_b ? column + ulong(j) * ldb : j + ulong(column) * ldb]);
            total = total + x * y;
        }
        total = alpha * total;
        if (beta != alpha_t(0)) total = total + beta * alpha_t(*result);
        cudaport::store(result, total);
    )";
};

template <typename T> struct Sum { typedef T type; };
template <> struct Sum<__half> { typedef float type; };

template <typename F>
cublasStatus_t attempt(cublasHandle_t handle, bool valid, F work) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!valid) return CUBLAS_STATUS_INVALID_VALUE;
    try {
        Batch batch;
        work(batch);
        batch.run();
    } catch (const std::exception&) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
    return CUBLAS_STATUS_SUCCESS;
}
// alpha and beta are in the CPU's memory unless the program chose otherwise.
template <typename T> T number(cublasHandle_t handle, const T* from) {
    T value{};
    if (handle && handle->mode == CUBLAS_POINTER_MODE_HOST) value = *from;
    else if (handle) cudaMemcpy(&value, from, sizeof value, cudaMemcpyDeviceToHost);
    return value;
}
template <typename T> void give(cublasHandle_t handle, T* to, T value) {
    if (handle->mode == CUBLAS_POINTER_MODE_HOST) *to = value;
    else cudaMemcpy(to, &value, sizeof value, cudaMemcpyHostToDevice);
}
constexpr unsigned int divide_up(unsigned int a) { return a / tile + (a % tile != 0); }

template <typename T, typename In>  // Adds with T, which can have more digits than the numbers.
cublasStatus_t sum(cublasHandle_t handle, int n, const In* x, int incx, const In* y, int incy, In* result, bool absolute, bool root) {
    T total = T(0);
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (n > 0) {
        T* memory = nullptr;
        status = attempt(handle, cudaMalloc(&memory, sizeof(T)) == cudaSuccess, [&](Batch& batch) {
            unsigned int count = divide_up(n);
            T* totals = count == 1 ? memory : batch.scratch<T>(count);
            batch.add<Dot>(count, (unsigned int)n, x, incx, y, incy, totals, int(absolute));
            while (count > 1) {
                T* next = divide_up(count) == 1 ? memory : batch.scratch<T>(divide_up(count));
                batch.add<Add>(divide_up(count), totals, next, count);
                totals = next;
                count = divide_up(count);
            }
        });
        if (status == CUBLAS_STATUS_SUCCESS) cudaMemcpy(&total, memory, sizeof total, cudaMemcpyDeviceToHost);
        cudaFree(memory);
    }
    if (status == CUBLAS_STATUS_SUCCESS) give(handle, result, In(root ? T(std::sqrt(total)) : total));
    return status;
}
template <typename T>
cublasStatus_t farthest(cublasHandle_t handle, int n, const T* x, int incx, int* result, bool nearest) {
    unsigned int position = 0;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    if (n > 0 && incx > 0) {
        unsigned int* memory = nullptr;
        status = attempt(handle, cudaMalloc(&memory, sizeof(unsigned int)) == cudaSuccess, [&](Batch& batch) {
            unsigned int count = n, *candidates = nullptr;
            do {
                unsigned int* next = divide_up(count) == 1 ? memory : batch.scratch<unsigned int>(divide_up(count));
                batch.add<Farthest>(divide_up(count), (unsigned int)n, x, incx, candidates, next, count, int(nearest));
                candidates = next;
                count = divide_up(count);
            } while (count > 1);
        });
        if (status == CUBLAS_STATUS_SUCCESS) cudaMemcpy(&position, memory, sizeof position, cudaMemcpyDeviceToHost);
        cudaFree(memory);
        ++position;  // BLAS counts from 1.
    }
    if (status == CUBLAS_STATUS_SUCCESS) give(handle, result, int(position));
    return status;
}
template <typename T, typename In, typename Out, typename Far>
cublasStatus_t gemm(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, int n, int k, const T* alpha,
                    In a, int lda, Far far_a, In b, int ldb, Far far_b, const T* beta, Out c, int ldc, Far far_c, int count) {
    typedef typename Sum<T>::type S;
    const bool valid = m >= 0 && n >= 0 && k >= 0 && count >= 0 && ldc >= m && lda >= (turn_a ? k : m) && ldb >= (turn_b ? n : k);
    const long long threads = (long long)m * n * count;
    if (valid && threads == 0) return CUBLAS_STATUS_SUCCESS;
    return attempt(handle, valid && threads <= 0x7fffffff, [&](Batch& batch) {
        batch.add<Gemm>(threads, (unsigned int)m, (unsigned int)n, (unsigned int)k, S(number(handle, alpha)), a, lda, far_a,
                        int(turn_a), b, ldb, far_b, int(turn_b), S(number(handle, beta)), c, ldc, far_c);
    });
}
inline cublasStatus_t move(int columns, int rows, int size, const void* from, int from_step, void* to, int to_step, cudaMemcpyKind kind) {
    return cudaMemcpy2D(to, size_t(to_step) * size, from, size_t(from_step) * size, size_t(rows) * size, columns, kind) == cudaSuccess
               ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}
}  // namespace cudaport_blas

// Templates, so that a program only compiles the kernels of the functions that it calls.
#define CUDAPORT_BLAS template <typename = void> cublasStatus_t
#define CUDAPORT_BLAS_FOR(T, S) \
    CUDAPORT_BLAS cublas##S##axpy(cublasHandle_t handle, int n, const T* alpha, const T* x, int incx, T* y, int incy) { \
        if (n <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, true, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Axpy>(n, n, cudaport_blas::number(handle, alpha), x, incx, y, incy); }); \
    } \
    CUDAPORT_BLAS cublas##S##scal(cublasHandle_t handle, int n, const T* alpha, T* x, int incx) { \
        if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, true, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Scal>(n, cudaport_blas::number(handle, alpha), x, incx); }); \
    } \
    CUDAPORT_BLAS cublas##S##copy(cublasHandle_t handle, int n, const T* x, int incx, T* y, int incy) { \
        if (n <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, true, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Swap>(n, n, const_cast<T*>(x), incx, y, incy, 0); }); \
    } \
    CUDAPORT_BLAS cublas##S##swap(cublasHandle_t handle, int n, T* x, int incx, T* y, int incy) { \
        if (n <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, true, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Swap>(n, n, x, incx, y, incy, 1); }); \
    } \
    CUDAPORT_BLAS cublas##S##dot(cublasHandle_t handle, int n, const T* x, int incx, const T* y, int incy, T* result) { \
        return cudaport_blas::sum<T>(handle, n, x, incx, y, incy, result, false, false); \
    } \
    /* shortcut: squares of numbers over 1e19 are too large for a float; scale them first when somebody needs that. */ \
    CUDAPORT_BLAS cublas##S##nrm2(cublasHandle_t handle, int n, const T* x, int incx, T* result) { \
        return cudaport_blas::sum<T>(handle, n, x, incx, x, incx, result, false, true); \
    } \
    CUDAPORT_BLAS cublas##S##asum(cublasHandle_t handle, int n, const T* x, int incx, T* result) { \
        return cudaport_blas::sum<T>(handle, n, x, incx, x, incx, result, true, false); \
    } \
    CUDAPORT_BLAS cublas##S##gemv(cublasHandle_t handle, cublasOperation_t turned, int m, int n, const T* alpha, const T* a, \
                                  int lda, const T* x, int incx, const T* beta, T* y, int incy) { \
        if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, lda >= m && incx && incy, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Gemv>(turned ? n : m, (unsigned int)m, (unsigned int)n, int(turned), \
                cudaport_blas::number(handle, alpha), a, lda, x, incx, cudaport_blas::number(handle, beta), y, incy); }); \
    } \
    CUDAPORT_BLAS cublas##S##ger(cublasHandle_t handle, int m, int n, const T* alpha, const T* x, int incx, const T* y, int incy, \
                                 T* a, int lda) { \
        if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, lda >= m && incx && incy, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Ger>(size_t(m) * n, (unsigned int)m, (unsigned int)n, cudaport_blas::number(handle, alpha), \
                x, incx, y, incy, a, lda); }); \
    } \
    CUDAPORT_BLAS cublas##S##geam(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, int n, \
                                  const T* alpha, const T* a, int lda, const T* beta, const T* b, int ldb, T* c, int ldc) { \
        if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS; \
        return cudaport_blas::attempt(handle, ldc >= m, [&](cudaport_blas::Batch& batch) { \
            batch.add<cudaport_blas::Geam>(size_t(m) * n, (unsigned int)m, cudaport_blas::number(handle, alpha), a, lda, \
                int(turn_a), cudaport_blas::number(handle, beta), b, ldb, int(turn_b), c, ldc); }); \
    }
#define CUDAPORT_BLAS_GEMM(T, S) \
    CUDAPORT_BLAS cublas##S##gemm(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, int n, int k, \
                                  const T* alpha, const T* a, int lda, const T* b, int ldb, const T* beta, T* c, int ldc) { \
        return cudaport_blas::gemm(handle, turn_a, turn_b, m, n, k, alpha, a, lda, 0ll, b, ldb, 0ll, beta, c, ldc, 0ll, 1); \
    } \
    CUDAPORT_BLAS cublas##S##gemmStridedBatched(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, \
            int n, int k, const T* alpha, const T* a, int lda, long long far_a, const T* b, int ldb, long long far_b, const T* beta, \
            T* c, int ldc, long long far_c, int count) { \
        return cudaport_blas::gemm(handle, turn_a, turn_b, m, n, k, alpha, a, lda, far_a, b, ldb, far_b, beta, c, ldc, far_c, count); \
    } \
    CUDAPORT_BLAS cublas##S##gemmBatched(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, int n, \
            int k, const T* alpha, const T* const a[], int lda, const T* const b[], int ldb, const T* beta, T* const c[], int ldc, \
            int count) { \
        return cudaport_blas::gemm(handle, turn_a, turn_b, m, n, k, alpha, a, lda, 0ll, b, ldb, 0ll, beta, c, ldc, 0ll, count); \
    }
CUDAPORT_BLAS_FOR(float, S)
CUDAPORT_BLAS_FOR(double, D)
CUDAPORT_BLAS_GEMM(float, S)
CUDAPORT_BLAS_GEMM(double, D)
CUDAPORT_BLAS_GEMM(__half, H)
#define CUDAPORT_BLAS_FIND(T, s) \
    CUDAPORT_BLAS cublasI##s##amax(cublasHandle_t handle, int n, const T* x, int incx, int* result) { \
        return cudaport_blas::farthest(handle, n, x, incx, result, false); \
    } \
    CUDAPORT_BLAS cublasI##s##amin(cublasHandle_t handle, int n, const T* x, int incx, int* result) { \
        return cudaport_blas::farthest(handle, n, x, incx, result, true); \
    }
CUDAPORT_BLAS_FIND(float, s)
CUDAPORT_BLAS_FIND(double, d)
#undef CUDAPORT_BLAS_FIND
CUDAPORT_BLAS cublasDotEx(cublasHandle_t handle, int n, const void* x, cudaDataType_t type_x, int incx, const void* y,
                          cudaDataType_t type_y, int incy, void* result, cudaDataType_t type, cudaDataType_t calculate) {
    const auto add = [&](auto in, auto total) {
        typedef decltype(in) T;
        return cudaport_blas::sum<decltype(total)>(handle, n, (const T*)x, incx, (const T*)y, incy, (T*)result, false, false);
    };
    if (type_x != type || type_y != type || calculate != (type == CUDA_R_64F ? CUDA_R_64F : CUDA_R_32F))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    switch (type) {
        case CUDA_R_32F: return add(float(), float());
        case CUDA_R_64F: return add(double(), double());
        case CUDA_R_16F: return add(__half(), float());
        case CUDA_R_16BF: return add(__nv_bfloat16(), float());
        default: return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}
CUDAPORT_BLAS cublasGemmStridedBatchedEx(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, int n, int k,
        const void* alpha, const void* a, cudaDataType_t type_a, int lda, long long far_a, const void* b, cudaDataType_t type_b, int ldb,
        long long far_b, const void* beta, void* c, cudaDataType_t type_c, int ldc, long long far_c, int count,
        cublasComputeType_t calculate, cublasGemmAlgo_t) {
    const auto multiply = [&](auto in, auto out, auto number) {  // number has the type of alpha and beta.
        typedef decltype(in) In;
        typedef decltype(out) Out;
        typedef decltype(number) T;
        return cudaport_blas::gemm(handle, turn_a, turn_b, m, n, k, (const T*)alpha, (const In*)a, lda, far_a, (const In*)b, ldb, far_b,
                                   (const T*)beta, (Out*)c, ldc, far_c, count);
    };
    const bool same = type_a == type_c, floats = calculate != CUBLAS_COMPUTE_64F && calculate != CUBLAS_COMPUTE_32I;
    if (type_a != type_b) return CUBLAS_STATUS_NOT_SUPPORTED;
    if (calculate == CUBLAS_COMPUTE_16F)
        return type_a == CUDA_R_16F && same ? multiply(__half(), __half(), __half()) : CUBLAS_STATUS_NOT_SUPPORTED;
    if (calculate == CUBLAS_COMPUTE_64F)
        return type_a == CUDA_R_64F && same ? multiply(double(), double(), double()) : CUBLAS_STATUS_NOT_SUPPORTED;
    if (type_a == CUDA_R_8I && type_c == CUDA_R_32I && calculate == CUBLAS_COMPUTE_32I)
        return multiply((signed char)0, int(), int());
    if (!floats || !(same || type_c == CUDA_R_32F)) return CUBLAS_STATUS_NOT_SUPPORTED;
    switch (type_a) {
        case CUDA_R_32F: return multiply(float(), float(), float());
        case CUDA_R_16F: return same ? multiply(__half(), __half(), float()) : multiply(__half(), float(), float());
        case CUDA_R_16BF: return same ? multiply(__nv_bfloat16(), __nv_bfloat16(), float()) : multiply(__nv_bfloat16(), float(), float());
        default: return CUBLAS_STATUS_NOT_SUPPORTED;
    }
}
CUDAPORT_BLAS cublasGemmEx(cublasHandle_t handle, cublasOperation_t turn_a, cublasOperation_t turn_b, int m, int n, int k,
        const void* alpha, const void* a, cudaDataType_t type_a, int lda, const void* b, cudaDataType_t type_b, int ldb, const void* beta,
        void* c, cudaDataType_t type_c, int ldc, cublasComputeType_t calculate, cublasGemmAlgo_t algorithm) {
    return cublasGemmStridedBatchedEx(handle, turn_a, turn_b, m, n, k, alpha, a, type_a, lda, 0, b, type_b, ldb, 0, beta, c, type_c, ldc, 0,
                                      1, calculate, algorithm);
}
#undef CUDAPORT_BLAS_GEMM
#undef CUDAPORT_BLAS_FOR
#undef CUDAPORT_BLAS
#undef CUDAPORT_AT

inline cublasStatus_t cublasSetVector(int n, int size, const void* x, int incx, void* y, int incy) {
    return cudaport_blas::move(n, 1, size, x, incx, y, incy, cudaMemcpyHostToDevice);
}
inline cublasStatus_t cublasGetVector(int n, int size, const void* x, int incx, void* y, int incy) {
    return cudaport_blas::move(n, 1, size, x, incx, y, incy, cudaMemcpyDeviceToHost);
}
inline cublasStatus_t cublasSetMatrix(int rows, int columns, int size, const void* a, int lda, void* b, int ldb) {
    return cudaport_blas::move(columns, rows, size, a, lda, b, ldb, cudaMemcpyHostToDevice);
}
inline cublasStatus_t cublasGetMatrix(int rows, int columns, int size, const void* a, int lda, void* b, int ldb) {
    return cudaport_blas::move(columns, rows, size, a, lda, b, ldb, cudaMemcpyDeviceToHost);
}
}  // namespace
