// cuBLAS must give the same as plain loops. The numbers are small and whole, so that every order of adding is exact.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int wrong = 0;
static cublasHandle_t handle;
static void expect(bool right, const char* what, int n) {
    if (!right) std::printf("FAIL: %s, %d\n", what, n), wrong++;
}
template <typename T> struct Array {  // The same numbers on the CPU and on the GPU.
    std::vector<T> cpu;
    T* gpu;
    Array(size_t size, int from) : cpu(size) {
        for (size_t i = 0; i < size; i++) cpu[i] = T(int((i * 7919 + from) % 9) - 4);
        cudaMalloc(&gpu, size * sizeof(T));
        cudaMemcpy(gpu, cpu.data(), size * sizeof(T), cudaMemcpyHostToDevice);
    }
    ~Array() { cudaFree(gpu); }
    bool same() const {
        std::vector<T> now(cpu.size());
        cudaMemcpy(now.data(), gpu, now.size() * sizeof(T), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < now.size(); i++) if (now[i] != cpu[i]) return false;
        return true;
    }
};
static size_t at(int i, int inc, int n) { return inc < 0 ? size_t(i + 1 - n) * inc : size_t(i) * inc; }

#define VECTORS(T, S, s) \
static void vectors_##S(int n, int incx, int incy) { \
    Array<T> x(size_t(n) * 2, 1), y(size_t(n) * 2, 5); \
    const T alpha = 3; T got = -1, sum = 0, squares = 0, sizes = 0; \
    int most = 0, least = 0, found = -1; \
    cublas##S##axpy(handle, n, &alpha, x.gpu, incx, y.gpu, incy); \
    for (int i = 0; i < n; i++) y.cpu[at(i, incy, n)] += alpha * x.cpu[at(i, incx, n)]; \
    expect(y.same(), "axpy", n); \
    for (int i = 0; i < n; i++) { \
        const T a = x.cpu[at(i, incx, n)]; \
        sum += a * y.cpu[at(i, incy, n)], squares += a * a, sizes += std::fabs(a); \
        if (std::fabs(a) > std::fabs(x.cpu[at(most, incx, n)])) most = i; \
        if (std::fabs(a) < std::fabs(x.cpu[at(least, incx, n)])) least = i; \
    } \
    cublas##S##dot(handle, n, x.gpu, incx, y.gpu, incy, &got); expect(got == sum, "dot", n); \
    cublas##S##nrm2(handle, n, x.gpu, incx, &got); expect(got == std::sqrt(squares), "nrm2", n); \
    cublas##S##asum(handle, n, x.gpu, incx, &got); expect(got == sizes, "asum", n); \
    if (incx > 0) { \
        cublasI##s##amax(handle, n, x.gpu, incx, &found); expect(found == most + 1, "amax", n); \
        cublasI##s##amin(handle, n, x.gpu, incx, &found); expect(found == least + 1, "amin", n); \
        cublas##S##scal(handle, n, &alpha, x.gpu, incx); \
        for (int i = 0; i < n; i++) x.cpu[at(i, incx, n)] *= alpha; \
        expect(x.same(), "scal", n); \
    } \
    cublas##S##swap(handle, n, x.gpu, incx, y.gpu, incy); \
    for (int i = 0; i < n; i++) std::swap(x.cpu[at(i, incx, n)], y.cpu[at(i, incy, n)]); \
    expect(x.same() && y.same(), "swap", n); \
    cublas##S##copy(handle, n, x.gpu, incx, y.gpu, incy); \
    for (int i = 0; i < n; i++) y.cpu[at(i, incy, n)] = x.cpu[at(i, incx, n)]; \
    expect(x.same() && y.same(), "copy", n); \
}
VECTORS(float, S, s)
VECTORS(double, D, d)

template <typename T> static T element(const T* a, int lda, bool turned, int row, int column) {
    return turned ? a[column + size_t(row) * lda] : a[row + size_t(column) * lda];
}
#define MATRICES(T, S) \
static void matrices_##S(int m, int n, int k, bool turn_a, bool turn_b, T beta) { \
    const int count = 3, lda = (turn_a ? k : m) + 2, ldb = (turn_b ? n : k) + 1, ldc = m + 3; \
    const int far_a = lda * (turn_a ? m : k), far_b = ldb * (turn_b ? k : n), far_c = ldc * n; \
    Array<T> a(far_a * count, 1), b(far_b * count, 2), c(far_c * count, 3); \
    const T alpha = 2; \
    const cublasOperation_t op_a = turn_a ? CUBLAS_OP_T : CUBLAS_OP_N, op_b = turn_b ? CUBLAS_OP_T : CUBLAS_OP_N; \
    auto calculate = [&](int from, int to) { \
        for (int i = from; i < to; i++) for (int column = 0; column < n; column++) for (int row = 0; row < m; row++) { \
            float total = 0; \
            for (int j = 0; j < k; j++) \
                total += float(element(&a.cpu[i * far_a], lda, turn_a, row, j)) * float(element(&b.cpu[i * far_b], ldb, turn_b, j, column)); \
            T& result = c.cpu[i * far_c + row + column * ldc]; \
            result = T(float(alpha) * total + float(beta) * float(result)); \
        } \
    }; \
    cublas##S##gemm(handle, op_a, op_b, m, n, k, &alpha, a.gpu, lda, b.gpu, ldb, &beta, c.gpu, ldc); \
    calculate(0, 1); \
    expect(c.same(), "gemm", m); \
    cublas##S##gemmStridedBatched(handle, op_a, op_b, m, n, k, &alpha, a.gpu, lda, far_a, b.gpu, ldb, far_b, &beta, c.gpu, ldc, far_c, count); \
    calculate(0, count); \
    expect(c.same(), "gemmStridedBatched", m); \
    T *lists[3 * count], **gpu_lists; \
    for (int i = 0; i < count; i++) \
        lists[i] = a.gpu + i * far_a, lists[count + i] = b.gpu + i * far_b, lists[2 * count + i] = c.gpu + i * far_c; \
    cudaMalloc(&gpu_lists, sizeof lists); \
    cudaMemcpy(gpu_lists, lists, sizeof lists, cudaMemcpyHostToDevice); \
    const T zero = 0; \
    cublas##S##gemmBatched(handle, op_a, op_b, m, n, k, &alpha, gpu_lists, lda, gpu_lists + count, ldb, &zero, gpu_lists + 2 * count, ldc, count); \
    beta = 0; \
    calculate(0, count); \
    expect(c.same(), "gemmBatched", m); \
    cudaFree(gpu_lists); \
}
MATRICES(float, S)
MATRICES(double, D)
MATRICES(half, H)

static void more(int m, int n) {
    Array<float> a((m + 1) * n, 1), b((n + 2) * m, 2), c(m * n, 3), x(2 * (m + n), 4), y(2 * (m + n), 5);
    const float alpha = 2, beta = -1;
    cublasSgemv(handle, CUBLAS_OP_N, m, n, &alpha, a.gpu, m + 1, x.gpu, 2, &beta, y.gpu, 1);
    for (int i = 0; i < m; i++) {
        float total = 0;
        for (int j = 0; j < n; j++) total += a.cpu[i + j * (m + 1)] * x.cpu[2 * j];
        y.cpu[i] = alpha * total + beta * y.cpu[i];
    }
    expect(y.same(), "gemv", m);
    cublasSgemv(handle, CUBLAS_OP_T, m, n, &alpha, a.gpu, m + 1, x.gpu, -1, &beta, y.gpu, 2);
    for (int i = 0; i < n; i++) {
        float total = 0;
        for (int j = 0; j < m; j++) total += a.cpu[j + i * (m + 1)] * x.cpu[m - 1 - j];
        y.cpu[2 * i] = alpha * total + beta * y.cpu[2 * i];
    }
    expect(y.same(), "gemv turned", m);
    cublasSgeam(handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, &alpha, a.gpu, m + 1, &beta, b.gpu, n + 2, c.gpu, m);
    for (int i = 0; i < m * n; i++) c.cpu[i] = alpha * a.cpu[i % m + i / m * (m + 1)] + beta * b.cpu[i / m + i % m * (n + 2)];
    expect(c.same(), "geam", m);
    cublasSger(handle, m, n, &alpha, x.gpu, 1, y.gpu, 2, c.gpu, m);
    for (int i = 0; i < m * n; i++) c.cpu[i] += alpha * x.cpu[i % m] * y.cpu[2 * (i / m)];
    expect(c.same(), "ger", m);
    float on_gpu = 0, plain = 0, *result;
    cudaMalloc(&result, sizeof(float));
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
    cublasSdot(handle, m, x.gpu, 1, x.gpu, 1, result);
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    cublasGetVector(1, sizeof(float), result, 1, &on_gpu, 1);
    for (int i = 0; i < m; i++) plain += x.cpu[i] * x.cpu[i];
    expect(on_gpu == plain, "dot into the GPU's memory", m);
    cudaFree(result);
}

template <typename In, typename Out, typename T>
static void named_types(cudaDataType_t in, cudaDataType_t out, cublasComputeType_t calculate) {
    const int m = 9, n = 7, k = 5;
    Array<In> a(m * k, 1), b(k * n, 2);
    Array<Out> c(m * n, 3);
    const T alpha = 2, beta = 3;
    expect(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, &alpha, a.gpu, in, m, b.gpu, in, n, &beta, c.gpu, out, m, calculate,
                        CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "gemmEx succeeds", calculate);
    for (int i = 0; i < m * n; i++) {
        float total = 0;
        for (int j = 0; j < k; j++) total += float(a.cpu[i % m + j * m]) * float(b.cpu[i / m + j * n]);
        c.cpu[i] = Out(2 * total + 3 * float(c.cpu[i]));
    }
    expect(c.same(), "gemmEx", in * 100 + out);
}
template <typename T> static void named_dot(cudaDataType_t type, cudaDataType_t calculate) {
    const int n = 700;
    Array<T> x(n, 1), y(n, 4);
    double total = 0;
    T got = 0;
    for (int i = 0; i < n; i++) total += double(float(x.cpu[i])) * double(float(y.cpu[i]));
    expect(cublasDotEx(handle, n, x.gpu, type, 1, y.gpu, type, 1, &got, type, calculate) == CUBLAS_STATUS_SUCCESS && got == T(total),
           "dotEx", type);
}

int main() {
    cublasCreate(&handle);
    named_types<float, float, float>(CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
    named_types<double, double, double>(CUDA_R_64F, CUDA_R_64F, CUBLAS_COMPUTE_64F);
    named_types<__half, __half, __half>(CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F);
    named_types<__half, float, float>(CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F);
    named_types<__nv_bfloat16, __nv_bfloat16, float>(CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F_FAST_16BF);
    named_types<signed char, int, int>(CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I);
    named_dot<float>(CUDA_R_32F, CUDA_R_32F), named_dot<double>(CUDA_R_64F, CUDA_R_64F);
    named_dot<__half>(CUDA_R_16F, CUDA_R_32F), named_dot<__nv_bfloat16>(CUDA_R_16BF, CUDA_R_32F);
    for (int n : {1, 2, 255, 256, 257, 70001}) vectors_S(n, 1, 1), vectors_D(n, 1, 1), vectors_S(n, 2, -1), vectors_D(n, -2, 1);
    for (int turns = 0; turns < 4; turns++) {
        for (int beta : {0, 1}) {
            matrices_S(17, 40, 9, turns & 1, turns & 2, beta);
            matrices_D(33, 5, 20, turns & 1, turns & 2, beta);
            matrices_H(8, 12, 6, turns & 1, turns & 2, beta);
        }
    }
    more(50, 31);
    expect(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 4, 4, 4, (float*)0, (float*)0, 2, (float*)0, 4, (float*)0, (float*)0, 4) ==
           CUBLAS_STATUS_INVALID_VALUE, "a matrix with columns that overlap is refused", 4);
    cublasDestroy(handle);
    std::printf("blas: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong != 0;
}
