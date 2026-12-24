// CUDA C++ as real programs write it: types and words behind macros, casts, pointers that are set later, [=] lambdas.
#include <cuda_runtime.h>
#include <thrust/transform.h>
#include <cstdint>
#define REAL float
#define HD __host__ __device__
#define BOTH HD __forceinline__
enum { WIDTH = 4, HEIGHT = 2 };
enum class Shape : int { ROUND, FLAT = 7 };
typedef struct Pair_ { REAL a, b; } Pair, *PairPointer;
typedef int Row[WIDTH];
constexpr int COUNT(WIDTH * HEIGHT);
constexpr int half_up(int n) { return (n + 1) / 2; }
static __device__ int first_one = 3, second_one = 4;
BOTH REAL area(REAL r) { return r * r * M_PI; }
__device__ int put(const int *__restrict__ from, volatile int *to, int i) { to[i] = from[i]; return to[i]; }
__device__ void add_to(int& sum, const int value) { sum += value; }
struct Copied { int v; HD Copied(int v) : v(v) {} HD Copied(const Copied& other) : v(other.v + 1) {} };
struct Total { int sum; HD Total& operator+=(int x) { sum += x; return *this; } HD int& get() { int& same = sum; same += 0; return sum; } };
template <typename T, int N, int M> __device__ T area(T x) {
    const T product = N * M;
    return N < M ? product * x : product;
}
#define EXTRA
#if defined(__cplusplus)
extern "C"
#endif
int only_declared(int x);
#ifdef __CUDACC__
__device__
#endif
inline int split_up(int a
#ifdef __CUDACC__
                    , int b
#endif
                    ) { return max((unsigned char)a, b); }
template <typename T> struct Four { T a, b, c, d; };
template <> struct Four<char> { int all; };
namespace {
__global__ void dialect(REAL *__restrict__ out, const REAL *in, Row *rows, std::size_t n
#ifdef EXTRA
                        , struct Pair_ *last
#else
                        , this_is_not_there
#endif
                        ) {
    __shared__ int block[COUNT];
    __shared__ Pair pairs[WIDTH];
    const std::uint32_t i = threadIdx.x;
    if (i >= n) return;
    int *cell, *start;
    const REAL *x = 0;
    cell = block + i;
    start = &block[0];
    x = in + i;
    *cell = i;
    int *bits = (int*)&pairs[i % WIDTH];
    if (i < WIDTH) { bits[0] = 0x40000000; *(float*)(bits + 1) = 3.0f; }  // 2 and 3.
    __syncthreads();
    if (i == 0) add_to(block[0], 100);
    __syncthreads();
    if (i == 0) {
        Total total = {0};
        (total += 3) += 4;
        Pair mine;
        memcpy(&mine, pairs, sizeof(mine));
        using Mine = Four<int>;
        int numbers[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const Four<int>* fours = reinterpret_cast<const Four<int>*>(numbers);
        last->a = mine.a + total.get() + (((Mine*)numbers)[1].b - fours[1].b) + split_up(0, 0) + area<int, 0, 5>(7);
        last->b = NULL == last ? 0 : 1;
    }
    static constexpr float quarter = 3.14159265358979 / 4;
    const Pair pair = pairs[i % WIDTH];
    out[i] = *x + area(1) + quarter + pair.a * pair.b + *cell + start[1];
    Copied one(5), two(one);
    int from[COUNT] = {0, 1, 2, 3, 4, 5, 6, 7}, to[COUNT];
    rows[i / WIDTH][i % WIDTH] = first_one * 1000 + second_one * 100 + int(Shape::FLAT) * 10 + half_up(3) + two.v
                                 + put(from, to, std::min(int(i), 3)) + reinterpret_cast<const int*>(in)[0];
}
__global__ void through_list(float* const* lists, float* more[], int count) {
    if (threadIdx.x < count) more[1][threadIdx.x] = lists[0][threadIdx.x] * 2 + lists[1][threadIdx.x];
}
}  // namespace
int main() {
    float *in, *out, *scaled, numbers[COUNT] = {0, 1, 2, 3, 4, 5, 6, 7}, got[COUNT], more[COUNT];
    Row *rows, cells[HEIGHT];
    cudaMalloc(&in, sizeof numbers); cudaMalloc(&out, sizeof got); cudaMalloc(&scaled, sizeof more); cudaMalloc(&rows, sizeof cells);
    cudaMemcpy(in, numbers, sizeof numbers, cudaMemcpyHostToDevice);
    Pair *last, end;
    cudaMalloc(&last, sizeof end);
#define LAUNCH(kernel, count, ...) \
    kernel \
        <<<1, count>>>(__VA_ARGS__)
    dim3 threads(1);
    threads = make_uint3(COUNT, 1, 1);
    LAUNCH(dialect, threads, out, in, rows, COUNT, last);
    cudaMemcpy(&end, last, sizeof end, cudaMemcpyDeviceToHost);
    float *lists[] = {in, out}, **gpu_lists, before[COUNT], after[COUNT];
    cudaMemcpy(before, out, sizeof before, cudaMemcpyDeviceToHost);
    cudaMalloc(&gpu_lists, sizeof lists);
    cudaMemcpy(gpu_lists, lists, sizeof lists, cudaMemcpyHostToDevice);
    through_list<<<1, COUNT>>>(gpu_lists, gpu_lists, COUNT);
    cudaMemcpy(after, out, sizeof after, cudaMemcpyDeviceToHost);
    cudaMemcpy(out, before, sizeof before, cudaMemcpyHostToDevice);
    float scale = 3, shift = 1;
    thrust::transform(thrust::device, in, in + COUNT, scaled, [=] __device__(float v) { float w = v * scale; return w + shift; });
    cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost);
    cudaMemcpy(more, scaled, sizeof more, cudaMemcpyDeviceToHost);
    cudaMemcpy(cells, rows, sizeof cells, cudaMemcpyDeviceToHost);
    int wrong = end.a != 9 || end.b != 1;
    for (int i = 0; i < COUNT; i++) {
        wrong += after[i] != numbers[i] * 2 + before[i];
        const float want = i + 3.14159265f * 1.25f + 6 + (i ? i : 100) + 1;
        const int cell = 3478 + min(i, 3), found = cells[i / WIDTH][i % WIDTH];
        if (fabsf(got[i] - want) > 1e-4f || found != cell || more[i] != i * 3 + 1)
            printf("%d: %g %d %g, expected %g %d %d\n", i, got[i], found, more[i], want, cell, i * 3 + 1), wrong++;
    }
    printf("dialect: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong;
}
