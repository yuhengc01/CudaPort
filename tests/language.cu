// Ordinary CUDA C++ that is awkward to translate: each value must come out as C++ defines it.
#include <cuda_runtime.h>
#include <helper_math.h>

#define FROM_COND 9
struct __align__(16) Wide { float a; int b; };
__device__ int two(int x) { return x * 2; }
__device__ int three(int x) { return x * 3; }
/* a comment with __global__ void fake(int* x) { } and "quotes */
const char* text = "__global__ void also_fake() { <<<1,1>>>(x) }";
enum Mode { SLOW = 1, FAST = 4 };
typedef struct { int first; float3 at; } Old;
struct Node { int value; Node* next; };
const int LIMIT = 5, OTHER = 6;
constexpr float TABLE[3] = {1.0f, 2.0f, 4.0f};
template <typename T, int N> struct Array { T data[N]; __host__ __device__ T sum() const { T t = 0; for (int i = 0; i < N; i++) t += data[i]; return t; } };
template <typename T> __device__ void bump(T* p, T by) { *p += by; }
__device__ int walk(const Node* n) { int total = 0; while (n) { total += n->value; n = n->next; } return total; }
__device__ void both(int& a, float& b, const Wide& w) { a += w.b; b += w.a; }
__device__ int early(int x);
inline __device__ float x_of(float2 v) { return v.x; }
__global__ void k(int* out, Old* old, Node* nodes, Wide wide, Array<int, 3> arr, float* f, Mode mode, bool flag, char small, unsigned long long big) {
    int i = threadIdx.x;
    if (i) return;
    int local = 1; float lf = 0.5f;
    both(local, lf, wide); both(out[9], f[1], wide);
    int* p = &local; bump(p, 10); bump(out + 10, 7);
    int *q = out, n = 3, *q2 = q + 1, m = 0; for (int *s = out + 16, *e = s + 1; s < e; s++) m++;
    auto r = &out[11]; *r = n * m; if (q2 != q + 1) return;
    out[0] = two(5); out[1] = three(5); out[2] = FROM_COND; out[3] = mode == FAST; out[4] = old[1].first + (int)old[1].at.y;
    out[5] = walk(nodes); out[6] = arr.sum(); out[7] = local; out[8] = int(lf * 100.0f);
    f[0] = TABLE[2] + LIMIT; q[12] = early(4) + OTHER; out[13] = flag ? small : 0; out[14] = (int)(big >> 40); out[15] = sizeof(Wide);
    out[16] = int(x_of(make_float2(3.0f, 4.0f)) + length(make_float3(2.0f, 3.0f, 6.0f)));
}
__device__ int early(int x) { return x * x; }
#define WIDE 4
template <typename T> __device__ void rotate(T& a, T& b, T& c, T& d, T& e, T& f, const T* add, int* sum) {
    T first = a; a = b; b = c; c = d; d = e; e = f; f = first + *add; *sum += int(f);
}
struct Holder { int value; __device__ Holder(int v) : value(v) {} __device__ int take(int&& other) { return value - other; } };
__device__ float corner(const float grid[][3][WIDE], int i) { return grid[i][2][3]; }
__global__ void arrays(const float grid[][3][WIDE], int list[5], int by = 3) {
    if (threadIdx.x) return;
    int a = 1, b = 2, c = 3, d = 4, e = 5, f = 6;
    rotate(a, b, c, d, e, f, list + 4, list);
    list[1] = a * 100000 + b * 10000 + c * 1000 + d * 100 + e * 10 + f;
    list[2] = int(grid[1][2][3] + corner(grid, 0));
    list[3] = Holder(10).take(by + 1);
}
int main() {
    float (*grid)[3][WIDE], numbers[24]; int *gpu_list, list[5] = {1, 0, 0, 0, 6}; cudaMalloc(&grid, 96); cudaMalloc(&gpu_list, 20);
    for (int i = 0; i < 24; i++) numbers[i] = i;
    cudaMemcpy(grid, numbers, 96, cudaMemcpyHostToDevice); cudaMemcpy(gpu_list, list, 20, cudaMemcpyHostToDevice);
    arrays<<<1, 4>>>(grid, gpu_list); cudaMemcpy(list, gpu_list, 20, cudaMemcpyDeviceToHost);
    int *out, got[17]; Old *old, o[2] = {{0, {0, 0, 0}}, {7, make_float3(1, 20, 3)}}; Node *nodes; float *f, gf[2];
    cudaMalloc(&out, sizeof got); cudaMemset(out, 0, sizeof got);
    cudaMalloc(&old, sizeof o); cudaMemcpy(old, o, sizeof o, cudaMemcpyHostToDevice);
    cudaMalloc(&nodes, 3 * sizeof(Node)); cudaMalloc(&f, 8); cudaMemset(f, 0, 8);
    Node h[3] = {{1, nodes + 2}, {100, nullptr}, {30, nodes + 1}}; cudaMemcpy(nodes, h, sizeof h, cudaMemcpyHostToDevice);
    k<<<1, 8>>>(out, old, nodes, Wide{1.5f, 40}, Array<int, 3>{{1, 2, 3}}, f, FAST, true, -5, 3ull << 41);
    cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost); cudaMemcpy(gf, f, 8, cudaMemcpyDeviceToHost);
    int want[17] = {10, 15, 9, 1, 27, 131, 6, 51, 200, 40, 7, 3, 22, -5, 6, 16, 10}, wrong = 0;
    for (int i = 0; i < 17; i++) if (got[i] != want[i]) printf("out[%d] = %d, expected %d\n", i, got[i], want[i]), wrong++;
    if (gf[0] != 9.0f || gf[1] != 1.5f) printf("f = %g %g\n", gf[0], gf[1]), wrong++;
    if (list[0] != 8 || list[1] != 234567 || list[2] != 34 || list[3] != 6) printf("arrays = %d %d %d %d\n", list[0], list[1], list[2], list[3]), wrong++;
    printf("language: %d wrong, %s\n", wrong, cudaGetErrorString(cudaGetLastError()));
    return wrong;
}
