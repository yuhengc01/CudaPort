// How far each math function on the GPU is from the CPU's, in units of the last digit.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

// F(number, function on the GPU, function on the CPU, smallest and largest input, units allowed)
#define FLOATS(F) \
    F(0, expf, exp, -80, 80, 8) F(1, exp2f, exp2, -120, 120, 8) F(2, exp10f, __exp10, -37, 37, 8) F(3, expm1f, expm1, -20, 80, 8) \
    F(4, logf, log, 0, 1e6, 8) F(5, log2f, log2, 0, 1e6, 8) F(6, log10f, log10, 0, 1e6, 8) F(7, log1pf, log1p, -0.9, 1e6, 8) \
    F(8, sinf, sin, -3, 3, 8) F(9, cosf, cos, -1.5, 1.5, 8) F(10, tanf, tan, -1.5, 1.5, 8) F(11, asinf, asin, -1, 1, 8) \
    F(12, acosf, acos, -1, 0.9, 8) F(13, atanf, atan, -100, 100, 8) F(14, sinhf, sinh, -80, 80, 8) F(15, coshf, cosh, -80, 80, 8) \
    F(16, tanhf, tanh, -20, 20, 8) F(17, asinhf, asinh, -100, 100, 8) F(18, acoshf, acosh, 1.1, 100, 8) F(19, atanhf, atanh, -0.9, 0.9, 8) \
    F(20, cbrtf, cbrt, -1e6, 1e6, 8) F(21, erff, erf, -5, 5, 8) F(22, erfcf, erfc, -3, 9, 16) F(23, sqrtf, sqrt, 0, 1e9, 0.5)
#define DOUBLES(F) \
    F(0, exp, exp, -700, 700, 4) F(1, exp2, exp2, -1000, 1000, 4) F(2, exp10, __exp10, -300, 300, 8) F(3, expm1, expm1, -20, 700, 8) \
    F(4, log, log, 0, 1e6, 4) F(5, log2, log2, 0, 1e6, 4) F(6, log10, log10, 0, 1e6, 4) F(7, log1p, log1p, -0.9, 1e6, 8) \
    F(8, sin, sin, -1000, 1000, 4) F(9, cos, cos, -1000, 1000, 4) F(10, tan, tan, -100, 100, 8) F(11, asin, asin, -1, 1, 8) \
    F(12, acos, acos, -1, 0.9, 8) F(13, atan, atan, -100, 100, 8) F(14, sinh, sinh, -700, 700, 8) F(15, cosh, cosh, -700, 700, 8) \
    F(16, tanh, tanh, -20, 20, 8) F(17, cbrt, cbrt, -1e6, 1e6, 8) F(18, erf, erf, -5, 5, 16) F(19, erfc, erfc, -3, 26, 16) \
    F(20, sqrt, sqrt, 0, 1e9, 0.5) F(21, asinh, asinh, -2e9, 2e9, 8) F(22, acosh, acosh, 1.1, 2e9, 8) \
    F(23, atanh, atanh, -0.99, 0.99, 8) F(24, sinpi, __sinpi, -100, 100, 8) F(25, cospi, __cospi, -100, 100, 8)
#define PAIRS(F) \
    F(0, powf, pow, 0, 30, 16) F(1, atan2f, atan2, -100, 100, 8) F(2, hypotf, hypot, -1e6, 1e6, 8) F(3, fmodf, fmod, -1e4, 1e4, 0)
#define DOUBLE_PAIRS(F) \
    F(0, pow, pow, 0, 80, 8) F(1, atan2, atan2, -100, 100, 8) F(2, hypot, hypot, -1e6, 1e6, 8) F(3, fmod, fmod, -1e6, 1e6, 0) \
    F(4, fdim, fdim, 3, 1e6, 0)
#define ONE(number, gpu, cpu, low, high, allowed) case number: return gpu(x);
#define TWO(number, gpu, cpu, low, high, allowed) case number: return gpu(x, y);

__device__ float call(int which, float x) { switch (which) { FLOATS(ONE) } return 0; }
__device__ double call(int which, double x) { switch (which) { DOUBLES(ONE) } return 0; }
__device__ float call(int which, float x, float y) { switch (which) { PAIRS(TWO) } return 0; }
__device__ double call(int which, double x, double y) { switch (which) { DOUBLE_PAIRS(TWO) } return 0; }
__global__ void one_float(int which, const float* x, float* out) { const int i = blockIdx.x * 256 + threadIdx.x; out[i] = call(which, x[i]); }
__global__ void one_double(int which, const double* x, double* out) { const int i = blockIdx.x * 256 + threadIdx.x; out[i] = call(which, x[i]); }
__global__ void two_floats(int which, const float* x, const float* y, float* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = call(which, x[i], y[i]);
}
__global__ void two_doubles(int which, const double* x, const double* y, double* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = call(which, x[i], y[i]);
}

const int COUNT = 1 << 16;
int functions, bad;
unsigned long long state = 1;
double random_between(double low, double high) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const double x = low + (high - low) * ((state >> 11) / 9007199254740992.0);
    return state >> 9 & 1 || low > 0 ? x : std::ldexp(x, -int(state >> 5 & 15));  // Half of them closer to 0.
}
template <typename T, typename Cpu>
void compare(const char* name, const T* x, const T* y, const T* got, Cpu cpu, double allowed) {
    const int digits = sizeof(T) == 4 ? 23 : 52;
    double worst = 0;
    int at = 0;
    for (int i = 0; i < COUNT; ++i) {
        const double want = cpu((double)x[i], (double)y[i]);
        if (!std::isfinite((T)want) || std::fabs(want) < (sizeof(T) == 4 ? 1.2e-38 : 2.3e-308)) continue;
        const double off = std::fabs((double)got[i] - want) / std::ldexp(1.0, std::ilogb(want) - digits);
        if (!(off <= worst)) worst = off, at = i;
    }
    ++functions;
    if (worst <= allowed) return;
    ++bad;
    std::printf("%s(%.9g, %.9g) is %.17g, off by %.1f units\n", name, (double)x[at], (double)y[at], (double)got[at], worst);
}

void start(int which, const float* x, float* out) { one_float<<<COUNT / 256, 256>>>(which, x, out); }
void start(int which, const double* x, double* out) { one_double<<<COUNT / 256, 256>>>(which, x, out); }
void start(int which, const float* x, const float* y, float* out) { two_floats<<<COUNT / 256, 256>>>(which, x, y, out); }
void start(int which, const double* x, const double* y, double* out) { two_doubles<<<COUNT / 256, 256>>>(which, x, y, out); }

int main() {
    static float x[COUNT], y[COUNT], out[COUNT];
    static double dx[COUNT], dy[COUNT], dout[COUNT];
    float *gx, *gy, *gout;
    double *gdx, *gdy, *gdout;
    cudaMalloc(&gx, sizeof x), cudaMalloc(&gy, sizeof y), cudaMalloc(&gout, sizeof out);
    cudaMalloc(&gdx, sizeof dx), cudaMalloc(&gdy, sizeof dy), cudaMalloc(&gdout, sizeof dout);
#define TEST(x, y, out, arguments, cpu, name, low, high, allowed) \
    for (int i = 0; i < COUNT; ++i) x[i] = random_between(low, high), y[i] = random_between(-3, 3); \
    cudaMemcpy(g##x, x, sizeof x, cudaMemcpyHostToDevice), cudaMemcpy(g##y, y, sizeof y, cudaMemcpyHostToDevice); \
    start arguments; \
    if (cudaMemcpy(out, g##out, sizeof out, cudaMemcpyDeviceToHost)) ++bad; \
    compare(name, x, y, out, [](double a, double b) -> double { (void)b; return cpu; }, allowed);
#define FLOAT_TEST(number, gpu, cpu, low, high, allowed) TEST(x, y, out, (number, gx, gout), cpu(a), #gpu, low, high, allowed)
#define DOUBLE_TEST(number, gpu, cpu, low, high, allowed) TEST(dx, dy, dout, (number, gdx, gdout), cpu(a), #gpu, low, high, allowed)
#define PAIR_TEST(number, gpu, cpu, low, high, allowed) TEST(x, y, out, (number, gx, gy, gout), cpu(a, b), #gpu, low, high, allowed)
#define DOUBLE_PAIR_TEST(number, gpu, cpu, low, high, allowed) TEST(dx, dy, dout, (number, gdx, gdy, gdout), cpu(a, b), #gpu, low, high, allowed)
    FLOATS(FLOAT_TEST)
    DOUBLES(DOUBLE_TEST)
    PAIRS(PAIR_TEST)
    DOUBLE_PAIRS(DOUBLE_PAIR_TEST)
    std::printf("math: %d functions, %d not accurate enough, %s\n", functions, bad, cudaGetErrorString(cudaGetLastError()));
    return bad != 0;
}
