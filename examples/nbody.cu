// A small science program: stars pulling on each other with gravity.
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

struct Star {
    float x, y, z, mass;
};
struct Pull {
    float x, y, z;
};
const float SOFTENING = 0.01f;  // Keeps the force finite when two stars nearly touch.

__host__ __device__ Pull pull_between(Star me, Star other) {
    float dx = other.x - me.x, dy = other.y - me.y, dz = other.z - me.z;
    float distance2 = dx * dx + dy * dy + dz * dz + SOFTENING;
    float strength = other.mass / (distance2 * sqrtf(distance2));
    Pull pull = {dx * strength, dy * strength, dz * strength};
    return pull;
}

__global__ void gravity(const Star* stars, Pull* pulls, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Pull total = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j < count; ++j) {
        Pull pull = pull_between(stars[i], stars[j]);
        total.x += pull.x;
        total.y += pull.y;
        total.z += pull.z;
    }
    pulls[i] = total;
}

int main() {
    const int count = 8192;
    std::vector<Star> stars(count);
    unsigned int seed = 1;
    auto random = [&] { return (seed = seed * 1664525u + 1013904223u) / 4294967296.0f * 2 - 1; };
    for (Star& star : stars) star = {random(), random(), random(), (random() + 1.5f) / count};

    Star* gpu_stars;
    Pull* gpu_pulls;
    std::vector<Pull> pulls(count);
    cudaMalloc(&gpu_stars, count * sizeof(Star));
    cudaMalloc(&gpu_pulls, count * sizeof(Pull));
    cudaMemcpy(gpu_stars, stars.data(), count * sizeof(Star), cudaMemcpyHostToDevice);
    auto setup = std::chrono::steady_clock::now();
    gravity<<<1, 1>>>(gpu_stars, gpu_pulls, 0);  // No stars: the Mac prepares a kernel the first time it is used.
    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();
    gravity<<<(count + 255) / 256, 256>>>(gpu_stars, gpu_pulls, count);
    cudaMemcpy(pulls.data(), gpu_pulls, count * sizeof(Pull), cudaMemcpyDeviceToHost);
    auto middle = std::chrono::steady_clock::now();
    cudaFree(gpu_stars);
    cudaFree(gpu_pulls);

    // Check against the CPU, which adds up in double precision.
    double worst = 0;
    for (int i = 0; i < count; ++i) {
        double x = 0, y = 0, z = 0;
        for (int j = 0; j < count; ++j) {
            Pull pull = pull_between(stars[i], stars[j]);
            x += pull.x, y += pull.y, z += pull.z;
        }
        double off = std::sqrt((x - pulls[i].x) * (x - pulls[i].x) + (y - pulls[i].y) * (y - pulls[i].y) +
                               (z - pulls[i].z) * (z - pulls[i].z));
        worst = std::fmax(worst, off / std::sqrt(x * x + y * y + z * z));
    }
    auto end = std::chrono::steady_clock::now();
    auto ms = [](auto time) { return std::chrono::duration<double, std::milli>(time).count(); };
    const cudaError_t error = cudaGetLastError();
    std::printf("nbody: %d stars, largest error %.1e of the pull, GPU %.0f ms (after %.0f ms of setup), "
                "one CPU core %.0f ms, %s\n",
                count, worst, ms(middle - start), ms(start - setup), ms(end - middle), cudaGetErrorString(error));
    return !(worst < 1e-4) || error;
}
