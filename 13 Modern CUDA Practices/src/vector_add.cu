#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_check.cuh"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kBenchmarkIterations = 100;

__global__ void vector_add(
    const float* a,
    const float* b,
    float* c,
    std::size_t num_elements) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        c[index] = a[index] + b[index];
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t num_elements =
        cuda_examples::parse_element_count(argc, argv, 1u << 20);
    if (num_elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        std::fprintf(stderr, "requested vector is too large\n");
        return EXIT_FAILURE;
    }

    const std::size_t bytes = num_elements * sizeof(float);
    const std::size_t block_count =
        cuda_examples::ceil_div(num_elements, kThreadsPerBlock);
    if (block_count > static_cast<std::size_t>(
                          std::numeric_limits<int>::max())) {
        std::fprintf(stderr, "requested vector needs too many CUDA blocks\n");
        return EXIT_FAILURE;
    }

    std::vector<float> host_a(num_elements);
    std::vector<float> host_b(num_elements);
    std::vector<float> expected(num_elements);
    std::vector<float> actual(num_elements);
    for (std::size_t i = 0; i < num_elements; ++i) {
        host_a[i] = static_cast<float>((i % 251) + 1) / 251.0f;
        host_b[i] = static_cast<float>((i % 127) + 1) / 127.0f;
        expected[i] = host_a[i] + host_b[i];
    }

    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_a), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_b), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_c), bytes));
    CUDA_CHECK(cudaMemcpy(
        device_a, host_a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        device_b, host_b.data(), bytes, cudaMemcpyHostToDevice));

    const int blocks = static_cast<int>(block_count);
    vector_add<<<blocks, kThreadsPerBlock>>>(device_a, device_b, device_c,
                                             num_elements);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start{};
    cudaEvent_t stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int iteration = 0; iteration < kBenchmarkIterations; ++iteration) {
        vector_add<<<blocks, kThreadsPerBlock>>>(
            device_a, device_b, device_c, num_elements);
        CUDA_CHECK_LAST();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    const double average_ms = elapsed_ms / kBenchmarkIterations;

    CUDA_CHECK(cudaMemcpy(
        actual.data(), device_c, bytes, cudaMemcpyDeviceToHost));
    bool correct = true;
    for (std::size_t i = 0; i < num_elements; ++i) {
        if (std::fabs(actual[i] - expected[i]) > 1.0e-6f) {
            std::fprintf(stderr,
                         "mismatch at %zu: expected %.8f, got %.8f\n",
                         i, expected[i], actual[i]);
            correct = false;
            break;
        }
    }

    const double bytes_per_iteration = 3.0 * static_cast<double>(bytes);
    const double effective_gb_per_second =
        bytes_per_iteration / average_ms * 1.0e-6;
    std::printf("elements: %zu\n", num_elements);
    std::printf("kernel average: %.4f ms (%d iterations)\n",
                average_ms, kBenchmarkIterations);
    std::printf("effective bandwidth: %.2f GB/s\n",
                effective_gb_per_second);
    std::printf("result: %s\n", correct ? "passed" : "failed");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
