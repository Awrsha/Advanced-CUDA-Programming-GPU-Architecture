#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

#include <cuda_runtime.h>

#include "cuda_check.cuh"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kElementsPerBlock = 2 * kThreadsPerBlock;
constexpr int kBenchmarkIterations = 100;

__global__ void reduce_blocks(
    const float* input,
    float* partial_sums,
    std::size_t num_elements) {
    __shared__ float shared[kThreadsPerBlock];

    const unsigned int thread = threadIdx.x;
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * kElementsPerBlock + thread;
    const std::size_t second = first + kThreadsPerBlock;
    float sum = 0.0f;
    if (first < num_elements) {
        sum += input[first];
    }
    if (second < num_elements) {
        sum += input[second];
    }
    shared[thread] = sum;
    __syncthreads();

    for (unsigned int stride = kThreadsPerBlock / 2; stride > 32; stride >>= 1) {
        if (thread < stride) {
            shared[thread] += shared[thread + stride];
        }
        __syncthreads();
    }

    if (thread < 32) {
        float value = shared[thread] + shared[thread + 32];
        value += __shfl_down_sync(0xffffffff, value, 16);
        value += __shfl_down_sync(0xffffffff, value, 8);
        value += __shfl_down_sync(0xffffffff, value, 4);
        value += __shfl_down_sync(0xffffffff, value, 2);
        value += __shfl_down_sync(0xffffffff, value, 1);
        if (thread == 0) {
            partial_sums[blockIdx.x] = value;
        }
    }
}

float* launch_reduction(
    const float* input,
    std::size_t num_elements,
    float* partial_a,
    float* partial_b) {
    const float* current_input = input;
    std::size_t current_count = num_elements;
    float* output = partial_a;

    while (true) {
        const std::size_t blocks =
            cuda_examples::ceil_div(current_count, kElementsPerBlock);
        reduce_blocks<<<static_cast<unsigned int>(blocks), kThreadsPerBlock>>>(
            current_input, output, current_count);
        CUDA_CHECK_LAST();

        current_count = blocks;
        if (current_count == 1) {
            return output;
        }
        current_input = output;
        output = output == partial_a ? partial_b : partial_a;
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
    const std::size_t max_partial_count =
        cuda_examples::ceil_div(num_elements, kElementsPerBlock);
    if (max_partial_count >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        std::fprintf(stderr, "requested vector needs too many CUDA blocks\n");
        return EXIT_FAILURE;
    }

    std::vector<float> host_input(num_elements);
    for (std::size_t i = 0; i < num_elements; ++i) {
        host_input[i] = static_cast<float>(i % 17) / 17.0f;
    }
    const double expected =
        std::accumulate(host_input.begin(), host_input.end(), 0.0);

    float* device_input = nullptr;
    float* partial_a = nullptr;
    float* partial_b = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_input), bytes));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&partial_a),
        max_partial_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&partial_b),
        max_partial_count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(
        device_input, host_input.data(), bytes, cudaMemcpyHostToDevice));

    float* result = launch_reduction(
        device_input, num_elements, partial_a, partial_b);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start{};
    cudaEvent_t stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int iteration = 0; iteration < kBenchmarkIterations; ++iteration) {
        result = launch_reduction(
            device_input, num_elements, partial_a, partial_b);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    const double average_ms = elapsed_ms / kBenchmarkIterations;
    float actual = 0.0f;
    CUDA_CHECK(cudaMemcpy(
        &actual, result, sizeof(float), cudaMemcpyDeviceToHost));

    const double tolerance = std::max(1.0e-5, std::abs(expected) * 2.0e-6);
    const bool correct =
        std::abs(static_cast<double>(actual) - expected) <= tolerance;
    std::printf("elements: %zu\n", num_elements);
    std::printf("reference sum: %.9f\n", expected);
    std::printf("CUDA sum: %.9f\n", actual);
    std::printf("kernel average: %.4f ms (%d iterations)\n",
                average_ms, kBenchmarkIterations);
    std::printf("result: %s\n", correct ? "passed" : "failed");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(partial_a));
    CUDA_CHECK(cudaFree(partial_b));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
