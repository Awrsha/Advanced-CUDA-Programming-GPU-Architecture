#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        const cudaError_t status = (call);                                 \
        if (status != cudaSuccess) {                                       \
            std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__,      \
                         __LINE__, #call, cudaGetErrorString(status));      \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

__global__ void multiply_by_two(float* data, int num_elements) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        data[index] *= 2.0f;
    }
}

__global__ void add_one(float* data, int num_elements) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        data[index] += 1.0f;
    }
}

int main() {
    constexpr int num_elements = 1'000'000;
    constexpr int threads_per_block = 256;
    const std::size_t bytes = num_elements * sizeof(float);
    const int blocks =
        (num_elements + threads_per_block - 1) / threads_per_block;

    float* host_data = nullptr;
    float* device_data = nullptr;
    cudaStream_t producer_stream{};
    cudaStream_t consumer_stream{};
    cudaEvent_t producer_complete{};

    CUDA_CHECK(cudaMallocHost(&host_data, bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_data), bytes));
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &producer_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &consumer_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(
        &producer_complete, cudaEventDisableTiming));

    for (int i = 0; i < num_elements; ++i) {
        host_data[i] = static_cast<float>(i);
    }

    CUDA_CHECK(cudaMemcpyAsync(
        device_data, host_data, bytes, cudaMemcpyHostToDevice, producer_stream));
    multiply_by_two<<<blocks, threads_per_block, 0, producer_stream>>>(
        device_data, num_elements);
    CUDA_CHECK(cudaGetLastError());

    // The second stream must wait before it reads the first kernel's output.
    CUDA_CHECK(cudaEventRecord(producer_complete, producer_stream));
    CUDA_CHECK(cudaStreamWaitEvent(consumer_stream, producer_complete, 0));
    add_one<<<blocks, threads_per_block, 0, consumer_stream>>>(
        device_data, num_elements);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(
        host_data, device_data, bytes, cudaMemcpyDeviceToHost, consumer_stream));
    CUDA_CHECK(cudaStreamSynchronize(consumer_stream));

    bool correct = true;
    for (int i = 0; i < num_elements; ++i) {
        const float expected = static_cast<float>(i) * 2.0f + 1.0f;
        if (std::fabs(host_data[i] - expected) > 1.0e-5f) {
            std::fprintf(stderr, "mismatch at %d: expected %f, got %f\n",
                         i, expected, host_data[i]);
            correct = false;
            break;
        }
    }
    std::printf("Cross-stream dependency: %s\n",
                correct ? "passed" : "failed");

    CUDA_CHECK(cudaEventDestroy(producer_complete));
    CUDA_CHECK(cudaStreamDestroy(producer_stream));
    CUDA_CHECK(cudaStreamDestroy(consumer_stream));
    CUDA_CHECK(cudaFree(device_data));
    CUDA_CHECK(cudaFreeHost(host_data));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
