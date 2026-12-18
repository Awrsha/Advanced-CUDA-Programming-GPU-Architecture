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

__global__ void vector_add(
    const float* a,
    const float* b,
    float* c,
    int num_elements) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements) {
        c[index] = a[index] + b[index];
    }
}

int main() {
    constexpr int num_elements = 50000;
    constexpr int threads_per_block = 256;
    const std::size_t bytes = num_elements * sizeof(float);
    const int blocks =
        (num_elements + threads_per_block - 1) / threads_per_block;

    float* host_a = nullptr;
    float* host_b = nullptr;
    float* host_c = nullptr;
    float* device_a = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    cudaStream_t stream_a{};
    cudaStream_t stream_b{};
    cudaEvent_t b_copy_complete{};

    CUDA_CHECK(cudaMallocHost(&host_a, bytes));
    CUDA_CHECK(cudaMallocHost(&host_b, bytes));
    CUDA_CHECK(cudaMallocHost(&host_c, bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_a), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_b), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_c), bytes));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&b_copy_complete, cudaEventDisableTiming));

    for (int i = 0; i < num_elements; ++i) {
        host_a[i] = static_cast<float>(i) * 0.25f;
        host_b[i] = static_cast<float>(i) * 0.5f;
    }

    // The two input copies can be queued independently.
    CUDA_CHECK(cudaMemcpyAsync(
        device_a, host_a, bytes, cudaMemcpyHostToDevice, stream_a));
    CUDA_CHECK(cudaMemcpyAsync(
        device_b, host_b, bytes, cudaMemcpyHostToDevice, stream_b));

    // The kernel consumes both inputs, so stream_a waits for stream_b's copy.
    CUDA_CHECK(cudaEventRecord(b_copy_complete, stream_b));
    CUDA_CHECK(cudaStreamWaitEvent(stream_a, b_copy_complete, 0));
    vector_add<<<blocks, threads_per_block, 0, stream_a>>>(
        device_a, device_b, device_c, num_elements);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(
        host_c, device_c, bytes, cudaMemcpyDeviceToHost, stream_a));
    CUDA_CHECK(cudaStreamSynchronize(stream_a));

    bool correct = true;
    for (int i = 0; i < num_elements; ++i) {
        const float expected = host_a[i] + host_b[i];
        if (std::fabs(host_c[i] - expected) > 1.0e-6f) {
            std::fprintf(stderr, "mismatch at %d: expected %f, got %f\n",
                         i, expected, host_c[i]);
            correct = false;
            break;
        }
    }
    std::printf("Vector addition: %s\n", correct ? "passed" : "failed");

    CUDA_CHECK(cudaEventDestroy(b_copy_complete));
    CUDA_CHECK(cudaStreamDestroy(stream_a));
    CUDA_CHECK(cudaStreamDestroy(stream_b));
    CUDA_CHECK(cudaFree(device_a));
    CUDA_CHECK(cudaFree(device_b));
    CUDA_CHECK(cudaFree(device_c));
    CUDA_CHECK(cudaFreeHost(host_a));
    CUDA_CHECK(cudaFreeHost(host_b));
    CUDA_CHECK(cudaFreeHost(host_c));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
