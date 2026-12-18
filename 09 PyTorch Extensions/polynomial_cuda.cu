#include <algorithm>
#include <cstdint>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

template <typename scalar_t>
__global__ void polynomial_activation_kernel(
    const scalar_t* input,
    scalar_t* output,
    int64_t numel) {
    const int64_t start =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride =
        static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t index = start; index < numel; index += stride) {
        const scalar_t value = input[index];
        output[index] = value * value + value + static_cast<scalar_t>(1);
    }
}

}  // namespace

torch::Tensor polynomial_activation_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "polynomial_activation expects a CUDA tensor");
    TORCH_CHECK(
        x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble,
        "polynomial_activation supports float32 and float64 tensors");

    const c10::cuda::CUDAGuard device_guard(x.device());
    const auto input = x.contiguous();
    auto output = torch::empty_like(input);
    const int64_t numel = input.numel();
    if (numel == 0) {
        return output;
    }

    constexpr int threads = 256;
    constexpr int max_blocks = 65535;
    const int64_t requested_blocks =
        numel / threads + (numel % threads != 0);
    const int blocks =
        static_cast<int>(std::min<int64_t>(requested_blocks, max_blocks));

    AT_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "polynomial_activation_cuda", [&] {
            polynomial_activation_kernel<scalar_t>
                <<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
                    input.data_ptr<scalar_t>(),
                    output.data_ptr<scalar_t>(),
                    numel);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def(
        "polynomial_activation",
        &polynomial_activation_cuda,
        "Compute x*x + x + 1 on a CUDA tensor");
}
