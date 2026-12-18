# GPU software ecosystem

This section introduces the tools that commonly sit around GPU kernels. It is a map of the ecosystem, not a benchmark: performance depends on the operation, hardware, software versions, and workload.

## Pick a layer

| Tool | What it is useful for | Examples in this repository |
|---|---|---|
| CUDA C++ | Fine-grained control over NVIDIA GPU kernels and memory | [Kernel lessons](<../05 Writing your First Kernels/README.md>) |
| cuBLAS and cuDNN | Optimized dense linear algebra and neural-network operations | [CUDA APIs](<../06 CUDA APIs/README.md>) |
| PyTorch | Tensor operations, automatic differentiation, and model training | [MNIST project](<../10 Final Project/README.md>) |
| torch.export and ExecuTorch | Exporting PyTorch programs and deploying them to edge devices | [Graph export](<Topic Examples/torch_export.py>) · [ExecuTorch guide](<Topic Examples/ExecuTorch.md>) |
| Triton | Writing GPU kernels with Python and a blocked programming model | [Triton examples](<../08 Triton/README.md>) |
| PyTorch C++/CUDA extensions | Integrating a custom C++ or CUDA operation with PyTorch | [Extension example](<../09 PyTorch Extensions/README.md>) |
| Nsight Systems and Nsight Compute | Finding application-level and kernel-level performance limits | [Profiling guide](<../05 Writing your First Kernels/03 Profiling/README.md>) |

CUDA is specific to NVIDIA GPUs. Other hardware ecosystems include AMD ROCm and Apple's Metal and MLX; their APIs, supported hardware, and compatibility requirements differ. Pick a runtime that matches the hardware and deployment target.

## A practical workflow

1. Build a clear reference implementation and check its output.
2. Use a vendor library when it already provides the operation you need.
3. Profile the application to find where time is spent.
4. Write a custom CUDA or Triton kernel when profiling shows that a specialized implementation is useful.
5. Recheck correctness and measure on the target GPU after each change.

Framework feature lists and product names change quickly. For current installation instructions and supported devices, use the [CUDA documentation](https://docs.nvidia.com/cuda/), [PyTorch installation selector](https://pytorch.org/get-started/locally/), [Triton documentation](https://triton-lang.org/main/index.html), and [ROCm documentation](https://rocm.docs.amd.com/).
