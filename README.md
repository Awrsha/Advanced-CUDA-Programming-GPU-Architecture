# Advanced CUDA Programming & GPU Architecture

[![Latest commit](https://img.shields.io/github/last-commit/Awrsha/Advanced-CUDA-Programming-GPU-Architecture)](https://github.com/Awrsha/Advanced-CUDA-Programming-GPU-Architecture/commits/master)
[![GitHub stars](https://img.shields.io/github/stars/Awrsha/Advanced-CUDA-Programming-GPU-Architecture?style=social)](https://github.com/Awrsha/Advanced-CUDA-Programming-GPU-Architecture/stargazers)

A hands-on learning path for GPU architecture, CUDA C++, performance analysis, Triton, and PyTorch extensions. The repository combines short notes with runnable examples, so you can move from a first kernel to profiling and optimization.

## Start here

1. Read the [GPU overview](<04 Gentle Intro to GPUs/README.md>) and [setup guide](<02 Setup/README.md>).
2. Work through [your first CUDA kernels](<05 Writing your First Kernels/README.md>).
3. Use the new [modern CUDA examples](<13 Modern CUDA Practices/README.md>) for checked builds, correctness checks, and CUDA-event timing.
4. Continue with [profiling](<05 Writing your First Kernels/03 Profiling/README.md>), [matrix multiplication](<07 Faster Matmul/README.md>), and [CUDA libraries](<06 CUDA APIs/README.md>).
5. Compare approaches with [Triton](<08 Triton/README.md>) and [PyTorch extensions](<09 PyTorch Extensions/README.md>), then explore the [MNIST capstone](<10 Final Project/README.md>).

## Course map

| Stage | Topics | Start here |
|---|---|---|
| 1. Orientation | GPU architecture, CUDA ecosystem, environment setup | [GPU overview](<04 Gentle Intro to GPUs/README.md>) · [Ecosystem](<01 Deep Learning Ecosystem/README.md>) · [Setup](<02 Setup/README.md>) |
| 2. Foundations | C/C++ review, indexing, memory, kernels | [Language review](<03 C C++ Python R and Mojo review/README.md>) · [First kernels](<05 Writing your First Kernels/README.md>) |
| 3. Correctness | Atomics, streams, asynchronous copies, error handling | [Atomics](<05 Writing your First Kernels/04 Atomics/README.md>) · [Streams](<05 Writing your First Kernels/05 Streams/README.md>) |
| 4. Performance | Nsight Systems, Nsight Compute, tiled GEMM, CUDA libraries | [Profiling](<05 Writing your First Kernels/03 Profiling/README.md>) · [Faster matmul](<07 Faster Matmul/README.md>) · [CUDA APIs](<06 CUDA APIs/README.md>) |
| 5. Higher-level tools | Triton, PyTorch C++/CUDA extensions | [Triton](<08 Triton/README.md>) · [Extensions](<09 PyTorch Extensions/README.md>) |
| 6. Projects | MNIST MLP, additional topics | [Final project](<10 Final Project/README.md>) · [Extras](<11 Extras/README.md>) · [Quantum](<12 Quantum/>) |

## Requirements

- An NVIDIA GPU and a compatible NVIDIA driver for running GPU examples.
- CUDA Toolkit for compiling the CUDA C++ examples with <code>nvcc</code>.
- A C++ compiler supported by the installed toolkit.
- Python and a CUDA-enabled PyTorch build for the Triton, extension, and PyTorch examples.
- CMake 3.24 or newer for the [modern CUDA examples](<13 Modern CUDA Practices/README.md>).

CUDA versions and supported GPU architectures change over time. Install a toolkit and driver combination supported by your GPU and operating system; use NVIDIA's [CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) and [CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/) instead of relying on a version number copied into an old course note. The examples are educational and may need architecture or dependency adjustments for a particular machine.

## Compile a first example

From the repository root, compile and run the checked vector-add example:

```sh
nvcc -I "13 Modern CUDA Practices/common" "13 Modern CUDA Practices/src/vector_add.cu" -o vector_add
./vector_add
```

In PowerShell, use <code>-o vector_add.exe</code> and run <code>.\vector_add.exe</code>.

For a checked CMake build with CUDA-event benchmarking, follow the [modern examples guide](<13 Modern CUDA Practices/README.md>).

## Repository layout

```text
01  Deep Learning ecosystem and tools
02  CUDA installation and environment setup
03  C, C++, Python, R, and Mojo reviews
04  GPU architecture fundamentals
05  CUDA kernels, profiling, atomics, and streams
06  cuBLAS, cuDNN, and optional CUDA libraries
07  Matrix multiplication optimization
08  Triton kernels
09  PyTorch C++/CUDA extension
10  MNIST CUDA capstone
11  Additional GPU architecture notes
12  Quantum computing notes
13  Modern, buildable CUDA examples
```

## Learning and contributing

Start with correctness, then profile the whole application before optimizing an individual kernel. Timings depend on the GPU, driver, toolkit, compiler flags, and workload, so examples report measurements from the current machine rather than promising a fixed speedup.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the example conventions and ways to improve the course. Please include the GPU model, driver, toolkit, and exact command when reporting a build or runtime issue.

## Reference documentation

- [CUDA Toolkit documentation](https://docs.nvidia.com/cuda/)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [Nsight Systems](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/)
- [PyTorch C++ and CUDA extensions](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
