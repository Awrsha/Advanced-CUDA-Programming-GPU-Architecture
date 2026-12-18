# Faster matrix multiplication

This lesson follows the path from a simple GEMM to tiled memory access, block tiling, vectorized loads, and library implementations. Read the notes with the CUDA sources in [Profiling](<../05 Writing your First Kernels/03 Profiling/README.md>) and the cuBLAS examples in [CUDA APIs](<../06 CUDA APIs/01 CUBLAS/README.md>).

## Optimization path

1. Establish a correct reference and record the full workload: dimensions, data type, layout, and device.
2. Inspect coalescing and reuse. Tiling can reduce repeated global-memory traffic.
3. Measure the kernel and the whole application separately.
4. Check register and shared-memory use before changing block sizes.
5. Compare against cuBLAS or CUTLASS for the same shapes and precision.

The included unrolling example is a focused compiler experiment, not a universal optimization recipe. Unrolling can increase code size and register pressure, so inspect generated code and measure before keeping it.

## Row-major matrices and cuBLAS

The traditional cuBLAS GEMM interface uses column-major matrices. A row-major matrix can often be used without physically transposing it by viewing its bytes as the column-major representation of its transpose and swapping operand order.

For row-major <code>A[M,K]</code>, <code>B[K,N]</code>, and <code>C[M,N]</code>, the identity <code>Cᵀ = BᵀAᵀ</code> lets a cuBLAS call compute the transposed output in-place in the same row-major storage. One common SGEMM setup is <code>m=N</code>, <code>n=M</code>, <code>k=K</code>, with <code>B</code> first, <code>A</code> second, and leading dimensions <code>N</code>, <code>K</code>, and <code>N</code>. Verify the transpose flags and dimensions for the exact operation; batched, transposed, and cuBLASLt calls have their own layout parameters.

For a maintained layout reference, see [cuBLAS GEMM documentation](https://docs.nvidia.com/cuda/cublas/#cublasgemm), [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/), and [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass).

## Occupancy and timing

Occupancy is the ratio of active warps on an SM to the hardware maximum. It is one constraint among several; maximizing occupancy alone does not guarantee the fastest kernel. Inspect resource use and profile the actual workload with Nsight Compute.

Use CUDA events for kernel timing. Host wall-clock timing around an asynchronous launch measures launch latency unless the device is synchronized, and synchronizing every launch changes the workload. Keep allocations and transfers outside a kernel-only measurement unless those costs are part of the target workload.

## Further reading

- [Simon Boehm: CUDA matrix multiplication](https://siboehm.com/articles/22/CUDA-MMM)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [NVIDIA matrix multiplication performance guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/)
