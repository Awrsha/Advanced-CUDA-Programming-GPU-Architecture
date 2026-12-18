# Writing your first CUDA kernels

This section moves from CUDA indexing to kernels, measurement, atomics, and streams. Follow the examples in order; each lesson uses concepts introduced earlier.

## Lessons

1. [CUDA basics](<01 CUDA Basics/README.md>) — thread indices and mapping work to the GPU.
2. [Kernels](<02 Kernels/README.md>) — vector addition and a first matrix multiplication.
3. [Profiling](<03 Profiling/README.md>) — timing and profiling with Nsight tools.
4. [Atomics](<04 Atomics/README.md>) — race conditions and atomic updates.
5. [Streams](<05 Streams/README.md>) — asynchronous copies, event dependencies, and overlap.

For a modern build layout with CUDA error checks and validated results, continue to [Modern CUDA Practices](<../13 Modern CUDA Practices/README.md>).

## Build a source file

The lesson files are standalone CUDA C++ demonstrations. Use the checked vector-add program in the modern examples section as a first build from the repository root:

```sh
nvcc -I "13 Modern CUDA Practices/common" "13 Modern CUDA Practices/src/vector_add.cu" -o vector_add
./vector_add
```

Some older lessons are intentionally minimal demonstrations. Check their README for dependencies and limitations before comparing timings. Never assume a benchmark result transfers to another GPU or input size.

## Useful references

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [CUDA Samples](https://github.com/NVIDIA/cuda-samples)
