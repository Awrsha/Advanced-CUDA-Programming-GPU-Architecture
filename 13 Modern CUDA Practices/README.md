# Modern CUDA practices

These examples provide a buildable starting point for CUDA work. They add explicit CUDA error reporting, arbitrary positive input sizes, correctness checks, and device-side timing to the ideas introduced in the first-kernel lessons.

## What is included

| Program | Idea | Measurement |
|---|---|---|
| <code>cuda_vector_add</code> | Bounds-safe vector kernel, host reference, and error checks | CUDA-event kernel time and estimated effective bandwidth |
| <code>cuda_reduction</code> | Multi-pass sum reduction using shared memory and warp shuffles | CUDA-event time across the reduction passes |

The timings are kernel-only: memory allocation and host/device copies happen outside the measured interval. The bandwidth number for vector addition estimates three float memory operations per element and should be treated as an effective rate, not a hardware specification.

## Build

Requirements: CMake 3.24+, a CUDA Toolkit with <code>nvcc</code>, and a compatible C++ compiler. Build from the repository root:

```sh
cmake -S "13 Modern CUDA Practices" -B build/cuda -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --config Release
```

CMake uses the architecture default reported by the installed CUDA compiler. To choose a target explicitly, pass <code>-DCMAKE_CUDA_ARCHITECTURES=XX</code> at configure time, replacing <code>XX</code> with a supported architecture for the target GPU. See CMake's [CUDA_ARCHITECTURES reference](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html).

## Run

On Linux:

```sh
./build/cuda/cuda_vector_add
./build/cuda/cuda_vector_add 4194304
./build/cuda/cuda_reduction
./build/cuda/cuda_reduction 4194304
```

On a multi-configuration Windows build, executables are commonly written below <code>build/cuda/Release</code>. Each program accepts one optional positive element count; the default is 1,048,576.

## Inspect and debug

Profile the vector kernel with Nsight Systems, then inspect its kernel metrics with Nsight Compute:

```sh
nsys profile --trace=cuda --stats=true -o vector-add ./build/cuda/cuda_vector_add
ncu --set basic ./build/cuda/cuda_vector_add
```

Run Compute Sanitizer to check memory accesses and synchronization:

```sh
compute-sanitizer --tool memcheck ./build/cuda/cuda_vector_add
compute-sanitizer --tool racecheck ./build/cuda/cuda_reduction
compute-sanitizer --tool synccheck ./build/cuda/cuda_reduction
```

See the [profiling lesson](<../05 Writing your First Kernels/03 Profiling/README.md>) and the [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/).
