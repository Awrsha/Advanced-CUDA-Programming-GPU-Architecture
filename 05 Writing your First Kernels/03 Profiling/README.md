# Profile CUDA applications

Measure the program before changing a kernel. Start with the application timeline to see copies, launches, synchronization, and idle gaps; then inspect a kernel's hardware metrics.

## Build with source line information

From the repository root:

```sh
nvcc -O2 -lineinfo "05 Writing your First Kernels/03 Profiling/02_tiled_matmul.cu" -o tiled_matmul
```

The profiling snippets in this lesson are small teaching examples. For a build that checks every CUDA call and validates its output, use [Modern CUDA Practices](<../../13 Modern CUDA Practices/README.md>).

## Nsight Systems: application timeline

```sh
nsys profile --trace=cuda,nvtx --stats=true -o matmul-profile ./tiled_matmul
nsys stats matmul-profile.nsys-rep
```

Nsight Systems helps locate time spent in host code, memory transfers, synchronization, and kernel launches. Open the <code>.nsys-rep</code> report in the Nsight Systems UI for the timeline.

## Nsight Compute: kernel metrics

```sh
ncu --set basic --target-processes all ./tiled_matmul
```

Nsight Compute examines a selected kernel, including occupancy, memory behavior, and instruction metrics. Use it after the timeline identifies a kernel worth investigating. The exact metric names and collection permissions depend on the installed tool and GPU.

## Check correctness before tuning

Use Compute Sanitizer to find device memory errors and synchronization hazards:

```sh
compute-sanitizer --tool memcheck ./tiled_matmul
compute-sanitizer --tool racecheck ./tiled_matmul
compute-sanitizer --tool synccheck ./tiled_matmul
```

These are correctness tools, not performance profilers. See the [Compute Sanitizer guide](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/) for options and supported checks.

## Official guides

- [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
