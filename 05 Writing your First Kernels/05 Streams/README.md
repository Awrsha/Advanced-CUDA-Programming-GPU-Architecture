# CUDA streams

A stream is an ordered queue of CUDA work. Operations in one stream execute in order. Separate streams can run concurrently when the GPU and dependencies allow it; using multiple streams does not guarantee overlap.

## Examples

- <code>01_stream_basics.cu</code> copies two inputs on separate streams, joins them with an event dependency, launches a vector-add kernel, and copies the result back.
- <code>02_stream_advanced.cu</code> records an event after one kernel, makes a second stream wait for it, then launches dependent work.

Both examples use pinned host buffers because asynchronous host/device copies need page-locked memory for reliable transfer overlap. Pinned memory is a limited resource; allocate only what the workload needs.

## Compile

From the repository root:

```sh
nvcc "05 Writing your First Kernels/05 Streams/01_stream_basics.cu" -o stream_basics
nvcc "05 Writing your First Kernels/05 Streams/02_stream_advanced.cu" -o stream_advanced
```

## Events and priorities

Use CUDA events to express dependencies between streams and to measure device work. Synchronize on the relevant event or stream before reading host output.

Stream priorities are scheduling hints, not a guarantee that one stream will run first or preempt another kernel. Check the installed device and toolkit documentation before relying on priority behavior.

The examples use event dependencies rather than the deprecated <code>cudaStreamAddCallback</code> API. For a lightweight host notification, current CUDA provides <code>cudaLaunchHostFunc</code>; its callback must not call CUDA APIs. Often the clearest option is to synchronize on an event from ordinary host code.

## References

- [Asynchronous concurrent execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#asynchronous-concurrent-execution)
- [CUDA C++ Best Practices Guide: pinned memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
