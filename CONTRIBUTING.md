# Contributing

This repository is a practical course. Contributions work best when a learner can follow the explanation, build the example, and check its result on their own machine.

## Improve an example

- Keep each example focused on one CUDA idea.
- Document the compiler command, required libraries, and expected kind of output.
- Check CUDA API calls and kernel launches, and synchronize at a point that reports asynchronous failures.
- Include a small correctness check before reporting performance.
- Explain what a benchmark measures. Separate kernel time from allocation and host-to-device/device-to-host transfer time.
- Avoid claiming one block size, architecture, toolkit version, or speedup is best for every GPU.
- Link to maintained vendor documentation when behavior depends on a toolkit or library version.
- Keep generated binaries, profiler reports, downloaded datasets, and local build directories out of commits.

## Report a problem

Include the path to the example, operating system, GPU model, driver version, CUDA Toolkit version, compiler command, and complete error message. For performance issues, include the input size and the exact profiling command.

## Local checks

Use the example's documented build command and verify its output on a CUDA-capable machine. If a change only updates documentation or Python code that does not require a GPU, say which checks were possible in the pull request.
