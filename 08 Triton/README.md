# Triton GPU kernels

Triton lets you express GPU work as blocked programs from Python. The compiler maps those programs onto GPU execution resources, while the programmer still chooses tiling, data layout, masks, and launch parameters.

Triton complements CUDA C++; it does not remove the need to understand memory traffic, synchronization, numerical behavior, or the target GPU.

## Examples

- <code>01_vec_add.py</code> — vector addition and a Triton/PyTorch benchmark.
- <code>02_softmax.py</code> — stable row-wise softmax for two-dimensional CUDA tensors, including non-contiguous inputs and widths greater than 1024.
- <code>02_softmax.cu</code> — a CUDA C++ softmax demonstration.

The Python vector-add example includes a benchmark. Treat its output as a measurement for the current machine and input sizes; do not compare runs from different machines as if they were controlled results.

## Install and run

Install a CUDA-enabled PyTorch build and Triton using their current installation instructions:

- [PyTorch installation selector](https://pytorch.org/get-started/locally/)
- [Triton installation and tutorials](https://triton-lang.org/main/getting-started/)

Then run an example from the repository root:

```sh
python "08 Triton/02_softmax.py"
```

The softmax example uses one Triton program per row, so it loads a complete row into that program. It supports widths up to 8192 and reports an error for wider rows instead of silently truncating them. Very wide rows usually need a multi-stage algorithm.

## Resources

- [Triton documentation](https://triton-lang.org/main/index.html)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/)
- [Triton language repository](https://github.com/triton-lang/triton)
