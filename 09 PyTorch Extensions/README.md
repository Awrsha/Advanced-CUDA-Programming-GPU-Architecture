# PyTorch C++ and CUDA extension

This example implements <code>f(x) = x² + x + 1</code> as a CUDA kernel and exposes it to Python through PyTorch's C++ extension tools. The Python wrapper supplies the derivative <code>2x + 1</code>, so the operation can participate in autograd.

The extension checks that its input is a CUDA floating-point tensor, supports non-contiguous input, uses PyTorch's current CUDA device and stream, and reports launch failures through PyTorch's CUDA error helpers.

## Requirements

- A CUDA-enabled PyTorch installation for the target system.
- A CUDA Toolkit/compiler compatible with the PyTorch build.
- A supported host C++ compiler.

Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install PyTorch first. CUDA extensions compile against the installed PyTorch and local toolkit; mismatched versions commonly cause build errors.

## Build

From this directory:

```sh
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-build-isolation .
```

<code>--no-build-isolation</code> lets the build use the PyTorch already installed in the active environment. To rebuild after changing C++/CUDA code, add <code>--force-reinstall</code> or remove the generated build directory first.

## Run

```sh
python polynomial_activation.py
```

The script compares the extension output with the PyTorch expression and reports CUDA-event timings. The extension requires a CUDA device; use the PyTorch implementation in the module when running on CPU.

## References

- [PyTorch C++ custom operators tutorial](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
- [PyTorch C++ and CUDA extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html)
- [PyTorch extension examples](https://github.com/pytorch/extension-cpp)
