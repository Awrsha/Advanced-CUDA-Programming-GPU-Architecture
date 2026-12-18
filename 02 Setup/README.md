# CUDA development setup

CUDA development uses two related pieces of software:

- The NVIDIA driver lets the operating system and applications communicate with the GPU.
- The CUDA Toolkit supplies <code>nvcc</code>, headers, libraries, and developer tools.

The driver and toolkit have separate release schedules. Check NVIDIA's current compatibility guidance for your GPU, driver, operating system, and desired toolkit before installing.

## Install

1. Check that the GPU is visible with <code>nvidia-smi</code>.
2. Choose your operating system and toolkit release on the [official CUDA downloads page](https://developer.nvidia.com/cuda-downloads).
3. Follow NVIDIA's [Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/) or the installer instructions for Windows.
4. Install or update the driver only through the supported installation route for your operating system. Avoid mixing a package-manager installation with a runfile installation unless NVIDIA's guide explicitly calls for it.
5. Reopen the terminal after changing PATH and library environment variables.

This guide intentionally does not pin an old toolkit release or run system-wide package upgrades. Toolkit packages, driver requirements, and supported architectures change over time.

## Check the installation

From a new terminal:

```sh
nvidia-smi
nvcc --version
```

The first command reports the installed driver and visible GPU. The second reports the CUDA compiler version; it is not the driver version. This repository includes a small [environment check script](verify-cuda.sh) for Linux and WSL.

Run the check script from the repository root with <code>bash "02 Setup/verify-cuda.sh"</code>.

## Build a sample

From the repository root, compile the checked vector-add example:

```sh
nvcc -I "13 Modern CUDA Practices/common" "13 Modern CUDA Practices/src/vector_add.cu" -o vector_add
./vector_add
```

In PowerShell, use <code>-o vector_add.exe</code> and run <code>.\vector_add.exe</code>. If <code>nvcc</code> is unavailable, install the CUDA Toolkit and ensure its <code>bin</code> directory is on PATH. If a program cannot initialize CUDA, first check <code>nvidia-smi</code> and then consult NVIDIA's [CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/).

## Python GPU examples

Install a PyTorch build that matches the target operating system and CUDA runtime using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Confirm that <code>torch.cuda.is_available()</code> is true before running the Triton and extension examples. Triton and PyTorch extension packages are tied to the Python and PyTorch environment; follow their current installation instructions rather than copying a stale version pin.

## Further reading

- [CUDA Toolkit documentation](https://docs.nvidia.com/cuda/)
- [CUDA installation guides](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
