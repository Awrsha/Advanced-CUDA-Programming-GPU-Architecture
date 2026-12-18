#!/usr/bin/env bash
set -euo pipefail

status=0

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "nvidia-smi was not found. Check the NVIDIA driver installation." >&2
    status=1
fi

if command -v nvcc >/dev/null 2>&1; then
    nvcc --version
else
    echo "nvcc was not found. Install the CUDA Toolkit and add its bin directory to PATH." >&2
    status=1
fi

exit "$status"
