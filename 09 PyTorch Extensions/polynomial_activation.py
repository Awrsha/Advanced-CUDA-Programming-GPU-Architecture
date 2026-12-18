"""PyTorch reference and custom autograd wrapper for the CUDA extension."""

import torch
from torch import nn

try:
    import polynomial_cuda
except ImportError:
    polynomial_cuda = None


class CUDAPolynomialActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if polynomial_cuda is None:
            raise RuntimeError(
                "polynomial_cuda is not built; follow the build instructions in README.md"
            )
        if not x.is_cuda:
            raise ValueError("the CUDA implementation requires a CUDA tensor")
        ctx.save_for_backward(x)
        return polynomial_cuda.polynomial_activation(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * (2 * x + 1)


class PolynomialActivation(nn.Module):
    def __init__(self, implementation="pytorch"):
        super().__init__()
        if implementation not in ("pytorch", "cuda"):
            raise ValueError(f"unknown implementation: {implementation}")
        self.implementation = implementation

    def forward(self, x):
        if self.implementation == "pytorch":
            return x.square() + x + 1
        return CUDAPolynomialActivation.apply(x)


def benchmark_ms(function, x, warmup=10, iterations=100):
    for _ in range(warmup):
        function(x)
    torch.cuda.synchronize(x.device)

    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        function(x)
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) / iterations


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA-enabled PyTorch installation and NVIDIA GPU are required")

    torch.manual_seed(0)
    x = torch.randn(1_000_000, device="cuda")
    reference = PolynomialActivation("pytorch")
    custom = PolynomialActivation("cuda")

    expected = reference(x)
    actual = custom(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    print(f"PyTorch: {benchmark_ms(reference, x):.4f} ms")
    print(f"CUDA extension: {benchmark_ms(custom, x):.4f} ms")


if __name__ == "__main__":
    main()
