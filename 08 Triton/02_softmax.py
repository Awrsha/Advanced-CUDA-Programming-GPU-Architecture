"""Stable row-wise Triton softmax for 2-D CUDA tensors."""

import torch
import triton
import triton.language as tl


MAX_ROW_WIDTH = 8192


@triton.jit
def _softmax_rows(
    input_ptr,
    output_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_index = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    input_row = input_ptr + row_index * input_row_stride
    output_row = output_ptr + row_index * output_row_stride
    values = tl.load(
        input_row + col_offsets * input_col_stride,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)

    row_max = tl.max(values, axis=0)
    exponentials = tl.exp(values - row_max)
    denominator = tl.sum(exponentials, axis=0)
    probabilities = exponentials / denominator

    tl.store(output_row + col_offsets, probabilities, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Return softmax(x, dim=1) for a 2-D CUDA tensor.

    This single-program-per-row implementation is intended for row widths up
    to MAX_ROW_WIDTH. Wider rows need a multi-stage reduction algorithm.
    """
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D tensor, got shape {tuple(x.shape)}")
    if not x.is_cuda:
        raise ValueError("the Triton softmax example requires a CUDA tensor")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"unsupported dtype: {x.dtype}")

    n_rows, n_cols = x.shape
    output = torch.empty(
        (n_rows, n_cols),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.contiguous_format,
    )
    if n_rows == 0 or n_cols == 0:
        return output
    if n_cols > MAX_ROW_WIDTH:
        raise ValueError(
            f"row width {n_cols} exceeds this example's limit of {MAX_ROW_WIDTH}; "
            "use a multi-stage softmax for wider rows"
        )

    block_size = triton.next_power_of_2(n_cols)
    _softmax_rows[(n_rows,)](
        x,
        output,
        x.stride(0),
        x.stride(1),
        output.stride(0),
        n_cols,
        BLOCK_SIZE=block_size,
    )
    return output


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA-enabled PyTorch installation and NVIDIA GPU are required")

    # Slice every second column to demonstrate the input column-stride handling.
    source = torch.randn((128, 4098), device="cuda", dtype=torch.float32)
    x = source[:, ::2]  # 128 x 2049, non-contiguous and wider than 1024 columns
    reference = torch.softmax(x, dim=1)
    result = triton_softmax(x)

    max_difference = (reference - result).abs().max().item()
    print(f"shape={tuple(x.shape)}, max absolute error={max_difference:.3e}")
    torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    main()
