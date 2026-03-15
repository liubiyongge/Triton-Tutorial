import torch
import triton
import triton.language as tl


@triton.jit
def layer_norm_kernel(
    input_ptr, output_ptr,
    n_cols, eps,
    stride_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_start = row_idx * stride_row
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    row = tl.load(input_ptr + row_start + col_offsets, mask=mask, other=0.0)

    mean = tl.sum(row, axis=0) / n_cols
    centered = tl.where(mask, row - mean, 0.0)
    var = tl.sum(centered * centered, axis=0) / n_cols
    inv_std = 1.0 / tl.sqrt(var + eps)
    normed = centered * inv_std

    tl.store(output_ptr + row_start + col_offsets, normed, mask=mask)


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    output = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    layer_norm_kernel[(M,)](x, output, N, 1e-5, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return output
