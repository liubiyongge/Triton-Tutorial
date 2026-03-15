import torch
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(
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

    # Compute RMS: sqrt(mean(x^2) + eps)
    sq = tl.where(mask, row * row, 0.0)
    mean_sq = tl.sum(sq, axis=0) / n_cols
    rms = tl.sqrt(mean_sq + eps)

    # Normalize
    normed = row / rms

    tl.store(output_ptr + row_start + col_offsets, normed, mask=mask)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    output = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    rms_norm_kernel[(M,)](x, output, N, 1e-6, x.stride(0), BLOCK_SIZE=BLOCK_SIZE)
    return output
