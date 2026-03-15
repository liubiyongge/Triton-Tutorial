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
    # TODO: Implement layer normalization for one row
    # 1. Load the row
    # 2. Compute mean
    # 3. Compute variance
    # 4. Normalize: (x - mean) / sqrt(var + eps)
    # 5. Store result
    pass


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    output = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    # TODO: Launch kernel
    return output
