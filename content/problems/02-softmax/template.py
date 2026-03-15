import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    n_cols,
    stride_row,
    BLOCK_SIZE: tl.constexpr,
):
    # TODO: Implement softmax for one row
    # 1. Get row index from program_id
    # 2. Load the row with masking
    # 3. Compute max for numerical stability
    # 4. Compute exp(x - max)
    # 5. Compute sum of exp values
    # 6. Divide and store
    pass


def softmax(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    output = torch.empty_like(x)
    # TODO: Determine BLOCK_SIZE (must be >= N, power of 2)
    # Launch kernel with M programs (one per row)
    return output
