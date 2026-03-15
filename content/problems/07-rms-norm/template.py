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
    # TODO: Implement RMS normalization for one row
    # 1. Get row index from program_id
    # 2. Load the row with masking (use other=0.0)
    # 3. Compute mean of squares: sum(x^2) / N
    # 4. Compute rms = sqrt(mean_sq + eps)
    # 5. Normalize: output = x / rms
    # 6. Store result with masking
    pass


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    output = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(N)
    # TODO: Launch kernel with M programs (one per row)
    return output
