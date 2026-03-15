import torch
import triton
import triton.language as tl


@triton.jit
def transpose_kernel(
    input_ptr, output_ptr,
    M, N,
    stride_im, stride_in,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # TODO: Implement matrix transpose
    # 1. Get 2D program IDs
    # 2. Calculate row/col offsets for input tile
    # 3. Load tile from input
    # 4. Store transposed tile to output
    pass


def transpose(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    output = torch.empty(N, M, device=x.device, dtype=x.dtype)
    BLOCK = 32
    grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))
    transpose_kernel[grid](
        x, output, M, N,
        x.stride(0), x.stride(1),
        output.stride(0), output.stride(1),
        BLOCK_M=BLOCK, BLOCK_N=BLOCK,
    )
    return output
