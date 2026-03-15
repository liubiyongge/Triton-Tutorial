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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    in_offsets = rm[:, None] * stride_im + rn[None, :] * stride_in
    in_mask = mask_m[:, None] & mask_n[None, :]
    tile = tl.load(input_ptr + in_offsets, mask=in_mask, other=0.0)

    out_offsets = rn[:, None] * stride_om + rm[None, :] * stride_on
    out_mask = mask_n[:, None] & mask_m[None, :]
    tl.store(output_ptr + out_offsets, tl.trans(tile), mask=out_mask)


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
