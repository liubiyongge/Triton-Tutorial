import torch
import triton
import triton.language as tl


@triton.jit
def rope_kernel(
    input_ptr, output_ptr,
    cos_ptr, sin_ptr,
    num_heads, seq_len, head_dim,
    stride_h, stride_s, stride_d,
    stride_cs, stride_cd,
    HALF_DIM: tl.constexpr,
):
    head_id = tl.program_id(0)
    pos = tl.program_id(1)

    half_offsets = tl.arange(0, HALF_DIM)

    # Load pre-computed cos and sin for this position
    cs_base = pos * stride_cs
    cos_val = tl.load(cos_ptr + cs_base + half_offsets * stride_cd)
    sin_val = tl.load(sin_ptr + cs_base + half_offsets * stride_cd)

    # Load x[head, pos, 2k] and x[head, pos, 2k+1]
    base = head_id * stride_h + pos * stride_s
    even_offsets = base + (2 * half_offsets) * stride_d
    odd_offsets = base + (2 * half_offsets + 1) * stride_d

    x_even = tl.load(input_ptr + even_offsets)
    x_odd = tl.load(input_ptr + odd_offsets)

    # Apply rotation
    out_even = x_even * cos_val - x_odd * sin_val
    out_odd = x_even * sin_val + x_odd * cos_val

    # Store
    tl.store(output_ptr + even_offsets, out_even)
    tl.store(output_ptr + odd_offsets, out_odd)


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0
    output = torch.empty_like(x)
    HALF_DIM = head_dim // 2
    rope_kernel[(num_heads, seq_len)](
        x, output,
        cos, sin,
        num_heads, seq_len, head_dim,
        x.stride(0), x.stride(1), x.stride(2),
        cos.stride(0), cos.stride(1),
        HALF_DIM=HALF_DIM,
    )
    return output
