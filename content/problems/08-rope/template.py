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
    # TODO: Implement RoPE for one (head, position) pair
    # 1. Get head index from program_id(0), position from program_id(1)
    # 2. Load pre-computed cos and sin for this position (shape: HALF_DIM)
    # 3. Load x[head, pos, 2k] and x[head, pos, 2k+1] for k in [0, HALF_DIM)
    # 4. Apply rotation:
    #    out[2k]   = x[2k] * cos[k] - x[2k+1] * sin[k]
    #    out[2k+1] = x[2k] * sin[k] + x[2k+1] * cos[k]
    # 5. Store results
    pass


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0
    output = torch.empty_like(x)
    HALF_DIM = head_dim // 2
    # TODO: Launch kernel with grid (num_heads, seq_len)
    return output
