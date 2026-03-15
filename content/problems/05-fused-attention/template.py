import torch
import triton
import triton.language as tl
import math


@triton.jit
def online_softmax_attn_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    seq_len,
    stride_qs, stride_qd,
    stride_ks, stride_kd,
    stride_vs, stride_vd,
    stride_os, stride_od,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # TODO: Implement online softmax attention (Flash Attention forward)
    # Each program handles BLOCK_M query rows, iterating over all K/V blocks
    #
    # Algorithm:
    #   1. Load Q block: (BLOCK_M, HEAD_DIM)
    #   2. Initialize accumulators: m = -inf, l = 0, acc = 0
    #   3. For each K/V block of size BLOCK_N:
    #      a. Load K block: (BLOCK_N, HEAD_DIM)
    #      b. S = Q @ K^T * scale               -- (BLOCK_M, BLOCK_N)
    #      c. m_new = max(m, rowmax(S))          -- update running max
    #      d. alpha = exp(m - m_new)             -- correction factor
    #      e. P = exp(S - m_new)                 -- attention weights
    #      f. l = alpha * l + rowsum(P)          -- update denominator
    #      g. acc = alpha * acc + P @ V_block    -- update numerator
    #      h. m = m_new
    #   4. Output = acc / l
    pass


def fused_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    seq_len, head_dim = Q.shape
    output = torch.empty_like(Q)
    BLOCK_M = 32
    BLOCK_N = 32
    # TODO: Launch kernel with grid (cdiv(seq_len, BLOCK_M),)
    return output
