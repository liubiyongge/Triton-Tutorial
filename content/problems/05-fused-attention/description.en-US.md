# Online Softmax Attention

Implement a fused online softmax attention kernel that computes `softmax(Q @ K^T / sqrt(d)) @ V` in a **single kernel** without materializing the full attention matrix.

## Description

Standard attention computes the full `(seq_len, seq_len)` attention score matrix, requiring O(N^2) memory. Online softmax (the core idea behind Flash Attention) avoids this by processing K/V in blocks while maintaining running softmax statistics.

Given Q, K, V matrices of shape `(seq_len, head_dim)`, compute:

```
Output = softmax(Q @ K^T / sqrt(head_dim)) @ V
```

### Online Softmax Algorithm

For each block of queries (BLOCK_M rows):

```
Initialize: m = -inf, l = 0, O = 0

For each K/V block (BLOCK_N rows):
    S = Q_block @ K_block^T * scale       -- partial scores
    m_new = max(m, rowmax(S))              -- update running max
    alpha = exp(m - m_new)                 -- correction factor
    P = exp(S - m_new)                     -- unnormalized weights
    l = alpha * l + rowsum(P)              -- running denominator
    O = alpha * O + P @ V_block            -- running weighted sum
    m = m_new

Output = O / l                             -- final normalization
```

The key insight: when a new block has a larger max, multiply the old accumulator by `alpha = exp(old_max - new_max)` to correct it, maintaining numerical stability without ever storing the full attention matrix.

## Requirements

1. Implement `online_softmax_attn_kernel` with `@triton.jit`
2. Implement `fused_attention(Q, K, V)` wrapper function
3. Each program processes BLOCK_M query rows, iterating over **all** K/V in BLOCK_N-sized blocks
4. Use `tl.dot` for matrix multiplications (Q@K^T and P@V)
5. All operations fused in a single kernel — no intermediate tensors materialized in global memory

## Constraints

- Q, K, V: `(seq_len, head_dim)`, float32, CUDA
- `head_dim` is a power of 2, `head_dim` <= 128
- `seq_len` <= 512
