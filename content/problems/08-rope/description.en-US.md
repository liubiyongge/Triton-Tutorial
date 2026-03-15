# Rotary Position Embedding (RoPE)

Implement a multi-head Rotary Position Embedding kernel using Triton.

## Description

RoPE encodes position information by rotating pairs of dimensions in the input tensor. In this problem, the rotation angles (cos/sin) are **pre-computed** and passed into the kernel — your task is to apply the rotation efficiently across multiple attention heads.

Given:
- Input `x` of shape `(num_heads, seq_len, head_dim)` where `head_dim` is even
- Pre-computed `cos` and `sin` of shape `(seq_len, head_dim // 2)`

For each head `h`, position `pos`, and pair index `k`:

```
out[h, pos, 2k]     = x[h, pos, 2k] * cos[pos, k] - x[h, pos, 2k+1] * sin[pos, k]
out[h, pos, 2k + 1] = x[h, pos, 2k] * sin[pos, k] + x[h, pos, 2k+1] * cos[pos, k]
```

The cos/sin values are computed externally as:
```
theta_k = 1.0 / (base ^ (2k / head_dim))
cos[pos, k] = cos(pos * theta_k)
sin[pos, k] = sin(pos * theta_k)
```

## Requirements

1. Implement `rope_kernel` with `@triton.jit`
2. Implement `rope(x, cos, sin)` wrapper function
3. Use a 2D grid: `program_id(0)` for head index, `program_id(1)` for position
4. Load pre-computed cos/sin from the input tensors (do NOT compute theta inside the kernel)
5. Apply rotation to every head independently, using the same cos/sin for all heads

## Constraints

- `x` shape: `(num_heads, seq_len, head_dim)`, float32, CUDA
- `cos`, `sin` shape: `(seq_len, head_dim // 2)`, float32, CUDA
- `head_dim` is always even, `head_dim` <= 256
- `num_heads` <= 64, `seq_len` <= 4096
