---
title: "Block-Level Programming"
order: 5
summary: "2D grids, tile-based matrix multiply, tl.dot, shared memory, and reduction patterns"
tags: ["intermediate", "matrix", "dot", "reduction"]
---

# Block-Level Programming

Triton's power lies in its block-level programming model. In this chapter, we'll explore 2D grids, tile-based algorithms, and reduction operations.

## Reduction Operations

Reductions collapse a dimension by applying an operation (sum, max, min) across elements. Triton provides built-in reduction functions:

```python
tl.sum(x, axis=0)   # Sum along axis 0
tl.max(x, axis=0)   # Maximum along axis 0
tl.min(x, axis=0)   # Minimum along axis 0
```

### Example: Row-wise Sum

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def row_sum_kernel(
    input_ptr, output_ptr,
    M, N,
    stride_m, stride_n,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_N)
    mask = col_offsets < N

    # Load one row
    row_ptr = input_ptr + row_idx * stride_m
    row = tl.load(row_ptr + col_offsets * stride_n, mask=mask, other=0.0)

    # Reduce: sum across columns
    row_sum = tl.sum(row, axis=0)

    # Store scalar result
    tl.store(output_ptr + row_idx, row_sum)

# Test
M, N = 128, 64
x = torch.randn(M, N, device='cuda')
output = torch.empty(M, device='cuda')

row_sum_kernel[(M,)](x, output, M, N, x.stride(0), x.stride(1), BLOCK_N=64)

expected = x.sum(dim=1)
print(f"Row sum correct: {torch.allclose(output, expected, atol=1e-4)}")
```

## Tile-Based Matrix Multiplication

Matrix multiplication is the canonical example of tile-based GPU programming. The idea:

1. Divide matrices A (M x K) and B (K x N) into tiles
2. Each program computes one tile of the output C (M x N)
3. Accumulate partial results by iterating over K dimension

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Offsets for this tile
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Iterate over K dimension in tiles
    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)

        # Load A tile [BLOCK_M, BLOCK_K]
        a_offsets = rm[:, None] * stride_am + rk[None, :] * stride_ak
        a_mask = (rm[:, None] < M) & (rk[None, :] < K)
        a_tile = tl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)

        # Load B tile [BLOCK_K, BLOCK_N]
        b_offsets = rk[:, None] * stride_bk + rn[None, :] * stride_bn
        b_mask = (rk[:, None] < K) & (rn[None, :] < N)
        b_tile = tl.load(b_ptr + b_offsets, mask=b_mask, other=0.0)

        # Accumulate: C += A @ B
        acc += tl.dot(a_tile, b_tile)

    # Store result
    c_offsets = rm[:, None] * stride_cm + rn[None, :] * stride_cn
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptr + c_offsets, acc, mask=c_mask)

# Test
M, N, K = 64, 64, 64
a = torch.randn(M, K, device='cuda')
b = torch.randn(K, N, device='cuda')
c = torch.empty(M, N, device='cuda')

BLOCK = 32
grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))
matmul_kernel[grid](
    a, b, c, M, N, K,
    a.stride(0), a.stride(1),
    b.stride(0), b.stride(1),
    c.stride(0), c.stride(1),
    BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
)

expected = a @ b
print(f"Matmul correct: {torch.allclose(c, expected, atol=1e-2)}")
print(f"Max error: {(c - expected).abs().max().item():.4f}")
```

## The tl.dot Function

`tl.dot(a, b)` performs a matrix multiplication of two 2D blocks:
- Input: `a` shape [M, K], `b` shape [K, N]
- Output: shape [M, N]
- This maps directly to GPU tensor cores for maximum performance

## Key Takeaways

1. Reductions (`tl.sum`, `tl.max`, `tl.min`) operate along a specified axis
2. Tile-based algorithms split the problem into blocks and iterate
3. `tl.dot` is the key primitive for matrix operations
4. 2D grids let you assign one tile per program instance
5. Accumulator patterns: initialize with zeros, accumulate in a loop, store once
