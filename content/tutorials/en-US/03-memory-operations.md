---
title: "Memory Operations"
order: 3
summary: "Deep dive into tl.load, tl.store, masking patterns, pointer arithmetic, and boundary handling"
tags: ["intermediate", "memory", "load", "store"]
---

# Memory Operations

Memory operations are the foundation of every Triton kernel. In this chapter, we'll explore how to efficiently read from and write to GPU memory.

## Pointer Arithmetic

In Triton, tensors are accessed through pointers. Pointer arithmetic works just like in C:

```python
# If x_ptr points to the start of a float32 array:
# x_ptr + 0 → first element
# x_ptr + 1 → second element
# x_ptr + n → (n+1)th element
```

Unlike C, Triton pointers are **element-indexed** (not byte-indexed), so `x_ptr + 1` always points to the next element regardless of dtype.

## tl.load — Reading from Memory

`tl.load` reads a block of elements from global memory:

```python
# Load BLOCK_SIZE elements starting from offset
data = tl.load(ptr + offsets, mask=mask, other=0.0)
```

Parameters:
- `ptr + offsets`: Where to read from (element addresses)
- `mask`: Boolean mask — which elements to actually load
- `other`: Default value for masked-out positions (default: 0)

## tl.store — Writing to Memory

`tl.store` writes a block of elements to global memory:

```python
# Store BLOCK_SIZE elements
tl.store(ptr + offsets, values, mask=mask)
```

## Advanced Masking Patterns

### Element-wise Operations with Masking

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # ReLU: max(x, 0)
    output = tl.where(x > 0, x, 0.0)
    tl.store(output_ptr + offsets, output, mask=mask)

# Test
x = torch.randn(1000, device='cuda')
output = torch.empty_like(x)
grid = lambda meta: (triton.cdiv(1000, meta['BLOCK_SIZE']),)
relu_kernel[grid](x, output, 1000, BLOCK_SIZE=256)

print(f"All non-negative: {(output >= 0).all().item()}")
print(f"Matches PyTorch: {torch.allclose(output, torch.relu(x))}")
```

### 2D Memory Access

For 2D arrays (matrices), you need to handle row and column offsets:

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def transpose_kernel(
    input_ptr, output_ptr,
    M, N,  # Matrix dimensions (M rows, N columns)
    stride_im, stride_in,  # Input strides
    stride_om, stride_on,  # Output strides
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # 2D grid: each program handles a BLOCK_M x BLOCK_N tile
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # Row and column offsets for this tile
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # 2D masks
    mask_m = rm < M
    mask_n = rn < N

    # Input: read [BLOCK_M, BLOCK_N] tile
    # offsets shape: [BLOCK_M, BLOCK_N] via broadcasting
    in_offsets = rm[:, None] * stride_im + rn[None, :] * stride_in
    mask = mask_m[:, None] & mask_n[None, :]
    tile = tl.load(input_ptr + in_offsets, mask=mask)

    # Output: write transposed [BLOCK_N, BLOCK_M] tile
    out_offsets = rn[:, None] * stride_om + rm[None, :] * stride_on
    out_mask = mask_n[:, None] & mask_m[None, :]
    tl.store(output_ptr + out_offsets, tl.trans(tile), mask=out_mask)

# Test
M, N = 64, 128
x = torch.randn(M, N, device='cuda')
output = torch.empty(N, M, device='cuda')

BLOCK = 32
grid = (triton.cdiv(M, BLOCK), triton.cdiv(N, BLOCK))
transpose_kernel[grid](
    x, output, M, N,
    x.stride(0), x.stride(1),
    output.stride(0), output.stride(1),
    BLOCK_M=BLOCK, BLOCK_N=BLOCK,
)

print(f"Transpose correct: {torch.allclose(output, x.T)}")
```

## Stride Parameters

Strides tell you how many elements to skip to move to the next row/column:

```python
# For a contiguous M x N matrix:
# stride_m = N  (skip N elements to go to next row)
# stride_n = 1  (skip 1 element to go to next column)

# In PyTorch: tensor.stride(dim)
x.stride(0)  # Row stride
x.stride(1)  # Column stride
```

## Key Takeaways

1. Pointers in Triton are element-indexed, not byte-indexed
2. `tl.load` and `tl.store` operate on blocks of elements
3. Always use masks for boundary handling
4. Use the `other` parameter in `tl.load` for safe default values
5. 2D access uses broadcasting with `[:, None]` and `[None, :]` patterns
6. Pass strides from the host to handle non-contiguous tensors

## What's Next?

In the next chapter, we'll learn about block-level programming: reductions, matrix multiplication, and how to use `tl.dot`.
