---
title: "Element-wise Operations & Built-in Functions"
order: 4
summary: "Master tl.where, tl.abs, tl.exp, tl.log, type casting, math functions, and build activation kernels"
tags: ["intermediate", "operations", "where", "math"]
---

# Element-wise Operations & Built-in Functions

Triton provides a rich set of element-wise operations and math functions that run directly on GPU. In this chapter, we'll explore the most important ones and use them to build practical activation function kernels.

## tl.where — Conditional Select

`tl.where` is one of the most frequently used operations. It selects elements from two sources based on a condition, analogous to `numpy.where` or `torch.where`:

```python
result = tl.where(condition, true_value, false_value)
```

- `condition`: A boolean tensor
- `true_value`: Values to use where condition is True
- `false_value`: Values to use where condition is False

### Example: ReLU with tl.where

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    # ReLU: if x > 0 then x, else 0
    out = tl.where(x > 0, x, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(1000, device='cuda')
out = torch.empty_like(x)
relu_kernel[(triton.cdiv(1000, 256),)](x, out, 1000, BLOCK=256)
print(f"ReLU correct: {torch.allclose(out, torch.relu(x))}")
```

### tl.where for Masking Computations

`tl.where` is essential for zeroing out invalid positions when `BLOCK_SIZE > n_elements`:

```python
# Common pattern: zero out padding before reduction
row = tl.load(ptr + offsets, mask=mask, other=0.0)
safe_row = tl.where(mask, row, 0.0)  # explicit zeroing for computations
mean = tl.sum(safe_row, axis=0) / n_cols
```

## Math Functions

Triton provides hardware-accelerated math functions that map to GPU intrinsics:

### Exponential & Logarithm

```python
tl.exp(x)      # e^x
tl.log(x)      # ln(x), natural logarithm
tl.exp2(x)     # 2^x
tl.log2(x)     # log base 2
```

### Power & Roots

```python
tl.sqrt(x)     # Square root
x * x          # Square (just multiply)
```

### Trigonometric

```python
tl.cos(x)      # Cosine
tl.sin(x)      # Sine
```

### Absolute Value & Comparison

```python
tl.abs(x)          # |x|
tl.maximum(a, b)   # Element-wise max(a, b)
tl.minimum(a, b)   # Element-wise min(a, b)
tl.clamp(x, min, max)  # Clamp x to [min, max]
```

## Type Casting

Use `.to()` to cast between data types. This is important for mixed-precision kernels:

```python
x_f32 = x_f16.to(tl.float32)   # Upcast for precision
result_f16 = result.to(tl.float16)  # Downcast for storage
```

Common types: `tl.float16`, `tl.bfloat16`, `tl.float32`, `tl.int32`, `tl.int64`, `tl.bool`

## Practical Example: GELU Activation

GELU (Gaussian Error Linear Unit) is the standard activation in transformers. The approximate formula:

```
GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
```

Since Triton doesn't have a `tl.tanh`, we compute it as `tanh(x) = 2 * sigmoid(2x) - 1`, where `sigmoid(x) = 1 / (1 + exp(-x))`:

```triton-interactive
import torch
import triton
import triton.language as tl
import math

@triton.jit
def gelu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)

    # Constants
    sqrt_2_over_pi = 0.7978845608  # sqrt(2/pi)
    coeff = 0.044715

    # tanh approximation via sigmoid: tanh(z) = 2*sigmoid(2z) - 1
    z = sqrt_2_over_pi * (x + coeff * x * x * x)
    tanh_z = 2.0 / (1.0 + tl.exp(-2.0 * z)) - 1.0

    out = 0.5 * x * (1.0 + tanh_z)
    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(2048, device='cuda')
out = torch.empty_like(x)
gelu_kernel[(triton.cdiv(2048, 256),)](x, out, 2048, BLOCK=256)
expected = torch.nn.functional.gelu(x, approximate='tanh')
print(f"GELU correct: {torch.allclose(out, expected, atol=1e-5)}")
print(f"Max error: {(out - expected).abs().max().item():.2e}")
```

## Practical Example: Fused Clamp + Absolute Value

Multiple element-wise operations can be fused into one kernel:

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def fused_clamp_abs_kernel(x_ptr, out_ptr, lo, hi, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)

    # Fuse: abs -> clamp
    x_abs = tl.abs(x)
    out = tl.minimum(tl.maximum(x_abs, lo), hi)

    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(1000, device='cuda')
out = torch.empty_like(x)
fused_clamp_abs_kernel[(triton.cdiv(1000, 256),)](x, out, 0.1, 2.0, 1000, BLOCK=256)
expected = x.abs().clamp(0.1, 2.0)
print(f"Fused clamp+abs correct: {torch.allclose(out, expected)}")
```

## Practical Example: Leaky ReLU

Leaky ReLU uses `tl.where` with a slope for the negative region:

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def leaky_relu_kernel(x_ptr, out_ptr, n, slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    out = tl.where(x >= 0, x, x * slope)
    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(1000, device='cuda')
out = torch.empty_like(x)
leaky_relu_kernel[(triton.cdiv(1000, 256),)](x, out, 1000, 0.01, BLOCK=256)
expected = torch.nn.functional.leaky_relu(x, 0.01)
print(f"Leaky ReLU correct: {torch.allclose(out, expected)}")
```

## Operations Quick Reference

| Operation | Syntax | Description |
|-----------|--------|-------------|
| `tl.where(c, a, b)` | Conditional select | `a` if `c` else `b` |
| `tl.abs(x)` | Absolute value | `|x|` |
| `tl.exp(x)` | Exponential | `e^x` |
| `tl.log(x)` | Natural log | `ln(x)` |
| `tl.sqrt(x)` | Square root | `√x` |
| `tl.cos(x)` / `tl.sin(x)` | Trigonometric | Cosine / Sine |
| `tl.maximum(a, b)` | Element-wise max | `max(a, b)` |
| `tl.minimum(a, b)` | Element-wise min | `min(a, b)` |
| `x.to(tl.float32)` | Type cast | Convert dtype |
| `tl.zeros(shape, dtype)` | Create zeros | Block of zeros |
| `tl.full(shape, val, dtype)` | Create constant | Block filled with `val` |

## Key Takeaways

1. `tl.where` is the primary branching mechanism — GPU kernels avoid `if/else` on data
2. Math functions (`exp`, `log`, `sqrt`, `cos`, `sin`) map to fast GPU hardware intrinsics
3. `tl.maximum` / `tl.minimum` are element-wise; `tl.max` / `tl.min` are reductions — don't confuse them
4. Always use `.to()` for explicit type casting in mixed-precision kernels
5. Fusing multiple element-wise operations into one kernel saves memory bandwidth

## What's Next?

In the next chapter, we'll learn about block-level programming: reductions, matrix multiplication, and how to use `tl.dot`.
