---
title: "Advanced Patterns"
order: 7
summary: "Fused operations, softmax kernel, online algorithms, and tips for real-world kernels"
tags: ["advanced", "fusion", "softmax", "attention"]
---

# Advanced Patterns

In this final chapter, we'll explore advanced kernel patterns used in real-world deep learning: fused operations and the softmax kernel.

## Kernel Fusion

Kernel fusion combines multiple operations into a single GPU kernel, eliminating intermediate memory reads/writes:

```
Unfused: Load A → Compute B → Store B → Load B → Compute C → Store C
Fused:   Load A → Compute B → Compute C → Store C
```

This saves memory bandwidth — often the bottleneck on modern GPUs.

## Fused Softmax Kernel

Softmax is a great example of fusion. The standard formula:

```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
```

This requires three passes (max, exp-sum, normalize). In a fused kernel, we do it in one pass per row:

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    n_cols,
    stride_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_start = row_idx * stride_row
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # Load row
    row = tl.load(input_ptr + row_start + col_offsets, mask=mask, other=float('-inf'))

    # Numerically stable softmax
    row_max = tl.max(row, axis=0)
    numerator = tl.exp(row - row_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    # Store result
    tl.store(output_ptr + row_start + col_offsets, softmax_output, mask=mask)

# Test
M, N = 128, 64
x = torch.randn(M, N, device='cuda')
output = torch.empty_like(x)

softmax_kernel[(M,)](x, output, N, x.stride(0), BLOCK_SIZE=64)

expected = torch.softmax(x, dim=1)
print(f"Softmax correct: {torch.allclose(output, expected, atol=1e-5)}")
print(f"Max error: {(output - expected).abs().max().item():.2e}")
print(f"Sum of each row ≈ 1: {output.sum(dim=1)[:5].tolist()}")
```

## Fused Add + ReLU

A simple but common fusion pattern:

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def fused_add_relu_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    result = tl.where(x + y > 0, x + y, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)

n = 10000
x = torch.randn(n, device='cuda')
y = torch.randn(n, device='cuda')
out = torch.empty(n, device='cuda')

grid = lambda meta: (triton.cdiv(n, meta['BLOCK']),)
fused_add_relu_kernel[grid](x, y, out, n, BLOCK=1024)

expected = torch.relu(x + y)
print(f"Fused add+relu correct: {torch.allclose(out, expected)}")
```

## Tips for Real-World Kernels

1. **Start simple**: Get a correct implementation first, optimize later
2. **Test against PyTorch**: Always verify correctness with `torch.allclose`
3. **Profile before optimizing**: Use `triton.testing.do_bench` to measure
4. **Fuse operations**: Look for chains of element-wise ops to fuse
5. **Watch precision**: Use `tl.float32` for accumulation even with fp16 inputs
6. **Handle edge cases**: Non-power-of-2 sizes, empty tensors, large dimensions

## Congratulations!

You've completed the Triton tutorial series! You now know how to:
- Write GPU kernels in Python with `@triton.jit`
- Handle memory with `tl.load` and `tl.store`
- Use block-level programming with reductions and `tl.dot`
- Optimize performance with `@triton.autotune`
- Build fused kernels for real-world operations

Head over to the **Practice** section to test your skills with hands-on problems!
