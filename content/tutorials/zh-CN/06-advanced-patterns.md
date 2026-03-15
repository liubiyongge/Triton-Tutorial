---
title: "高级模式"
order: 7
summary: "融合操作、Softmax 内核、在线算法以及实际内核开发技巧"
tags: ["高级", "融合", "softmax", "attention"]
---

# 高级模式

在最后一章中，我们将探索实际深度学习中使用的高级内核模式：融合操作和 Softmax 内核。

## 内核融合

内核融合将多个操作合并为一个 GPU 内核，消除了中间的内存读写：

```
未融合: 加载 A → 计算 B → 存储 B → 加载 B → 计算 C → 存储 C
融合:   加载 A → 计算 B → 计算 C → 存储 C
```

这节省了内存带宽——通常是现代 GPU 的瓶颈。

## 融合 Softmax 内核

Softmax 是融合的绝佳示例。标准公式：

```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
```

这需要三次遍历（max、exp-sum、归一化）。在融合内核中，我们对每行只做一次遍历：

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

    row = tl.load(input_ptr + row_start + col_offsets, mask=mask, other=float('-inf'))

    row_max = tl.max(row, axis=0)
    numerator = tl.exp(row - row_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    tl.store(output_ptr + row_start + col_offsets, softmax_output, mask=mask)

# 测试
M, N = 128, 64
x = torch.randn(M, N, device='cuda')
output = torch.empty_like(x)

softmax_kernel[(M,)](x, output, N, x.stride(0), BLOCK_SIZE=64)

expected = torch.softmax(x, dim=1)
print(f"Softmax 正确: {torch.allclose(output, expected, atol=1e-5)}")
print(f"最大误差: {(output - expected).abs().max().item():.2e}")
print(f"每行之和 ≈ 1: {output.sum(dim=1)[:5].tolist()}")
```

## 融合 Add + ReLU

一个简单但常见的融合模式：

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
print(f"融合 add+relu 正确: {torch.allclose(out, expected)}")
```

## 实际内核开发技巧

1. **从简单开始**：先实现正确的版本，再优化
2. **与 PyTorch 对比测试**：始终用 `torch.allclose` 验证正确性
3. **优化前先分析**：使用 `triton.testing.do_bench` 进行测量
4. **融合操作**：寻找逐元素操作链进行融合
5. **注意精度**：即使输入是 fp16，也使用 `tl.float32` 进行累加
6. **处理边界情况**：非 2 的幂次大小、空张量、大维度

## 恭喜！

你已经完成了 Triton 教程系列！现在你知道如何：
- 用 `@triton.jit` 在 Python 中编写 GPU 内核
- 用 `tl.load` 和 `tl.store` 处理内存
- 使用归约和 `tl.dot` 进行块级编程
- 用 `@triton.autotune` 优化性能
- 构建实际操作的融合内核

前往**实战**部分，通过动手练习来检验你的技能吧！
