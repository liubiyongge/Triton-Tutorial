---
title: "块级编程"
order: 5
summary: "二维网格、基于分块的矩阵乘法、tl.dot、共享内存和归约模式"
tags: ["中级", "矩阵", "dot", "归约"]
---

# 块级编程

Triton 的强大之处在于其块级编程模型。在本章中，我们将探索二维网格、基于分块的算法和归约操作。

## 归约操作

归约通过对元素应用操作（求和、最大值、最小值）来折叠一个维度。Triton 提供了内置的归约函数：

```python
tl.sum(x, axis=0)   # 沿轴 0 求和
tl.max(x, axis=0)   # 沿轴 0 取最大值
tl.min(x, axis=0)   # 沿轴 0 取最小值
```

### 示例：按行求和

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

    row_ptr = input_ptr + row_idx * stride_m
    row = tl.load(row_ptr + col_offsets * stride_n, mask=mask, other=0.0)

    row_sum = tl.sum(row, axis=0)

    tl.store(output_ptr + row_idx, row_sum)

# 测试
M, N = 128, 64
x = torch.randn(M, N, device='cuda')
output = torch.empty(M, device='cuda')

row_sum_kernel[(M,)](x, output, M, N, x.stride(0), x.stride(1), BLOCK_N=64)

expected = x.sum(dim=1)
print(f"按行求和正确: {torch.allclose(output, expected, atol=1e-4)}")
```

## 基于分块的矩阵乘法

矩阵乘法是基于分块的 GPU 编程的经典示例。思路如下：

1. 将矩阵 A (M x K) 和 B (K x N) 分成小块
2. 每个程序计算输出 C (M x N) 的一个小块
3. 通过遍历 K 维度累积部分结果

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

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)

        a_offsets = rm[:, None] * stride_am + rk[None, :] * stride_ak
        a_mask = (rm[:, None] < M) & (rk[None, :] < K)
        a_tile = tl.load(a_ptr + a_offsets, mask=a_mask, other=0.0)

        b_offsets = rk[:, None] * stride_bk + rn[None, :] * stride_bn
        b_mask = (rk[:, None] < K) & (rn[None, :] < N)
        b_tile = tl.load(b_ptr + b_offsets, mask=b_mask, other=0.0)

        acc += tl.dot(a_tile, b_tile)

    c_offsets = rm[:, None] * stride_cm + rn[None, :] * stride_cn
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptr + c_offsets, acc, mask=c_mask)

# 测试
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
print(f"矩阵乘法正确: {torch.allclose(c, expected, atol=1e-2)}")
print(f"最大误差: {(c - expected).abs().max().item():.4f}")
```

## tl.dot 函数

`tl.dot(a, b)` 对两个二维块执行矩阵乘法：
- 输入：`a` 形状 [M, K]，`b` 形状 [K, N]
- 输出：形状 [M, N]
- 直接映射到 GPU tensor core 以获得最佳性能

## 要点总结

1. 归约操作（`tl.sum`、`tl.max`、`tl.min`）沿指定轴操作
2. 基于分块的算法将问题拆分为块并迭代
3. `tl.dot` 是矩阵操作的关键原语
4. 二维网格让你为每个程序实例分配一个块
5. 累加器模式：用零初始化，在循环中累积，存储一次
