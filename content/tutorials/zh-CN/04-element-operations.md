---
title: "逐元素操作与内置函数"
order: 4
summary: "掌握 tl.where、tl.abs、tl.exp、tl.log、类型转换、数学函数，并构建激活函数内核"
tags: ["中级", "操作", "where", "数学函数"]
---

# 逐元素操作与内置函数

Triton 提供了丰富的逐元素操作和数学函数，可直接在 GPU 上运行。在本章中，我们将探索最重要的操作，并用它们构建实用的激活函数内核。

## tl.where — 条件选择

`tl.where` 是最常用的操作之一。它根据条件从两个来源中选择元素，类似于 `numpy.where` 或 `torch.where`：

```python
result = tl.where(condition, true_value, false_value)
```

- `condition`：布尔张量
- `true_value`：条件为 True 时使用的值
- `false_value`：条件为 False 时使用的值

### 示例：用 tl.where 实现 ReLU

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
    # ReLU: 如果 x > 0 则取 x，否则取 0
    out = tl.where(x > 0, x, 0.0)
    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(1000, device='cuda')
out = torch.empty_like(x)
relu_kernel[(triton.cdiv(1000, 256),)](x, out, 1000, BLOCK=256)
print(f"ReLU 正确: {torch.allclose(out, torch.relu(x))}")
```

### tl.where 用于掩码计算

当 `BLOCK_SIZE > n_elements` 时，`tl.where` 对于将无效位置清零至关重要：

```python
# 常见模式：在归约前将填充位置清零
row = tl.load(ptr + offsets, mask=mask, other=0.0)
safe_row = tl.where(mask, row, 0.0)  # 显式清零以确保计算正确
mean = tl.sum(safe_row, axis=0) / n_cols
```

## 数学函数

Triton 提供了硬件加速的数学函数，它们映射到 GPU 硬件指令：

### 指数与对数

```python
tl.exp(x)      # e^x
tl.log(x)      # ln(x)，自然对数
tl.exp2(x)     # 2^x
tl.log2(x)     # 以 2 为底的对数
```

### 幂与根号

```python
tl.sqrt(x)     # 平方根
x * x          # 平方（直接相乘）
```

### 三角函数

```python
tl.cos(x)      # 余弦
tl.sin(x)      # 正弦
```

### 绝对值与比较

```python
tl.abs(x)          # |x|
tl.maximum(a, b)   # 逐元素 max(a, b)
tl.minimum(a, b)   # 逐元素 min(a, b)
tl.clamp(x, min, max)  # 将 x 限制在 [min, max] 范围内
```

## 类型转换

使用 `.to()` 进行数据类型转换。这在混合精度内核中非常重要：

```python
x_f32 = x_f16.to(tl.float32)   # 向上转换以提高精度
result_f16 = result.to(tl.float16)  # 向下转换以节省存储
```

常用类型：`tl.float16`、`tl.bfloat16`、`tl.float32`、`tl.int32`、`tl.int64`、`tl.bool`

## 实战示例：GELU 激活函数

GELU（高斯误差线性单元）是 Transformer 中的标准激活函数。近似公式：

```
GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
```

由于 Triton 没有 `tl.tanh`，我们通过 `tanh(x) = 2 * sigmoid(2x) - 1` 来计算，其中 `sigmoid(x) = 1 / (1 + exp(-x))`：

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

    # 常数
    sqrt_2_over_pi = 0.7978845608  # sqrt(2/pi)
    coeff = 0.044715

    # 通过 sigmoid 近似 tanh: tanh(z) = 2*sigmoid(2z) - 1
    z = sqrt_2_over_pi * (x + coeff * x * x * x)
    tanh_z = 2.0 / (1.0 + tl.exp(-2.0 * z)) - 1.0

    out = 0.5 * x * (1.0 + tanh_z)
    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(2048, device='cuda')
out = torch.empty_like(x)
gelu_kernel[(triton.cdiv(2048, 256),)](x, out, 2048, BLOCK=256)
expected = torch.nn.functional.gelu(x, approximate='tanh')
print(f"GELU 正确: {torch.allclose(out, expected, atol=1e-5)}")
print(f"最大误差: {(out - expected).abs().max().item():.2e}")
```

## 实战示例：融合 Clamp + 绝对值

多个逐元素操作可以融合到一个内核中：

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

    # 融合操作: abs -> clamp
    x_abs = tl.abs(x)
    out = tl.minimum(tl.maximum(x_abs, lo), hi)

    tl.store(out_ptr + offs, out, mask=mask)

x = torch.randn(1000, device='cuda')
out = torch.empty_like(x)
fused_clamp_abs_kernel[(triton.cdiv(1000, 256),)](x, out, 0.1, 2.0, 1000, BLOCK=256)
expected = x.abs().clamp(0.1, 2.0)
print(f"融合 clamp+abs 正确: {torch.allclose(out, expected)}")
```

## 实战示例：Leaky ReLU

Leaky ReLU 使用 `tl.where` 对负数区域应用斜率：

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
print(f"Leaky ReLU 正确: {torch.allclose(out, expected)}")
```

## 操作速查表

| 操作 | 语法 | 描述 |
|------|------|------|
| `tl.where(c, a, b)` | 条件选择 | 如果 `c` 则 `a`，否则 `b` |
| `tl.abs(x)` | 绝对值 | `|x|` |
| `tl.exp(x)` | 指数函数 | `e^x` |
| `tl.log(x)` | 自然对数 | `ln(x)` |
| `tl.sqrt(x)` | 平方根 | `√x` |
| `tl.cos(x)` / `tl.sin(x)` | 三角函数 | 余弦 / 正弦 |
| `tl.maximum(a, b)` | 逐元素最大值 | `max(a, b)` |
| `tl.minimum(a, b)` | 逐元素最小值 | `min(a, b)` |
| `x.to(tl.float32)` | 类型转换 | 转换数据类型 |
| `tl.zeros(shape, dtype)` | 创建零张量 | 全零的块 |
| `tl.full(shape, val, dtype)` | 创建常量张量 | 填充值为 `val` 的块 |

## 要点总结

1. `tl.where` 是主要的分支机制——GPU 内核避免在数据上使用 `if/else`
2. 数学函数（`exp`、`log`、`sqrt`、`cos`、`sin`）映射到快速的 GPU 硬件指令
3. `tl.maximum` / `tl.minimum` 是逐元素操作；`tl.max` / `tl.min` 是归约操作——不要混淆
4. 在混合精度内核中始终使用 `.to()` 进行显式类型转换
5. 将多个逐元素操作融合到一个内核中可以节省内存带宽

## 下一步

在下一章中，我们将学习块级编程：归约操作、矩阵乘法以及如何使用 `tl.dot`。
