---
title: "内存操作"
order: 3
summary: "深入学习 tl.load、tl.store、掩码模式、指针运算和边界处理"
tags: ["中级", "内存", "load", "store"]
---

# 内存操作

内存操作是每个 Triton 内核的基础。在本章中，我们将探索如何高效地从 GPU 内存读取和写入数据。

## 指针运算

在 Triton 中，张量通过指针访问。指针运算与 C 语言类似：

```python
# 如果 x_ptr 指向 float32 数组的起始位置：
# x_ptr + 0 → 第一个元素
# x_ptr + 1 → 第二个元素
# x_ptr + n → 第 (n+1) 个元素
```

与 C 不同的是，Triton 指针是**按元素索引**的（不是按字节），所以 `x_ptr + 1` 始终指向下一个元素，无论数据类型如何。

## tl.load — 从内存读取

`tl.load` 从全局内存读取一个块的元素：

```python
data = tl.load(ptr + offsets, mask=mask, other=0.0)
```

参数：
- `ptr + offsets`：从哪里读取（元素地址）
- `mask`：布尔掩码——实际加载哪些元素
- `other`：被掩码屏蔽位置的默认值（默认：0）

## tl.store — 写入内存

`tl.store` 将一个块的元素写入全局内存：

```python
tl.store(ptr + offsets, values, mask=mask)
```

## 高级掩码模式

### 带掩码的逐元素操作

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

# 测试
x = torch.randn(1000, device='cuda')
output = torch.empty_like(x)
grid = lambda meta: (triton.cdiv(1000, meta['BLOCK_SIZE']),)
relu_kernel[grid](x, output, 1000, BLOCK_SIZE=256)

print(f"全部非负: {(output >= 0).all().item()}")
print(f"与 PyTorch 匹配: {torch.allclose(output, torch.relu(x))}")
```

### 二维内存访问

对于二维数组（矩阵），你需要处理行和列的偏移量：

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def transpose_kernel(
    input_ptr, output_ptr,
    M, N,
    stride_im, stride_in,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    in_offsets = rm[:, None] * stride_im + rn[None, :] * stride_in
    mask = mask_m[:, None] & mask_n[None, :]
    tile = tl.load(input_ptr + in_offsets, mask=mask)

    out_offsets = rn[:, None] * stride_om + rm[None, :] * stride_on
    out_mask = mask_n[:, None] & mask_m[None, :]
    tl.store(output_ptr + out_offsets, tl.trans(tile), mask=out_mask)

# 测试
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

print(f"转置正确: {torch.allclose(output, x.T)}")
```

## 步长参数

步长告诉你移动到下一行/列需要跳过多少个元素：

```python
# 对于连续的 M x N 矩阵：
# stride_m = N（跳过 N 个元素到下一行）
# stride_n = 1（跳过 1 个元素到下一列）

# 在 PyTorch 中：tensor.stride(dim)
x.stride(0)  # 行步长
x.stride(1)  # 列步长
```

## 要点总结

1. Triton 中的指针按元素索引，不是按字节
2. `tl.load` 和 `tl.store` 操作元素块
3. 始终使用掩码处理边界
4. 使用 `tl.load` 的 `other` 参数设置安全默认值
5. 二维访问使用 `[:, None]` 和 `[None, :]` 的广播模式
6. 从主机传递步长以处理非连续张量

## 下一步

在下一章中，我们将学习块级编程：归约操作、矩阵乘法以及如何使用 `tl.dot`。
