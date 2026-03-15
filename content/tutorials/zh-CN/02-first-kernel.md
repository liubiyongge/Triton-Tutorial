---
title: "编写你的第一个内核"
order: 2
summary: "学习 @triton.jit、program_id、arange、grid 函数，构建向量加法内核"
tags: ["入门", "内核", "jit"]
---

# 编写你的第一个内核

在本章中，你将从零开始编写一个完整的 Triton 内核——一个在 GPU 上逐元素相加两个数组的向量加法。

## @triton.jit 装饰器

每个 Triton 内核都以 `@triton.jit` 装饰器开始。它告诉 Triton 编译器将函数 JIT 编译为 GPU 机器码：

```python
import triton
import triton.language as tl

@triton.jit
def my_kernel(...):
    # GPU 代码写在这里
    pass
```

在 `@triton.jit` 函数内部，只能使用 Triton 语言原语（`tl.*`），不能使用普通 Python 操作。

## 理解 program_id

当你启动一个内核时，Triton 会创建许多并行运行的实例（称为**程序**）。每个程序都有一个唯一的 ID：

```
网格: [程序 0] [程序 1] [程序 2] ... [程序 N-1]
```

使用 `tl.program_id(axis=0)` 获取当前程序的索引：

```python
pid = tl.program_id(axis=0)  # 我是哪个块？
```

## arange 函数

`tl.arange(start, end)` 在块内创建一个索引范围，类似于 `numpy.arange`：

```python
# 如果 BLOCK_SIZE = 4：
# tl.arange(0, 4) = [0, 1, 2, 3]
offsets = tl.arange(0, BLOCK_SIZE)
```

## 完整实现：向量加法

让我们一步步构建一个向量加法内核：

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr,      # 第一个输入向量的指针
    y_ptr,      # 第二个输入向量的指针
    output_ptr, # 输出向量的指针
    n_elements, # 元素总数
    BLOCK_SIZE: tl.constexpr,  # 每个块处理的元素数
):
    # 第 1 步：确定我们是哪个块
    pid = tl.program_id(axis=0)

    # 第 2 步：计算当前块要处理的偏移量
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # 第 3 步：创建边界处理的掩码
    # （最后一个块可能超出数组范围）
    mask = offsets < n_elements

    # 第 4 步：从全局内存加载数据
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # 第 5 步：执行计算
    output = x + y

    # 第 6 步：将结果写回全局内存
    tl.store(output_ptr + offsets, output, mask=mask)

# --- 主机代码 ---
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    n_elements = output.numel()

    # 计算网格大小（需要多少个块）
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    # 启动内核
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output

# 测试
torch.manual_seed(0)
size = 98432  # 故意不是 2 的幂
x = torch.rand(size, device='cuda')
y = torch.rand(size, device='cuda')

output_triton = add(x, y)
output_torch = x + y

print(f"输入大小: {size}")
print(f"最大误差: {(output_triton - output_torch).abs().max().item():.2e}")
print(f"结果匹配: {torch.allclose(output_triton, output_torch)}")
```

## 网格如何工作

**网格**决定启动多少个程序实例：

```python
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
```

- `triton.cdiv(a, b)` 计算向上取整除法：`ceil(a / b)`
- 对于 `n_elements=98432` 和 `BLOCK_SIZE=1024`：`ceil(98432/1024) = 97` 个块
- 网格是一个维度元组——`(97,)` 表示有 97 个程序的一维网格

## constexpr 参数

标记为 `tl.constexpr` 的参数是**编译时常量**。Triton 会为每个唯一值编译一个单独的内核，从而实现激进的优化：

```python
BLOCK_SIZE: tl.constexpr  # 编译时已知
n_elements                 # 运行时已知
```

## 掩码模式

最后一个块可能会超出数组范围。掩码防止越界访问：

```
数组:  [0] [1] [2] [3] [4] [5] [6]    (7 个元素)
块 0:  [0] [1] [2] [3]                (BLOCK_SIZE=4)
块 1:  [4] [5] [6] [X]  ← mask=[T,T,T,F]
```

## 要点总结

1. 用 `@triton.jit` 装饰内核函数
2. 用 `tl.program_id()` 标识每个块
3. 用 `tl.arange()` 创建块内的元素偏移量
4. 始终对最后一个块使用掩码，避免越界访问
5. 用 `tl.load()` / `tl.store()` 进行内存操作
6. 用 `kernel[grid](...)` 启动内核

## 下一步

在下一章中，我们将深入学习内存操作：加载、存储和高级掩码模式。
