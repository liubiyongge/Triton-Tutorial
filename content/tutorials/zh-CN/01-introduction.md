---
title: "Triton 入门介绍"
order: 1
summary: "了解 Triton 是什么、为什么使用它、GPU 编程模型概述以及环境搭建"
tags: ["入门", "介绍", "环境搭建"]
---

# Triton 入门介绍

## 什么是 Triton？

Triton 是由 OpenAI 开发的开源编程语言和编译器，旨在让编写 GPU 内核像编写 NumPy 代码一样简单。它提供了一种基于 Python 的 DSL（领域特定语言），使开发者无需深入了解 CUDA 就能编写高度优化的 GPU 代码。

## 为什么选择 Triton？

| 特性 | CUDA | Triton |
|------|------|--------|
| 语言 | C/C++ | Python |
| 学习曲线 | 陡峭 | 平缓 |
| 内存管理 | 手动 | 自动 |
| 性能 | 专家级 | 接近专家级 |
| 可移植性 | 仅 NVIDIA | 多后端 |

核心优势：
- **Python 原生**：用纯 Python 编写 GPU 内核
- **自动优化**：编译器自动处理内存合并、共享内存和线程调度
- **块级编程**：以块为单位思考，而非单个线程
- **易于集成**：与 PyTorch 张量无缝配合

## GPU 编程模型

在传统 GPU 编程（CUDA）中，你需要考虑单个线程。在 Triton 中，你以**块**（一组一起处理的元素）为单位思考：

```
CUDA:    线程 0  线程 1  线程 2  ... 线程 N
Triton:  [=====块 0=====]  [=====块 1=====]  ... [块 M]
```

每个 Triton 内核一次处理一个块。关键概念包括：

- **程序 ID** (`tl.program_id`)：标识当前内核实例正在处理哪个块
- **块大小** (`BLOCK_SIZE`)：每个块处理的元素数量
- **网格** (Grid)：需要启动多少个块

## 环境搭建

Triton 需要 Python 3.8+ 和支持 CUDA 的 GPU。验证环境：

```triton-interactive
import triton
import torch

print(f"Triton 版本: {triton.__version__}")
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA 版本: {torch.version.cuda}")
```

## 初体验

下面是一个 Triton 内核的预览。不用担心暂时看不懂每一行——我们将在接下来的章节中逐一讲解：

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

# 测试
size = 1024
x = torch.rand(size, device='cuda')
y = torch.rand(size, device='cuda')
output = torch.empty(size, device='cuda')

grid = lambda meta: (triton.cdiv(size, meta['BLOCK_SIZE']),)
add_kernel[grid](x, y, output, size, BLOCK_SIZE=256)

print(f"最大误差: {(output - (x + y)).abs().max().item():.2e}")
print("向量加法成功！")
```

## 下一步

在下一章中，我们将逐行拆解这个示例，并从零开始编写第一个内核。
