---
title: "性能优化与自动调优"
order: 6
summary: "使用 @triton.autotune、triton.testing 进行基准测试、与 PyTorch 性能对比"
tags: ["高级", "autotune", "基准测试", "性能"]
---

# 性能优化与自动调优

编写正确的内核只是成功的一半。在本章中，我们将学习如何使用 Triton 的自动调优系统来优化内核性能。

## @triton.autotune 装饰器

不同的 GPU 硬件和输入大小可能受益于不同的块大小。与其猜测，不如让 Triton 尝试多种配置并选择最佳的：

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 64}),
        triton.Config({'BLOCK_SIZE': 128}),
        triton.Config({'BLOCK_SIZE': 256}),
        triton.Config({'BLOCK_SIZE': 512}),
        triton.Config({'BLOCK_SIZE': 1024}),
    ],
    key=['n_elements'],  # 当这个参数变化时重新调优
)
@triton.jit
def my_kernel(..., BLOCK_SIZE: tl.constexpr):
    ...
```

`key` 参数指定哪些参数会影响性能。Triton 会为每种唯一的 key 组合缓存最佳配置。

## 性能基准测试

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)

def triton_add(x, y):
    output = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, output, n, BLOCK_SIZE=1024)
    return output

import time

sizes = [1024, 10240, 102400, 1024000]
for size in sizes:
    x = torch.rand(size, device='cuda')
    y = torch.rand(size, device='cuda')

    for _ in range(10):
        triton_add(x, y)
        torch.add(x, y)
    torch.cuda.synchronize()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        triton_add(x, y)
    torch.cuda.synchronize()
    triton_time = (time.perf_counter() - t0) / 100

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        torch.add(x, y)
    torch.cuda.synchronize()
    torch_time = (time.perf_counter() - t0) / 100

    print(f"大小 {size:>8d}: Triton {triton_time*1e6:8.1f}us | PyTorch {torch_time*1e6:8.1f}us | 比率: {triton_time/torch_time:.2f}x")
```

## 配置参数

除了 `BLOCK_SIZE`，还可以调优许多参数：

```python
triton.Config(
    {'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32},
    num_stages=3,    # 内存操作的流水线阶段
    num_warps=4,     # 每个块的 warp 数量
)
```

- **num_stages**：控制内存流水线深度（越高 = 越多的延迟隐藏）
- **num_warps**：控制块内的并行度（每个 warp 32 个线程）

## 性能优化技巧

1. **选择 2 的幂次块大小**：GPU 硬件为此优化
2. **最大化内存合并**：访问连续的内存地址
3. **平衡占用率**：不要每个块使用过多的共享内存
4. **使用 float16/bfloat16**：当精度允许时，可以减半内存带宽
5. **最小化全局内存访问**：在寄存器/共享内存中重用数据

## 要点总结

1. `@triton.autotune` 自动找到最优内核参数
2. `key` 参数控制何时重新调优
3. 始终与基线（PyTorch/CUDA）进行基准对比
4. `num_stages` 和 `num_warps` 是重要的调优旋钮
5. 性能依赖于硬件，所以始终在目标 GPU 上测试
