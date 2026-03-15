---
title: "Performance & Auto-Tuning"
order: 6
summary: "Using @triton.autotune, benchmarking with triton.testing, and comparing performance vs PyTorch"
tags: ["advanced", "autotune", "benchmark", "performance"]
---

# Performance & Auto-Tuning

Writing a correct kernel is only half the battle. In this chapter, we'll learn how to make kernels fast using Triton's auto-tuning system.

## The @triton.autotune Decorator

Different GPU hardware and input sizes may benefit from different block sizes. Instead of guessing, let Triton try multiple configurations and pick the best one:

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 64}),
        triton.Config({'BLOCK_SIZE': 128}),
        triton.Config({'BLOCK_SIZE': 256}),
        triton.Config({'BLOCK_SIZE': 512}),
        triton.Config({'BLOCK_SIZE': 1024}),
    ],
    key=['n_elements'],  # Re-tune when this changes
)
@triton.jit
def my_kernel(..., BLOCK_SIZE: tl.constexpr):
    ...
```

The `key` parameter specifies which arguments affect performance. Triton caches the best config for each unique key combination.

## Benchmarking with triton.testing

Triton provides a built-in benchmarking utility:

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

# Simple benchmark
import time

sizes = [1024, 10240, 102400, 1024000]
for size in sizes:
    x = torch.rand(size, device='cuda')
    y = torch.rand(size, device='cuda')

    # Warmup
    for _ in range(10):
        triton_add(x, y)
        torch.add(x, y)
    torch.cuda.synchronize()

    # Benchmark Triton
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        triton_add(x, y)
    torch.cuda.synchronize()
    triton_time = (time.perf_counter() - t0) / 100

    # Benchmark PyTorch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        torch.add(x, y)
    torch.cuda.synchronize()
    torch_time = (time.perf_counter() - t0) / 100

    print(f"Size {size:>8d}: Triton {triton_time*1e6:8.1f}us | PyTorch {torch_time*1e6:8.1f}us | Ratio: {triton_time/torch_time:.2f}x")
```

## Config Parameters

Beyond `BLOCK_SIZE`, you can tune many parameters:

```python
triton.Config(
    {'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32},
    num_stages=3,    # Pipeline stages for memory operations
    num_warps=4,     # Number of warps per block
)
```

- **num_stages**: Controls memory pipeline depth (higher = more latency hiding)
- **num_warps**: Controls parallelism within a block (32 threads per warp)

## Performance Tips

1. **Choose power-of-2 block sizes**: GPU hardware is optimized for these
2. **Maximize memory coalescing**: Access consecutive memory addresses
3. **Balance occupancy**: Don't use too much shared memory per block
4. **Use float16/bfloat16**: When precision allows, halves memory bandwidth
5. **Minimize global memory access**: Reuse data in registers/shared memory

## Key Takeaways

1. `@triton.autotune` automatically finds optimal kernel parameters
2. The `key` parameter controls when to re-tune
3. Always benchmark against the baseline (PyTorch/CUDA)
4. `num_stages` and `num_warps` are important tuning knobs
5. Performance depends on hardware, so always test on your target GPU
