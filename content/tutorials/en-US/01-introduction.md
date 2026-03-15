---
title: "Introduction to Triton"
order: 1
summary: "What is Triton, why use it, GPU programming model overview, and environment setup"
tags: ["beginner", "introduction", "setup"]
---

# Introduction to Triton

## What is Triton?

Triton is an open-source programming language and compiler developed by OpenAI, designed to make writing GPU kernels as easy as writing NumPy code. It provides a Python-based DSL (Domain-Specific Language) that allows developers to write highly optimized GPU code without needing deep knowledge of CUDA.

## Why Triton?

| Feature | CUDA | Triton |
|---------|------|--------|
| Language | C/C++ | Python |
| Learning Curve | Steep | Gentle |
| Memory Management | Manual | Automatic |
| Performance | Expert-level | Near-expert |
| Portability | NVIDIA only | Multi-backend |

Key advantages:
- **Python-native**: Write GPU kernels in pure Python
- **Automatic optimization**: The compiler handles memory coalescing, shared memory, and thread scheduling
- **Block-level programming**: Think in blocks, not individual threads
- **Easy integration**: Works seamlessly with PyTorch tensors

## GPU Programming Model

In traditional GPU programming (CUDA), you think about individual threads. In Triton, you think about **blocks** (groups of elements processed together):

```
CUDA:    Thread 0  Thread 1  Thread 2  ... Thread N
Triton:  [====Block 0====]  [====Block 1====]  ... [Block M]
```

Each Triton kernel processes one block at a time. The key concepts are:

- **Program ID** (`tl.program_id`): Identifies which block this kernel instance is processing
- **Block size** (`BLOCK_SIZE`): How many elements each block handles
- **Grid**: How many blocks to launch

## Environment Setup

Triton requires Python 3.8+ and a CUDA-capable GPU. Install it with:

```triton-interactive
import triton
import torch

print(f"Triton version: {triton.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
```

## Your First Taste

Here's a preview of what a Triton kernel looks like. Don't worry about understanding every line yet - we'll cover each concept in the following chapters:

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

# Test it
size = 1024
x = torch.rand(size, device='cuda')
y = torch.rand(size, device='cuda')
output = torch.empty(size, device='cuda')

grid = lambda meta: (triton.cdiv(size, meta['BLOCK_SIZE']),)
add_kernel[grid](x, y, output, size, BLOCK_SIZE=256)

print(f"Max difference: {(output - (x + y)).abs().max().item():.2e}")
print("Vector addition successful!")
```

## What's Next?

In the next chapter, we'll break down this example line by line and write our first kernel from scratch.
