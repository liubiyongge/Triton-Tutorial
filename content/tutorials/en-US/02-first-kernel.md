---
title: "Writing Your First Kernel"
order: 2
summary: "Learn @triton.jit, program_id, arange, grid functions, and build a vector addition kernel"
tags: ["beginner", "kernel", "jit"]
---

# Writing Your First Kernel

In this chapter, you'll write a complete Triton kernel from scratch — a vector addition that adds two arrays element-by-element on the GPU.

## The @triton.jit Decorator

Every Triton kernel starts with the `@triton.jit` decorator. This tells the Triton compiler to JIT-compile the function into GPU machine code:

```python
import triton
import triton.language as tl

@triton.jit
def my_kernel(...):
    # GPU code goes here
    pass
```

Inside a `@triton.jit` function, you can only use Triton language primitives (`tl.*`), not regular Python operations.

## Understanding program_id

When you launch a kernel, Triton creates many instances (called **programs**) that run in parallel. Each program gets a unique ID:

```
Grid: [Program 0] [Program 1] [Program 2] ... [Program N-1]
```

Use `tl.program_id(axis=0)` to get the current program's index:

```python
pid = tl.program_id(axis=0)  # Which block am I?
```

## The arange Function

`tl.arange(start, end)` creates a range of indices within a block, similar to `numpy.arange`:

```python
# If BLOCK_SIZE = 4:
# tl.arange(0, 4) = [0, 1, 2, 3]
offsets = tl.arange(0, BLOCK_SIZE)
```

## Putting It Together: Vector Addition

Let's build a vector addition kernel step by step:

```triton-interactive
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr,      # Pointer to first input vector
    y_ptr,      # Pointer to second input vector
    output_ptr, # Pointer to output vector
    n_elements, # Total number of elements
    BLOCK_SIZE: tl.constexpr,  # Number of elements per block
):
    # Step 1: Determine which block we are
    pid = tl.program_id(axis=0)

    # Step 2: Calculate the offsets this block will process
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # Step 3: Create a mask for boundary handling
    # (last block may extend beyond the array)
    mask = offsets < n_elements

    # Step 4: Load data from global memory
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # Step 5: Perform the computation
    output = x + y

    # Step 6: Store results back to global memory
    tl.store(output_ptr + offsets, output, mask=mask)

# --- Host code ---
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    n_elements = output.numel()

    # Calculate grid size (how many blocks we need)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    # Launch the kernel
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output

# Test
torch.manual_seed(0)
size = 98432  # Intentionally not a power of 2
x = torch.rand(size, device='cuda')
y = torch.rand(size, device='cuda')

output_triton = add(x, y)
output_torch = x + y

print(f"Input size: {size}")
print(f"Max difference: {(output_triton - output_torch).abs().max().item():.2e}")
print(f"Results match: {torch.allclose(output_triton, output_torch)}")
```

## How the Grid Works

The **grid** determines how many program instances to launch:

```python
grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
```

- `triton.cdiv(a, b)` computes ceil division: `ceil(a / b)`
- For `n_elements=98432` and `BLOCK_SIZE=1024`: `ceil(98432/1024) = 97` blocks
- The grid is a tuple of dimensions — `(97,)` means a 1D grid with 97 programs

## The constexpr Parameter

Parameters marked with `tl.constexpr` are **compile-time constants**. Triton compiles a separate kernel for each unique value, enabling aggressive optimization:

```python
BLOCK_SIZE: tl.constexpr  # Known at compile time
n_elements                 # Known at runtime
```

## The Masking Pattern

The last block may extend beyond the array. The mask prevents out-of-bounds access:

```
Array:  [0] [1] [2] [3] [4] [5] [6]    (7 elements)
Block 0: [0] [1] [2] [3]                (BLOCK_SIZE=4)
Block 1: [4] [5] [6] [X]  ← mask=[T,T,T,F]
```

## Key Takeaways

1. Decorate kernels with `@triton.jit`
2. Use `tl.program_id()` to identify each block
3. Use `tl.arange()` to create element offsets within a block
4. Always mask the last block to avoid out-of-bounds access
5. Use `tl.load()` / `tl.store()` for memory operations
6. Launch kernels with `kernel[grid](...)`

## What's Next?

In the next chapter, we'll dive deeper into memory operations: loading, storing, and advanced masking patterns.
