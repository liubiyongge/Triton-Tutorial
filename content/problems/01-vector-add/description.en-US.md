# Vector Addition

Implement a Triton kernel that performs element-wise addition of two vectors.

## Description

Given two 1D tensors `x` and `y` of the same size, compute `output = x + y` using a Triton GPU kernel.

## Requirements

1. Implement the `add_kernel` function decorated with `@triton.jit`
2. Implement the `vector_add` wrapper function that:
   - Creates the output tensor
   - Calculates the grid size
   - Launches the kernel
   - Returns the result
3. Handle non-power-of-2 input sizes correctly (use masking)

## Example

```
Input:  x = [1.0, 2.0, 3.0], y = [4.0, 5.0, 6.0]
Output: [5.0, 7.0, 9.0]
```

## Constraints

- Input tensors are 1D, same size, on CUDA device
- Input sizes can be any positive integer (not necessarily power of 2)
