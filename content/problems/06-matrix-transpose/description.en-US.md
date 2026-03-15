# Matrix Transpose

Implement a matrix transpose kernel using Triton.

## Description

Given a 2D matrix of shape `(M, N)`, produce its transpose of shape `(N, M)`.

## Requirements

1. Implement `transpose_kernel` with `@triton.jit` using a 2D grid
2. Implement `transpose` wrapper function
3. Handle non-square matrices and non-aligned sizes

## Constraints

- Input is 2D `(M, N)` on CUDA, float32
- M, N <= 1024
