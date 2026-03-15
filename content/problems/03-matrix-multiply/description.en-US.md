# Matrix Multiplication

Implement a tiled matrix multiplication kernel using Triton.

## Description

Given matrices A (M x K) and B (K x N), compute C = A @ B using a tile-based approach with `tl.dot`.

## Requirements

1. Implement `matmul_kernel` with `@triton.jit` using a 2D grid
2. Implement `matmul` wrapper that launches the kernel
3. Use tile-based accumulation: iterate over K in blocks
4. Use `tl.dot` for the tile multiplication

## Constraints

- A is (M, K), B is (K, N), output is (M, N)
- All matrices on CUDA, float32
- M, N, K <= 512
