# Layer Normalization

Implement a fused Layer Normalization kernel.

## Description

Given a 2D input `(M, N)`, compute layer norm for each row:

```
mean = sum(x) / N
var = sum((x - mean)^2) / N
output = (x - mean) / sqrt(var + eps)
```

## Requirements

1. Implement `layer_norm_kernel` with `@triton.jit`
2. Implement `layer_norm` wrapper (eps=1e-5)
3. Each program processes one row
4. Compute mean and variance in a single kernel

## Constraints

- Input 2D `(M, N)` on CUDA, N <= 4096
- eps = 1e-5
