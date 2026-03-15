# Row-wise Softmax

Implement a numerically stable softmax kernel that operates on each row of a 2D matrix.

## Description

Given a 2D tensor of shape `(M, N)`, compute the softmax along each row:

```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
```

The subtraction of `max(x)` per row ensures numerical stability.

## Requirements

1. Implement a `softmax_kernel` with `@triton.jit`
2. Implement a `softmax` wrapper function
3. Must be numerically stable (subtract row max before exp)
4. Each program should process one row

## Constraints

- Input is 2D `(M, N)` on CUDA, N <= 4096
- Output has the same shape, each row sums to 1.0
