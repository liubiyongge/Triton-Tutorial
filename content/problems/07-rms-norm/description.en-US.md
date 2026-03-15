# RMS Normalization

Implement a fused RMS Normalization (Root Mean Square Normalization) kernel using Triton.

## Description

RMSNorm is a simplification of Layer Normalization that removes the mean-centering step. Given a 2D input `(M, N)`, compute RMSNorm for each row:

```
rms = sqrt(mean(x^2) + eps)
output = x / rms
```

Equivalently:

```
rms = sqrt(sum(x_i^2) / N + eps)
output_i = x_i / rms
```

RMSNorm is widely used in modern LLMs (e.g., LLaMA, Gemma) as a more efficient alternative to LayerNorm.

## Requirements

1. Implement `rms_norm_kernel` with `@triton.jit`
2. Implement `rms_norm` wrapper function (eps=1e-6)
3. Each program should process one row
4. Handle non-power-of-2 column sizes correctly with masking

## Example

```
Input:  x = [[1.0, 2.0, 3.0],
             [4.0, 5.0, 6.0]]

Row 0: rms = sqrt((1+4+9)/3 + eps) = sqrt(4.667 + eps) ≈ 2.160
       output = [0.463, 0.926, 1.389]

Row 1: rms = sqrt((16+25+36)/3 + eps) = sqrt(25.667 + eps) ≈ 5.066
       output = [0.790, 0.987, 1.185]
```

## Constraints

- Input is 2D `(M, N)` on CUDA, float32
- N <= 4096
- eps = 1e-6
