# RMS 归一化

使用 Triton 实现融合的 RMS 归一化（均方根归一化）内核。

## 描述

RMSNorm 是层归一化的简化版本，去掉了中心化步骤。给定二维输入 `(M, N)`，计算每行的 RMSNorm：

```
rms = sqrt(mean(x^2) + eps)
output = x / rms
```

等价于：

```
rms = sqrt(sum(x_i^2) / N + eps)
output_i = x_i / rms
```

RMSNorm 在现代大语言模型（如 LLaMA、Gemma）中广泛使用，是 LayerNorm 更高效的替代方案。

## 要求

1. 用 `@triton.jit` 实现 `rms_norm_kernel`
2. 实现 `rms_norm` 包装函数（eps=1e-6）
3. 每个程序处理一行
4. 使用掩码正确处理非 2 的幂次列大小

## 示例

```
输入:  x = [[1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0]]

第 0 行: rms = sqrt((1+4+9)/3 + eps) = sqrt(4.667 + eps) ≈ 2.160
         output = [0.463, 0.926, 1.389]

第 1 行: rms = sqrt((16+25+36)/3 + eps) = sqrt(25.667 + eps) ≈ 5.066
         output = [0.790, 0.987, 1.185]
```

## 约束

- 输入是 CUDA 上的二维张量 `(M, N)`，float32
- N <= 4096
- eps = 1e-6
