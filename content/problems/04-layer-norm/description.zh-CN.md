# 层归一化

实现一个融合的层归一化内核。

## 描述

给定二维输入 `(M, N)`，计算每行的层归一化：

```
mean = sum(x) / N
var = sum((x - mean)^2) / N
output = (x - mean) / sqrt(var + eps)
```

## 要求

1. 用 `@triton.jit` 实现 `layer_norm_kernel`
2. 实现 `layer_norm` 包装函数（eps=1e-5）
3. 每个程序处理一行
4. 在单个内核中计算均值和方差

## 约束

- 输入是 CUDA 上的二维张量 `(M, N)`，N <= 4096
- eps = 1e-5
