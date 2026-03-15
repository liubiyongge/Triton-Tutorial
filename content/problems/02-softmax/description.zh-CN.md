# 按行 Softmax

实现一个数值稳定的 Softmax 内核，对二维矩阵的每一行进行操作。

## 描述

给定一个形状为 `(M, N)` 的二维张量，计算每行的 softmax：

```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
```

每行减去 `max(x)` 确保数值稳定性。

## 要求

1. 用 `@triton.jit` 实现 `softmax_kernel`
2. 实现 `softmax` 包装函数
3. 必须数值稳定（在 exp 之前减去行最大值）
4. 每个程序处理一行

## 约束

- 输入是 CUDA 上的二维张量 `(M, N)`，N <= 4096
- 输出形状相同，每行之和为 1.0
