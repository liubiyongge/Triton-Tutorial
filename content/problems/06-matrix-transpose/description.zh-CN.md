# 矩阵转置

使用 Triton 实现矩阵转置内核。

## 描述

给定形状为 `(M, N)` 的二维矩阵，生成其形状为 `(N, M)` 的转置。

## 要求

1. 用 `@triton.jit` 实现 `transpose_kernel`，使用二维网格
2. 实现 `transpose` 包装函数
3. 处理非方阵和非对齐大小

## 约束

- 输入是 CUDA 上的二维张量 `(M, N)`，float32
- M, N <= 1024
