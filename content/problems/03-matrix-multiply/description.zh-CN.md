# 矩阵乘法

使用 Triton 实现基于分块的矩阵乘法内核。

## 描述

给定矩阵 A (M x K) 和 B (K x N)，使用分块方法和 `tl.dot` 计算 C = A @ B。

## 要求

1. 用 `@triton.jit` 实现 `matmul_kernel`，使用二维网格
2. 实现启动内核的 `matmul` 包装函数
3. 使用基于分块的累积：按块遍历 K 维度
4. 使用 `tl.dot` 进行分块乘法

## 约束

- A 形状 (M, K)，B 形状 (K, N)，输出形状 (M, N)
- 所有矩阵在 CUDA 上，float32
- M, N, K <= 512
