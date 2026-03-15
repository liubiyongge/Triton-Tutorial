# 在线 Softmax 注意力

实现一个融合的在线 softmax 注意力内核，在**单个内核**中计算 `softmax(Q @ K^T / sqrt(d)) @ V`，无需实例化完整的注意力矩阵。

## 描述

标准注意力机制会计算完整的 `(seq_len, seq_len)` 注意力分数矩阵，需要 O(N^2) 内存。在线 softmax（Flash Attention 的核心思想）通过分块处理 K/V 并维护运行时 softmax 统计量来避免这个问题。

给定形状为 `(seq_len, head_dim)` 的 Q、K、V 矩阵，计算：

```
Output = softmax(Q @ K^T / sqrt(head_dim)) @ V
```

### 在线 Softmax 算法

对于每个查询块（BLOCK_M 行）：

```
初始化: m = -inf, l = 0, O = 0

对于每个 K/V 块 (BLOCK_N 行):
    S = Q_block @ K_block^T * scale       -- 部分注意力分数
    m_new = max(m, rowmax(S))              -- 更新运行最大值
    alpha = exp(m - m_new)                 -- 校正因子
    P = exp(S - m_new)                     -- 未归一化的权重
    l = alpha * l + rowsum(P)              -- 运行分母
    O = alpha * O + P @ V_block            -- 运行加权和
    m = m_new

Output = O / l                             -- 最终归一化
```

核心思想：当新的块有更大的最大值时，将旧的累加器乘以 `alpha = exp(旧最大值 - 新最大值)` 来校正，在不存储完整注意力矩阵的情况下保持数值稳定性。

## 要求

1. 用 `@triton.jit` 实现 `online_softmax_attn_kernel`
2. 实现 `fused_attention(Q, K, V)` 包装函数
3. 每个程序处理 BLOCK_M 行查询，遍历**所有** K/V 的 BLOCK_N 大小的块
4. 使用 `tl.dot` 进行矩阵乘法（Q@K^T 和 P@V）
5. 所有操作融合在单个内核中 — 不在全局内存中实例化中间张量

## 约束

- Q、K、V：`(seq_len, head_dim)`，float32，CUDA
- `head_dim` 为 2 的幂，`head_dim` <= 128
- `seq_len` <= 512
