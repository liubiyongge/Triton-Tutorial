# 旋转位置编码 (RoPE)

使用 Triton 实现多头注意力的旋转位置编码内核。

## 描述

RoPE 通过旋转输入张量的维度对来编码位置信息。在本题中，旋转角度（cos/sin）已经**预先计算好**并传入内核——你的任务是高效地将旋转应用到多个注意力头上。

给定：
- 输入 `x`，形状为 `(num_heads, seq_len, head_dim)`，其中 `head_dim` 为偶数
- 预计算的 `cos` 和 `sin`，形状为 `(seq_len, head_dim // 2)`

对于每个头 `h`、位置 `pos` 和维度对索引 `k`：

```
out[h, pos, 2k]     = x[h, pos, 2k] * cos[pos, k] - x[h, pos, 2k+1] * sin[pos, k]
out[h, pos, 2k + 1] = x[h, pos, 2k] * sin[pos, k] + x[h, pos, 2k+1] * cos[pos, k]
```

cos/sin 值在外部按如下方式计算：
```
theta_k = 1.0 / (base ^ (2k / head_dim))
cos[pos, k] = cos(pos * theta_k)
sin[pos, k] = sin(pos * theta_k)
```

## 要求

1. 用 `@triton.jit` 实现 `rope_kernel`
2. 实现 `rope(x, cos, sin)` 包装函数
3. 使用二维网格：`program_id(0)` 对应头索引，`program_id(1)` 对应位置
4. 从输入张量加载预计算的 cos/sin（不要在内核中计算 theta）
5. 对所有头独立应用旋转，所有头共享相同的 cos/sin

## 约束

- `x` 形状：`(num_heads, seq_len, head_dim)`，float32，CUDA
- `cos`、`sin` 形状：`(seq_len, head_dim // 2)`，float32，CUDA
- `head_dim` 始终为偶数，`head_dim` <= 256
- `num_heads` <= 64，`seq_len` <= 4096
