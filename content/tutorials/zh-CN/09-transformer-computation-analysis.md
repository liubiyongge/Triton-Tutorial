---
title: "Transformer 计算量与内存分析"
order: 9
summary: "Transformer 层的详细 FLOPs 和内存带宽分析：注意力、MLP、嵌入，含 roofline 模型和优化策略"
tags: ["transformer", "performance", "flops", "memory", "roofline", "optimization"]
---

# Transformer 计算量与内存分析

理解 Transformer 模型的计算（FLOPs）和内存（带宽）特性对于优化至关重要。本教程提供每个组件的详细分析。

## 1. Transformer 架构回顾

标准 Transformer 解码器层由以下组成：

```
输入
  │
  ├─→ [注意力块] ──→ LayerNorm ──┐
  │    (QKV 投影，                   │
  │     注意力，                     │
  │     输出投影)                   │
  │                                 ├──→ 输出
  ├─→ [MLP 块] ────────→ LayerNorm ──┘
       (FC1, 激活，
        FC2)
```

**符号说明：**
- `B`: 批次大小（每批次的序列数）
- `S`: 序列长度（每序列的 Token 数）
- `H`: 隐藏维度（如 4096）
- `H_q`: 每个头的查询维度（如 128）
- `N_h`: 注意力头数（如 32）
- `H_int`: MLP 中间维度（如 SwiGLU 为 4H）
- `V`: 词表大小（如 128K）

## 2. 嵌入层分析

### 前向传播

```python
# 输入：input_ids [B, S]
# 输出：hidden_states [B, S, H]

# Token 嵌入查找
hidden = embedding_table[input_ids]  # 形状：[B, S, H]

# 位置嵌入（学习或 RoPE）
hidden += position_embedding[position_ids]
```

### FLOPs 分析

**Token 嵌入：**
- 操作：基于索引的查找（无数学运算）
- **FLOPs: 0**（内存受限操作）

**位置嵌入（RoPE）：**
- RoPE 应用旋转：`q_rot = RoPE(q, positions)`
- 每 Token：每个头 `2 × H_q` 次乘法 + `2 × H_q` 次加法
- 总计：`B × S × N_h × 4 × H_q = 4 × B × S × H` FLOPs

### 内存分析

**内存读取：**
- Input IDs: `B × S × 4` 字节 (int32)
- 嵌入表：`V × H × 2` 字节 (FP16，但随机访问)
- Position IDs: `B × S × 4` 字节

**内存写入：**
- 隐藏状态：`B × S × H × 2` 字节 (FP16)

**总内存流量：**
```
Memory_read = B×S×4 + V×H×2 + B×S×4 + B×S×H×2  (嵌入查找是只读)
Memory_write = B×S×H×2

对于 B=1, S=4096, H=4096, V=128000:
  Memory_read ≈ 128K×4096×2 + 4096×4096×2 = 1.05 GB + 33.5 MB ≈ 1.08 GB
  Memory_write = 4096×4096×2 = 33.5 MB
  
  总计：~1.11 GB
```

**关键洞察：** 由于大型嵌入表的随机访问模式，嵌入查找**极度内存受限**。

## 3. 注意力块分析

### 3.1 QKV 投影

```python
# W_q, W_k, W_v: [H, H] 每个
# 输入：x [B, S, H]

q = x @ W_q  # [B, S, H]
k = x @ W_k  # [B, S, H]
v = x @ W_v  # [B, S, H]
```

**FLOPs：**
- 每个投影：`2 × B × S × H × H` FLOPs（矩阵乘法）
- QKV 总计：`3 × 2 × B × S × H² = 6 × B × S × H²` FLOPs

**内存：**
- 读取：输入 `B×S×H×2`，权重 `3×H×H×2`
- 写入：输出 `3×B×S×H×2`

### 3.2 注意力分数计算

```python
# 多头重塑
q = q.reshape(B, S, N_h, H_q).transpose(1, 2)  # [B, N_h, S, H_q]
k = k.reshape(B, S, N_h, H_q).transpose(1, 2)  # [B, N_h, S, H_q]
v = v.reshape(B, S, N_h, H_q).transpose(1, 2)  # [B, N_h, S, H_q]

# 注意力分数
scores = q @ k.transpose(-2, -1)  # [B, N_h, S, S]
scores = scores / sqrt(H_q)
```

**FLOPs：**
- `q @ k^T`: `2 × B × N_h × S × S × H_q = 2 × B × S² × H` FLOPs
- 缩放：`B × N_h × S × S` FLOPs（可忽略）

**内存：**
- 读取：`q [B×N_h×S×H_q×2]`, `k [B×N_h×S×H_q×2]`
- 写入：`scores [B×N_h×S×S×2]`

**关键问题：** 注意力分数在 FLOPs 和内存上都按 **O(S²)** 扩展！

### 3.3 Softmax 和注意力输出

```python
# 最后一维的 Softmax
attn_weights = softmax(scores, dim=-1)  # [B, N_h, S, S]

# 注意力应用于值
output = attn_weights @ v  # [B, N_h, S, H_q]

# 重塑回原始形状
output = output.transpose(1, 2).reshape(B, S, H)  # [B, S, H]
```

**FLOPs：**
- Softmax: `B × N_h × S × S × (exp + sum + divide) ≈ 5 × B × N_h × S²` FLOPs
- `attn @ v`: `2 × B × N_h × S × S × H_q = 2 × B × S² × H` FLOPs
- 重塑：0 FLOPs

**内存：**
- 读取：`scores [B×N_h×S×S×2]`, `v [B×S×H×2]`
- 写入：`attn_weights [B×N_h×S×S×2]`, `output [B×S×H×2]`

### 3.4 输出投影

```python
# W_o: [H, H]
output = output @ W_o  # [B, S, H]
```

**FLOPs：** `2 × B × S × H × H = 2 × B × S × H²` FLOPs

**内存：**
- 读取：输入 `B×S×H×2`，权重 `H×H×2`
- 写入：输出 `B×S×H×2`

### 3.5 注意力块总计

**总 FLOPs：**
```
FLOPs_attention = 6×B×S×H² + 2×B×S²×H + 5×B×N_h×S² + 2×B×S²×H + 2×B×S×H²
                = 8×B×S×H² + 4×B×S²×H + 5×B×N_h×S²

对于 B=1, S=4096, H=4096, N_h=32:
  = 8×1×4096×4096² + 4×1×4096²×4096 + 5×1×32×4096²
  = 549B + 274B + 2.7B
  ≈ 826 GFLOPs
```

**总内存：**
```
Memory_read ≈ 4×B×S×H×2 + 4×H²×2  (输入 + 权重)
            = 4×1×4096×4096×2 + 4×4096²×2
            = 134 MB + 134 MB = 268 MB

Memory_write ≈ 4×B×S×H×2 + 2×B×N_h×S²×2  (输出 + 注意力矩阵)
             = 4×1×4096×4096×2 + 2×1×32×4096²×2
             = 134 MB + 2.1 GB = 2.23 GB

总计：~2.5 GB
```

**算术强度：**
```
AI = FLOPs / Bytes = 826B / 2.5GB ≈ 330 FLOPs/byte
```

**计算 vs 内存受限：**
- H100 FP16 TensorCore: 989 TFLOPS, 3.35 TB/s 带宽
- 所需计算时间：826B / 989T = 0.84 ms
- 所需内存时间：2.5GB / 3.35TB/s = 0.75 ms
- **长序列时注意力是计算受限**

## 4. MLP 块分析

### 4.1 标准 MLP (SwiGLU)

```python
# SwiGLU: 3 个矩阵 (gate, up, down)
# W_g, W_u: [H, H_int], W_d: [H_int, H]
# 通常 H_int = 4H (或 MoE 为 8H/3H)

gate = x @ W_g  # [B, S, H_int]
up = x @ W_u    # [B, S, H_int]

# SwiGLU 激活
output = (silu(gate) * up) @ W_d  # [B, S, H]
```

**FLOPs：**
- `x @ W_g`: `2 × B × S × H × H_int`
- `x @ W_u`: `2 × B × S × H × H_int`
- `silu(gate)`: `B × S × H_int × 3` (近似)
- `gate * up`: `B × S × H_int`
- `output @ W_d`: `2 × B × S × H_int × H`

**总计：**
```
FLOPs_mlp = 2×B×S×H×H_int + 2×B×S×H×H_int + 3×B×S×H_int + B×S×H_int + 2×B×S×H_int×H
          ≈ 5 × B × S × H × H_int  (主要由矩阵乘法主导)

对于 H_int = 4H:
          = 20 × B × S × H²

对于 B=1, S=4096, H=4096, H_int=16384:
          = 20 × 1 × 4096 × 4096² = 1.37 TFLOPs
```

**内存：**
```
Memory_read = B×S×H×2 + 3×H×H_int×2  (输入 + 3 个权重矩阵)
            = 1×4096×4096×2 + 3×4096×16384×2
            = 33.5 MB + 402 MB = 435.5 MB

Memory_write = 2×B×S×H_int×2 + B×S×H×2  (gate, up, output)
             = 2×1×4096×16384×2 + 1×4096×4096×2
             = 268 MB + 33.5 MB = 301.5 MB

总计：~737 MB
```

**算术强度：**
```
AI = 1.37T / 737MB ≈ 1860 FLOPs/byte
```

**MLP 是强计算受限！**

### 4.2 MLP vs 注意力对比

| 组件 | FLOPs (B=1, S=4096) | 内存 | AI | 受限 |
|------|---------------------|------|-----|------|
| 注意力 | 826 GFLOPs | 2.5 GB | 330 | 计算 |
| MLP (SwiGLU) | 1.37 TFLOPs | 737 MB | 1860 | 计算 |
| **比率** | MLP:注意力 = 1.66:1 | | | |

## 5. 完整 Transformer 层分析

### 5.1 每层总 FLOPs

```
FLOPs_layer = FLOPs_attention + FLOPs_mlp
            = 8×B×S×H² + 4×B×S²×H + 20×B×S×H²
            = 28×B×S×H² + 4×B×S²×H

对于 B=1, S=4096, H=4096:
            = 28×1×4096×4096² + 4×1×4096²×4096
            = 1.92T + 274B
            ≈ 2.2 TFLOPs per layer
```

### 5.2 每层总内存

```
Memory_layer ≈ Memory_attention + Memory_mlp
             ≈ 2.5 GB + 737 MB
             ≈ 3.24 GB per layer
```

### 5.3 缩放定律

**随序列长度 S：**
- 注意力 FLOPs: O(S²) 由于注意力矩阵
- MLP FLOPs: O(S)（序列长度线性）
- **长序列时，注意力主导！**

**随隐藏大小 H：**
- 注意力和 MLP 都是：O(H²)
- **更大模型总是计算受限**

**随批次大小 B：**
- 所有组件：O(B)
- **更大批次提高算术强度**

## 6. Roofline 模型分析

Roofline 模型将性能与算术强度关联：

```
性能 = min(Peak_FLOPS, Peak_Bandwidth × AI)
```

### 6.1 H100 GPU 特性

| 指标 | FP16 TensorCore | FP8 TensorCore |
|------|----------------|----------------|
| 峰值 FLOPS | 989 TFLOPS | 1979 TFLOPS |
| 峰值带宽 | 3.35 TB/s | 3.35 TB/s |
| 平衡 AI | 295 FLOPs/byte | 590 FLOPs/byte |

### 6.2 H100 上的组件分析

| 组件 | AI (FLOPs/byte) | 受限 | 最大性能 |
|------|-----------------|------|---------|
| 嵌入 | ~1 | 内存 | 3.35 TFLOPS |
| 注意力 (S=4096) | 330 | 计算 | 989 TFLOPS |
| MLP (SwiGLU) | 1860 | 计算 | 989 TFLOPS |

**关键洞察：**
1. **嵌入严重内存受限** - 仅实现约 0.3% 的峰值 FLOPS
2. **S > 1024 时注意力变为计算受限**
3. **MLP 总是计算受限** - 远高于平衡 AI

### 6.3 优化策略

**对于内存受限组件（嵌入）：**
- 使用量化（INT8/FP8）减少内存流量
- 对频繁 Token 实现缓存
- 使用内核融合减少中间写入

**对于计算受限组件（注意力、MLP）：**
- 使用 TensorCore/WMMA 指令
- 实现分块以更好地利用缓存
- 使用混合精度（FP8 权重，FP16 累加）
- 重叠内存传输与计算

## 7. 实际计算示例

### 示例 1: Llama-2 7B 前向传播

**模型规格：**
- H = 4096, N_h = 32, H_int = 11008 (SwiGLU)
- V = 32000, Layers = 32
- B = 1, S = 4096

**每层：**
```
FLOPs_layer = 28×1×4096×4096² + 4×1×4096²×4096
            = 1.92T + 274B ≈ 2.2 TFLOPs

Memory_layer ≈ 3.24 GB
```

**完整模型（32 层）：**
```
Total FLOPs = 32 × 2.2T + embedding (33M params × 2)
            ≈ 70.4 TFLOPs

Total Memory = 32 × 3.24GB + 13.5GB (weights)
             ≈ 117 GB (适合 H100 80GB，使用激活检查点)
```

**H100 上的理论时间：**
```
Compute time = 70.4T / 989T = 71 ms
Memory time = 117GB / 3.35TB/s = 35 ms

Total ≈ 71 ms (计算受限)
```

### 示例 2: 序列长度的影响

比较 S=512 vs S=8192：

**S = 512：**
```
FLOPs_attention = 8×1×512×4096² + 4×1×512²×4096
                = 68.7B + 4.3B = 73 GFLOPs

Memory_attention ≈ 350 MB

AI = 73B / 350MB = 209 FLOPs/byte (边界)
```

**S = 8192：**
```
FLOPs_attention = 8×1×8192×4096² + 4×1×8192²×4096
                = 1.37T + 1.1T = 2.47 TFLOPs

Memory_attention ≈ 8.7 GB

AI = 2.47T / 8.7GB = 284 FLOPs/byte (计算受限)
```

**关键结论：** 更长序列提高算术强度但内存二次增长！

## 8. 优化检查清单

### 内存优化
- [ ] 使用激活检查点（用计算换内存）
- [ ] 实现 PagedAttention 用于高效 KV 缓存
- [ ] 对权重和 KV 缓存使用 FP8 量化
- [ ] 训练期间应用梯度检查点
- [ ] 大批次使用 CPU 卸载

### 计算优化
- [ ] 启用 TensorCore (FP16/FP8/BF16)
- [ ] 对长序列使用 FlashAttention (O(S) 内存复杂度)
- [ ] 实现融合内核（QKV 投影、SwiGLU）
- [ ] 应用内核自动调优（Triton、CUTLASS）
- [ ] 大模型使用流水线并行

### 通信优化（分布式）
- [ ] 重叠通信与计算
- [ ] 分布式训练使用梯度压缩
- [ ] 内存高效分布式训练使用 ZeRO
- [ ] 大模型使用张量并行

## 总结

| 组件 | FLOPs 公式 | 内存公式 | 典型 AI | 受限 |
|------|-----------|---------|--------|------|
| 嵌入 | 0 | O(V×H + B×S×H) | ~1 | 内存 |
| 注意力 | O(B×S×H² + B×S²×H) | O(B×S×H + B×S²) | 200-400 | 计算 (长序列) |
| MLP | O(B×S×H×H_int) | O(B×S×H + H×H_int) | 1500-2000 | 计算 |

**经验法则：**
1. **短序列 (S < 512)**: 总体内存受限
2. **长序列 (S > 2048)**: 计算受限，注意力主导
3. **大批次 (B > 32)**: 计算受限，更好的 GPU 利用率
4. **始终分析**: 使用 `nsys`、`torch.profiler` 识别瓶颈
