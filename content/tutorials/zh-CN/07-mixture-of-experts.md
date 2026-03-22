---
title: "混合专家模型 (MoE) 深度解析"
order: 7
summary: "MoE 架构、稀疏路由、专家并行、Grouped GEMM、负载均衡、量化，以及 SGLang/vLLM 推理优化"
tags: ["moe", "advanced", "inference", "distributed", "expert-parallelism"]
---

# 混合专家模型 (MoE) 深度解析

## 什么是 MoE？

混合专家模型（Mixture of Experts, MoE）是一种**稀疏架构**，它在不成比例增加计算量的前提下扩展模型参数。MoE 不会为每个 Token 激活整个模型，而是将每个 Token 路由到一组被称为**专家（Experts）**的专门子网络中。

```
输入 Token
    │
    ▼
┌──────────┐
│  路由器   │  ← 门控网络：对专家得分做 softmax
│ (Gate)   │
└──────────┘
    │ Top-K 选择（通常 K=1 或 K=2）
    ▼
┌───┬───┬───┬───┬───┬───┬───┬───┐
│ E0│ E1│ E2│ E3│ E4│ E5│ E6│ E7│  ← 8 个专家（FFN 层）
└───┴───┴───┴───┴───┴───┴───┴───┘
    │
    ▼ 被选中专家输出的加权求和
  输出
```

使用 MoE 的关键模型：**DeepSeek-V3**（256 个专家，Top-8）、**Mixtral 8x7B**（8 个专家，Top-2）、**Switch Transformer**（2048 个专家，Top-1）。

## 路由器（门控网络）

路由器是一个简单的线性层，将 Token 的隐藏状态映射为专家得分：

```python
# 简化的路由器逻辑
gate_scores = softmax(W_gate @ hidden_state)  # 形状: [num_experts]
top_k_indices = topk(gate_scores, k=2)        # 选择 top-2 专家
weights = gate_scores[top_k_indices]           # 路由权重
weights = weights / weights.sum()              # 归一化
```

### 为什么路由是不确定的

具有**完全相同前缀**的两个提示可能激活**不同的专家路径**，原因在于：

1. **动态门控**：路由器根据完整的隐藏状态计算得分，而隐藏状态随上下文演变
2. **负载均衡偏置**：推理框架可能添加偏置，将 Token 从过载的 GPU 引导开
3. **训练时噪声**：某些设计在门控得分中注入噪声，以鼓励探索
4. **数值精度**：FP16/BF16 的四舍五入可能翻转边界路由决策

这对 **KV 缓存**有深远影响（下文讨论）。

## 负载均衡：专家热点问题

就像数据库中 B+ 树叶子节点的倾斜一样，MoE 也会遭受**专家热点**——某些专家被激活的频率远高于其他专家。

### 为什么负载均衡很重要

| 场景 | 稠密模型 | MoE 模型 |
|------|---------|---------|
| 计算分配 | 层间均匀 | 专家间倾斜 |
| GPU 利用率 | 均衡 | 部分 GPU 空闲，部分过载 |
| 尾延迟 | 可预测 | 受最慢专家支配 |

### Token Dropping：训练 vs 推理

**训练中**（Switch Transformer）：Token Dropping 是允许的。如果某个专家的缓冲区已满，多余的 Token 被丢弃，仅通过残差连接传递。这有助于稳定训练。

**推理中**：Token Dropping **绝对禁止**。丢弃 Token 意味着模型对那些位置"断片"——用户会得到乱码或不完整的回复。这是不可接受的。

### 推理负载均衡方案

1. **专家副本**：将热点专家克隆到多个 GPU 上（类似数据库中的读副本）
2. **动态偏置注入**：运行时调整路由器偏置，将 Token 引导到负载较轻的 GPU
3. **容量感知调度**：为过载专家排队 Token，而不是丢弃，接受更高延迟但保证正确性

## 动态 Shape 与 Grouped GEMM

### Padding 的问题

MoE 在每一层为每个专家分配的 Token 数量是不确定的：

```
专家 A: 10 个 token   → [10, hidden_size] × [hidden_size, ffn_size]
专家 B: 500 个 token  → [500, hidden_size] × [hidden_size, ffn_size]
专家 C: 3 个 token    → [3, hidden_size] × [hidden_size, ffn_size]
```

传统的 `torch.matmul` 要求维度统一。朴素地将所有专家 Pad 到最大长度（500）会对专家 A **浪费 98% 的算力**。

### Grouped GEMM：解决方案

Grouped GEMM 在**单次内核启动中执行多个不同大小的矩阵乘法**：

```
┌─ 专家 A: [10, H] × [H, F]    ─┐
│  专家 B: [500, H] × [H, F]    │  → 一个 CUDA 内核
│  专家 C: [3, H] × [H, F]      │     基于偏移量的调度
└────────────────────────────────┘
```

在 Triton 或 CUTLASS 中，实现方式是：
1. 计算每个专家的 Token **偏移量**：`[0, 10, 510, 513]`
2. 线程块根据这些偏移量动态选取工作
3. 没有 Padding，没有浪费——先完成的线程块可以继续处理剩余工作

### MoE 的 Triton Block 设计

```python
# MoE 专家调度的 Triton 概念方法
@triton.jit
def moe_grouped_gemm(
    input_ptr, weight_ptr, output_ptr,
    expert_offsets,  # 每个专家的累积 Token 数
    M_per_expert,    # 每个专家的 Token 数
    N, K,            # 权重维度
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # 每个 program 处理某个专家计算的一个 tile
    pid = tl.program_id(0)
    # 根据偏移量将 pid 映射到 (expert_id, tile_within_expert)
    expert_id = find_expert_for_pid(pid, expert_offsets, BLOCK_M)
    local_tile = pid - expert_start_pid[expert_id]
    # ... 使用专家特定偏移量的标准 GEMM tile 计算
```

## 专家并行 (EP) 与 All-to-All 通信

### TP vs EP 通信对比

在 GPU 间分布 MoE 时，我们有两种选择：

| | 张量并行 (TP) | 专家并行 (EP) |
|--|--------------|--------------|
| 策略 | 将每个专家的权重分割到多个 GPU | 将不同专家分配到不同 GPU |
| 通信 | 每层后做 **AllReduce** | 专家计算前后做 **All-to-All** |
| 数据量 | 固定：每 GPU `2 × data_size` | 可变：取决于路由分布 |
| 带宽模式 | 均匀、可预测 | 突发性、路由依赖 |

### All-to-All：MoE 的通信原语

```
All-to-All 之前：            All-to-All 之后：
GPU 0: [t0→E0, t1→E2]      GPU 0 (E0,E1): [t0, t3]
GPU 1: [t2→E1, t3→E0]      GPU 1 (E2,E3): [t1, t2]

每个 GPU 将 Token 发送到托管目标专家的 GPU。
```

### 通信-计算重叠

关键优化：使用 **CUDA Stream** 实现通信和计算的重叠：

```
时间 →
Stream 0 (计算): [第 N 层专家计算] [第 N+1 层专家计算]
Stream 1 (通信):      [第 N+1 层 All-to-All]   [第 N+2 层 All-to-All]
                 ←── 重叠 ──→
```

当 GPU 计算当前层的专家输出时，它同时传输下一层专家调度所需的 Token。这将延迟隐藏在计算之后。

## 细粒度专家与内存带宽

### DeepSeek 的方案

DeepSeek-V3 使用 **256 个细粒度专家**，Top-8 路由。每个专家很小，但数量众多。

### 对硬件的影响

**L2 缓存**：256 个专家的激活模式近乎随机。与可以受益于预取的顺序数据库扫描不同，MoE 的专家访问是**不可预测的**——L2 缓存命中率急剧下降。

**HBM 带宽**：在**解码阶段**（自回归生成），每一步：
1. 仅激活 Top-K 个专家（例如 256 个中的 8 个）
2. 必须从 HBM 加载这些专家的权重
3. 执行极小的矩阵乘法（batch_size=1）

这造成了严重的**内存受限**瓶颈：

```
稠密模型解码：  加载固定权重 → 计算 → 重复
               （可预测，可预取）

MoE 模型解码：  路由 → 加载专家 A 权重 → 微小计算
                     → 加载专家 C 权重 → 微小计算
               （随机访问，无法预取，带宽匮乏）
```

### 算术强度对比

| 阶段 | 稠密模型 | MoE (Top-8/256) |
|------|---------|-----------------|
| 预填充 | 计算受限 | 计算受限 |
| 解码 | 内存受限 | **严重**内存受限 |
| 每步加载的权重 | 100%（可预测） | ~3%（随机） |
| L2 缓存利用率 | 高 | 很低 |

## 缓存挑战：Radix Cache + MoE

### 问题所在

在标准 Transformer 中，SGLang 的 Radix Cache 通过匹配 Token ID 序列来复用 KV 缓存。但在 MoE 中：

- 相同的 Token 序列 → 可能走不同的专家路径
- 不同的专家路径 → 不同的隐藏状态 → 不同的 KV 值
- 盲目复用来自不同专家路径的缓存 KV → **静默的正确性错误**

### 应该缓存专家激活路径吗？

**对于 KV 缓存：不需要**。KV 缓存存储的是注意力状态，它在 MoE 层**之前**（在注意力模块中）计算。因此 KV 缓存复用通常是安全的——专家路由不影响注意力的 key/value 计算。

**对于专家权重预取：需要**。如果我们能预测哪些专家将被激活（基于前缀模式），就可以将那些专家权重**预取**到更快的内存中。

### Multi-LoRA + MoE 的 Buffer 管理

当 LoRA 适配器与 MoE 结合时，内存管理变得复杂：

```
内存池：
├── 基础模型权重（静态）
├── KV 缓存块（动态，按请求）
├── 专家权重（静态但随机访问）
├── LoRA 适配器（动态，按请求）
└── 专家激活缓冲区（动态，按层）
```

统一的 Buffer 管理器需要处理：
1. **LoRA 适配器**：按请求加载/卸载，小但数量多
2. **专家权重**：常驻，随机访问
3. **激活缓冲区**：每层不同的 Token 调度/收集缓冲区

## MoE 的量化

### 门控网络：不要量化

门控网络的输出决定**哪些专家被激活**。微小的精度误差可能翻转路由决策，导致完全不同的计算路径。门控网络应保持 FP16/BF16。

### 专家权重量化 (W4A8)

对于专家的 FFN 权重，W4A8（4 位权重，8 位激活）是有效的，但异常值处理至关重要：

| 策略 | 粒度 | 权衡 |
|------|------|------|
| Per-tensor | 每个矩阵 1 个缩放因子 | 快速，但破坏异常值精度 |
| Per-channel | 每个输出通道 1 个缩放因子 | 对大多数专家的良好平衡 |
| Per-block | 每个 128×128 块 1 个缩放因子 | 最佳精度，轻微开销 |
| 混合策略 | 默认 Per-channel + 异常专家 Per-block | 最优：识别并专门处理问题专家 |

### 实践方法

```python
# 自适应 MoE 量化的伪代码
for expert_id, expert_weights in enumerate(experts):
    outlier_ratio = count_outliers(expert_weights, threshold=6.0)
    if outlier_ratio > 0.01:  # >1% 异常值
        quantize(expert_weights, strategy="per_block_128")
    else:
        quantize(expert_weights, strategy="per_channel")
```

## 总结

| 挑战 | 根本原因 | 解决方案 |
|------|---------|---------|
| 专家热点 | 不均匀的路由 | 副本 + 动态偏置 |
| Padding 浪费 | 每个专家的 Token 数可变 | Grouped GEMM |
| 通信开销 | EP 的 All-to-All | 通过 CUDA Stream 实现计算-通信重叠 |
| 解码内存受限 | 随机专家访问，微小批次 | 权重预取，量化 |
| 缓存失效 | 不确定的路由 | 安全的 KV 复用，专家路径追踪 |
| 量化精度 | 门控敏感性，权重异常值 | 门控保持 FP16，自适应缩放 |
