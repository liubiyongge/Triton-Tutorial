---
title: "Mixture of Experts (MoE) Deep Dive"
order: 7
summary: "MoE architecture, sparse routing, Expert Parallelism, Grouped GEMM, load balancing, quantization, and inference optimization with SGLang/vLLM"
tags: ["moe", "advanced", "inference", "distributed", "expert-parallelism"]
---

# Mixture of Experts (MoE) Deep Dive

## What is MoE?

Mixture of Experts (MoE) is a **sparse architecture** that scales model parameters without proportionally scaling compute. Instead of activating the entire model for every token, MoE routes each token to a subset of specialized sub-networks called **experts**.

```
Input Token
    │
    ▼
┌──────────┐
│  Router  │  ← Gating network: softmax over expert scores
│ (Gate)   │
└──────────┘
    │ Top-K selection (typically K=1 or K=2)
    ▼
┌───┬───┬───┬───┬───┬───┬───┬───┐
│ E0│ E1│ E2│ E3│ E4│ E5│ E6│ E7│  ← 8 Experts (FFN layers)
└───┴───┴───┴───┴───┴───┴───┴───┘
    │
    ▼ Weighted sum of selected expert outputs
  Output
```

Key models using MoE: **DeepSeek-V3** (256 experts, Top-8), **Mixtral 8x7B** (8 experts, Top-2), **Switch Transformer** (2048 experts, Top-1).

## The Router (Gating Network)

The router is a simple linear layer that maps a token's hidden state to expert scores:

```python
# Simplified router logic
gate_scores = softmax(W_gate @ hidden_state)  # shape: [num_experts]
top_k_indices = topk(gate_scores, k=2)        # select top-2 experts
weights = gate_scores[top_k_indices]           # routing weights
weights = weights / weights.sum()              # normalize
```

### Why Routing is Non-Deterministic

Two prompts with the **exact same prefix** may activate **different expert paths** because:

1. **Dynamic gating**: The router computes scores based on the full hidden state, which evolves with context
2. **Load-balancing bias**: Inference frameworks may add bias to route tokens away from overloaded GPUs
3. **Training-time noise**: Some designs inject noise into gate scores to encourage exploration
4. **Numerical precision**: FP16/BF16 rounding can flip borderline routing decisions

This has profound implications for **KV caching** (discussed below).

## Load Balancing: The Expert Hotspot Problem

Just like B+ tree leaf skew in databases, MoE suffers from **expert hotspots** -- certain experts get activated far more than others.

### Why It Matters

| Scenario | Dense Model | MoE Model |
|----------|------------|-----------|
| Compute distribution | Uniform across layers | Skewed across experts |
| GPU utilization | Balanced | Some GPUs idle, others overloaded |
| Tail latency | Predictable | Dominated by slowest expert |

### Token Dropping: Training vs Inference

**In training** (Switch Transformer): Token dropping is allowed. If an expert's buffer is full, excess tokens are dropped and passed through only the residual connection. This stabilizes training.

**In inference**: Token dropping is **absolutely forbidden**. Dropping tokens means the model "blacks out" for those positions -- users get garbled or incomplete responses. This is unacceptable.

### Solutions for Inference Load Balancing

1. **Expert replication**: Clone hot experts across multiple GPUs (similar to read replicas in databases)
2. **Dynamic bias injection**: Adjust router bias at runtime to steer tokens toward underloaded GPUs
3. **Capacity-aware scheduling**: Queue tokens for overloaded experts rather than dropping them, accepting higher latency over incorrectness

## Dynamic Shapes and Grouped GEMM

### The Padding Problem

MoE assigns variable numbers of tokens to each expert per layer:

```
Expert A: 10 tokens   → [10, hidden_size] × [hidden_size, ffn_size]
Expert B: 500 tokens  → [500, hidden_size] × [hidden_size, ffn_size]
Expert C: 3 tokens    → [3, hidden_size] × [hidden_size, ffn_size]
```

Traditional `torch.matmul` requires uniform dimensions. Naive padding to max length (500) wastes **98% of compute** for Expert A.

### Grouped GEMM: The Solution

Grouped GEMM executes **multiple matrix multiplications of different sizes in a single kernel launch**:

```
┌─ Expert A: [10, H] × [H, F]   ─┐
│  Expert B: [500, H] × [H, F]   │  → One CUDA kernel
│  Expert C: [3, H] × [H, F]     │     with offset-based dispatch
└─────────────────────────────────┘
```

In Triton or CUTLASS, this works by:
1. Computing token **offsets** per expert: `[0, 10, 510, 513]`
2. Thread blocks dynamically pick work based on these offsets
3. No padding, no wasted compute -- blocks that finish early pick up remaining work

### Triton Block Design for MoE

```python
# Conceptual Triton approach for MoE expert dispatch
@triton.jit
def moe_grouped_gemm(
    input_ptr, weight_ptr, output_ptr,
    expert_offsets,  # cumulative token counts per expert
    M_per_expert,    # token count per expert
    N, K,            # weight dimensions
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Each program handles a tile of one expert's computation
    pid = tl.program_id(0)
    # Map pid to (expert_id, tile_within_expert) using offsets
    expert_id = find_expert_for_pid(pid, expert_offsets, BLOCK_M)
    local_tile = pid - expert_start_pid[expert_id]
    # ... standard GEMM tile computation with expert-specific offsets
```

## Expert Parallelism (EP) and All-to-All Communication

### TP vs EP Communication

When distributing MoE across GPUs, we have two choices:

| | Tensor Parallelism (TP) | Expert Parallelism (EP) |
|--|------------------------|------------------------|
| Strategy | Split each expert's weights across GPUs | Assign different experts to different GPUs |
| Communication | **AllReduce** after each layer | **All-to-All** before/after expert computation |
| Data volume | Fixed: `2 × data_size` per GPU | Variable: depends on routing distribution |
| Bandwidth pattern | Uniform, predictable | Bursty, routing-dependent |

### All-to-All: The MoE Communication Primitive

```
Before All-to-All:          After All-to-All:
GPU 0: [t0→E0, t1→E2]      GPU 0 (E0,E1): [t0, t3]
GPU 1: [t2→E1, t3→E0]      GPU 1 (E2,E3): [t1, t2]

Each GPU sends tokens to the GPU that hosts the target expert.
```

### Communication-Computation Overlap

The key optimization: use **CUDA Streams** to overlap communication and computation:

```
Time →
Stream 0 (Compute): [Expert Layer N compute] [Expert Layer N+1 compute]
Stream 1 (Comms):        [All-to-All for Layer N+1]   [All-to-All for Layer N+2]
                    ←── overlap ──→
```

While GPU computes the current layer's expert outputs, it simultaneously transfers tokens for the next layer's expert dispatch. This hides latency behind compute.

## Fine-Grained Experts and Memory Bandwidth

### The DeepSeek Approach

DeepSeek-V3 uses **256 fine-grained experts** with Top-8 routing. Each expert is small, but there are many.

### Impact on Hardware

**L2 Cache**: With 256 experts, activation patterns are nearly random. Unlike sequential database scans that benefit from prefetching, MoE expert access is **unpredictable** -- L2 cache hit rate plummets.

**HBM Bandwidth**: In the **decode phase** (autoregressive generation), each step:
1. Activates only Top-K experts (e.g., 8 out of 256)
2. Must load those experts' weights from HBM
3. Performs tiny matrix multiplications (batch_size=1)

This creates a severe **memory-bound** bottleneck:

```
Dense Model Decode:   Load fixed weights → Compute → Repeat
                      (predictable, prefetchable)

MoE Model Decode:     Route → Load Expert A weights → Tiny compute
                             → Load Expert C weights → Tiny compute
                      (random access, no prefetch, bandwidth-starved)
```

### Arithmetic Intensity Comparison

| Phase | Dense | MoE (Top-8/256) |
|-------|-------|-----------------|
| Prefill | Compute-bound | Compute-bound |
| Decode | Memory-bound | **Severely** memory-bound |
| Weight loaded per step | 100% (predictable) | ~3% (random) |
| L2 cache utilization | High | Very low |

## Caching Challenges: Radix Cache + MoE

### The Problem

In standard Transformers, SGLang's Radix Cache matches token ID sequences to reuse KV cache. But in MoE:

- Same token sequence → potentially different expert paths
- Different expert paths → different hidden states → different KV values
- Blindly reusing cached KV from a different expert path → **silent correctness errors**

### Should We Cache Expert Activation Paths?

**No, for KV cache**: The KV cache stores attention states, which are computed **before** the MoE layer (in the attention block). So KV cache reuse is generally safe -- the expert routing doesn't affect the attention key/value computation.

**Yes, for expert weight prefetching**: If we can predict which experts will be activated (based on prefix patterns), we can **prefetch** those expert weights into faster memory.

### Multi-LoRA + MoE Buffer Management

When combining LoRA adapters with MoE, memory management becomes complex:

```
Memory Pool:
├── Base Model Weights (static)
├── KV Cache Blocks (dynamic, per-request)
├── Expert Weights (static but accessed randomly)
├── LoRA Adapters (dynamic, per-request)
└── Expert Activation Buffers (dynamic, per-layer)
```

A unified buffer manager must handle:
1. **LoRA adapters**: Load/unload per request, small but numerous
2. **Expert weights**: Always resident, accessed randomly
3. **Activation buffers**: Token dispatch/gather buffers that vary per layer

## Quantization for MoE

### Gate Network: Do Not Quantize

The gating network's output determines **which experts are activated**. Small precision errors can flip routing decisions, causing completely different computation paths. The gate should remain in FP16/BF16.

### Expert Weight Quantization (W4A8)

For expert FFN weights, W4A8 (4-bit weights, 8-bit activations) is effective, but outlier handling is critical:

| Strategy | Granularity | Trade-off |
|----------|-------------|-----------|
| Per-tensor | 1 scale per matrix | Fast, but destroys outlier precision |
| Per-channel | 1 scale per output channel | Good balance for most experts |
| Per-block | 1 scale per 128×128 block | Best precision, slight overhead |
| Mixed | Per-channel default + per-block for outlier experts | Optimal: identifies and handles problematic experts specifically |

### Practical Approach

```python
# Pseudocode for adaptive MoE quantization
for expert_id, expert_weights in enumerate(experts):
    outlier_ratio = count_outliers(expert_weights, threshold=6.0)
    if outlier_ratio > 0.01:  # >1% outliers
        quantize(expert_weights, strategy="per_block_128")
    else:
        quantize(expert_weights, strategy="per_channel")
```

## Summary

| Challenge | Root Cause | Solution |
|-----------|-----------|----------|
| Expert hotspot | Uneven routing | Replication + dynamic bias |
| Padding waste | Variable token counts per expert | Grouped GEMM |
| Communication overhead | All-to-All for EP | Compute-comm overlap via CUDA streams |
| Decode memory-bound | Random expert access, tiny batches | Weight prefetching, quantization |
| Cache invalidation | Non-deterministic routing | Safe KV reuse, expert path tracking |
| Quantization accuracy | Gate sensitivity, weight outliers | Keep gate in FP16, adaptive scaling |
