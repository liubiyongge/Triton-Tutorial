---
title: "Transformer Computation and Memory Analysis"
order: 9
summary: "Detailed FLOPs and memory bandwidth analysis for Transformer layers: attention, MLP, embedding, with roofline model and optimization strategies"
tags: ["transformer", "performance", "flops", "memory", "roofline", "optimization"]
---

# Transformer Computation and Memory Analysis

Understanding the computational (FLOPs) and memory (bandwidth) characteristics of Transformer models is crucial for optimization. This tutorial provides detailed analysis of each component.

## 1. Transformer Architecture Recap

A standard Transformer decoder layer consists of:

```
Input
  │
  ├─→ [Attention Block] ──→ LayerNorm ──┐
  │    (QKV projection,                    │
  │     Attention,                          │
  │     Output projection)                 │
  │                                        ├──→ Output
  ├─→ [MLP Block] ────────→ LayerNorm ──┘
       (FC1, Activation,
        FC2)
```

**Notation:**
- `B`: Batch size (sequences per batch)
- `S`: Sequence length (tokens per sequence)
- `H`: Hidden dimension (e.g., 4096)
- `H_q`: Query dimension per head (e.g., 128)
- `N_h`: Number of attention heads (e.g., 32)
- `H_int`: MLP intermediate dimension (e.g., 4H for SwiGLU)
- `V`: Vocabulary size (e.g., 128K)

## 2. Embedding Layer Analysis

### Forward Pass

```python
# Input: input_ids [B, S]
# Output: hidden_states [B, S, H]

# Token embedding lookup
hidden = embedding_table[input_ids]  # Shape: [B, S, H]

# Position embedding (learned or RoPE)
hidden += position_embedding[position_ids]
```

### FLOPs Analysis

**Token Embedding:**
- Operation: Index-based lookup (no arithmetic)
- **FLOPs: 0** (memory-bound operation)

**Position Embedding (RoPE):**
- RoPE applies rotation: `q_rot = RoPE(q, positions)`
- Per token: `2 × H_q` multiplications + `2 × H_q` additions for each head
- Total: `B × S × N_h × 4 × H_q = 4 × B × S × H` FLOPs

### Memory Analysis

**Memory Read:**
- Input IDs: `B × S × 4` bytes (int32)
- Embedding table: `V × H × 2` bytes (FP16, but accessed randomly)
- Position IDs: `B × S × 4` bytes

**Memory Write:**
- Hidden states: `B × S × H × 2` bytes (FP16)

**Total Memory Traffic:**
```
Memory_read = B×S×4 + V×H×2 + B×S×4 + B×S×H×2  (embedding lookup is read-only)
Memory_write = B×S×H×2

For B=1, S=4096, H=4096, V=128000:
  Memory_read ≈ 128K×4096×2 + 4096×4096×2 = 1.05 GB + 33.5 MB ≈ 1.08 GB
  Memory_write = 4096×4096×2 = 33.5 MB
  
  Total: ~1.11 GB
```

**Key Insight:** Embedding lookup is **extremely memory-bound** due to the large embedding table with random access patterns.

## 3. Attention Block Analysis

### 3.1 QKV Projection

```python
# W_q, W_k, W_v: [H, H] each
# Input: x [B, S, H]

q = x @ W_q  # [B, S, H]
k = x @ W_k  # [B, S, H]
v = x @ W_v  # [B, S, H]
```

**FLOPs:**
- Each projection: `2 × B × S × H × H` FLOPs (matrix multiply)
- Total QKV: `3 × 2 × B × S × H² = 6 × B × S × H²` FLOPs

**Memory:**
- Read: Input `B×S×H×2`, Weights `3×H×H×2`
- Write: Output `3×B×S×H×2`

### 3.2 Attention Score Computation

```python
# Reshape for multi-head
q = q.reshape(B, S, N_h, H_q).transpose(1, 2)  # [B, N_h, S, H_q]
k = k.reshape(B, S, N_h, H_q).transpose(1, 2)  # [B, N_h, S, H_q]
v = v.reshape(B, S, N_h, H_q).transpose(1, 2)  # [B, N_h, S, H_q]

# Attention scores
scores = q @ k.transpose(-2, -1)  # [B, N_h, S, S]
scores = scores / sqrt(H_q)
```

**FLOPs:**
- `q @ k^T`: `2 × B × N_h × S × S × H_q = 2 × B × S² × H` FLOPs
- Scaling: `B × N_h × S × S` FLOPs (negligible)

**Memory:**
- Read: `q [B×N_h×S×H_q×2]`, `k [B×N_h×S×H_q×2]`
- Write: `scores [B×N_h×S×S×2]`

**Key Issue:** Attention scores scale as **O(S²)** in both FLOPs and memory!

### 3.3 Softmax and Attention Output

```python
# Softmax over last dimension
attn_weights = softmax(scores, dim=-1)  # [B, N_h, S, S]

# Apply attention to values
output = attn_weights @ v  # [B, N_h, S, H_q]

# Reshape back
output = output.transpose(1, 2).reshape(B, S, H)  # [B, S, H]
```

**FLOPs:**
- Softmax: `B × N_h × S × S × (exp + sum + divide) ≈ 5 × B × N_h × S²` FLOPs
- `attn @ v`: `2 × B × N_h × S × S × H_q = 2 × B × S² × H` FLOPs
- Reshape: 0 FLOPs

**Memory:**
- Read: `scores [B×N_h×S×S×2]`, `v [B×S×H×2]`
- Write: `attn_weights [B×N_h×S×S×2]`, `output [B×S×H×2]`

### 3.4 Output Projection

```python
# W_o: [H, H]
output = output @ W_o  # [B, S, H]
```

**FLOPs:** `2 × B × S × H × H = 2 × B × S × H²` FLOPs

**Memory:**
- Read: Input `B×S×H×2`, Weights `H×H×2`
- Write: Output `B×S×H×2`

### 3.5 Total Attention Block Summary

**Total FLOPs:**
```
FLOPs_attention = 6×B×S×H² + 2×B×S²×H + 5×B×N_h×S² + 2×B×S²×H + 2×B×S×H²
                = 8×B×S×H² + 4×B×S²×H + 5×B×N_h×S²

For B=1, S=4096, H=4096, N_h=32:
  = 8×1×4096×4096² + 4×1×4096²×4096 + 5×1×32×4096²
  = 549B + 274B + 2.7B
  ≈ 826 GFLOPs
```

**Total Memory:**
```
Memory_read ≈ 4×B×S×H×2 + 4×H²×2  (inputs + weights)
            = 4×1×4096×4096×2 + 4×4096²×2
            = 134 MB + 134 MB = 268 MB

Memory_write ≈ 4×B×S×H×2 + 2×B×N_h×S²×2  (outputs + attention matrix)
             = 4×1×4096×4096×2 + 2×1×32×4096²×2
             = 134 MB + 2.1 GB = 2.23 GB

Total: ~2.5 GB
```

**Arithmetic Intensity:**
```
AI = FLOPs / Bytes = 826B / 2.5GB ≈ 330 FLOPs/byte
```

**Compute vs Memory Bound:**
- H100 FP16 TensorCore: 989 TFLOPS, 3.35 TB/s bandwidth
- Required compute time: 826B / 989T = 0.84 ms
- Required memory time: 2.5GB / 3.35TB/s = 0.75 ms
- **Attention is compute-bound for long sequences**

## 4. MLP Block Analysis

### 4.1 Standard MLP (SwiGLU)

```python
# SwiGLU: 3 matrices (gate, up, down)
# W_g, W_u: [H, H_int], W_d: [H_int, H]
# Typically H_int = 4H (or 8H/3H for MoE)

gate = x @ W_g  # [B, S, H_int]
up = x @ W_u    # [B, S, H_int]

# SwiGLU activation
output = (silu(gate) * up) @ W_d  # [B, S, H]
```

**FLOPs:**
- `x @ W_g`: `2 × B × S × H × H_int`
- `x @ W_u`: `2 × B × S × H × H_int`
- `silu(gate)`: `B × S × H_int × 3` (approximate)
- `gate * up`: `B × S × H_int`
- `output @ W_d`: `2 × B × S × H_int × H`

**Total:**
```
FLOPs_mlp = 2×B×S×H×H_int + 2×B×S×H×H_int + 3×B×S×H_int + B×S×H_int + 2×B×S×H_int×H
          ≈ 5 × B × S × H × H_int  (dominated by matmuls)

For H_int = 4H:
          = 20 × B × S × H²

For B=1, S=4096, H=4096, H_int=16384:
          = 20 × 1 × 4096 × 4096² = 1.37 TFLOPs
```

**Memory:**
```
Memory_read = B×S×H×2 + 3×H×H_int×2  (input + 3 weight matrices)
            = 1×4096×4096×2 + 3×4096×16384×2
            = 33.5 MB + 402 MB = 435.5 MB

Memory_write = 2×B×S×H_int×2 + B×S×H×2  (gate, up, output)
             = 2×1×4096×16384×2 + 1×4096×4096×2
             = 268 MB + 33.5 MB = 301.5 MB

Total: ~737 MB
```

**Arithmetic Intensity:**
```
AI = 1.37T / 737MB ≈ 1860 FLOPs/byte
```

**MLP is strongly compute-bound!**

### 4.2 MLP vs Attention Comparison

| Component | FLOPs (B=1, S=4096) | Memory | AI | Bound |
|-----------|---------------------|--------|-----|-------|
| Attention | 826 GFLOPs | 2.5 GB | 330 | Compute |
| MLP (SwiGLU) | 1.37 TFLOPs | 737 MB | 1860 | Compute |
| **Ratio** | MLP:Attention = 1.66:1 | | | |

## 5. Full Transformer Layer Analysis

### 5.1 Total FLOPs per Layer

```
FLOPs_layer = FLOPs_attention + FLOPs_mlp
            = 8×B×S×H² + 4×B×S²×H + 20×B×S×H²
            = 28×B×S×H² + 4×B×S²×H

For B=1, S=4096, H=4096:
            = 28×1×4096×4096² + 4×1×4096²×4096
            = 1.92T + 274B
            ≈ 2.2 TFLOPs per layer
```

### 5.2 Total Memory per Layer

```
Memory_layer ≈ Memory_attention + Memory_mlp
             ≈ 2.5 GB + 737 MB
             ≈ 3.24 GB per layer
```

### 5.3 Scaling Laws

**With sequence length S:**
- Attention FLOPs: O(S²) due to attention matrix
- MLP FLOPs: O(S) (linear in sequence length)
- **For long sequences, attention dominates!**

**With hidden size H:**
- Both attention and MLP: O(H²)
- **Larger models are always compute-bound**

**With batch size B:**
- All components: O(B)
- **Larger batches improve arithmetic intensity**

## 6. Roofline Model Analysis

The roofline model relates performance to arithmetic intensity:

```
Performance = min(Peak_FLOPS, Peak_Bandwidth × AI)
```

### 6.1 H100 GPU Characteristics

| Metric | FP16 TensorCore | FP8 TensorCore |
|--------|-----------------|----------------|
| Peak FLOPS | 989 TFLOPS | 1979 TFLOPS |
| Peak Bandwidth | 3.35 TB/s | 3.35 TB/s |
| Break-even AI | 295 FLOPs/byte | 590 FLOPs/byte |

### 6.2 Component Analysis on H100

| Component | AI (FLOPs/byte) | Bound | Max Performance |
|-----------|-----------------|-------|-----------------|
| Embedding | ~1 | Memory | 3.35 TFLOPS |
| Attention (S=4096) | 330 | Compute | 989 TFLOPS |
| MLP (SwiGLU) | 1860 | Compute | 989 TFLOPS |

**Key Insights:**
1. **Embedding is severely memory-bound** - only achieves ~0.3% of peak FLOPS
2. **Attention becomes compute-bound for S > 1024**
3. **MLP is always compute-bound** - well above break-even AI

### 6.3 Optimization Strategies

**For Memory-Bound Components (Embedding):**
- Use quantization (INT8/FP8) to reduce memory traffic
- Implement caching for frequent tokens
- Use kernel fusion to reduce intermediate writes

**For Compute-Bound Components (Attention, MLP):**
- Use TensorCore/WMMA instructions
- Implement tiling for better cache utilization
- Use mixed precision (FP8 weights, FP16 accumulation)
- Overlap memory transfers with computation

## 7. Practical Calculation Examples

### Example 1: Llama-2 7B Forward Pass

**Model specs:**
- H = 4096, N_h = 32, H_int = 11008 (SwiGLU)
- V = 32000, Layers = 32
- B = 1, S = 4096

**Per layer:**
```
FLOPs_layer = 28×1×4096×4096² + 4×1×4096²×4096
            = 1.92T + 274B ≈ 2.2 TFLOPs

Memory_layer ≈ 3.24 GB
```

**Full model (32 layers):**
```
Total FLOPs = 32 × 2.2T + embedding (33M params × 2)
            ≈ 70.4 TFLOPs

Total Memory = 32 × 3.24GB + 13.5GB (weights)
             ≈ 117 GB (fits in H100 80GB with activation checkpointing)
```

**Theoretical time on H100:**
```
Compute time = 70.4T / 989T = 71 ms
Memory time = 117GB / 3.35TB/s = 35 ms

Total ≈ 71 ms (compute-bound)
```

### Example 2: Effect of Sequence Length

Compare S=512 vs S=8192:

**S = 512:**
```
FLOPs_attention = 8×1×512×4096² + 4×1×512²×4096
                = 68.7B + 4.3B = 73 GFLOPs

Memory_attention ≈ 350 MB

AI = 73B / 350MB = 209 FLOPs/byte (borderline)
```

**S = 8192:**
```
FLOPs_attention = 8×1×8192×4096² + 4×1×8192²×4096
                = 1.37T + 1.1T = 2.47 TFLOPs

Memory_attention ≈ 8.7 GB

AI = 2.47T / 8.7GB = 284 FLOPs/byte (compute-bound)
```

**Key takeaway:** Longer sequences improve arithmetic intensity but increase memory quadratically!

## 8. Optimization Checklist

### Memory Optimization
- [ ] Use activation checkpointing (trade compute for memory)
- [ ] Implement PagedAttention for efficient KV cache
- [ ] Use FP8 quantization for weights and KV cache
- [ ] Apply gradient checkpointing during training
- [ ] Use CPU offloading for large batches

### Compute Optimization
- [ ] Enable TensorCore (FP16/FP8/BF16)
- [ ] Use FlashAttention for O(S) memory complexity
- [ ] Implement fused kernels (QKV projection, SwiGLU)
- [ ] Apply kernel autotuning (Triton, CUTLASS)
- [ ] Use pipeline parallelism for large models

### Communication Optimization (Distributed)
- [ ] Overlap communication with computation
- [ ] Use gradient compression for distributed training
- [ ] Implement ZeRO for memory-efficient distributed training
- [ ] Use tensor parallelism for large models

## Summary

| Component | FLOPs Formula | Memory Formula | Typical AI | Bound |
|-----------|---------------|----------------|------------|-------|
| Embedding | 0 | O(V×H + B×S×H) | ~1 | Memory |
| Attention | O(B×S×H² + B×S²×H) | O(B×S×H + B×S²) | 200-400 | Compute (long seq) |
| MLP | O(B×S×H×H_int) | O(B×S×H + H×H_int) | 1500-2000 | Compute |

**Rules of Thumb:**
1. **Short sequences (S < 512)**: Memory-bound overall
2. **Long sequences (S > 2048)**: Compute-bound, attention dominates
3. **Large batches (B > 32)**: Compute-bound, better GPU utilization
4. **Always profile**: Use `nsys`, `torch.profiler` to identify bottlenecks
