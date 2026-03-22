---
title: "MoE Engineering Practice in SGLang"
order: 8
summary: "Production MoE deployment: DeepEP communication, TBO overlap, EPLB load balancing, quantization strategies, and kernel selection in SGLang"
tags: ["moe", "sglang", "production", "distributed", "optimization"]
---

# MoE Engineering Practice in SGLang

This guide covers production-grade MoE deployment patterns learned from SGLang's implementation of DeepSeek-V3, Mixtral, and other large MoE models.

## 1. Architecture Overview

SGLang's MoE system is built on a **modular strategy pattern** with clear separation:

```
┌─────────────────────────────────────────────────────────────┐
│                    SGLang MoE Stack                         │
├─────────────────────────────────────────────────────────────┤
│  Model Layer      │ DeepSeekV2, Mixtral, QwenMoE, GLM4MoE   │
├───────────────────┼─────────────────────────────────────────┤
│  Router/Gate      │ Fused TopK kernels, correction bias     │
│  (topk.py)        │ Standard/Triton/Bypass output formats   │
├───────────────────┼─────────────────────────────────────────┤
│  Dispatcher       │ DeepEP, Mooncake, NIXL, MORI, FlashInfer│
│  (token_dispatcher)│ All-to-All backends for different HW   │
├───────────────────┼─────────────────────────────────────────┤
│  Compute Runner   │ Triton, CUTLASS, DeepGEMM, FlashInfer   │
│  (moe_runner)     │ Grouped GEMM with FP8/FP4 quantization  │
├───────────────────┼─────────────────────────────────────────┤
│  Overlap          │ Two-Batch Overlap (TBO), Single-Batch   │
│  (batch_overlap)  │ Hide communication behind computation   │
├───────────────────┼─────────────────────────────────────────┤
│  Load Balancing   │ EPLB: Expert replication, hierarchical  │
│  (/eplb)          │ packing, NVLink vs RDMA optimization    │
└─────────────────────────────────────────────────────────────┘
```

## 2. Router Implementation

### Fused TopK Kernel

SGLang uses custom CUDA kernels for efficient expert selection:

```python
# Location: python/sglang/srt/layers/moe/topk.py

@triton.jit
def fused_topk_deepseek_kernel(
    gate_logits_ptr,      # [num_tokens, num_experts]
    topk_weights_ptr,     # [num_tokens, top_k]
    topk_ids_ptr,         # [num_tokens, top_k]
    router_logits_scale: tl.constexpr,
    top_k: tl.constexpr,
    num_experts: tl.constexpr,
):
    """
    Fused TopK with:
    - Softcapping: tanh(logits/scale) * scale
    - Renormalization of selected weights
    - Expert correction bias (optional)
    """
    # Each program handles one token's expert selection
    token_idx = tl.program_id(0)
    
    # Load logits, apply softcap, select top-k
    logits = tl.load(gate_logits_ptr + token_idx * num_experts + tl.arange(0, num_experts))
    logits = tl.math.tanh(logits / router_logits_scale) * router_logits_scale
    
    # Apply correction bias if provided (for load balancing)
    if correction_bias is not None:
        logits += tl.load(correction_bias_ptr + tl.arange(0, num_experts))
    
    # Select top-k and renormalize
    topk_indices = tl.topk(logits, k=top_k)
    topk_weights = tl.gather(logits, topk_indices)
    topk_weights = topk_weights / tl.sum(topk_weights)
    
    tl.store(topk_weights_ptr + token_idx * top_k + tl.arange(0, top_k), topk_weights)
    tl.store(topk_ids_ptr + token_idx * top_k + tl.arange(0, top_k), topk_indices)
```

**Key Design Decisions:**

1. **Softcapping**: Prevents router overconfidence, stabilizes training
2. **Correction Bias**: Learnable per-expert bias updated outside gradient descent for load balancing
3. **Fused Operation**: Combines softmax, top-k selection, and renormalization in one kernel

### Router Output Formats

SGLang supports multiple output formats for different use cases:

```python
@dataclass
class StandardTopKOutput:
    """Standard format for most models"""
    topk_weights: torch.Tensor  # [num_tokens, top_k]
    topk_ids: torch.Tensor      # [num_tokens, top_k]
    router_logits: torch.Tensor # [num_tokens, num_experts]

@dataclass
class TritonKernelTopKOutput:
    """Optimized for Triton kernels - transposed layout"""
    sorted_token_indices: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    num_valid_tokens_per_expert: torch.Tensor

@dataclass
class BypassedTopKOutput:
    """For MoE models with bypass/identity path"""
    hidden_states: torch.Tensor  # Original hidden states
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
```

## 3. Communication: DeepEP Dispatcher

### Dispatch-Combine Pattern

SGLang uses the **dispatch-combine** pattern for Expert Parallelism:

```python
class DeepEPDispatcher(BaseDispatcher):
    def dispatch(self, hidden_states, topk_output):
        """
        All-to-All: Scatter tokens to expert owners
        
        Input:
          hidden_states: [num_tokens, hidden_size]
          topk_output: topk_ids, topk_weights from router
        
        Output:
          hidden_states: [num_recv_tokens, hidden_size] - tokens sorted by expert
          topk_ids: [num_recv_tokens, top_k]
          masked_m: [num_experts] - token count per expert
        """
        # 1. Quantize activations to FP8 (optional)
        if use_fp8:
            hidden_states, scale = quantize_to_fp8(hidden_states)
        
        # 2. All-to-All: Each GPU sends tokens to expert owners
        # GPU 0 sends Expert-3 tokens to GPU 1, receives Expert-0 tokens from GPU 2, etc.
        hidden_states, recv_counts = all_to_all_single(
            hidden_states,
            topk_output.topk_ids,
            num_experts_per_rank=self.num_local_experts,
        )
        
        # 3. Return sorted tokens (contiguous per expert)
        return DeepEPNormalDispatchOutput(
            hidden_states=hidden_states,
            topk_ids=topk_output.topk_ids,
            topk_weights=topk_output.topk_weights,
            masked_m=recv_counts,  # Per-expert token counts
        )
    
    def combine(self, expert_outputs, topk_ids, topk_weights):
        """
        All-to-All: Gather expert outputs and reduce
        
        Input:
          expert_outputs: [num_recv_tokens, hidden_size]
          topk_ids: which experts were used
          topk_weights: routing weights
        
        Output:
          final_hidden_states: [num_tokens, hidden_size]
        """
        # 1. Apply routing weights
        weighted_outputs = expert_outputs * topk_weights.unsqueeze(-1)
        
        # 2. All-to-All: Send outputs back to original token owners
        final_hidden_states = all_to_all_single(
            weighted_outputs,
            topk_ids,
            mode="combine",  # Reverse of dispatch
        )
        
        # 3. Reduce across top-k experts (sum partial contributions)
        final_hidden_states = scatter_reduce(
            final_hidden_states,
            dim=0,
            index=topk_ids,
            reduce="sum",
        )
        
        return final_hidden_states
```

### Supported All-to-All Backends

| Backend | File | Best For |
|---------|------|----------|
| **DeepEP** | `deepep.py` | NVIDIA GPUs with NVLink |
| **Mooncake** | `mooncake.py` | RDMA clusters (InfiniBand/RoCE) |
| **NIXL-EP** | `nixl.py` | NVIDIA NIXL framework integration |
| **MORI-EP** | `moriep.py` | AMD ROCm GPUs |
| **FlashInfer** | `flashinfer.py` | FlashInfer library users |
| **Ascend FuseEP** | `fuseep.py` | Huawei Ascend NPUs |

**Selection:**
```bash
# Auto-select based on hardware
python -m sglang.launch_server --moe-a2a-backend auto

# Force specific backend
python -m sglang.launch_server --moe-a2a-backend deepep
python -m sglang.launch_server --moe-a2a-backend mooncake
```

## 4. Computation: Grouped GEMM Runners

### DeepGEMM Runner (Recommended for Hopper)

DeepGEMM provides optimized grouped GEMM for both prefill and decode:

```python
class DeepGemmRunnerCore(MoeRunnerCore):
    def _run_contiguous_gemm(self, runner_input):
        """
        For prefill: all experts have similar token counts
        
        Uses: DeepGEMM's contiguous GEMM kernel
        - High occupancy
        - Standard TensorCore usage
        """
        hidden_states = deep_gemm.gemm_fp8_fp8_bf16_nt(
            lhs=runner_input.hidden_states,      # [num_tokens, hidden_size]
            rhs=runner_input.expert_weights,     # [num_experts, hidden_size, ffn_size]
            lhs_scales=runner_input.act_scales,
            rhs_scales=runner_input.weight_scales,
            out=runner_output_buffer,
            num_tokens_per_expert=runner_input.num_tokens_per_expert,
        )
        return hidden_states
    
    def _run_masked_gemm(self, runner_input):
        """
        For decode: experts have highly variable token counts
        
        Uses: DeepGEMM's masked GEMM kernel
        - Handles variable-length sequences
        - Avoids padding waste
        - Uses masked TensorCore operations
        """
        hidden_states = deep_gemm.moe_gemm_fp8_fp8_bf16_nt(
            lhs=runner_input.hidden_states,
            rhs=runner_input.expert_weights,
            lhs_scales=runner_input.act_scales,
            rhs_scales=runner_input.weight_scales,
            out=runner_output_buffer,
            num_tokens_per_expert=runner_input.masked_m,  # Per-expert token counts
            masked_m=True,  # Enable masked mode
        )
        return hidden_states
```

### Triton Runner (Portable across GPUs)

```python
@triton.jit
def fused_moe_kernel_gptq_awq(
    # Pointers to matrices
    a_ptr, b_ptr, c_ptr,  # Activations, weights, output
    a_scales_ptr, b_scales_ptr,
    # Strides
    stride_a, stride_b, stride_c,
    # Dimensions
    M: tl.constexpr,  # Total tokens (sum across experts)
    N: tl.constexpr,  # FFN output size
    K: tl.constexpr,  # Hidden size
    # Block sizes
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    # Expert metadata
    num_experts: tl.constexpr,
    tokens_per_expert_ptr,  # [num_experts]
    expert_offset_ptr,      # [num_experts] - cumulative token offsets
):
    """
    Triton kernel for MoE grouped GEMM with quantization support.
    
    Key features:
    - Each program handles one tile of one expert's computation
    - Dynamic expert assignment via offset array
    - Supports GPTQ/AWQ quantization
    - Avoids thread divergence with careful block mapping
    """
    pid = tl.program_id(0)
    
    # Map program ID to (expert_id, tile_within_expert)
    expert_id = find_expert_for_pid(pid, expert_offset_ptr, BLOCK_M)
    local_tile = pid - expert_start_pid[expert_id]
    
    # Compute pointers for this expert's data
    a_expert_ptr = a_ptr + expert_offset_ptr[expert_id] * stride_a
    b_expert_ptr = b_ptr + expert_id * stride_b
    c_expert_ptr = c_ptr + expert_offset_ptr[expert_id] * stride_c
    
    # Standard GEMM tile computation
    offs_m = local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    a = tl.load(a_expert_ptr + offs_m[:, None] * stride_a + offs_k[None, :])
    b = tl.load(b_expert_ptr + offs_k[:, None] * stride_b + offs_n[None, :])
    
    # Apply quantization scales
    a_scale = tl.load(a_scales_ptr + ...)
    b_scale = tl.load(b_scales_ptr + ...)
    
    c = tl.dot(a, b) * a_scale * b_scale
    tl.store(c_expert_ptr + offs_m[:, None] * stride_c + offs_n[None, :], c)
```

### Kernel Selection Guide

| Scenario | Recommended Runner | Reason |
|----------|-------------------|--------|
| Hopper (H100/H200) | DeepGEMM | TensorCore-optimized, FP8 native |
| Ampere (A100) | CUTLASS | Mature FP16/INT8 support |
| Cross-vendor | Triton | Portable, easy to tune |
| Low-latency decode | DeepGEMM masked | Variable-length optimized |
| High-throughput prefill | DeepGEMM contiguous | Maximum occupancy |

## 5. Two-Batch Overlap (TBO)

TBO is SGLang's key optimization for hiding MoE communication latency:

```python
class TBOOverlapScheduler:
    """
    Overlaps attention computation with MoE dispatch/combine
    """
    def forward_microbatch(self, batch):
        # Split batch into two micro-batches
        microbatch_1, microbatch_2 = split_batch(batch)
        
        # Timeline:
        # Time →
        # Stream 0: [Attn MB1] [MoE MB1] [Attn MB2] [MoE MB2]
        # Stream 1:         [Dispatch MB1] [Combine MB1] [Dispatch MB2]
        # Overlap:          ←──────────→   ←──────────→
        
        # Execute with overlap
        stream_compute = torch.cuda.Stream()
        stream_comm = torch.cuda.Stream()
        
        with torch.cuda.stream(stream_compute):
            attn_out_1 = self.attention(microbatch_1)
            
            with torch.cuda.stream(stream_comm):
                dispatch_out_1 = self.dispatcher.dispatch(attn_out_1)
            
            expert_out_1 = self.moe_runner(dispatch_out_1)
            
            with torch.cuda.stream(stream_comm):
                combine_out_1 = self.dispatcher.combine(expert_out_1)
            
            # While combine runs, start next microbatch's attention
            attn_out_2 = self.attention(microbatch_2)
        
        stream_compute.synchronize()
        return combine_out_1 + attn_out_2  # Merge results
```

**Performance Impact:**
- **Prefill**: 1.3-1.5x throughput improvement
- **Decode**: 1.5-2.0x throughput improvement
- **Latency**: Slight increase (~5%) due to scheduling overhead

**Enable TBO:**
```bash
python -m sglang.launch_server \
  --enable-two-batch-overlap \
  --moe-a2a-backend deepep \
  --tp-size 8 --ep-size 8
```

## 6. Expert Load Balancing (EPLB)

### Hierarchical Expert Packing

DeepSeek's EPLB algorithm optimizes for hierarchical networks:

```python
def rebalance_experts_hierarchical(
    expert_load: torch.Tensor,  # [num_layers, num_logical_experts]
    num_physical_experts: int,
    num_nodes: int,
    gpus_per_node: int,
):
    """
    Three-stage optimization:
    
    1. Node Assignment (balanced packing)
       - Assign experts to nodes to minimize max load per node
       - Consider RDMA bandwidth constraints
    
    2. Intra-Node Replication
       - Create redundant copies of hot experts within node
       - Distribute load across NVLink-connected GPUs
    
    3. GPU Assignment
       - Map physical experts to specific GPUs
       - Balance NVLink traffic
    """
    
    # Stage 1: Greedy packing to nodes
    node_loads = torch.zeros(num_nodes)
    expert_to_node = torch.full((num_layers, num_logical_experts), -1)
    
    for layer in range(num_layers):
        # Sort experts by load (descending)
        sorted_experts = torch.argsort(expert_load[layer], descending=True)
        
        for expert_idx in sorted_experts:
            # Assign to least-loaded node
            target_node = torch.argmin(node_loads)
            expert_to_node[layer, expert_idx] = target_node
            node_loads[target_node] += expert_load[layer, expert_idx]
    
    # Stage 2: Replication within nodes
    for node in range(num_nodes):
        node_experts = (expert_to_node == node).nonzero()
        
        # Identify hot experts (>2x average load)
        avg_load = expert_load[node_experts].mean()
        hot_experts = node_experts[expert_load[node_experts] > 2 * avg_load]
        
        # Create replicas on underloaded GPUs
        for expert in hot_experts:
            target_gpu = find_least_loaded_gpu_in_node(node)
            create_expert_replica(expert, target_gpu)
    
    return expert_to_node, replication_map
```

### Correction Bias for Dynamic Balancing

SGLang implements **auxiliary-loss-free** load balancing:

```python
class LoadBalancedRouter(nn.Module):
    def __init__(self, num_experts):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Learnable correction bias (not updated via gradient)
        self.correction_bias = nn.Parameter(torch.zeros(num_experts))
        self.register_buffer("expert_usage", torch.zeros(num_experts))
    
    def forward(self, hidden_states):
        # Compute router logits
        logits = self.gate(hidden_states)
        
        # Update expert usage (exponential moving average)
        with torch.no_grad():
            current_usage = F.softmax(logits, dim=-1).mean(dim=0)
            self.expert_usage = 0.99 * self.expert_usage + 0.01 * current_usage
        
        # Compute correction bias (outside gradient graph)
        # Penalize overused experts, boost underused
        with torch.no_grad():
            target_usage = 1.0 / self.num_experts
            self.correction_bias = 0.1 * torch.log(target_usage / (self.expert_usage + 1e-9))
        
        # Apply correction
        corrected_logits = logits + self.correction_bias.unsqueeze(0)
        
        # Select top-k
        topk_weights, topk_ids = torch.topk(corrected_logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_weights, dim=-1)
        
        return topk_weights, topk_ids
```

**Key Insight:** The correction bias is updated **outside the gradient computation**, so it doesn't interfere with the main task loss. This avoids the tuning complexity of auxiliary loss coefficients.

## 7. Quantization Strategies

### FP8 Blockwise MoE

SGLang supports per-block FP8 quantization for MoE:

```python
class Fp8BlockwiseMoEMethod(FusedMoEMethodBase):
    def apply(self, layer, hidden_states, topk_output):
        """
        FP8 blockwise quantization:
        - Block size: 128×128
        - Per-block scales for weights
        - Per-token scales for activations
        """
        # Quantize activations to FP8
        act_fp8, act_scales = quantize_to_fp8_per_token(hidden_states)
        
        # Expert weights are pre-quantized to FP8 (per-block)
        # weight_fp8 shape: [num_experts, hidden_size/128, ffn_size/128, 128, 128]
        # weight_scales shape: [num_experts, hidden_size/128, ffn_size/128]
        
        # Dispatch tokens to experts
        dispatch_out = self.dispatcher.dispatch(act_fp8, topk_output)
        
        # Blockwise GEMM using CUTLASS FP8 tensor cores
        expert_out = cutlass_fp8_blockwise_gemm(
            lhs=dispatch_out.hidden_states,
            rhs=layer.weight_fp8,
            lhs_scales=dispatch_out.act_scales,
            rhs_scales=layer.weight_scales,
            num_tokens_per_expert=dispatch_out.masked_m,
        )
        
        # Combine outputs
        final_out = self.dispatcher.combine(expert_out, topk_output.topk_ids, topk_output.topk_weights)
        
        return final_out
```

### Gate Quantization: What NOT to Quantize

**Critical:** The router/gate should **NOT** be quantized:

```python
class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep gate in BF16/FP16 - DO NOT QUANTIZE
        self.gate = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        
        # Expert weights can be quantized
        self.experts = Fp8FusedMoE(...)
    
    def forward(self, x):
        # Gate computation in high precision
        router_logits = self.gate(x)  # BF16
        
        # Small precision errors here can flip Top-K selection!
        # Example: Expert scores [0.301, 0.299] might become [0.300, 0.300] in FP8
        # This changes which experts are activated - completely different computation path
        
        topk_weights, topk_ids = torch.topk(router_logits, k=2, dim=-1)
        
        # Experts can use quantized weights
        expert_out = self.experts(x, topk_weights, topk_ids)
        
        return expert_out
```

### Quantization Scheme Comparison

| Scheme | Gate | Expert Weights | Activations | Use Case |
|--------|------|----------------|-------------|----------|
| **BF16** | BF16 | BF16 | BF16 | Baseline, highest accuracy |
| **W8A8** | FP16 | INT8 | INT8 | Good balance |
| **W4A8** | FP16 | INT4 | FP8 | High compression |
| **W8A4** | FP16 | FP8 | FP4 | Memory-constrained |
| **MXFP4** | FP16 | MXFP4 | FP8 | ModelOpt FP4 models |

## 8. Memory Management

### Expert Weight Layout

```python
class ExpertLocationMetadata:
    """
    Tracks physical location of logical experts across GPUs
    """
    def __init__(self, num_layers, num_logical_experts, num_physical_experts):
        # Which logical expert is at each physical slot
        self.physical_to_logical_map = torch.zeros(
            (num_layers, num_physical_experts), dtype=torch.int32
        )
        
        # All physical locations of each logical expert (supports replication)
        self.logical_to_all_physical_map = torch.full(
            (num_layers, num_logical_experts, MAX_REPLICAS),
            fill_value=-1, dtype=torch.int32
        )
        
        # How many replicas each logical expert has
        self.logical_to_all_physical_map_num_valid = torch.zeros(
            (num_layers, num_logical_experts), dtype=torch.int32
        )
    
    @property
    def num_local_experts(self) -> int:
        """Experts per GPU"""
        return self.num_physical_experts // world_size
```

### NVLink/RDMA Buffer Allocation

DeepEP manages communication buffers:

```python
class DeepEPBufferAllocator:
    def allocate_buffers(
        self,
        hidden_size: int,
        num_experts: int,
        num_gpus: int,
        num_max_dispatch_tokens: int,
    ):
        """
        Allocate NVLink and RDMA buffers based on topology
        """
        param_bytes = 2  # BF16
        hidden_bytes = hidden_size * param_bytes
        
        # NVLink buffer (intra-node)
        num_nvl_bytes = hidden_bytes * num_max_dispatch_tokens * num_experts // num_gpus
        
        # RDMA buffer (inter-node)
        # Size hint from DeepEP library
        num_rdma_bytes = DeepEP_Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens,
            hidden_size=hidden_size,
            num_ranks=num_gpus,
            num_experts=num_experts,
        )
        
        # Allocate on each GPU
        for gpu in range(num_gpus):
            torch.cuda.set_device(gpu)
            self.nvl_buffer[gpu] = torch.cuda.ByteTensor(num_nvl_bytes)
            self.rdma_buffer[gpu] = torch.cuda.ByteTensor(num_rdma_bytes)
```

### RadixCache + MoE Interaction

**Important:** RadixCache and MoE weights are managed separately:

```python
class RadixCache:
    """
    Manages KV cache for attention - independent of MoE
    """
    def __init__(self):
        # KV cache blocks (dynamically allocated per request)
        self.kv_cache_pool = MemoryPool(block_size=16)  # 16 tokens per block
        
        # MoE expert weights are NOT in RadixCache
        # They are statically allocated in expert memory pool
    
    def allocate(self, num_tokens):
        """Allocate KV cache blocks for new request"""
        num_blocks = (num_tokens + 15) // 16
        return self.kv_cache_pool.allocate(num_blocks)
    
    def prefix_cached(self, token_ids):
        """
        Check if prefix is cached
        MoE routing doesn't affect KV cache - safe to reuse!
        """
        # Even if two prompts activate different experts,
        # their shared prefix has identical KV cache
        return self.tree.match(token_ids)
```

**Key Insight:** KV cache stores attention states, which are computed **before** the MoE layer. Expert routing affects FFN computation, not attention. Therefore:
- ✅ KV cache reuse is **safe** for shared prefixes
- ✅ RadixCache works transparently with MoE
- ❌ Do NOT cache expert activation paths (they're unpredictable)

## 9. Production Deployment Guide

### DeepSeek-V3 on 8×H100

```bash
# Configuration for DeepSeek-V3 (256 experts, Top-8)
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3 \
  --tp-size 8 \
  --ep-size 8 \
  --moe-a2a-backend deepep \
  --moe-runner-backend deep_gemm \
  --enable-two-batch-overlap \
  --enable-eplb \
  --quantization fp8 \
  --mem-fraction-static 0.90 \
  --max-running-requests 256

# Expected performance (H100):
# - Prefill: ~150 tokens/s
# - Decode: ~25 tokens/s
# - Memory: ~70GB per GPU (FP8)
```

### Mixtral 8x7B on 4×A100

```bash
# Configuration for Mixtral (8 experts, Top-2)
python -m sglang.launch_server \
  --model-path mistralai/Mixtral-8x7B-Instruct-v0.1 \
  --tp-size 4 \
  --ep-size 4 \
  --moe-a2a-backend deepep \
  --moe-runner-backend triton \
  --quantization w8a8 \
  --mem-fraction-static 0.85

# Expected performance (A100 80GB):
# - Prefill: ~80 tokens/s
# - Decode: ~15 tokens/s
# - Memory: ~35GB per GPU (INT8)
```

### Multi-Node MoE (32×H100)

```bash
# 4 nodes × 8 GPUs each
# EP across nodes, TP within nodes

# Node 0
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V3 \
  --tp-size 32 \
  --ep-size 32 \
  --moe-a2a-backend mooncake \
  --moe-runner-backend deep_gemm \
  --enable-eplb \
  --dist-init-addr 192.168.1.1:29500 \
  --nnodes 4 \
  --node-rank 0

# Nodes 1-3 (same command, different --node-rank)
```

## 10. Debugging and Profiling

### Enable MoE Debugging

```bash
# Verbose MoE logging
export SGLANG_MOE_LOGGING=DEBUG

# Profile MoE kernels
export SGLANG_PROFILE_MOE=1

# Dump expert load statistics
export SGLANG_EPLB_LOG_STATS=1
```

### Common Issues

**Issue 1: Expert Imbalance**
```
Symptoms: Some GPUs at 100%, others idle
Solution: Enable EPLB with correction bias
  --enable-eplb
  Check router logits distribution in logs
```

**Issue 2: All-to-All Deadlock**
```
Symptoms: Hangs during dispatch
Solution: Verify EP size matches TP size
  --ep-size must equal --tp-size for pure EP
  Or use hybrid EP×TP with proper constraints
```

**Issue 3: FP8 NaN Outputs**
```
Symptoms: Model produces NaN after enabling FP8
Solution: Check weight scale initialization
  Ensure per-block scales are properly computed
  Verify no zero/negative scales
```

## Summary

SGLang's MoE implementation demonstrates production-grade patterns:

| Pattern | Benefit | Trade-off |
|---------|---------|-----------|
| **Fused TopK** | 2-3× router speedup | CUDA kernel complexity |
| **DeepEP Dispatcher** | Flexible backend support | Multiple code paths to maintain |
| **DeepGEMM** | TensorCore-optimized | Hopper-only (H100/H200) |
| **Two-Batch Overlap** | 1.5-2× throughput | Slight latency increase |
| **EPLB** | Balanced utilization | Extra memory for replicas |
| **FP8 Blockwise** | 2× memory reduction | Quantization overhead |

The modular architecture allows mixing and matching components based on hardware and workload requirements.
