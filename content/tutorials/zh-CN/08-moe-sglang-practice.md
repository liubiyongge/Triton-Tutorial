---
title: "SGLang 中 MoE 工程实践"
order: 8
summary: "生产级 MoE 部署：DeepEP 通信、TBO 重叠、EPLB 负载均衡、量化策略，以及 SGLang 中的内核选择"
tags: ["moe", "sglang", "production", "distributed", "optimization"]
---

# SGLang 中 MoE 工程实践

本指南涵盖从 SGLang 实现 DeepSeek-V3、Mixtral 和其他大型 MoE 模型中学到的生产级 MoE 部署模式。

## 1. 架构概览

SGLang 的 MoE 系统基于**模块化策略模式**，具有清晰的分离：

```
┌─────────────────────────────────────────────────────────────┐
│                    SGLang MoE 栈                            │
├─────────────────────────────────────────────────────────────┤
│  模型层          │ DeepSeekV2、Mixtral、QwenMoE、GLM4MoE    │
├─────────────────┼──────────────────────────────────────────┤
│  路由器/门控     │ Fused TopK 内核、校正偏置                 │
│  (topk.py)     │ Standard/Triton/Bypass 输出格式          │
├─────────────────┼──────────────────────────────────────────┤
│  调度器         │ DeepEP、Mooncake、NIXL、MORI、FlashInfer │
│  (token_dispatcher) │ 不同硬件的所有到所有通信后端           │
├─────────────────┼──────────────────────────────────────────┤
│  计算 Runner    │ Triton、CUTLASS、DeepGEMM、FlashInfer    │
│  (moe_runner)  │ 带 FP8/FP4 量化的 Grouped GEMM            │
├─────────────────┼──────────────────────────────────────────┤
│  重叠           │ 双批次重叠 (TBO)、单批次                   │
│  (batch_overlap) │ 将通信隐藏在计算之后                      │
├─────────────────┼──────────────────────────────────────────┤
│  负载均衡       │ EPLB：专家副本、分层                        │
│  (/eplb)       │ 打包、NVLink vs RDMA 优化                 │
└─────────────────────────────────────────────────────────────┘
```

## 2. 路由器实现

### Fused TopK 内核

SGLang 使用自定义 CUDA 内核进行高效的专家选择：

```python
# 位置：python/sglang/srt/layers/moe/topk.py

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
    Fused TopK 功能：
    - Softcapping: tanh(logits/scale) * scale
    - 选中权重的归一化
    - 专家校正偏置（可选）
    """
    # 每个 program 处理一个 Token 的专家选择
    token_idx = tl.program_id(0)
    
    # 加载 logits，应用 softcap，选择 top-k
    logits = tl.load(gate_logits_ptr + token_idx * num_experts + tl.arange(0, num_experts))
    logits = tl.math.tanh(logits / router_logits_scale) * router_logits_scale
    
    # 如果提供则应用校正偏置（用于负载均衡）
    if correction_bias is not None:
        logits += tl.load(correction_bias_ptr + tl.arange(0, num_experts))
    
    # 选择 top-k 并归一化
    topk_indices = tl.topk(logits, k=top_k)
    topk_weights = tl.gather(logits, topk_indices)
    topk_weights = topk_weights / tl.sum(topk_weights)
    
    tl.store(topk_weights_ptr + token_idx * top_k + tl.arange(0, top_k), topk_weights)
    tl.store(topk_ids_ptr + token_idx * top_k + tl.arange(0, top_k), topk_indices)
```

**关键设计决策：**

1. **Softcapping**：防止路由器过度自信，稳定训练
2. **校正偏置**：在梯度下降之外更新的可学习每专家偏置，用于负载均衡
3. **融合操作**：将 softmax、top-k 选择和归一化合并到一个内核中

### 路由器输出格式

SGLang 支持多种输出格式以适应不同使用场景：

```python
@dataclass
class StandardTopKOutput:
    """大多数模型的标准格式"""
    topk_weights: torch.Tensor  # [num_tokens, top_k]
    topk_ids: torch.Tensor      # [num_tokens, top_k]
    router_logits: torch.Tensor # [num_tokens, num_experts]

@dataclass
class TritonKernelTopKOutput:
    """针对 Triton 内核优化 - 转置布局"""
    sorted_token_indices: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    num_valid_tokens_per_expert: torch.Tensor

@dataclass
class BypassedTopKOutput:
    """用于带有旁路/恒等路径的 MoE 模型"""
    hidden_states: torch.Tensor  # 原始隐藏状态
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
```

## 3. 通信：DeepEP 调度器

### Dispatch-Combine 模式

SGLang 使用 **dispatch-combine** 模式进行专家并行：

```python
class DeepEPDispatcher(BaseDispatcher):
    def dispatch(self, hidden_states, topk_output):
        """
        All-to-All：将 Token 分散到专家所有者
        
        输入：
          hidden_states: [num_tokens, hidden_size]
          topk_output: 来自路由器的 topk_ids, topk_weights
        
        输出：
          hidden_states: [num_recv_tokens, hidden_size] - 按专家排序的 Token
          topk_ids: [num_recv_tokens, top_k]
          masked_m: [num_experts] - 每个专家的 Token 数
        """
        # 1. 量化激活值为 FP8（可选）
        if use_fp8:
            hidden_states, scale = quantize_to_fp8(hidden_states)
        
        # 2. All-to-All：每个 GPU 将 Token 发送到专家所有者
        # GPU 0 将专家 3 的 Token 发给 GPU 1，从 GPU 2 接收专家 0 的 Token 等
        hidden_states, recv_counts = all_to_all_single(
            hidden_states,
            topk_output.topk_ids,
            num_experts_per_rank=self.num_local_experts,
        )
        
        # 3. 返回排序的 Token（每个专家连续）
        return DeepEPNormalDispatchOutput(
            hidden_states=hidden_states,
            topk_ids=topk_output.topk_ids,
            topk_weights=topk_output.topk_weights,
            masked_m=recv_counts,  # 每个专家的 Token 数
        )
    
    def combine(self, expert_outputs, topk_ids, topk_weights):
        """
        All-to-All：收集专家输出并归约
        
        输入：
          expert_outputs: [num_recv_tokens, hidden_size]
          topk_ids: 使用了哪些专家
          topk_weights: 路由权重
        
        输出：
          final_hidden_states: [num_tokens, hidden_size]
        """
        # 1. 应用路由权重
        weighted_outputs = expert_outputs * topk_weights.unsqueeze(-1)
        
        # 2. All-to-All：将输出发回原始 Token 所有者
        final_hidden_states = all_to_all_single(
            weighted_outputs,
            topk_ids,
            mode="combine",  # dispatch 的反向
        )
        
        # 3. 跨 top-k 专家归约（求和部分贡献）
        final_hidden_states = scatter_reduce(
            final_hidden_states,
            dim=0,
            index=topk_ids,
            reduce="sum",
        )
        
        return final_hidden_states
```

### 支持的所有到所有后端

| 后端 | 文件 | 最适合 |
|------|------|--------|
| **DeepEP** | `deepep.py` | 带 NVLink 的 NVIDIA GPU |
| **Mooncake** | `mooncake.py` | RDMA 集群（InfiniBand/RoCE） |
| **NIXL-EP** | `nixl.py` | NVIDIA NIXL 框架集成 |
| **MORI-EP** | `moriep.py` | AMD ROCm GPU |
| **FlashInfer** | `flashinfer.py` | FlashInfer 库用户 |
| **Ascend FuseEP** | `fuseep.py` | 华为 Ascend NPU |

**选择：**
```bash
# 基于硬件自动选择
python -m sglang.launch_server --moe-a2a-backend auto

# 强制特定后端
python -m sglang.launch_server --moe-a2a-backend deepep
python -m sglang.launch_server --moe-a2a-backend mooncake
```

## 4. 计算：Grouped GEMM Runner

### DeepGEMM Runner（推荐用于 Hopper）

DeepGEMM 为预填充和解码提供优化的 grouped GEMM：

```python
class DeepGemmRunnerCore(MoeRunnerCore):
    def _run_contiguous_gemm(self, runner_input):
        """
        用于预填充：所有专家有相似的 Token 数
        
        使用：DeepGEMM 的 contiguous GEMM 内核
        - 高占用率
        - 标准 TensorCore 使用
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
        用于解码：专家有高度可变的 Token 数
        
        使用：DeepGEMM 的 masked GEMM 内核
        - 处理可变长度序列
        - 避免 Padding 浪费
        - 使用 masked TensorCore 操作
        """
        hidden_states = deep_gemm.moe_gemm_fp8_fp8_bf16_nt(
            lhs=runner_input.hidden_states,
            rhs=runner_input.expert_weights,
            lhs_scales=runner_input.act_scales,
            rhs_scales=runner_input.weight_scales,
            out=runner_output_buffer,
            num_tokens_per_expert=runner_input.masked_m,  # 每个专家的 Token 数
            masked_m=True,  # 启用 masked 模式
        )
        return hidden_states
```

### Triton Runner（跨 GPU 可移植）

```python
@triton.jit
def fused_moe_kernel_gptq_awq(
    # 矩阵指针
    a_ptr, b_ptr, c_ptr,  # 激活值、权重、输出
    a_scales_ptr, b_scales_ptr,
    # 步长
    stride_a, stride_b, stride_c,
    # 维度
    M: tl.constexpr,  # 总 Token 数（跨专家求和）
    N: tl.constexpr,  # FFN 输出大小
    K: tl.constexpr,  # 隐藏大小
    # 块大小
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    # 专家元数据
    num_experts: tl.constexpr,
    tokens_per_expert_ptr,  # [num_experts]
    expert_offset_ptr,      # [num_experts] - 累积 Token 偏移量
):
    """
    支持量化的 MoE grouped GEMM 的 Triton 内核。
    
    关键特性：
    - 每个 program 处理一个专家计算的一个 tile
    - 通过偏移量数组动态专家分配
    - 支持 GPTQ/AWQ 量化
    - 通过仔细的块映射避免线程发散
    """
    pid = tl.program_id(0)
    
    # 将 program ID 映射到 (expert_id, tile_within_expert)
    expert_id = find_expert_for_pid(pid, expert_offset_ptr, BLOCK_M)
    local_tile = pid - expert_start_pid[expert_id]
    
    # 计算此专家数据的指针
    a_expert_ptr = a_ptr + expert_offset_ptr[expert_id] * stride_a
    b_expert_ptr = b_ptr + expert_id * stride_b
    c_expert_ptr = c_ptr + expert_offset_ptr[expert_id] * stride_c
    
    # 标准 GEMM tile 计算
    offs_m = local_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    a = tl.load(a_expert_ptr + offs_m[:, None] * stride_a + offs_k[None, :])
    b = tl.load(b_expert_ptr + offs_k[:, None] * stride_b + offs_n[None, :])
    
    # 应用量化缩放因子
    a_scale = tl.load(a_scales_ptr + ...)
    b_scale = tl.load(b_scales_ptr + ...)
    
    c = tl.dot(a, b) * a_scale * b_scale
    tl.store(c_expert_ptr + offs_m[:, None] * stride_c + offs_n[None, :], c)
```

### 内核选择指南

| 场景 | 推荐 Runner | 原因 |
|------|------------|------|
| Hopper (H100/H200) | DeepGEMM | TensorCore 优化，原生 FP8 |
| Ampere (A100) | CUTLASS | 成熟的 FP16/INT8 支持 |
| 跨供应商 | Triton | 可移植，易于调优 |
| 低延迟解码 | DeepGEMM masked | 可变长度优化 |
| 高吞吐量预填充 | DeepGEMM contiguous | 最大占用率 |

## 5. 双批次重叠 (TBO)

TBO 是 SGLang 隐藏 MoE 通信延迟的关键优化：

```python
class TBOOverlapScheduler:
    """
    重叠注意力计算与 MoE dispatch/combine
    """
    def forward_microbatch(self, batch):
        # 将批次分成两个微批次
        microbatch_1, microbatch_2 = split_batch(batch)
        
        # 时间线：
        # 时间 →
        # Stream 0: [Attn MB1] [MoE MB1] [Attn MB2] [MoE MB2]
        # Stream 1:         [Dispatch MB1] [Combine MB1] [Dispatch MB2]
        # 重叠：          ←──────────→   ←──────────→
        
        # 带重叠执行
        stream_compute = torch.cuda.Stream()
        stream_comm = torch.cuda.Stream()
        
        with torch.cuda.stream(stream_compute):
            attn_out_1 = self.attention(microbatch_1)
            
            with torch.cuda.stream(stream_comm):
                dispatch_out_1 = self.dispatcher.dispatch(attn_out_1)
            
            expert_out_1 = self.moe_runner(dispatch_out_1)
            
            with torch.cuda.stream(stream_comm):
                combine_out_1 = self.dispatcher.combine(expert_out_1)
            
            # 当 combine 运行时，开始下一个微批次的注意力
            attn_out_2 = self.attention(microbatch_2)
        
        stream_compute.synchronize()
        return combine_out_1 + attn_out_2  # 合并结果
```

**性能影响：**
- **预填充**：1.3-1.5 倍吞吐量提升
- **解码**：1.5-2.0 倍吞吐量提升
- **延迟**：轻微增加（约 5%），由于调度开销

**启用 TBO：**
```bash
python -m sglang.launch_server \
  --enable-two-batch-overlap \
  --moe-a2a-backend deepep \
  --tp-size 8 --ep-size 8
```

## 6. 专家负载均衡 (EPLB)

### 分层专家打包

DeepSeek 的 EPLB 算法针对分层网络优化：

```python
def rebalance_experts_hierarchical(
    expert_load: torch.Tensor,  # [num_layers, num_logical_experts]
    num_physical_experts: int,
    num_nodes: int,
    gpus_per_node: int,
):
    """
    三阶段优化：
    
    1. 节点分配（平衡打包）
       - 分配专家到节点以最小化每节点最大负载
       - 考虑 RDMA 带宽约束
    
    2. 节点内副本
       - 在节点内创建热点专家的冗余副本
       - 跨 NVLink 连接的 GPU 分布负载
    
    3. GPU 分配
       - 将物理专家映射到特定 GPU
       - 平衡 NVLink 流量
    """
    
    # 阶段 1：贪婪打包到节点
    node_loads = torch.zeros(num_nodes)
    expert_to_node = torch.full((num_layers, num_logical_experts), -1)
    
    for layer in range(num_layers):
        # 按负载排序专家（降序）
        sorted_experts = torch.argsort(expert_load[layer], descending=True)
        
        for expert_idx in sorted_experts:
            # 分配给负载最轻的节点
            target_node = torch.argmin(node_loads)
            expert_to_node[layer, expert_idx] = target_node
            node_loads[target_node] += expert_load[layer, expert_idx]
    
    # 阶段 2：节点内复制
    for node in range(num_nodes):
        node_experts = (expert_to_node == node).nonzero()
        
        # 识别热点专家（>2 倍平均负载）
        avg_load = expert_load[node_experts].mean()
        hot_experts = node_experts[expert_load[node_experts] > 2 * avg_load]
        
        # 在负载不足的 GPU 上创建副本
        for expert in hot_experts:
            target_gpu = find_least_loaded_gpu_in_node(node)
            create_expert_replica(expert, target_gpu)
    
    return expert_to_node, replication_map
```

### 动态平衡的校正偏置

SGLang 实现**无辅助损失**的负载均衡：

```python
class LoadBalancedRouter(nn.Module):
    def __init__(self, num_experts):
        super().__init__()
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # 可学习的校正偏置（不通过梯度更新）
        self.correction_bias = nn.Parameter(torch.zeros(num_experts))
        self.register_buffer("expert_usage", torch.zeros(num_experts))
    
    def forward(self, hidden_states):
        # 计算路由器 logits
        logits = self.gate(hidden_states)
        
        # 更新专家使用率（指数移动平均）
        with torch.no_grad():
            current_usage = F.softmax(logits, dim=-1).mean(dim=0)
            self.expert_usage = 0.99 * self.expert_usage + 0.01 * current_usage
        
        # 计算校正偏置（在梯度图之外）
        # 惩罚过度使用的专家，提升使用不足的
        with torch.no_grad():
            target_usage = 1.0 / self.num_experts
            self.correction_bias = 0.1 * torch.log(target_usage / (self.expert_usage + 1e-9))
        
        # 应用校正
        corrected_logits = logits + self.correction_bias.unsqueeze(0)
        
        # 选择 top-k
        topk_weights, topk_ids = torch.topk(corrected_logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_weights, dim=-1)
        
        return topk_weights, topk_ids
```

**关键洞察：** 校正偏置在**梯度计算之外**更新，所以它不会干扰主任务损失。这避免了辅助损失系数的调优复杂性。

## 7. 量化策略

### FP8 分块 MoE

SGLang 支持每块 FP8 量化用于 MoE：

```python
class Fp8BlockwiseMoEMethod(FusedMoEMethodBase):
    def apply(self, layer, hidden_states, topk_output):
        """
        FP8 分块量化：
        - 块大小：128×128
        - 权重的每块缩放因子
        - 激活值的每 Token 缩放因子
        """
        # 量化激活值到 FP8
        act_fp8, act_scales = quantize_to_fp8_per_token(hidden_states)
        
        # 专家权重预量化为 FP8（每块）
        # weight_fp8 形状：[num_experts, hidden_size/128, ffn_size/128, 128, 128]
        # weight_scales 形状：[num_experts, hidden_size/128, ffn_size/128]
        
        # 调度 Token 到专家
        dispatch_out = self.dispatcher.dispatch(act_fp8, topk_output)
        
        # 使用 CUTLASS FP8 tensor cores 进行分块 GEMM
        expert_out = cutlass_fp8_blockwise_gemm(
            lhs=dispatch_out.hidden_states,
            rhs=layer.weight_fp8,
            lhs_scales=dispatch_out.act_scales,
            rhs_scales=layer.weight_scales,
            num_tokens_per_expert=dispatch_out.masked_m,
        )
        
        # 组合输出
        final_out = self.dispatcher.combine(expert_out, topk_output.topk_ids, topk_output.topk_weights)
        
        return final_out
```

### 门控量化：不要量化什么

**关键：** 路由器/门控**不应该**被量化：

```python
class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        # 门控保持 BF16/FP16 - 不要量化
        self.gate = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        
        # 专家权重可以量化
        self.experts = Fp8FusedMoE(...)
    
    def forward(self, x):
        # 高精度门控计算
        router_logits = self.gate(x)  # BF16
        
        # 这里的微小精度误差可能翻转 Top-K 选择！
        # 例如：专家分数 [0.301, 0.299] 在 FP8 中可能变成 [0.300, 0.300]
        # 这改变了哪些专家被激活 - 完全不同的计算路径
        
        topk_weights, topk_ids = torch.topk(router_logits, k=2, dim=-1)
        
        # 专家可以使用量化权重
        expert_out = self.experts(x, topk_weights, topk_ids)
        
        return expert_out
```

### 量化方案比较

| 方案 | 门控 | 专家权重 | 激活值 | 使用场景 |
|------|------|---------|--------|---------|
| **BF16** | BF16 | BF16 | BF16 | 基线，最高精度 |
| **W8A8** | FP16 | INT8 | INT8 | 良好平衡 |
| **W4A8** | FP16 | INT4 | FP8 | 高压缩 |
| **W8A4** | FP16 | FP8 | FP4 | 内存受限 |
| **MXFP4** | FP16 | MXFP4 | FP8 | ModelOpt FP4 模型 |

## 8. 内存管理

### 专家权重布局

```python
class ExpertLocationMetadata:
    """
    跟踪逻辑专家跨 GPU 的物理位置
    """
    def __init__(self, num_layers, num_logical_experts, num_physical_experts):
        # 每个物理槽位的逻辑专家
        self.physical_to_logical_map = torch.zeros(
            (num_layers, num_physical_experts), dtype=torch.int32
        )
        
        # 每个逻辑专家的所有物理位置（支持副本）
        self.logical_to_all_physical_map = torch.full(
            (num_layers, num_logical_experts, MAX_REPLICAS),
            fill_value=-1, dtype=torch.int32
        )
        
        # 每个逻辑专家有多少副本
        self.logical_to_all_physical_map_num_valid = torch.zeros(
            (num_layers, num_logical_experts), dtype=torch.int32
        )
    
    @property
    def num_local_experts(self) -> int:
        """每 GPU 专家数"""
        return self.num_physical_experts // world_size
```

### NVLink/RDMA 缓冲区分配

DeepEP 管理通信缓冲区：

```python
class DeepEPBuffer分配器:
    def allocate_buffers(
        self,
        hidden_size: int,
        num_experts: int,
        num_gpus: int,
        num_max_dispatch_tokens: int,
    ):
        """
        基于拓扑分配 NVLink 和 RDMA 缓冲区
        """
        param_bytes = 2  # BF16
        hidden_bytes = hidden_size * param_bytes
        
        # NVLink 缓冲区（节点内）
        num_nvl_bytes = hidden_bytes * num_max_dispatch_tokens * num_experts // num_gpus
        
        # RDMA 缓冲区（节点间）
        # 来自 DeepEP 库的大小提示
        num_rdma_bytes = DeepEP_Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=num_max_dispatch_tokens,
            hidden_size=hidden_size,
            num_ranks=num_gpus,
            num_experts=num_experts,
        )
        
        # 在每个 GPU 上分配
        for gpu in range(num_gpus):
            torch.cuda.set_device(gpu)
            self.nvl_buffer[gpu] = torch.cuda.ByteTensor(num_nvl_bytes)
            self.rdma_buffer[gpu] = torch.cuda.ByteTensor(num_rdma_bytes)
```

### RadixCache + MoE 交互

**重要：** RadixCache 和 MoE 权重是分开管理的：

```python
class RadixCache:
    """
    管理注意力的 KV 缓存 - 独立于 MoE
    """
    def __init__(self):
        # KV 缓存块（按请求动态分配）
        self.kv_cache_pool = MemoryPool(block_size=16)  # 每块 16 个 Token
        
        # MoE 专家权重不在 RadixCache 中
        # 它们静态分配在专家内存池中
    
    def allocate(self, num_tokens):
        """为新请求分配 KV 缓存块"""
        num_blocks = (num_tokens + 15) // 16
        return self.kv_cache_pool.allocate(num_blocks)
    
    def prefix_cached(self, token_ids):
        """
        检查前缀是否被缓存
        MoE 路由不影响 KV 缓存 - 安全复用！
        """
        # 即使两个提示激活不同的专家，
        # 它们的共享前缀有相同的 KV 缓存
        return self.tree.match(token_ids)
```

**关键洞察：** KV 缓存存储注意力状态，它在 MoE 层**之前**计算（在注意力块中）。专家路由影响 FFN 计算，不影响注意力。因此：
- ✅ KV 缓存复用对于共享前缀是**安全的**
- ✅ RadixCache 与 MoE 透明工作
- ❌ 不要缓存专家激活路径（它们不可预测）

## 9. 生产部署指南

### 8×H100 上的 DeepSeek-V3

```bash
# DeepSeek-V3 配置（256 个专家，Top-8）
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

# 预期性能（H100）：
# - 预填充：~150 tokens/s
# - 解码：~25 tokens/s
# - 内存：~70GB/GPU (FP8)
```

### 4×A100 上的 Mixtral 8x7B

```bash
# Mixtral 配置（8 个专家，Top-2）
python -m sglang.launch_server \
  --model-path mistralai/Mixtral-8x7B-Instruct-v0.1 \
  --tp-size 4 \
  --ep-size 4 \
  --moe-a2a-backend deepep \
  --moe-runner-backend triton \
  --quantization w8a8 \
  --mem-fraction-static 0.85

# 预期性能（A100 80GB）：
# - 预填充：~80 tokens/s
# - 解码：~15 tokens/s
# - 内存：~35GB/GPU (INT8)
```

### 多节点 MoE（32×H100）

```bash
# 4 节点 × 8 GPU
# 跨节点 EP，节点内 TP

# 节点 0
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

# 节点 1-3（相同命令，不同的 --node-rank）
```

## 10. 调试和性能分析

### 启用 MoE 调试

```bash
# 详细 MoE 日志
export SGLANG_MOE_LOGGING=DEBUG

# 分析 MoE 内核
export SGLANG_PROFILE_MOE=1

# 转储专家负载统计
export SGLANG_EPLB_LOG_STATS=1
```

### 常见问题

**问题 1：专家不均衡**
```
症状：一些 GPU 100%，其他空闲
解决方案：启用带校正偏置的 EPLB
  --enable-eplb
  检查日志中的路由器 logits 分布
```

**问题 2：All-to-All 死锁**
```
症状：在 dispatch 期间挂起
解决方案：验证 EP 大小匹配 TP 大小
  --ep-size 必须等于 --tp-size 用于纯 EP
  或使用混合 EP×TP 带适当约束
```

**问题 3：FP8 NaN 输出**
```
症状：启用 FP8 后模型产生 NaN
解决方案：检查权重缩放初始化
  确保每块缩放因子正确计算
  验证没有零/负缩放因子
```

## 总结

SGLang 的 MoE 实现展示了生产级模式：

| 模式 | 收益 | 权衡 |
|------|------|------|
| **Fused TopK** | 2-3 倍路由器加速 | CUDA 内核复杂性 |
| **DeepEP 调度器** | 灵活的后端支持 | 多条代码路径需要维护 |
| **DeepGEMM** | TensorCore 优化 | 仅 Hopper (H100/H200) |
| **双批次重叠** | 1.5-2 倍吞吐量 | 轻微延迟增加 |
| **EPLB** | 均衡利用率 | 副本的额外内存 |
| **FP8 分块** | 2 倍内存减少 | 量化开销 |

模块化架构允许根据硬件和工作负载需求混合和匹配组件。
