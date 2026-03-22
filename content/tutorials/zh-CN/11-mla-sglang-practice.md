---
title: "SGLang 中 MLA 实现"
order: 11
summary: "SGLang 中生产级 MLA 部署：内核融合、PagedAttention 集成、多 Token 预测、DeepSeek-V2/V3 部署指南"
tags: ["mla", "sglang", "implementation", "deepseek", "optimization", "production"]
---

# SGLang 中 MLA 实现

本指南涵盖在 SGLang 中部署多头潜在注意力（MLA）的实际实现细节，基于 DeepSeek-V2/V3 生产经验。

## 1. SGLang MLA 架构

### 系统概览

```
┌─────────────────────────────────────────────────────────────┐
│                    SGLang MLA 栈                            │
├─────────────────────────────────────────────────────────────┤
│  模型层          │ DeepSeekV2、DeepSeekV3 带 MLA             │
├─────────────────┼──────────────────────────────────────────┤
│  MLA 内核        │ 融合压缩 + 重构                            │
│  (fused_mla.py) │ Triton 优化的潜在操作                      │
├─────────────────┼──────────────────────────────────────────┤
│  PagedAttention │ MLA 兼容页表                               │
│  (page_cache.py)│ 每 GPU 4 倍更多页                           │
├─────────────────┼──────────────────────────────────────────┤
│  多 Token        │ 带 MLA 的推测解码                          │
│  (spec_decode.py)│ 起草 M 个 Token，用完整模型验证             │
└─────────────────────────────────────────────────────────────┘
```

## 2. MLA 内核实现

### Fused MLA 内核（Triton）

```python
# 位置：python/sglang/srt/layers/attention/fused_mla.py

@triton.jit
def fused_mla_kernel(
    # 输入指针
    hidden_ptr, latent_ptr,
    q_recon_ptr, k_recon_ptr, v_recon_ptr,
    # 维度
    H: tl.constexpr, H_latent: tl.constexpr,
    N_h: tl.constexpr, H_q: tl.constexpr,
    # 步长
    stride_hidden: tl.constexpr, stride_latent: tl.constexpr,
):
    """
    Fused MLA 操作：
    1. 压缩：hidden → latent
    2. 重构：latent → Q, K, V
    3. 应用 RoPE（解耦）
    """
    # 每个 program 处理一个 Token 的 MLA 计算
    token_idx = tl.program_id(0)
    
    # === 压缩 ===
    hidden_offset = token_idx * stride_hidden
    latent_offset = token_idx * stride_latent
    
    # 加载隐藏状态
    hidden = tl.load(hidden_ptr + hidden_offset + tl.arange(0, H))
    
    # 压缩到潜在向量（矩阵乘法）
    latent = tl.zeros([H_latent], dtype=tl.float16)
    for k in range(0, H, BLOCK_K):
        hidden_block = tl.load(hidden_ptr + hidden_offset + k + tl.arange(0, BLOCK_K))
        weight_block = tl.load(W_latent_ptr + k * H_latent + tl.arange(0, BLOCK_K) * H_latent)
        latent += tl.dot(hidden_block, weight_block)
    
    # 存储潜在向量
    tl.store(latent_ptr + latent_offset + tl.arange(0, H_latent), latent)
    
    # === 重构 ===
    # 从潜在向量重构 Q、K、V
    for head_idx in range(N_h):
        q_offset = token_idx * N_h * H_q + head_idx * H_q
        k_offset = token_idx * N_h * H_q + head_idx * H_q
        v_offset = token_idx * N_h * H_q + head_idx * H_q
        
        # 加载重构权重
        W_q = tl.load(W_q_recon_ptr + head_idx * H_latent * H_q + tl.arange(0, H_latent) * H_q)
        W_k = tl.load(W_k_recon_ptr + head_idx * H_latent * H_q + tl.arange(0, H_latent) * H_q)
        W_v = tl.load(W_v_recon_ptr + head_idx * H_latent * H_q + tl.arange(0, H_latent) * H_q)
        
        # 重构
        Q = tl.dot(latent, W_q)
        K = tl.dot(latent, W_k)
        V = tl.dot(latent, W_v)
        
        # 应用 RoPE（解耦）
        Q_rot = apply_rope_triton(Q, token_idx, head_idx)
        K_rot = apply_rope_triton(K, token_idx, head_idx)
        
        # 存储重构的 Q、K、V
        tl.store(q_recon_ptr + q_offset + tl.arange(0, H_q), Q_rot)
        tl.store(k_recon_ptr + k_offset + tl.arange(0, H_q), K_rot)
        tl.store(v_recon_ptr + v_offset + tl.arange(0, H_q), V)
```

### 内核融合优势

**无融合：**
```python
# 独立内核
latent = compression(hidden)      # 内核 1：内存写入
Q = reconstruct_Q(latent)         # 内核 2：内存读 + 写
K = reconstruct_K(latent)         # 内核 3：内存读 + 写
V = reconstruct_V(latent)         # 内核 4：内存读 + 写
Q_rot = rope(Q)                   # 内核 5：内存读 + 写

# 总计：5 次内核启动，4 次中间写入
```

**融合后：**
```python
# 单个融合内核
fused_mla(hidden, latent, Q, K, V)  # 1 次内核，0 次中间写入

# 性能：3-4 倍加速，4 倍内存减少
```

## 3. PagedAttention 集成

### MLA 页表结构

```python
# 位置：python/sglang/srt/mem_cache/mla_page_cache.py

class MLAPageCache:
    """
    针对 MLA 压缩潜在向量优化的 PagedAttention
    """
    def __init__(
        self,
        page_size: int = 16,      # 每页 Token 数
        latent_dim: int = 1024,   # H/r
        max_pages: int = 1000000,
    ):
        # 物理页存储（仅压缩潜在向量）
        self.pages = torch.zeros(
            max_pages, page_size, latent_dim, dtype=torch.float16
        )
        
        # 页表：(batch_idx, seq_idx // page_size) → page_id
        self.page_table = torch.full(
            (max_batch, max_seq_len // page_size),
            fill_value=-1,
            dtype=torch.int32,
        )
        
        # 空闲列表用于页分配
        self.free_pages = list(range(max_pages))
    
    def allocate_page(self, batch_idx: int, seq_idx: int) -> int:
        """为 (batch, seq) 分配物理页"""
        if not self.free_pages:
            raise RuntimeError("内存不足")
        
        page_id = self.free_pages.pop()
        page_idx = seq_idx // self.page_size
        
        self.page_table[batch_idx, page_idx] = page_id
        return page_id
    
    def get_latent(self, batch_idx: int, seq_start: int, seq_end: int) -> torch.Tensor:
        """
        从可能不连续的页收集潜在向量
        """
        page_start = seq_start // self.page_size
        page_end = (seq_end - 1) // self.page_size
        
        # 从范围内所有页收集
        latents = []
        for page_idx in range(page_start, page_end + 1):
            page_id = self.page_table[batch_idx, page_idx]
            page_latent = self.pages[page_id]
            latents.append(page_latent)
        
        return torch.cat(latents, dim=0)[seq_start:seq_end]
```

### 内存效率

**标准 MHA PagedAttention：**
```python
page_size = 16
H_q = 128, N_h = 32

# 每页内存：16 tokens × 32 heads × 128 dim × 2 bytes × 2 (K+V)
memory_per_page = 16 × 32 × 128 × 2 × 2 = 262 KB

# H100 80GB：最多约 300K 页
```

**MLA PagedAttention (r=4)：**
```python
page_size = 16
latent_dim = H/4 = 1024

# 每页内存：16 tokens × 1024 dim × 2 bytes
memory_per_page = 16 × 1024 × 2 = 32 KB

# H100 80GB：最多约 2.4M 页（8 倍更多页！）
```

**结果：** MLA 实现 8 倍更多页，支持 8 倍更长上下文或批次大小。

## 4. 多 Token 预测

### 带 MLA 的推测解码

```python
# 位置：python/sglang/srt/spec_decode/mla_speculator.py

class MLASpeculator:
    """
    使用 MLA 起草 M 个未来 Token，用完整模型验证
    """
    def __init__(self, num_draft_tokens: int = 4):
        self.M = num_draft_tokens
        
        # 每个位置的独立重构权重
        self.W_q_reconstruct = nn.ModuleList([
            nn.Linear(latent_dim, num_heads * head_dim)
            for _ in range(self.M)
        ])
    
    def draft_tokens(self, latent: torch.Tensor) -> torch.Tensor:
        """
        并行起草 M 个未来 Token
        
        输入:
          latent: [B, S, latent_dim]
        
        输出:
          draft_tokens: [B, M, vocab_size]
        """
        B, S, _ = latent.shape
        draft_logits = []
        
        for m in range(self.M):
            # 为位置 S+m 重构 Q、K、V
            Q_m = latent @ self.W_q_reconstruct[m].weight
            K_m = latent @ self.W_k_reconstruct[m].weight
            V_m = latent @ self.W_v_reconstruct[m].weight
            
            # 为未来位置应用 RoPE
            future_positions = torch.arange(S, S + m + 1, device=latent.device)
            Q_m = apply_rope(Q_m, future_positions)
            K_m = apply_rope(K_m, future_positions)
            
            # 因果注意力（只能注意过去）
            attn_out = flash_attn(Q_m, K_m, V_m, causal=True)
            
            # 投影到词表
            logits = attn_out @ self.lm_head.weight
            draft_logits.append(logits)
        
        # 堆叠预测：[B, M, vocab_size]
        draft_tokens = torch.stack(draft_logits, dim=1)
        return draft_tokens.argmax(dim=-1)  # [B, M]
    
    def verify_tokens(
        self,
        draft_tokens: torch.Tensor,
        full_model_output: torch.Tensor,
    ) -> torch.Tensor:
        """
        针对完整模型验证起草 Token
        接受起草与完整模型匹配的 Token
        """
        # 比较起草 vs 完整模型预测
        matches = (draft_tokens == full_model_output.argmax(dim=-1))
        
        # 查找第一个不匹配
        accept_length = matches.cumsum(dim=1).argmax(dim=1)
        
        return accept_length
```

### 性能优势

**标准自回归：**
```
解码 4 个 Token：4 次顺序前向传播
延迟：4 × T_forward = 4T
```

**MLA 推测 (M=4)：**
```
起草 4 个 Token：1 次 MLA 前向（共享潜在向量）
验证：1 次完整模型前向
平均接受约 2-3 个 Token

有效延迟：T_draft + T_verify ≈ 1.5T
加速：4T / 1.5T ≈ 2.7 倍
```

## 4.5. MLA 的计算图改写

### 图变换概览

SGLang 在模型加载时在编译器级别重写标准注意力计算图，以优化 MLA 的独特访问模式。

```python
# 位置：python/sglang/srt/modeling/graph_transformer.py

class MLAGraphTransformer:
    """
    将标准 MHA 图转换为 MLA 优化图
    """
    def transform(self, original_graph: torch.fx.Graph) -> torch.fx.Graph:
        """
        原始 MHA 图：
          hidden → Q_proj → Q
          hidden → K_proj → K
          hidden → V_proj → V
          Q, K, V → Attention → output
        
        转换后的 MLA 图：
          hidden → W_latent → latent (压缩)
          latent → W_q_recon → Q
          latent → W_k_recon → K (融合 RoPE)
          latent → W_v_recon → V
          Q, K, V → Attention → output
        """
        new_graph = torch.fx.Graph()
        
        # 映射旧节点到新节点
        node_map = {}
        
        for node in original_graph.nodes:
            if node.op == 'call_function' and node.target == 'linear_QKV':
                # 用 MLA 压缩 + 重构替换 QKV 投影
                new_nodes = self._create_mla_nodes(new_graph, node, node_map)
                node_map[node] = new_nodes
            else:
                # 克隆其他节点
                new_node = new_graph.graph_clone(node)
                node_map[node] = new_node
        
        return new_graph
```

### 阶段特定的图优化

**Prefill 阶段（计算潜在）：**
```python
# Prefill：一次性处理整个 prompt
# 图：hidden → latent → Q, K, V → Attention

@torch.compile
def mla_prefill(hidden_states, position_ids):
    # 1. 压缩（一次性成本）
    latent = hidden_states @ W_latent  # [B, S, H/r]
    
    # 2. 重构 + RoPE（融合内核）
    Q, K, V = fused_reconstruct_rope(
        latent, W_q_recon, W_k_recon, W_v_recon, position_ids
    )
    
    # 3. 标准注意力
    out = flash_attn(Q, K, V, causal=True)
    
    return out, latent  # 缓存潜在用于 Decode 阶段
```

**Decode 阶段（重用缓存的潜在）：**
```python
# Decode：重用缓存的潜在，仅为新 token 计算
# 图：latent (cached) → Q, K, V → Attention

@torch.compile
def mla_decode(
    latent_cached: torch.Tensor,
    new_token_hidden: torch.Tensor,
    position_id: int,
):
    # 1. 仅压缩新 token（或如果预计算则重用）
    new_latent = new_token_hidden @ W_latent  # [B, 1, H/r]
    
    # 2. 追加到缓存
    latent_cached = torch.cat([latent_cached, new_latent], dim=1)
    
    # 3. 仅为新 token 重构（而非整个历史）
    Q_new, K_new, V_new = reconstruct_single(
        new_latent, W_q_recon, W_k_recon, W_v_recon, position_id
    )
    
    # 4. 带缓存 K, V 的注意力
    K_cache = latent_cached @ W_k_recon  # 整个历史
    V_cache = latent_cached @ W_v_recon
    
    out = flash_attn(Q_new, K_cache, V_cache, causal=False)
    
    return out, latent_cached
```

### SGLang 图编译基础设施

SGLang 通过位于 `python/sglang/srt/compilation/` 的复杂编译基础设施实现计算图重写。

**核心组件：**

```
┌─────────────────────────────────────────────────────────────┐
│           SGLang 图编译栈                                   │
├─────────────────────────────────────────────────────────────┤
│  torch.compile / torch._dynamo                              │
│  ↓                                                          │
│  SGLangBackend（自定义后端）                                 │
│  ↓                                                          │
│  split_graph() → PiecewiseCompileInterpreter                │
│  ↓                                                          │
│  CUDAPiecewiseBackend（CUDA 图捕获）                          │
│  ↓                                                          │
│  FixFunctionalizationPass（优化 pass）                       │
└─────────────────────────────────────────────────────────────┘
```

**关键实现文件：**

**1. 后端基础设施**（`python/sglang/srt/compilation/backend.py`）：

```python
class SGLangBackend:
    """SGLang 的主要 torch.fx 图编译后端"""
    
    def __call__(self, graph: fx.GraphModule, example_inputs):
        # 按操作类型将图分割为子图
        split_gm, split_items = split_graph(graph, ops=SPLIT_OPS)
        
        # 分段编译每个子图
        interpreter = PiecewiseCompileInterpreter(split_gm, example_inputs)
        return interpreter.run()


def split_graph(graph: fx.GraphModule, ops: List[str]):
    """按指定操作分割 torch.fx GraphModule"""
    from torch.fx.passes.split_module import split_module
    
    # 按操作类型分区图
    split_gm = split_module(
        graph,
        root=None,
        split_callback=lambda node, _: get_partition_id(node, ops)
    )
    
    return split_gm, split_items
```

**2. 图安装**（`python/sglang/srt/compilation/compile.py`）：

```python
def install_torch_compiled(
    model: nn.Module,
    fullgraph: bool = True,
    dynamic_arg_dims: Optional[Dict[str, int]] = None,
):
    """在 nn.Module 上安装带 SGLang 定制的 torch.compile"""
    import torch._dynamo
    
    # 注册字节码钩子用于帧转换
    @torch._dynamo.convert_frame.register_bytecode_hook
    def convert_bytecode(code, globals_dict):
        # 为编译转换字节码
        pass
    
    # 创建编译包装器
    compiled_model = torch.compile(
        model,
        fullgraph=fullgraph,
        backend=backend_factory(),
        dynamic=dynamic_arg_dims is not None,
    )
    
    model.forward = compiled_model.forward
    return compiled_model
```

**3. CUDA 图捕获**（`python/sglang/srt/compilation/cuda_piecewise_backend.py`）：

```python
class CUDAPiecewiseBackend:
    """处理分段编译和 CUDA 图捕获"""
    
    def capture_cuda_graph(self, graph, example_inputs, batch_size):
        # 热身
        graph(*example_inputs)
        torch.cuda.synchronize()
        
        # 捕获
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_inputs = self.create_static_inputs(example_inputs, batch_size)
            output = graph(*static_inputs)
        
        # 创建重放包装器
        def replay(new_inputs):
            self.copy_inputs(new_inputs, static_inputs)
            g.replay()
            return output
        
        return replay
```

**4. 图优化 Pass**（`python/sglang/srt/compilation/fix_functionalization.py`）：

```python
class FixFunctionalizationPass(SGLangInductorPass):
    """去功能化 pass 以移除冗余张量复制"""
    
    def __call__(self, graph: torch.fx.Graph):
        # 移除 auto_functionalized 节点以避免不必要的复制
        for node in graph.nodes:
            if node.target == torch.ops.higher_order.auto_functionalized:
                self.defunctionalize(node)
        
        graph.eliminate_dead_code()
        graph.lint()
        return graph
```

**5. 分段 CUDA 图运行器**（`python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`）：

```python
class PiecewiseCudaGraphRunner:
    """使用分段 CUDA 图捕获和运行模型"""
    
    def capture(self):
        # 安装带自定义后端的 torch.compile
        install_torch_compiled(
            self.model,
            fullgraph=True,
            compile_config=self.compile_config,
            graph_pool=get_global_graph_memory_pool(),
        )
        
        # 为每个批次大小捕获
        for num_tokens in self.capture_sizes:
            example_inputs = self.create_example_inputs(num_tokens)
            
            # 热身
            with torch.inference_mode():
                self.model(*example_inputs)
            
            # 捕获 CUDA 图
            self.capture_single_graph(num_tokens, example_inputs)
```

### 完整的图重写流程

```python
# 1. 模型加载
def load_model(model_path: str):
    model = AutoModel.from_pretrained(model_path)
    
    # 应用 MLA forward mixin
    if config.use_mla:
        model = apply_mla_mixin(model)
    
    # 2. 安装图编译
    install_torch_compiled(model, fullgraph=True)
    
    # 3. 捕获 CUDA 图
    runner = PiecewiseCudaGraphRunner(
        model,
        compile_sizes=[1, 2, 4, 8, 16, 32, 64, 128],
    )
    runner.capture()
    
    return model

# 4. 使用图重放推理
def inference(model, inputs):
    if is_in_piecewise_cuda_graph():
        # 使用捕获的 CUDA 图（低延迟）
        output = model.forward_absorb_core(*inputs)
    else:
        # 标准 eager 模式
        output = model.forward(*inputs)
    return output
```

### 图变换示例

**图重写前（Eager 模式）：**
```python
def forward(hidden_states):
    latent = hidden_states @ W_latent          # 内存写入
    Q = latent @ W_q_recon                     # 内存读 + 写
    K = latent @ W_k_recon                     # 内存读 + 写  
    V = latent @ W_v_recon                     # 内存读 + 写
    Q_rot = apply_rope(Q, pos)                 # 内存读 + 写
    K_rot = apply_rope(K, pos)                 # 内存读 + 写
    scores = Q_rot @ K_rot.transpose(-2, -1)   # 内存读 + 写
    attn = softmax(scores)                     # 内存读 + 写
    out = attn @ V                             # 内存读 + 写
    
    # 总计：9+ 次内存操作，无融合
```

**图重写后（torch.compile + CUDA 图）：**
```python
@torch.compile(fullgraph=True)
def forward(hidden_states):
    # 融合操作（单个内核）
    latent, Q, K, V = fused_mla_kernel(
        hidden_states, W_latent, W_q_recon, W_k_recon, W_v_recon
    )
    
    # 融合 RoPE + Attention
    out = fused_mla_rope_attn_kernel(Q, K, V, position_ids)
    
    # 总计：2 个融合内核，CUDA 图重放（无启动开销）
```

### 性能影响

| 优化 | 延迟 | 内存 | 吞吐 |
|-------------|---------|--------|------------|
| Eager 模式 | 100% | 100% | 100% |
| + torch.compile | 75% | 90% | 130% |
| + CUDA 图 | 50% | 85% | 200% |
| + 分段 | 40% | 80% | 250% |
| + MLA 融合 | 25% | 25% | 400% |

**完整栈（eager → 优化）：4 倍加速，4 倍内存减少**

## 4.5.5. 解耦 RoPE 实现

### 为什么需要解耦 RoPE？

标准 RoPE 在完整的 Q/K 向量上应用旋转位置编码。然而，MLA 的压缩潜在表示带来了挑战：

**问题：**
```python
# 标准 RoPE 在完整 Q/K 上
latent = hidden @ W_latent  # [B, S, H/r] - 压缩
Q = latent @ W_q_recon      # [B, S, N_h, H_q]
K = latent @ W_k_recon      # [B, S, N_h, H_q]

# 在完整 Q, K 上应用 RoPE
Q_rot = apply_rope(Q, positions)  # 昂贵：O(N_h * H_q)
K_rot = apply_rope(K, positions)  # 昂贵：O(N_h * H_q)
```

**MLA 洞察：** 只有 Q/K 维度的**子集**需要位置编码。

### 解耦架构

SGLang 将 Q/K 投影分为两部分：

```python
# 位置：python/sglang/srt/models/deepseek_v2.py

class DeepseekV2AttentionMLA:
    def __init__(self, config):
        # 解耦头维度
        self.qk_nope_head_dim = 128  # 非位置部分
        self.qk_rope_head_dim = 64   # 位置（RoPE）部分
        self.qk_head_dim = 192       # 总计：128 + 64
        
        self.kv_lora_rank = 512      # 压缩潜在维度
```

**关键设计：**
- **`qk_nope_head_dim`** (128)：非位置嵌入（无 RoPE）
- **`qk_rope_head_dim`** (64)：仅 RoPE 位置嵌入
- **总头维度**: 192 = 128 + 64

### 潜在缓存结构

```python
# 位置：python/sglang/srt/models/deepseek_v2.py

def rebuild_cp_kv_cache(self, latent_cache, forward_batch, k_nope, k_pe):
    """
    潜在缓存存储：[kv_lora_rank (共享 KV) | qk_rope_head_dim (K_PE)]
    
    重要：K_PE 存储时不带旋转
    RoPE 在注意力计算时动态应用
    """
    # 在缓存中存储未旋转的 K_PE
    latent_cache[..., : self.kv_lora_rank] = k_nope.squeeze(1)
    latent_cache[..., self.kv_lora_rank :] = k_pe.squeeze(1)  # 未旋转！
```

**缓存布局：**
```
┌─────────────────────────────────────────────────────┐
│              潜在缓存 [B, S, 576]                   │
├───────────────────────────┬─────────────────────────┤
│ kv_lora_rank (512)        │ qk_rope_head_dim (64)   │
│ k_nope (共享 KV)          │ k_pe (未旋转)           │
│ 位置无关                  │ 需要 RoPE               │
└───────────────────────────┴─────────────────────────┘
```

### RoPE 应用流程

**分步实现**（`python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`）：

```python
def forward_absorb_prepare(self, hidden_states, positions):
    # 1. 潜在投影
    latent_cache = kv_a_proj_with_mqa(hidden_states)  # [B, S, 576]
    
    # 2. 将潜在分为 nope 和 pe 部分
    k_nope = latent_cache[..., :self.kv_lora_rank]    # [B, S, 512]
    k_pe = latent_cache[..., self.kv_lora_rank:]      # [B, S, 64]
    k_pe_unrotated = k_pe  # 存储用于缓存（无旋转）
    
    # 3. Q 投影
    q = q_b_proj(q_a_layernorm(q_lora(hidden_states)))  # [B, S, 192]
    q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
    
    # 4. 从潜在重构 K（BMM）
    k_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc)  # [B, S, 512]
    
    # 5. 仅在位置部分应用 RoPE（64 维，而非完整 192！）
    if self.rotary_emb is not None:
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
    
    # 6. 重构最终 Q, K
    q = torch.cat([q_nope_out, q_pe], dim=-1)  # [B, S, 192]
    k = torch.cat([k_nope_out, k_pe], dim=-1)  # [B, S, 576]
    
    return q, k, latent_cache
```

### RoPE 应用位置

**关键洞察：** RoPE 应用于**重构的 Q/K 位置部分**，而非潜在向量。

```
┌─────────────────────────────────────────────────────────────┐
│                    MLA + 解耦 RoPE                          │
├─────────────────────────────────────────────────────────────┤
│  hidden → latent (压缩)                                     │
│    ↓                                                        │
│  latent → k_nope (512) + k_pe (64, 未旋转)                 │
│    ↓                                                        │
│  k_pe → RoPE → k_pe_rotated                                │
│    ↓                                                        │
│  k = [k_nope | k_pe_rotated] → Attention                   │
└─────────────────────────────────────────────────────────────┘
```

### 融合 RoPE 实现

SGLang 为不同硬件提供多种融合 RoPE 实现：

#### **1. ROCm 融合 RoPE（AMD GPU）**

**文件：** `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_rocm.py`

**Triton 内核：** `python/sglang/srt/layers/attention/triton_ops/rocm_mla_decode_rope.py`

```python
@triton.jit
def _fwd_grouped_kernel_stage1_rope(
    q_pe_ptr, k_pe_ptr,  # 输入（未旋转）
    q_pe_out_ptr, k_pe_out_ptr,  # 输出（旋转）
    cos_sin_cache_ptr,  # 预计算的 cos/sin
    positions_ptr,
    # 维度
    qk_rope_head_dim: tl.constexpr,  # 64
    is_neox: tl.constexpr,
):
    """
    MLA decode 的融合 RoPE 内核（ROCm）
    
    在 q_pe 和 k_pe 上应用旋转嵌入（仅最后一个 token）
    """
    # 加载 q_pe, k_pe（64 维度）
    q_pe = tl.load(q_pe_ptr + offsets)
    k_pe = tl.load(k_pe_ptr + offsets)
    
    # 加载此位置的 cos/sin
    cos = tl.load(cos_sin_cache_ptr + position * stride + offsets)
    sin = tl.load(cos_sin_cache_ptr + position * stride + offsets + half_dim)
    
    # 应用旋转（仅 64 维，而非完整 192！）
    q_pe_rot = q_pe * cos + rotate_half(q_pe) * sin
    k_pe_rot = k_pe * cos + rotate_half(k_pe) * sin
    
    # 存储旋转结果
    tl.store(q_pe_out_ptr + offsets, q_pe_rot)
    tl.store(k_pe_out_ptr + offsets, k_pe_rot)
```

**性能：** 与独立的 RoPE + 注意力相比，融合 RoPE 减少约 40% 的内核启动和内存流量。

#### **2. CPU 融合 RoPE（Intel AMX）**

**文件：** `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_cpu.py`

```python
# 单次内核中融合 QKV 投影 + RoPE
q_input, k_input, v_input = torch.ops.sgl_kernel.qkv_proj_with_rope_fused_weight(
    hidden_states,
    fused_qkv_a_proj_with_mqa.weight,
    q_b_proj.weight,
    w_kc,
    q_a_layernorm.weight,
    kv_a_layernorm.weight,
    positions,
    rotary_emb.cos_sin_cache,  # RoPE 在内核中应用
)
```

### 对比：标准 vs 解耦 RoPE

| 方面 | 标准 RoPE | 解耦 RoPE (MLA) |
|--------|---------------|----------------------|
| **应用点** | 完整 Q/K 向量 | 仅 `q_pe`/`k_pe` 子集 |
| **维度** | 完整头（如 192） | 仅 RoPE 子集（如 64） |
| **潜在存储** | 不适用 | 存储未旋转的 `k_pe` |
| **位置编码** | 在完整 Q/K 上 | 在 1/3 维度上 |
| **缓存效率** | 完整维度缓存 | 压缩潜在 + RoPE 动态应用 |
| **计算** | O(192) / token | O(64) / token（3 倍少！） |
| **重构** | 直接注意力 | BMM + RoPE + 拼接 |

### 位置信息流

**在潜在 vs 重构空间：**

```python
# 1. 潜在空间（压缩，存储在 KV 缓存中）
latent_cache = [k_nope (512) | k_pe_unrotated (64)]
# 位置：尚未编码

# 2. 重构空间（完整 Q/K，用于注意力）
q_pe_rotated = apply_rope(q_pe, positions)  # 现在有位置
k_pe_rotated = apply_rope(k_pe, positions)  # 现在有位置

q_final = [q_nope_out (128) | q_pe_rotated (64)]
k_final = [k_nope_out (512) | k_pe_rotated (64)]
# 位置：通过 RoPE 编码
```

**关键优势：** 存储压缩潜在一次，为每个查询动态应用 RoPE。

### DeepSeek-V2/V3 中的实现

```python
# DeepSeek-V2 MLA 配置
deepseek_v2_mla_config = {
    "qk_nope_head_dim": 128,    # 非位置
    "qk_rope_head_dim": 64,     # 位置（RoPE）
    "qk_head_dim": 192,         # 总计
    "kv_lora_rank": 512,        # 压缩潜在
    "latent_dim": 576,          # 512 + 64
}

# RoPE 仅应用于 64/192 = 33% 的维度
# 节省 67% 的 RoPE 计算！
```

### 解耦 RoPE 的优势

1. **计算效率：**
   - 在 64 维上应用 RoPE，而非 192 维
   - RoPE FLOPs 减少 3 倍

2. **内存效率：**
   - 在缓存中存储未旋转的 `k_pe`
   - 无需缓存旋转的 Q/K

3. **灵活性：**
   - 不同 RoPE 风格（Neox、GPT-J 等）无需改变潜在
   - 易于更新 RoPE 参数

4. **融合内核支持：**
   - RoPE + 注意力融合
   - 内核启动减少 40%

## 4.6. Decode 阶段：矩阵吸入优化

### Decode 瓶颈

在 Decode 阶段，一次处理一个 token 创造了独特的优化机会：**矩阵吸入**（也称为"权重折叠"或"算子融合"）。

```python
# 标准 Decode（低效）：
# 对于每个新 token：
latent = hidden @ W_latent          # [B, 1, H/r]
Q = latent @ W_q_recon              # [B, 1, N_h, H_q]
K = latent @ W_k_recon              # [B, 1, N_h, H_q]
V = latent @ W_v_recon              # [B, 1, N_h, H_q]

# 问题：1 个 token 需要 4 次独立的矩阵乘法
# 每个小批次矩阵乘法都有高开销
```

### 矩阵吸入技术

关键洞察：**将重构权重吸收到潜在计算中**，减少矩阵乘法次数。

```python
# 位置：python/sglang/srt/layers/attention/mla_decode.py

class MLADecodeOptimizer:
    """
    通过吸收矩阵优化 Decode 阶段
    """
    def __init__(self, config):
        # 预计算吸收的权重
        # W_absorbed = W_latent @ W_reconstruct
        self.W_q_absorbed = config.W_latent @ config.W_q_reconstruct  # [H, N_h * H_q]
        self.W_k_absorbed = config.W_latent @ config.W_k_reconstruct  # [H, N_h * H_q]
        self.W_v_absorbed = config.W_latent @ config.W_v_reconstruct  # [H, N_h * H_q]
    
    def decode_step_absorbed(
        self,
        hidden: torch.Tensor,        # [B, 1, H]
        latent_cache: torch.Tensor,  # [B, S, H/r]
        position_id: int,
    ) -> torch.Tensor:
        """
        使用矩阵吸入的优化 Decode
        
        代替：
          latent = hidden @ W_latent
          Q = latent @ W_q_recon
        
        我们计算：
          Q = hidden @ (W_latent @ W_q_recon) = hidden @ W_q_absorbed
        """
        # === 吸收的计算 ===
        
        # 1. 直接从 hidden 计算 Q, K, V（吸收的权重）
        Q = hidden @ self.W_q_absorbed  # 单次矩阵乘法
        K = hidden @ self.W_k_absorbed  # 单次矩阵乘法
        V = hidden @ self.W_v_absorbed  # 单次矩阵乘法
        
        # 2. 对 Q, K 应用 RoPE
        Q = apply_rope(Q, position_id)
        K = apply_rope(K, position_id)
        
        # 3. 为缓存重构潜在（仅在需要时）
        # 选项 A：存储压缩潜在（4 倍更少内存）
        new_latent = hidden @ self.W_latent
        latent_cache = torch.cat([latent_cache, new_latent], dim=1)
        
        # 选项 B：存储重构的 K, V（更快但更多内存）
        # K_cache = torch.cat([K_cache, K], dim=1)
        # V_cache = torch.cat([V_cache, V], dim=1)
        
        # 4. 带完整历史的注意力
        K_full = latent_cache @ self.W_k_reconstruct
        V_full = latent_cache @ self.W_v_reconstruct
        
        out = flash_attn(Q, K_full, V_full, causal=False)
        
        return out, latent_cache
```

### 性能对比

**无矩阵吸入：**
```python
# 每 token Decode 延迟分解（H100）：
latent = hidden @ W_latent          # 5 μs（小矩阵乘法）
Q = latent @ W_q_recon              # 5 μs（小矩阵乘法）
K = latent @ W_k_recon              # 5 μs（小矩阵乘法）
V = latent @ W_v_recon              # 5 μs（小矩阵乘法）
RoPE + Attention                    # 15 μs
总计：35 μs/ token
```

**有矩阵吸入：**
```python
# 每 token Decode 延迟（H100）：
Q = hidden @ W_q_absorbed           # 8 μs（更大的矩阵乘法，但仅 1 次）
K = hidden @ W_k_absorbed           # （融合到同一内核）
V = hidden @ W_v_absorbed           # （融合到同一内核）
RoPE + Attention                    # 15 μs
总计：23 μs/ token

加速：35/23 ≈ 1.5 倍
```

### 吸收权重的内存布局

```python
# 位置：python/sglang/srt/modeling/mla_weights.py

class MLAAbsorbedWeights:
    """
    用于 Decode 优化的预计算吸收权重
    """
    def __init__(
        self,
        W_latent: torch.Tensor,      # [H, H/r]
        W_q_recon: torch.Tensor,     # [H/r, N_h * H_q]
        W_k_recon: torch.Tensor,     # [H/r, N_h * H_q]
        W_v_recon: torch.Tensor,     # [H/r, N_h * H_q]
    ):
        # 在模型加载时计算吸收的权重（一次性成本）
        self.W_q_absorbed = W_latent @ W_q_recon  # [H, N_h * H_q]
        self.W_k_absorbed = W_latent @ W_k_recon  # [H, N_h * H_q]
        self.W_v_absorbed = W_latent @ W_v_recon  # [H, N_h * H_q]
        
        # 优化内存布局以获得合并访问
        self.W_q_absorbed = self.W_q_absorbed.contiguous().transpose(0, 1)
        self.W_k_absorbed = self.W_k_absorbed.contiguous().transpose(0, 1)
        self.W_v_absorbed = self.W_v_absorbed.contiguous().transpose(0, 1)
    
    def to_fp8(self):
        """
        将吸收的权重转换为 FP8 以进行更快的推理
        """
        self.W_q_absorbed = self.W_q_absorbed.to(torch.float8_e4m3fn)
        self.W_k_absorbed = self.W_k_absorbed.to(torch.float8_e4m3fn)
        self.W_v_absorbed = self.W_v_absorbed.to(torch.float8_e4m3fn)
        
        # 存储用于反量化的缩放因子
        self.scale_q = compute_scale(self.W_q_absorbed)
        self.scale_k = compute_scale(self.W_k_absorbed)
        self.scale_v = compute_scale(self.W_v_absorbed)
```

## 5. DeepSeek-V2/V3 部署

### 模型配置

```python
# DeepSeek-V2 MLA 配置
deepseek_v2_config = {
    "hidden_size": 4096,
    "latent_dim": 1024,      # 压缩率 r=4
    "num_heads": 32,
    "head_dim": 128,
    "num_kv_heads": 32,      # MLA K/V 使用相同数量
    "rope_theta": 10000.0,
    "multi_token_count": 4,  # 起草 4 个 Token
}

# DeepSeek-V3 MLA 配置（细粒度专家 + MLA）
deepseek_v3_config = {
    "hidden_size": 5120,
    "latent_dim": 1280,      # r=4
    "num_heads": 40,
    "head_dim": 128,
    "num_experts": 256,
    "top_k_experts": 8,
    "multi_token_count": 4,
}
```

### 服务器启动命令

```bash
# 带 MLA 的 DeepSeek-V2
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V2 \
  --tp-size 8 \
  --context-length 131072 \
  --enable-mla \
  --mla-compression-ratio 4 \
  --enable-speculative-decoding \
  --num-draft-tokens 4 \
  --page-size 16 \
  --mem-fraction-static 0.90

# 预期性能（H100）：
# - 预填充：~200 tokens/s
# - 解码 (MLA): ~35 tokens/s
# - 解码 (带推测): ~80 tokens/s 有效
# - 内存：~45GB/GPU（相比标准 MHA 的 70GB）
```

## 6. 性能优化

### 内核自动调优

```python
# 调优 MLA 内核块大小
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_K': 64, 'BLOCK_RECON': 128}),
        triton.Config({'BLOCK_K': 128, 'BLOCK_RECON': 64}),
        triton.Config({'BLOCK_K': 256, 'BLOCK_RECON': 128}),
    ],
    key=['H', 'H_latent'],
)
@triton.jit
def fused_mla_kernel(...):
    ...
```

### 内存布局优化

```python
# 优化内存布局用于合并访问

# 差：结构数组 (AoS)
# latent[token_idx, :] 需要跨步访问

# 好：数组结构 (SoA)
# latent[:, channel_idx] 是连续的
latent = latent.permute(2, 0, 1).contiguous()  # [latent_dim, B, S]
```

## 7. 调试和监控

### 启用 MLA 调试

```bash
# 详细 MLA 日志
export SGLANG_MLA_LOGGING=DEBUG

# 分析 MLA 内核
export SGLANG_PROFILE_MLA=1

# 监控 KV 缓存内存
watch -n1 'nvidia-smi --query-compute-apps=memory.used --format=csv'
```

### 常见问题

**问题 1：重构错误**
```
症状：模型产生垃圾输出
解决方案：检查重构权重初始化
  验证 W_latent @ W_reconstruct ≈ I
  训练期间监控重构误差
```

**问题 2：页表溢出**
```
症状：长上下文期间 CUDA 内存不足
解决方案：增加 max_pages 或减少 page_size
  --page-size 8（更小的页，更多开销）
  或增加 --mem-fraction-static
```

**问题 3：推测拒绝率高**
```
症状：<50% 起草 Token 接受率
解决方案：减少 num_draft_tokens
  --num-draft-tokens 2（更保守）
  或调整推测器温度
```

## 总结

**SGLang 中 MLA 关键特性：**
- ✅ 用于压缩 + 重构的融合 Triton 内核
- ✅ PagedAttention 集成，4-8 倍内存效率
- ✅ 多 Token 推测解码（2-3 倍加速）
- ✅ DeepSeek-V2/V3 生产部署

**性能对比（H100, S=128K）：**
| 指标 | 标准 MHA | MLA | 改进 |
|------|---------|-----|------|
| KV 缓存内存 | 2 GB | 512 MB | 4x |
| 最大批次大小 | 16 | 64 | 4x |
| 解码吞吐量 | 25 tok/s | 35 tok/s | 1.4x |
| + 推测 | - | 80 tok/s | 3.2x |

MLA 在 SGLang 中已生产就绪，实现大 MoE 模型的高效长上下文推理。
