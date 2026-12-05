---
title: 注意力内核与 Triton KV 写入：Varlen & Paged Attention
---

在现代 LLM 推理引擎中，**Attention 层是控制面（BlockManager、Scheduler、ModelRunner）与计算面（GPU SM、HBM、FlashAttention 内核）的唯一交汇点**。上游调度器为每个请求分配了离散的物理块号 `block_table` 与线性槽位 `slot_mapping`，而下游 Transformer 模型代码（`Qwen3ForCausalLM`）却希望像普通 PyTorch 模型一样只接收 `(input_ids, positions)`。

`nano-vllm` 仅用 **102 行源码**（`utils/context.py` 27 行 + `layers/attention.py` 75 行）就优雅地打通了这层抽象：用模块级全局 `Context` 隔离元数据传递、用单行 Grid 的 Triton 内核实现零拷贝 KV 散射写入、用双分支 FlashAttention 同时覆盖无缓存 Prefill、前缀缓存 Prefill 与 Paged Decode 三种计算模式。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">utils/context.py（27 行）</div>
    <p>通过 <code>@dataclass(slots=True)</code> 全局上下文传递 8 个注意力元数据字段，保持模型 <code>forward(input_ids, positions)</code> 签名零污染，并天然兼容 CUDA Graph 静态指针绑定。</p>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">Triton store_kvcache_kernel</div>
    <p>启动 <code>(N,)</code> 一维网格（每 token 一个 Program），利用内维连续性断言免去 <code>v.contiguous()</code> 拷贝，并通过 <code>if slot == -1: return</code> 拦截 CUDA Graph 填充槽位。</p>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">Attention 双路径调度</div>
    <p>Prefill 走 <code>flash_attn_varlen_func</code>（按 <code>block_tables</code> 切换直读或读 KV Cache，右下角因果对齐）；Decode 走 <code>flash_attn_with_kvcache</code>（原生 GQA + FlashDecoding Split-KV）。</p>
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">vLLM V1 生产级演进</div>
    <p>对比 <code>vllm/v1/attention/</code> 的 <code>AttentionBackend</code>、<code>CommonAttentionMetadata</code>、FA3/FA4 统一混合批次调度、FlashInfer、Composite 路由与 DeepSeek MLA 后端。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> `utils/context.py`：全局注意力上下文与 CUDA Graph 解耦

先精读 `upstream/nanovllm/utils/context.py` 全文（仅 27 行）：

```python
# upstream/nanovllm/utils/context.py
from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
```

### 1.1 八个元数据字段的精确语义与生命周期

`Context` 中的 8 个字段分别由 `ModelRunner.prepare_prefill()` 和 `ModelRunner.prepare_decode()`（位于 `nanovllm/engine/model_runner.py`）在每次前向推理前构造并写入 GPU：

| 字段名 | 类型 / 形状 | Prefill（无缓存） | Prefill（Prefix Cache 命中） | Decode | 消费方与作用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `is_prefill` | `bool` | `True` | `True` | `False` | 决定 `Attention.forward` 走 `varlen` 还是 `with_kvcache` |
| `cu_seqlens_q` | `int32 [B+1]` | 累计本次调度 Query 长度 | 同左（仅含未命中后缀） | `None` | 打包变长张量中各请求 Q 的起止偏移 |
| `cu_seqlens_k` | `int32 [B+1]` | 与 `cu_seqlens_q` 相等 | 累计总历史+后缀 Key 长度 | `None` | 告知 FlashAttention 各请求完整上下文长度 $L_k$ |
| `max_seqlen_q` | `int` | $\max_i L_{q,i}$ | $\max_i L_{q,i}$ | `0` | 用于 kernel 启动 Grid 维度计算，避免 GPU→CPU 同步 |
| `max_seqlen_k` | `int` | $\max_i L_{k,i}$ | $\max_i L_{k,i}$ | `0` | 决定 Key/Value 循环上界与 tile 调度 |
| `slot_mapping` | `int32 [N]` | 新 token 的物理槽位号 | 仅含未命中后缀的物理槽位号 | `int32 [B]` | `store_kvcache_kernel` 散射写入的线性地址索引 |
| `context_lens` | `int32 [B]` | `None` | `None` | 当前每条序列总长度 | `flash_attn_with_kvcache` 的 `cache_seqlens` |
| `block_tables` | `int32 [B, M]` | `None` | 填充 `-1` 的物理块表 | 填充 `-1` 的物理块表 | 页表映射：逻辑块号 $\to$ 物理块号 |

### 1.2 为什么采用模块级全局 `_CONTEXT`，而不是层层传参？

如果把 `Context` 作为显式参数传入模型，那么从 `Qwen3ForCausalLM.forward` $\to$ `Qwen3Model.forward` $\to$ `Qwen3DecoderLayer.forward` $\to$ `Qwen3Attention.forward` $\to$ `Attention.forward` 的整条调用链都需要携带与数学建模无关的运行时调度元数据。使用模块级全局 `get_context()` 带来三重直接收益：

1. **模型接口极简且与 HF/标准结构一致**：在 `nanovllm/models/qwen3.py` 中，`Qwen3ForCausalLM.forward(self, input_ids, positions)` 与每一层 `Qwen3DecoderLayer.forward(self, positions, hidden_states, residual)` 完全不感知 PagedAttention 的存在；只有最底层的 `Attention.forward(q, k, v)` 调用一次 `get_context()`。
2. **`@dataclass(slots=True)` 消除高频属性查找开销**：一个 36 层模型每步要调用 36 次 `Attention.forward`，每层读取 `context` 的 4~6 个字段。`slots=True` 用固定 C 结构体槽位替代 Python `__dict__` 哈希表，既减少单步对象分配内存，又降低 Python 解释器在 Decode 小 batch 时的 dispatch 延迟。
3. **天然契合 CUDA Graph 的静态地址绑定**：观察 `ModelRunner.capture_cudagraph()`（`model_runner.py` 第 238–248 行）：
   ```python
   for bs in reversed(self.graph_bs):
       graph = torch.cuda.CUDAGraph()
       set_context(False, slot_mapping=slot_mapping[:bs],
                   context_lens=context_lens[:bs], block_tables=block_tables[:bs])
       outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
       with torch.cuda.graph(graph, self.graph_pool):
           outputs[:bs] = self.model(input_ids[:bs], positions[:bs])  # capture
   ```
   捕获阶段 `get_context()` 返回的张量切片指向预分配的静态显存缓冲区 `graph_vars`；推理回放（`graph.replay()`）时根本不会再执行 Python 层的 `Attention.forward`，`ModelRunner.run_model()` 只需把当前步的 `context.slot_mapping` / `context_lens` / `block_tables` 原地拷贝进 `graph_vars`，录制好的 GPU 内核就会直接从固定设备指针读取新元数据。

<div markdown="1" class="intuition-box">
<div class="box-label">工程隐患：如果忘记在每步末尾调用 reset_context() 会发生什么？</div>
在 `ModelRunner.run()` 第 219 行，采样结束后立即执行 `reset_context()`，将模块级全局变量 `_CONTEXT` 重置为空 `Context()`。若删除这一行，`_CONTEXT` 会一直持有上一步的 GPU 张量引用（`cu_seqlens_q`、`block_tables`、`slot_mapping`），导致 PyTorch Caching Allocator 无法在空闲期间或异常路径回收这些显存；更危险的是，如果下一次调试或单元测试直接调用 `model(input_ids, positions)` 而未先 `set_context()`，会静默读到残留的旧步骤元数据，造成极难排查的显存越界或注意力掩码错位。
</div>

---

## <span class="step-badge">Step 2</span> Triton `store_kvcache_kernel`：零拷贝槽位映射写入

在注意力计算开始之前，当前步新生成的 $K, V$ 必须先按页表落盘到离散的物理 KV Cache 槽位中。下面逐行拆解 `upstream/nanovllm/layers/attention.py` 第 10–40 行：

```python
# upstream/nanovllm/layers/attention.py
@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)
```

先通过下面的交互寻址器直观感受物理块号 `block_id`、块内偏移 `offset` 与 `D = H_kv * d_head` 如何联合决定 Triton 的线性写入指针：

<div class="interactive-widget" data-widget="nv-kv-slot-map"></div>

### 2.1 网格划分与单 Program 向量化策略

- **Grid `(N,)`**：每个待写入的 token 对应一个独立的 Triton Program（GPU 上一个 CTA / Thread Block），`idx = tl.program_id(0)` 覆盖 $0, 1, \dots, N-1$。
- **单指令加载整条 KV 向量**：`D = num_kv_heads * head_dim` 作为编译期常量 `tl.constexpr` 传入。以 Qwen3-8B 单卡配置为例（$H_{kv} = 8, d = 128 \Rightarrow D = 1024$，BF16 下为 2 KiB），单个 Program 用 `tl.arange(0, D)` 一次性发射合并访存（Coalesced Memory Transactions），把该 token 所有 KV head 的 $K$ 和 $V$ 读入寄存器，再直接写入目标物理槽位 `slot * D + tl.arange(0, D)`。

### 2.2 四条 Stride 断言的深层原因：为什么不能假设 `key_stride == D`？

很多读者初看第 36–38 行会疑惑：既然 `key` 形状是 `(N, num_kv_heads, head_dim)`，为什么既要断言 `stride(-1) == 1`、`stride(1) == head_dim`，却又专门把 `key.stride(0)` 和 `value.stride(0)` 作为动态参数传给内核？

把视线切回 `upstream/nanovllm/models/qwen3.py` 第 77–86 行，真相立刻浮出水面：

```python
# upstream/nanovllm/models/qwen3.py
qkv = self.qkv_proj(hidden_states)                                     # [N, q_size + 2 * kv_size] 连续
q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1) # 沿最后一维切片：均为非连续视图！
q = q.view(-1, self.num_heads, self.head_dim)
k = k.view(-1, self.num_kv_heads, self.head_dim)
v = v.view(-1, self.num_kv_heads, self.head_dim)
if not self.qkv_bias:
    q = self.q_norm(q)                                                 # 返回新连续张量
    k = self.k_norm(k)                                                 # 返回新连续张量
q, k = self.rotary_emb(positions, q, k)                                # v 从未被拷贝过！
o = self.attn(q, k, v)
```

看 `v` 的内存步长（stride）：`v` 是从融合的 `qkv` 输出沿最后一维切出来的视图（view），后面既不经过 `RMSNorm` 也不经过 `RoPE`，因此：

- **Token 内部完全连续**：`v.stride(-1) == 1`（单个 head 内连续），`v.stride(1) == head_dim`（同一 token 的 `num_kv_heads` 个 head 紧挨着排列，总共占 $D = \text{kv\_size}$ 个元素）。
- **Token 之间跨度大于 $D$**：`v.stride(0) == q_size + 2 * kv_size`（每跳过一个 token，必须越过该 token 的 $Q$ 和 $K$！）。

这就是 `store_kvcache` 设计的精妙之处：**它只要求单个 token 内的 $D$ 个元素在显存中连续，允许 token 间存在任意步长 `stride(0)`**。如果内核写死 `idx * D`，调用前就必须执行 `v = v.contiguous()`，白白多出一次额外的全量 HBM 读+写拷贝与一次 kernel 启动。

同理，来看第 38 行 `assert k_cache.stride(1) == D` 的几何含义。在 `ModelRunner.allocate_kv_cache()`（`model_runner.py` 第 115–120 行）中，全局 KV Cache 分配为一个 6D 连续张量：

```python
self.kv_cache = torch.empty(
    2, hf_config.num_hidden_layers, config.num_kvcache_blocks,
    self.block_size, num_kv_heads, head_dim
)
module.k_cache = self.kv_cache[0, layer_id]  # shape: [num_blocks, block_size, num_kv_heads, head_dim]
module.v_cache = self.kv_cache[1, layer_id]
```

对于每一层的 `k_cache`，其四维步长严格满足：
- $\text{stride}(3) = 1$，$\text{stride}(2) = d$，$\text{stride}(1) = H_{kv} \cdot d = D$，$\text{stride}(0) = B_{\text{blk}} \cdot D$（其中 $B_{\text{blk}} = \text{block\_size} = 256$）。

因此，任意逻辑定位 $(\text{block\_id}, \text{offset})$ 的一维元素偏移天然等价于拍平后的线性槽位号 $\text{slot} = \text{block\_id} \cdot B_{\text{blk}} + \text{offset}$：

$$\text{elem\_offset} = \text{block\_id} \cdot \text{stride}(0) + \text{offset} \cdot \text{stride}(1) = (\text{block\_id} \cdot B_{\text{blk}} + \text{offset}) \cdot D = \text{slot} \cdot D$$

于是 Triton 内核无需做整数除法与取模（`/`、`%`），直接一条 `cache_offsets = slot * D + tl.arange(0, D)` 即可精确寻址 4D 物理块池中的目标槽位。

### 2.3 `if slot == -1: return`：CUDA Graph 填充槽位的安全闸门

第 23 行短短 18 个字符是保证静态图回放不踩踏显存的生命线。在 Decode 阶段，CUDA Graph 只对离散分桶大小 `graph_bs = [1, 2, 4, 8, 16, 32, ..., 512]` 录制计算图。当实际请求数 $b < \text{graph\_bs}$ 时，`ModelRunner.run_model()`（`model_runner.py` 第 206–207 行）执行：

```python
graph_vars["slot_mapping"].fill_(-1)
graph_vars["slot_mapping"][:bs] = context.slot_mapping
```

图回放启动的 Grid 大小固定为 `(graph_bs,)`。对于索引 `idx >= bs` 的填充假 token，其 `slot` 为 `-1`；内核读取后立即 `return`，不发射任何 `tl.load`/`tl.store`。**如果删除这一行**，`cache_offsets = -1 * D + tl.arange(0, D)` 会往 `k_cache_ptr` 之前的负偏移写入垃圾数据——对于 `layer_id == 0` 直接触发非法访存（`CUDA error: an illegal memory access was encountered`），而对于 `layer_id > 0` 则会静默覆盖上一层 KV Cache 最后一个物理块的末尾槽位，导致生成结果莫名乱码！

<div markdown="1" class="formula-card">
<div class="box-label">系统推导：Triton store_kvcache_kernel 带宽模型 vs PyTorch 索引散射</div>

设单步写入 token 数为 $N$，单卡 KV 维度为 $D = H_{kv} \cdot d$，数据类型字节数为 $s$（BF16/FP16 时 $s = 2$）。

1. **单层 HBM 访存总量**：每个有效 Program 读取 1 个 `int32` 槽位号（$4\text{ B}$）、读取 $K, V$ 各 $D \cdot s$ 字节、写入 $K_{\text{cache}}, V_{\text{cache}}$ 各 $D \cdot s$ 字节：

$$\text{Bytes}_{\text{store}} = N \cdot \left(4 + 4 \cdot H_{kv} \cdot d \cdot s\right)$$

2. **理论耗时估算**：以 Qwen3（单卡 $H_{kv}=8, d=128, s=2\text{ B}$）在 H100（HBM3 峰值带宽 $3.35\text{ TB/s}$）运行 $N=256$ 为例：

$$\text{Bytes}_{\text{store}} = 256 \times (4 + 4 \times 1024 \times 2) \approx 2.00\text{ MiB}, \qquad t_{\text{ideal}} = \frac{2.00\text{ MiB}}{3.35\text{ TB/s}} \approx 0.63\,\mu\text{s}$$

3. **为什么不能用 PyTorch 原生索引替代？**
   若改写为 `valid = slot_mapping >= 0; k_cache.view(-1, H_kv, d)[slot_mapping[valid]] = k[valid]`：
   - **破坏 CUDA Graph**：布尔掩码索引 `slot_mapping[valid]` 的输出形状依赖设备端数据值，会强制触发 `cudaStreamSynchronize`（GPU→CPU 同步）且在 `torch.cuda.graph` 捕获时直接报错；
   - **额外开销**：即使不考虑 `-1` 过滤，对 $K$ 和 $V$ 分别做 scatter 也至少需要 2 次 kernel launch，且 `v` 非连续还会触发中间临时张量拷贝，单步延迟翻倍以上。

4. **隐藏约束提醒**：`tl.arange(0, D)` 要求编译期常量 `D` 必须是 **2 的幂**（如 256、512、1024、2048）。Qwen3/Llama 系列常规配置均满足此条件，但若遇到非 2 的幂（例如 TP=2 切分 6 个 KV head 得到 $H_{kv}=3, D=384$），Triton 会抛出编译错误（见文末思考题 1）。
</div>

---

## <span class="step-badge">Step 3</span> `Attention.forward` 双执行路径：Varlen Prefill 与 Paged Decode

接下来逐行精读 `upstream/nanovllm/layers/attention.py` 第 43–75 行：

```python
# upstream/nanovllm/layers/attention.py
class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
```

### 3.1 启动预热守卫：`if k_cache.numel() and v_cache.numel():`

在 `Attention.__init__` 第 57 行，`self.k_cache` 和 `self.v_cache` 被初始化为空张量 `torch.tensor([])`。为什么不直接分配显存？

回顾 `ModelRunner.__init__()` 的初始化顺序（`model_runner.py` 第 34–35 行）：
1. 先调用 `self.warmup_model()`：构造最大长度假序列运行一次前向，目的是触发 `torch.cuda.memory_stats()["allocated_bytes.all.peak"]` 测出前向激活值的峰值显存；
2. 再调用 `self.allocate_kv_cache()`：用剩余显存减去激活峰值算出 `config.num_kvcache_blocks`，分配 6D 大张量 `self.kv_cache` 并把每层的 `self.kv_cache[0, layer_id]` / `self.kv_cache[1, layer_id]` 挂载到每个 `Attention` 模块的 `k_cache` / `v_cache` 上。

在 warmup 期间，`seq.block_table` 为空，`slot_mapping` 是空张量，同时 `k_cache.numel() == 0`。第 62 行的守卫确保了 warmup 阶段自动跳过 `store_kvcache`，直接用刚算出的 `k, v` 跑完 `flash_attn_varlen_func`，既测准了激活峰值又不会崩溃。

### 3.2 Prefill 路径：`flash_attn_varlen_func` 与前缀缓存的双子模式

进入 `if context.is_prefill:` 后，`q` 的形状是去除 padding 后的 3D 打包张量 `(sum(L_q), num_heads, head_dim)`。相比传统的 4D 填充张量 `(B, max_L, num_heads, head_dim)`，变长打包（varlen packing）彻底消除了批次内长短句混排时的无效计算与显存浪费。

尤为关键的是第 65–66 行，它把 Prefill 清晰地划分为**两种截然不同的数据来源**：

- **子路径 A（无 Prefix Cache 命中，`context.block_tables is None`）**：
  在 `ModelRunner.prepare_prefill()` 第 162 行，只有当 `cu_seqlens_k[-1] > cu_seqlens_q[-1]`（即至少有一个序列复用到了历史缓存块）时才会构造 `block_tables`。否则 `block_tables` 为 `None`，此时 `flash_attn_varlen_func` **直接消费刚算出来的连续打包张量 `k, v`**，完全省去页表查表（page-table indirection）开销；同时前面的 `store_kvcache` 已经顺手把这批 $K, V$ 落盘供后续 Decode 使用。
- **子路径 B（Prefix Cache 命中，`context.block_tables is not None`）**：
  此时 `q` 只包含**未命中的后缀 token**（长度为 $L_q = L_k - L_{\text{cached}}$），而新算出来的 `k, v` 也同样只有后缀部分，缺少前面 $L_{\text{cached}}$ 个历史 token 的 KV！
  第 63 行的 `store_kvcache` 已经先把后缀的 $K, V$ 写入了物理页池中对应的空闲槽位；紧接着第 66 行把 `k, v = k_cache, v_cache` 替换为**全量 4D 物理块池**，并把 `block_table=context.block_tables` 和完整的 `cu_seqlens_k` 传给 `flash_attn_varlen_func`。内核在计算后缀 Query 对整条序列（命中前缀 + 新算后缀）的注意力时，通过 `block_table` 透明地从 `k_cache`/`v_cache` 读取所有需要的物理块，无需把历史前缀的 KV 拷贝拼接成连续张量！

<div markdown="1" class="formula-card">
<div class="box-label">数学推导：Prefix Cache 命中（$L_q < L_k$）时的右下角因果掩码对齐</div>

假设某条请求共有 $L_k$ 个 token，其中前 $L_c = \text{num\_cached\_tokens}$ 个 token 命中前缀缓存，本次 Prefill 仅调度末尾 $L_q = L_k - L_c$ 个后缀 token（$L_q < L_k$）。

1. **局部下标与绝对位置的映射**：
   输入到 `flash_attn_varlen_func` 的 Query 切片局部下标为 $i \in \{0, 1, \dots, L_q - 1\}$，它在原序列中的绝对位置为：

$$p_q(i) = L_c + i = i + (L_k - L_q)$$

   而通过 `block_table` 读出的 Key 覆盖整条序列，其下标 $j \in \{0, 1, \dots, L_k - 1\}$ 本身就是绝对位置 $p_k(j) = j$。

2. **因果可见性条件**：
   自回归语言模型要求 Query 只能看到不晚于自身绝对位置的 Key，即 $p_k(j) \le p_q(i)$：

$$j \le i + (L_k - L_q) \iff j - i \le L_k - L_q$$

3. **矩阵几何直觉（Bottom-Right Alignment）**：
   在 $L_q \times L_k$ 的注意力分数矩阵 $S$ 中，合法对角线并非从左上角 $(0, 0)$ 出发（那会变成 $j \le i$，导致第 0 个后缀 token 只能看第 0 个历史 token 而完全漏掉位置 $1 \dots L_c$！），而是**锚定在右下角 $(L_q - 1, L_k - 1)$**。
   - 对于左侧的 $L_q \times L_c$ 矩形区域（所有历史缓存前缀），均有 $j < L_c \le i + L_c$，因此**全部可见（无遮挡）**；
   - 对于右侧的 $L_q \times L_q$ 方阵（本次新计算的后缀内部），退化为标准下三角因果掩码。

FlashAttention 的 `causal=True` 原生采用的就是这种右下角对齐规则（当 $L_q = L_k$ 时自然退化为普通下三角），因此 `nano-vllm` 无需构造任何显式 attention mask 张量即可精确支持前缀缓存。
</div>

### 3.3 Decode 路径：`flash_attn_with_kvcache`、原生 GQA 与 FlashDecoding

进入 `else:` 分支后，批次中每条序列仅生成 1 个新 token，传入的 `q` 形状为 `(B, num_heads, head_dim)`：

1. **为什么是 `q.unsqueeze(1)`？**
   `flash_attn_with_kvcache` 的 API 约定 Query 为 4D 张量 `(batch_size, seqlen_q, num_heads, head_dim)`，因此 `q.unsqueeze(1)` 构造出零拷贝视图 `(B, 1, H_q, d)`；其输出 `o` 形状同样为 `(B, 1, H_q, d)`。
   回头看 `qwen3.py` 第 87 行：`output = self.o_proj(o.flatten(1, -1))`。
   - Prefill 路径下 `o` 形状为 `(N, H_q, d)`，`o.flatten(1, -1)` 展平为 `(N, H_q * d)`；
   - Decode 路径下 `o` 形状为 `(B, 1, H_q, d)`，`o.flatten(1, -1)` **同样展平为 `(B, H_q * d)`**！
   这一设计让 `Qwen3Attention` 无需编写任何 `if is_prefill` 形状分支。
2. **CUDA Graph 填充请求的零长度安全隔离**：
   在 `run_model()` 第 208–209 行，填充槽位对应的 `graph_vars["context_lens"]` 被清零（`zero_()`）。当 `flash_attn_with_kvcache` 读到 `cache_seqlens[b] == 0` 时，内核直接跳过该请求的 KV 块遍历，既不浪费带宽，也不会去解引用无效的 `block_tables` 条目。
3. **原生 GQA 与 FlashDecoding（Split-KV）并行加速**：

<div markdown="1" class="formula-card">
<div class="box-label">数学与系统推导：GQA 带宽收益与 FlashDecoding Split-KV 在线合并</div>

设单卡 Query 头数为 $H_q$，KV 头数为 $H_{kv}$，分组比率 $g = H_q / H_{kv}$（如 Qwen3-8B 中 $H_q = 32, H_{kv} = 8 \Rightarrow g = 4$），Batch Size 为 $B$，平均上下文长度为 $\bar{L}$，头维度为 $d$，精度字节数为 $s$。

1. **GQA 显存带宽与计算强度（Arithmetic Intensity）**：
   在 Decode 阶段，每个请求读取的 $Q$ 仅占 $2 H_q d$ 字节，可忽略不计；HBM 流量几乎全部来自扫描物理页池中的历史 $K, V$：

$$\text{KV\_Bytes}_{\text{layer}} = 2 \cdot B \cdot \bar{L} \cdot H_{kv} \cdot d \cdot s = \frac{1}{g} \cdot \text{KV\_Bytes}_{\text{MHA}}$$

   而 $QK^\top$ 与 $PV$ 两次矩阵乘法的总浮点运算量为 $\text{FLOPs}_{\text{attn}} \approx 4 \cdot B \cdot \bar{L} \cdot H_q \cdot d$，因此 Decode Attention 的计算强度为：

$$\text{AI}_{\text{decode}} = \frac{4 B \bar{L} H_q d}{2 B \bar{L} H_{kv} d \cdot s} = \frac{2g}{s} \;\; \text{FLOPs/Byte}$$

   在 BF16（$s=2$）下，$\text{AI}_{\text{decode}} = g$。即使 $g = 4$，也远低于 H100 Tensor Core 的计算-带宽拐点（$\approx 295\text{ FLOPs/Byte}$），证明 **Decode Attention 严格受限于 HBM 内存带宽**。`flash_attn_with_kvcache` 在内核寄存器层把同一组 $g$ 个 Query head 映射到同一个 KV head（无需在显存中 `repeat_interleave` 复制 KV 张量），直接将 HBM 读流量压低 $g$ 倍、解码注意力吞吐提升近 $g$ 倍。

2. **FlashDecoding（Split-KV）解决小 Batch SM 空闲问题**：
   传统 FlashAttention 仅沿 $(B, H_{kv})$ 维并行分配 Thread Block。当 $B = 2, H_{kv} = 4$ 时，仅产生 8 个 CTA，在拥有 132 个 SM 的 H100 上利用率不足 $7\%$！
   `flash_attn_with_kvcache` 内置 FlashDecoding：把长上下文 $\bar{L}$ 沿 KV 序列维均匀切成 $S$ 段分配给多个 SM 并行扫描，第 $k$ 段独立产出局部输出 $O_k$ 与局部对数指数和（Log-Sum-Exp）$\text{LSE}_k = \ln \sum_{j \in \text{chunk}_k} e^{s_j}$；随后一个极轻量的归约内核利用 Online Softmax 结合律在常数时间内精确合并：

$$\text{LSE} = \ln \sum_{k=1}^{S} e^{\text{LSE}_k}, \qquad O = \sum_{k=1}^{S} e^{\text{LSE}_k - \text{LSE}} \, O_k$$

   这样即使在 $B=1$ 的单并发长上下文场景下，也能打满整卡 HBM 带宽。
</div>

---

## <span class="step-badge">Step 4</span> vLLM V1 生产级延伸：多架构统一注意力抽象

`nano-vllm` 的 `layers/attention.py` 绑定了单一的 FlashAttention 2 接口，且假设单个 step 要么全是 Prefill、要么全是 Decode。但生产级 `vLLM V1` 需要同时支撑 **Chunked Prefill + Decode 单步混合调度**、**FP8 / NVFP4 KV 量化**、**Hopper FA3 / Blackwell FA4 / FlashInfer / ROCm AITER**、**Sliding Window / Attention Sink / 多模态 PrefixLM** 以及 **DeepSeek MLA（Multi-head Latent Attention）**。

阅读 `upstream-vllm/vllm/v1/attention/` 与 `docs/design/attention_backends.md`，可以看到 vLLM V1 用四层清晰抽象取代了硬编码的 `Attention` 类：

### 4.1 后端抽象与四级架构（`vllm/v1/attention/backend.py` & `selector.py`）

1. **`AttentionBackend` + `validate_configuration()`**：
   每个后端（在 `vllm/v1/attention/backends/registry.py` 的 `AttentionBackendEnum` 中注册，包含 `FLASH_ATTN`、`FLASHINFER`、`TRITON_ATTN`、`TRITON_FLASH_ATTN`、`TRITON_FLASHINFER`、`FLASHMLA`、`FLASHINFER_MLA` 等数十种）声明自身支持的 `head_size`、`dtype`、`kv_cache_dtype`、`block_size`（支持 `MultipleOf(16)` 等约束）、`compute_capability`、滑动窗口、Sink 与 MLA 能力。`selector.py` 中的 `get_attn_backend()` 构造 `AttentionSelectorConfig`，按硬件平台优先级遍历并调用 `validate_configuration()` 自动选择首个兼容后端。
2. **`CommonAttentionMetadata`（单步统一批次抽象）**：
   对比 `nano-vllm` 的 `Context`，`vllm/v1/attention/backend.py` 中的 `CommonAttentionMetadata` **彻底移除了 `is_prefill` 布尔标志**：
   - 无论一个 batch 中同时包含 1 条 2048-token 的 Chunked Prefill、32 条 1-token 的 Decode、还是 4 条 5-token 的 Speculative Decode 验证请求，全都被统一编码为 `query_start_loc`（即 `cu_seqlens_q`）、`seq_lens`（每条请求的完整上下文长度）、`block_table_tensor` 与 `slot_mapping`。
3. **`AttentionMetadataBuilder` 与 `AttentionCGSupport`**：
   不同后端对元数据和 CUDA Graph 的需求不同。`AttentionMetadataBuilder` 将通用的 `CommonAttentionMetadata` 转换为后端专属元数据（如 `FlashAttentionMetadata`），并通过四级枚举 `AttentionCGSupport` 声明图捕获能力：
   - `ALWAYS`（如 FA3 / FA4）：支持任意混合 Prefill+Decode 的全量 CUDA Graph；
   - `UNIFORM_BATCH`（如 FA2 / 部分 Spec-Decode 路径）：仅支持批次内所有请求 `query_len` 相同的图；
   - `UNIFORM_SINGLE_TOKEN_DECODE`：仅支持纯 `query_len == 1` 的 Decode 图（等价于 `nano-vllm` 的做法）；
   - `NEVER`：不支持注意力层进全量 CUDA Graph。
4. **`AttentionImpl` 与算子融合钩子**：
   基类 `AttentionImpl` 除了定义 `forward(...)` 外，还暴露了 `fused_qk_norm_rope_kvcache_supported()`、`fused_rope_kvcache_supported()`、`fused_output_quant_supported()` 等编译期钩子，允许 `torch.compile` 融合 Pass 将 `QKNorm + RoPE + KV Cache 写入` 合并为单个内核，消除 `nano-vllm` 中 `q_norm`、`k_norm`、`rotary_emb`、`store_kvcache` 之间的 4 次 HBM 往返。

### 4.2 生产级四大代表后端对比

- **Unified FlashAttention（`vllm/v1/attention/backends/flash_attn.py`）**：
  - **KV 写入解耦**：`FlashAttentionBackend.forward_includes_kv_cache_update = False`，由 `FlashAttentionImpl.do_kv_cache_update()` 调用 `reshape_and_cache_flash()` 完成散射写入，并原生支持 FP8 KV 量化缩放因子（`layer._k_scale` / `layer._v_scale`）。
  - **统一前向 + AOT 调度**：`FlashAttentionImpl.forward()` 不再拆分 prefill/decode 分支，而是统一调用 `flash_attn_varlen_func(..., cu_seqlens_q=cu_seqlens_q, seqused_k=seqused_k, block_table=block_table, scheduler_metadata=scheduler_metadata, fa_version=...)`。在 Hopper（SM90）FA3 上，`FlashAttentionMetadataBuilder._get_scheduler_metadata()` 提前计算 Split-KV 调度计划并拷贝至持久化 buffer `self.scheduler_metadata`，配合固定的 `max_num_splits`，让混合批次也能安全跑进全量 CUDA Graph；在 Blackwell（SM100+）FA4 上，进一步支持 CuTE-DSL `mask_mod` 实现零膨胀的 token 级多模态双向掩码（`mm_prefix`）与 R-SWA 掩码。
- **FlashInfer（`vllm/v1/attention/backends/flashinfer.py`）**：
  封装 `BatchPrefillWithPagedKVCacheWrapper` 与 `BatchDecodeWithPagedKVCacheWrapper`，并在 SM90/SM100 上自动路由至 XQA / `trtllm_batch_decode_with_kv_cache` / `trtllm_batch_context_with_kv_cache`，原生支持 FP8 与 NVFP4 量化 KV Cache（`nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`）。
- **Composite 复合路由后端（`vllm/v1/attention/backends/composite.py`）**：
  针对多模态 PrefixLM（如 Gemma 4），`TRITON_FLASH_ATTN`（Hopper）与 `TRITON_FLASHINFER`（Blackwell）通过 `create_composite_attention_backend` 与 `MMPrefixAttentionRouting` 共享同一份 KV Cache：仅当当前 batch 的 query 包含图像双向注意力区间时才切入 Triton 内核，普通因果文本 Prefill 与 Decode 仍走高速 FA4 或 FlashInfer。
- **MLA 专用后端与状态合并（`vllm/v1/attention/backends/mla/` & `ops/merge_attn_states.py`）**：
  针对 DeepSeek 系列低秩潜变量压缩 KV，MLA 将 Prefill 与 Decode 拆分为独立可选后端（Prefill 走 `FLASH_ATTN` / `FLASHINFER` / TRT-LLM Ragged，Decode 走 `FLASHMLA` / `TRITON_MLA` / `FLASHINFER_MLA` 以及稀疏索引后端 `FLASHMLA_SPARSE`）。值得一提的是，早期 V1 曾利用 `common_prefix_len` 与 `merge_attn_states` 实现 **Cascade Attention**（把多条请求共享的超长系统前缀与各自后缀拆成两次注意力再用 LSE 合并，大幅降低重复读前缀 KV 的 HBM 流量）；而在最新上游 `vllm/v1/attention/backend.py` 中，`common_prefix_len` 参数已标记为 deprecated（恒为 `0`），但 `vllm/v1/attention/ops/merge_attn_states.py` 仍在 **DCP（Decode Context Parallelism）** 中承担将跨卡历史 KV 分片与当前新 token 注意力按 LSE 精确归约的核心职责。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Nano-vLLM（102 行教学级极简实现）</h4>
    <ul>
      <li><strong>元数据传递</strong>：模块级全局 <code>_CONTEXT</code>，依赖 <code>is_prefill</code> 严格分离 Prefill 与 Decode 步。</li>
      <li><strong>KV 写入</strong>：手写 21 行 Triton <code>store_kvcache_kernel</code>，仅支持 FP16/BF16、要求 <code>D</code> 为 2 的幂。</li>
      <li><strong>内核调度</strong>：固定 <code>flash_attn_varlen_func</code> + <code>flash_attn_with_kvcache</code> 双分支，无量化、无滑动窗口、无 MLA。</li>
      <li><strong>CUDA Graph</strong>：仅覆盖纯 Decode（相当于 <code>UNIFORM_SINGLE_TOKEN_DECODE</code>）。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>vLLM V1（生产级多硬件统一架构）</h4>
    <ul>
      <li><strong>元数据传递</strong>：<code>CommonAttentionMetadata</code> 统一编码 Chunked Prefill + Decode + Spec-Decode，由 <code>AttentionMetadataBuilder</code> 转译。</li>
      <li><strong>KV 写入</strong>：<code>reshape_and_cache_flash</code> / NVFP4 融合写入，支持 <code>torch.compile</code> 融合 <code>QKNorm+RoPE+KVCache</code>。</li>
      <li><strong>内核调度</strong>：<code>AttentionBackendEnum</code> 按平台自动选择 FA3/FA4、FlashInfer/TRTLLM-Gen、Composite、MLA 及其稀疏变体。</li>
      <li><strong>CUDA Graph</strong>：支持 <code>AttentionCGSupport.ALWAYS</code> + FA3 AOT <code>scheduler_metadata</code> 全量图捕获。</li>
    </ul>
  </div>
</div>

---

## 工程自检与思考题

{% details 思考题 1：如果 TP 切分后出现 `num_kv_heads = 3, head_dim = 128`（`D = 384`），`store_kvcache_kernel` 会发生什么？如何修复？ %}
**故障分析**：
在 Triton 中，`tl.arange(0, D)` 严格要求区间长度 `D` 是 **2 的整数次幂**（因为底层需要映射到 warp 级向量宽度与寄存器布局）。当 `D = 384` 时，Triton JIT 编译阶段会直接抛出 `ValueError: arange's range must be a power of 2`。

**最小代价修复方案**：
将编译期常量改为 `BLOCK_D: tl.constexpr = triton.next_power_of_2(D)`，并同时把真实的 `D: tl.constexpr` 传入内核，使用掩码保护越界元素：
```python
offs = tl.arange(0, BLOCK_D)
mask = offs < D
key = tl.load(key_ptr + idx * key_stride + offs, mask=mask)
value = tl.load(value_ptr + idx * value_stride + offs, mask=mask)
tl.store(k_cache_ptr + slot * D + offs, key, mask=mask)
tl.store(v_cache_ptr + slot * D + offs, value, mask=mask)
```
当 `D` 本身已是 2 的幂时，`BLOCK_D == D`，`mask` 在编译期常量折叠为全 `True`，零额外开销；当 `D` 非 2 的幂（如 384 → `BLOCK_D = 512`）时既能正常编译，又不会越界读写下一个 token 的显存。
{% enddetails %}

{% details 思考题 2：Prefill 命中 Prefix Cache 时，如果删掉 `k, v = k_cache, v_cache` 或把 `store_kvcache` 移到 `flash_attn_varlen_func` 之后，分别会引发什么 bug？ %}
1. **若删掉 `if context.block_tables is not None: k, v = k_cache, v_cache`**：
   `flash_attn_varlen_func` 收到非空的 `block_table`，会按 4D Paged KV Cache 格式 `(num_blocks, block_size, H_kv, d)` 去解析传入的 `k, v`；但未替换时的 `k, v` 实际上是 3D 张量 `(sum(L_q), H_kv, d)`，直接触发维度/形状断言失败崩溃！即便强行不传 `block_table`，也因为 `cu_seqlens_k[-1] > k.shape[0]` 导致越界读取或完全丢弃缓存前缀。
2. **若把 `store_kvcache` 移到 `flash_attn_varlen_func` 之后**：
   - 在无 Prefix Cache 命中时似乎能跑通（因为直接读新鲜 `k, v`）；
   - 一旦命中 Prefix Cache 或进入 Decode 阶段，`k_cache`/`v_cache` 里**尚未写入本次新 token 的 $K, V$**！此时 `flash_attn_varlen_func`（读缓存后缀部分）和 `flash_attn_with_kvcache`（读 `context_lens` 最后一个位置）都会读到物理块池里残留的**未初始化垃圾值或旧请求的脏 KV**，导致模型输出彻底损坏却不会抛出任何报错。因此 `store_kvcache` 必须严格先于注意力计算执行。
{% enddetails %}

{% details 思考题 3：CUDA Graph 回放时（假设 `bs = 10` 命中 `graph_bs = 16`），`slot_mapping[10:16] = -1` 和 `context_lens[10:16] = 0` 分别保护了什么？删掉其中一个会怎样？ %}
这两条初始化（位于 `model_runner.py` 第 206、208 行）构成前后两道独立防线：

1. **`graph_vars["slot_mapping"].fill_(-1)` 保护 `store_kvcache_kernel`**：
   图回放时 `store_kvcache_kernel` 的 Grid 固定为 `(16,)`。索引 `10..15` 的假 token 靠 `slot == -1` 提前 `return`。若删掉 `fill_(-1)`，则 `slot_mapping[10:16]` 会残留上一步大 batch（比如上一步 `bs = 16`）留下的真实物理槽位号，导致假 token 的 $K, V$ **静默覆写正在运行的其他请求的 KV Cache**！
2. **`graph_vars["context_lens"].zero_()` 保护 `flash_attn_with_kvcache`**：
   图回放时 `flash_attn_with_kvcache` 同样对 16 个 batch 槽位发起计算。索引 `10..15` 的 `context_lens` 为 0 时内核直接跳过 KV 遍历。若删掉 `zero_()`，`context_lens[10:16]` 会残留上一步的旧长度，且 `block_tables[10:16]` 也残留旧块号（甚至 `-1` 填充值），内核可能解引用 `-1` 块号引发 `CUDA illegal memory access` 崩溃，或白白消耗大量无意义的 HBM 带宽读取已释放物理块。
{% enddetails %}

{% details 思考题 4：`Qwen3Attention.forward` 第 87 行仅用 `o.flatten(1, -1)` 如何同时兼容 Prefill 与 Decode 两种不同维度的注意力输出？ %}
追踪 `Attention.forward` 的返回形状：
- **Prefill 路径**：输入 `q` 为 3D 打包张量 `(N, num_heads, head_dim)`，`flash_attn_varlen_func` 返回 3D 张量 `o`，形状 `(N, num_heads, head_dim)`。调用 `o.flatten(1, -1)` 将第 1 维至最后一维合并，得到 `(N, num_heads * head_dim)`。
- **Decode 路径**：输入 `q` 为 `(B, num_heads, head_dim)`，经 `q.unsqueeze(1)` 变为 4D `(B, 1, num_heads, head_dim)`，`flash_attn_with_kvcache` 返回 4D 张量 `o`，形状 `(B, 1, num_heads, head_dim)`。调用 `o.flatten(1, -1)` 将 `(1, num_heads, head_dim)` 合并为一维，结果恰好是 `(B, num_heads * head_dim)`（且在 Decode 步 $N = B$）！

**隐含前提**：这要求 Decode 步每个请求严格只有 `seqlen_q == 1`。一旦扩展到 Speculative Decoding（每请求验证 $k > 1$ 个 draft token，`o` 形状变为 `(B, k, num_heads, head_dim)`），`o.flatten(1, -1)` 会把 `k` 也压进特征维变成 `(B, k * H_q * d)` 而报错——这也是 vLLM V1 全面转向统一 3D 变长表示 `(num_actual_tokens, num_heads, head_dim)` + `flash_attn_varlen_func` 的根本动因之一。
{% enddetails %}

<div markdown="1" class="takeaway">
<strong>本章核心结论</strong>：
<ul>
  <li><strong>控制面与计算面的干净边界</strong>：<code>utils/context.py</code> 用 27 行全局 <code>Context</code> 解耦了模型结构与 PagedAttention 调度，并让静态图捕获与原地 buffer 更新成为可能。</li>
  <li><strong>零拷贝散射写入的本质</strong>：<code>store_kvcache_kernel</code> 通过放宽 <code>stride(0)</code>、仅约束单 token 内连续性，避免了 <code>qkv.split</code> 后 <code>v</code> 的显存重排；借助 <code>slot == -1</code> 守护 CUDA Graph 安全。</li>
  <li><strong>一页表服务三场景</strong>：无缓存 Prefill 直读新鲜 <code>k, v</code>，命中前缀缓存时切换 <code>k_cache, v_cache</code> 并依赖 FlashAttention 右下角因果对齐，Decode 依赖原生 GQA + FlashDecoding Split-KV 压榨 HBM 带宽。</li>
  <li><strong>迈向 vLLM V1</strong>：生产引擎将双分支收敛为统一的 <code>CommonAttentionMetadata</code> + 变长页表内核，配合 <code>AttentionBackend</code> 注册验证、FA3/FA4 AOT 调度元数据、FlashInfer/Composite/MLA 多后端矩阵，实现对混合批次、低比特量化与前沿模型结构的全面覆盖。</li>
</ul>
</div>
