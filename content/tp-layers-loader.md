---
title: 张量并行算子层、Qwen3 模型实现与权重加载器
---

前六章已经打通了 `nano-vllm` 的控制面（`Sequence` / `Scheduler` / `BlockManager`）与执行面（`ModelRunner` / `Attention` / CUDA Graph）。这一章进入最贴近模型权重与 GPU 算力的核心层：我们逐行拆解 `nanovllm/layers/` 下的 6 个算子模块（`linear.py`、`embed_head.py`、`layernorm.py`、`rotary_embedding.py`、`activation.py`、`sampler.py`）、`nanovllm/models/qwen3.py` 完整网络装配，以及 `nanovllm/utils/loader.py` 的流式权重加载机制——总计不到 600 行 Python，就实现了工业级 Megatron-LM 风格张量并行（Tensor Parallelism, TP）、算子融合与零冗余加载。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">张量并行线性层体系</div>
    <p><code>layers/linear.py</code>（156 行）以 <code>LinearBase</code> 为基类，将分片策略挂载到 <code>nn.Parameter.weight_loader</code> 上，通过列并行融合 GEMM 与行并行 AllReduce 把每层 Transformer 通信压缩至 <strong>2 次</strong>。</p>
  </div>
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">词表并行与最后 Token 切片</div>
    <p><code>layers/embed_head.py</code>（66 行）按词表区间切分 Embedding 与 LM Head；Prefill 阶段仅对每个序列最后一个 Token 计算 logits，并通过 <code>dist.gather</code> 仅汇聚到 Rank 0。</p>
  </div>
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">编译融合算子与 Gumbel-Max</div>
    <p><code>layernorm.py</code> / <code>rotary_embedding.py</code> / <code>activation.py</code> / <code>sampler.py</code> 借助 <code>@torch.compile</code> 完成残差+RMSNorm 融合、RoPE 旋转、SwiGLU 与零 CPU 同步采样。</p>
  </div>
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">Qwen3 装配与流式权重映射</div>
    <p><code>models/qwen3.py</code>（216 行）与 <code>utils/loader.py</code>（28 行）实现 QK-Norm、跨层残差传递与 <code>packed_modules_mapping</code> 权重打包，按张量流式直写 GPU 分片。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 张量并行线性层体系（`layers/linear.py`）

当单卡显存无法容纳大模型权重，或为了降低单请求 Decode 延迟而需要把单层矩阵乘法（GEMM）分摊到 $P$ 张 GPU 的 HBM 带宽上时，推理引擎采用 **Megatron-LM 风格张量并行**。其核心数学不变式非常简洁：对连续两层线性变换（Attention 的 `QKV → O`，或 MLP 的 `Gate/Up → Down`），前一层按**输出维度（列并行，Column Parallel）**切分，后一层按**输入维度（行并行，Row Parallel）**切分。

<div markdown="1" class="formula-card">

### 数学推导：列并行 → 行并行的分块矩阵等价性

设输入激活矩阵 $X \in \mathbb{R}^{T \times H}$ 在所有 $P$ 个 TP Rank 上完全相同（Replicated）。考虑连续两个线性层 $W_1 \in \mathbb{R}^{D \times H}$ 与 $W_2 \in \mathbb{R}^{H \times D}$（遵循 PyTorch `F.linear(x, W) = x W^T` 约定，权重形状为 `[out_features, in_features]`），中间为逐元素非线性算子 $\sigma(\cdot)$（如 SwiGLU 或按头独立的 Attention）。

将 $W_1$ 沿第 0 维（输出通道）均分为 $P$ 块 $W_{1,r} \in \mathbb{R}^{(D/P) \times H}$，将 $W_2$ 沿第 1 维（输入通道）均分为 $P$ 块 $W_{2,r} \in \mathbb{R}^{H \times (D/P)}$，其中 $r \in \{0, 1, \dots, P-1\}$：

$$
W_1 = \begin{bmatrix} W_{1,0} \\ W_{1,1} \\ \vdots \\ W_{1,P-1} \end{bmatrix}, \qquad
W_2 = \begin{bmatrix} W_{2,0} & W_{2,1} & \cdots & W_{2,P-1} \end{bmatrix}
$$

第 $r$ 张卡独立执行列并行 GEMM 与逐元素变换，得到局部隐状态 $Z_r = \sigma(X W_{1,r}^T) \in \mathbb{R}^{T \times (D/P)}$——**全程零跨卡通信**。随后各卡独立执行行并行局部 GEMM $Y_r = Z_r W_{2,r}^T \in \mathbb{R}^{T \times H}$，再通过一次 `AllReduce(SUM)` 求和：

$$
Y = \sum_{r=0}^{P-1} Z_r W_{2,r}^T + b_2 = \underbrace{\left(Z_0 W_{2,0}^T + b_2\right)}_{\text{Rank } 0} + \sum_{r=1}^{P-1} \underbrace{\left(Z_r W_{2,r}^T\right)}_{\text{Rank } r \ge 1} = \sigma(X W_1^T) W_2^T + b_2
$$

每个 Transformer Decoder Layer 仅包含 1 组 Attention（`qkv_proj → o_proj`）和 1 组 MLP（`gate_up_proj → down_proj`），因此无论模型有多少头或隐藏维度多大，**每层严格只需 2 次 AllReduce**。若底层采用 Ring-AllReduce，单次通信每卡发送字节数为 $2 \cdot \frac{P-1}{P} \cdot T \cdot H \cdot \text{sizeof}(\text{dtype})$。

</div>

### 1.1 `LinearBase` 与 `weight_loader` 参数挂载模式

打开 `nanovllm/layers/linear.py`（第 7–52 行），最精巧的设计出现在第 26 行和第 29 行：

```python
def divide(numerator, denominator):
    assert numerator % denominator == 0
    return numerator // denominator


class LinearBase(nn.Module):

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        super().__init__()
        self.tp_dim = tp_dim
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
```

<div markdown="1" class="intuition-box">
<strong>为什么要把 <code>weight_loader</code> 直接挂在 <code>nn.Parameter</code> 对象上？</strong><br>
PyTorch 的 <code>model.get_parameter(param_name)</code> 根据 checkpoint 中的键名（如 <code>model.layers.0.self_attn.qkv_proj.weight</code>）只能直接拿到 <code>nn.Parameter</code>，而拿不到它所属的 <code>nn.Module</code>。把绑定方法 <code>self.weight_loader</code> 直接设为 <code>param.weight_loader</code> 属性，意味着<strong>每个参数自身携带了“如何从完整权重中切出本 Rank 分片”的元逻辑</strong>。通用加载器 <code>loader.py</code> 无需写任何 <code>isinstance(module, QKVParallelLinear)</code> 分支，只需 <code>getattr(param, "weight_loader")</code> 即可多态分发——这正是从 vLLM 继承而来的核心解耦范式。
</div>

最基础的子类 `ReplicatedLinear`（第 37–51 行）不切分权重（`tp_dim=None`），直接全量拷贝并执行 `F.linear(x, self.weight, self.bias)`，用于那些输出维度较小或必须在每卡保留全量的线性层。

### 1.2 `ColumnParallelLinear`、`MergedColumnParallelLinear` 与 `QKVParallelLinear`

这三个类构成了列并行家族，全部将 `tp_dim` 设为 `0`（沿 `weight` 的行维度 / 输出特征维度切分）：

```python
class ColumnParallelLinear(LinearBase):

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)
```

在普通 `ColumnParallelLinear` 之上，推理引擎为了消除小矩阵乘法带来的 Kernel Launch 开销并提升 Tensor Core 利用率，将**共享同一输入 `x` 的多个列并行投影融合成单个大 GEMM**：

#### `MergedColumnParallelLinear`（第 76–93 行）

用于 SwiGLU MLP，把 `gate_proj` 与 `up_proj` 合并为一个权重矩阵 `gate_up_proj`，其 `output_sizes = [intermediate_size, intermediate_size]`，单卡权重形状为 `[2 * intermediate_size // tp_size, hidden_size]`：

```python
class MergedColumnParallelLinear(ColumnParallelLinear):

    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = False):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)
```

注意第 89–93 行的内存布局细节：**并不是先把完整的 `gate` 和 `up` 拼起来再切分**，而是把 `gate` 切分后的第 `tp_rank` 块放入前半段（`loaded_shard_id=0`，`shard_offset=0`），把 `up` 切分后的第 `tp_rank` 块放入后半段（`loaded_shard_id=1`，`shard_offset=intermediate_size // tp_size`）。这样每张卡的输出天然是 `[gate_r || up_r]` 对齐排布，紧接着的 `SiluAndMul` 只需 `chunk(2, -1)` 就能精准配对做逐元素乘法 `silu(gate_r) * up_r`！若错用整体切分，Rank 0 将全拿到 `gate`、Rank 1 全拿到 `up`，数学结果彻底错误。

#### `QKVParallelLinear`（第 96–128 行）

用于 GQA（Grouped-Query Attention），把 `q_proj`、`k_proj`、`v_proj` 融合成单次 `qkv_proj` GEMM：

```python
class QKVParallelLinear(ColumnParallelLinear):

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)
```

以 **Qwen3-8B**（`hidden_size=4096, total_num_heads=32, total_num_kv_heads=8, head_dim=128`）在 `TP=4` 为例：每张卡持有 `num_heads=8` 个 Q 头与 `num_kv_heads=2` 个 KV 头，单卡 `qkv_proj.weight` 形状为 `[(8 + 2*2) * 128, 4096] = [1536, 4096]`。每张卡内部连续存放 `[Q_r (1024) | K_r (256) | V_r (256)]`，与 GQA 组映射（每 4 个 Q 头对应 1 个 KV 头）保持严格对齐。同时，`divide(total_num_kv_heads, tp_size)` 也隐式约束了 `nano-vllm` 中 `tp_size <= total_num_kv_heads`（即无法在不复制 KV 头的情况下对 8 KV 头模型开 TP=16）。

### 1.3 `RowParallelLinear`：1D Bias 防护与 Rank 0 偏置陷阱

紧接在 `o_proj` 和 `down_proj` 位置的是 `RowParallelLinear`（第 131–156 行），它将 `tp_dim` 设为 `1`（切分输入维度）：

```python
class RowParallelLinear(LinearBase):

    def __init__(self, input_size: int, output_size: int, bias: bool = False):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        if param_data.ndim == 1:
            param_data.copy_(loaded_weight)
            return
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
```

这里暗藏两处极易写错的工程细节：
- **为什么 `weight_loader` 第 144 行必须判断 `if param_data.ndim == 1`？** 因为 `LinearBase.__init__` 把 `self.bias.weight_loader` 也绑定到了同一个 `self.weight_loader`。当 `bias=True` 时，`bias` 是一维张量 `[output_size]`，它在输出维度上并不切分；如果缺少 `ndim == 1` 早退分支，下一行 `param_data.size(self.tp_dim)`（即 `size(1)`）会直接抛出 `IndexError: Dimension out of range`。
- **为什么 `forward` 第 153 行只允许 `self.tp_rank == 0` 加 `self.bias`？** 因为第 155 行紧接着要对所有 Rank 的 `y` 做 `dist.all_reduce(y)`（默认归约算子为 `ReduceOp.SUM`）。若每张卡都加上 `self.bias`，AllReduce 之后输出就变成 $\sum_{r=0}^{P-1} Z_r W_{2,r}^T + P \cdot b$，偏置被错误放大了 $P$ 倍！只在 Rank 0 上加一次 `bias`，其他 Rank 传 `None`，AllReduce 求和后恰好得到 $\sum_r Z_r W_{2,r}^T + b$，且零额外通信。

拖动下方滑块，观察 Qwen3-8B 在不同 `tp_size` 下各线性层权重的精确形状与通信次数变化：

<div class="interactive-widget" data-widget="nv-tp-sharding"></div>

---

## <span class="step-badge">Step 2</span> 词表并行 Embedding 与 LM Head（`layers/embed_head.py`）

现代大模型的词表非常庞大——Qwen3 的 `vocab_size = 151,936`，配合 `hidden_size = 4096`（BF16），仅单个词嵌入矩阵就占 $151936 \times 4096 \times 2 \approx 1.24\,\text{GB}$。如果每张卡都完整复制 `embed_tokens` 和 `lm_head`，会白白吞噬大量可用于 KV Cache 的宝贵显存。`nanovllm/layers/embed_head.py`（66 行）用词表并行（Vocabulary Parallelism）解决这一问题。

### 2.1 `VocabParallelEmbedding`：越界索引清零与全归约

```python
class VocabParallelEmbedding(nn.Module):

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        assert num_embeddings % self.tp_size == 0
        self.num_embeddings = num_embeddings
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        self.weight.weight_loader = self.weight_loader

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(0)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            x = mask * (x - self.vocab_start_idx)
        y = F.embedding(x, self.weight)
        if self.tp_size > 1:
            y = mask.unsqueeze(1) * y
            dist.all_reduce(y)
        return y
```

逐行追踪 `forward` 中 `tp_size > 1` 时的三次变换（设本卡负责词表半开区间 $[V_{\text{start}}, V_{\text{end}})$）：
1. **区间掩码与局部偏移（第 36–37 行）**：对任意输入 Token ID $t$，若 $t \in [V_{\text{start}}, V_{\text{end}})$，`mask` 为 `True`（即 `1`），映射为合法局部下标 $t - V_{\text{start}}$；若 $t$ 属于其他 Rank，`mask` 为 `False`（`0`），`mask * (x - vocab_start_idx)` 把它强行钳位成合法索引 **`0`**！**如果删掉第 37 行的 `mask *`**，负下标或大于 `num_embeddings_per_partition` 的下标会立刻在 `F.embedding` 的 CUDA Kernel 中触发 `device-side assert` 越界崩溃。
2. **输出归零（第 40 行）**：由于不属于本卡的 Token 刚刚被映射到了下标 `0`，它们查表拿到的是本卡的第 0 行词向量（脏数据）。`y = mask.unsqueeze(1) * y` 将所有非本卡 Token 的输出整行置零。
3. **跨卡求和（第 41 行）**：对于每一个输入 Token，全局 $P$ 张卡中**有且仅有 1 张卡**的对应行非零，其余 $P-1$ 张卡均为全零向量。执行 `dist.all_reduce(y)` 后，所有 Rank 都得到了完整且一致的隐状态 `[T, H]`。

### 2.2 `ParallelLMHead`：Prefill 末位切片与单向 Gather

`ParallelLMHead` 直接继承自 `VocabParallelEmbedding`（第 45–66 行），从而白嫖了完全相同的权重分片形状 `[V/P, H]` 与 `weight_loader`：

```python
class ParallelLMHead(VocabParallelEmbedding):

    def __init__(self, num_embeddings: int, embedding_dim: int, bias: bool = False):
        assert not bias
        super().__init__(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor):
        context = get_context()
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        logits = F.linear(x, self.weight)
        if self.tp_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            dist.gather(logits, all_logits, 0)
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        return logits
```

这里有两项对吞吐量与显存极其关键的优化：
- **Prefill 末位 Token 切片（第 58–60 行）**：假设一个 Prefill Batch 包含 $B=8$ 条序列、每条 2048 个新 Token，总 Token 数 $T = 16384$。在变长打包格式下，`cu_seqlens_q = [0, 2048, 4096, ..., 16384]`，每条序列只有最后一个 Token 的隐状态需要预测下一个生成的词，其索引恰好是 `cu_seqlens_q[1:] - 1`。如果直接对全量 `x: [16384, 4096]` 做 `F.linear(x, self.weight)`，不仅会产生 $16384 \times 151936 \times 2 \approx 4.98\,\text{GB}$ 的瞬时 Logits 显存峰值（极易 OOM），还会多做 $2048\times$ 的无用 GEMM 计算！切片后 `x` 骤缩为 `[8, 4096]`，显存降至 $2.4\,\text{MB}$。
- **为什么用 `dist.gather(..., dst=0)` 而不是 `dist.all_gather`？（第 62–65 行）**：回看 `ModelRunner.run()`（`model_runner.py` 第 216–218 行），只有 `rank == 0` 负责准备 `temperatures` 并调用 `self.sampler(logits, temperatures)`，其余 Rank 直接返回 `None`。因此把各卡的局部 logits `[B, V/P]` 单向汇聚到 Rank 0 再沿最后一维 `torch.cat` 拼接为 `[B, V]`，既省去了非 Rank 0 上 `all_logits` 的显存分配，也避免了 AllGather 的多播流量。

---

## <span class="step-badge">Step 3</span> 编译融合逐元素算子与 Gumbel-Max 采样

在 Decode 阶段，除 GEMM 与 Attention 外，大量看似不起眼的逐元素（Memory-Bound）算子——RMSNorm、残差加法、RoPE、SwiGLU、Softmax 采样——如果用原生 PyTorch Eager 模式逐条执行，每次都会把完整激活张量写回 HBM 再重新读出，造成严重的带宽浪费和 Kernel Launch 延迟。`nano-vllm` 没有手写一长串 CUDA C++，而是利用 PyTorch 2 的 **`@torch.compile`（TorchInductor）** 在几十行极简 Python 内自动生成融合的 Triton 内核。

### 3.1 `RMSNorm`：FP32 归约与残差加法融合（`layers/layernorm.py`）

```python
class RMSNorm(nn.Module):

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x

    @torch.compile
    def add_rms_forward(
        self, x: torch.Tensor, residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
```

两个设计要点值得细品：
1. **全程 FP32 累加精度保护**：BF16 仅有 7 位尾数（FP16 最大值仅 65504），直接对激活值求 `x.pow(2).mean()` 极易溢出或丢失小方差精度；`x = x.float()` 及 `x.float().add_(residual.float())` 在寄存器内提升至 FP32 完成残差相加、平方均值与 `torch.rsqrt(var + self.eps)`，最后才降回 `orig_dtype` 并乘以缩放参数 `self.weight`。
2. **`add_rms_forward` 消除一次完整 HBM 读写**：在常规实现中，`residual = residual + x` 和 `x = rms_norm(residual)` 是两个独立 Kernel，需要写回并重读一次 `[T, H]` 张量。融合后，TorchInductor 把加法、更新后的 `residual` 写回、以及归一化后的 `x` 写回合并进**同一个 Triton Kernel**，数据在 SRAM 寄存器内一次性流过。这也是为什么 `forward` 在传入 `residual` 时返回 `(x, residual)` 二元组。

### 3.2 `RotaryEmbedding`：预计算缓存与半切分旋转（`layers/rotary_embedding.py`）

```python
def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(self, head_size: int, rotary_dim: int, max_position_embeddings: int, base: float) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(head_size: int, rotary_dim: int, max_position: int, base: float):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
```

拆解四处精确细节：
- **NeoX / Llama 风格半切分旋转**：对每个注意力头维度 $d$，频率向量 $\theta_j = \text{base}^{-2j/d}$（$j = 0, \dots, d/2 - 1$），位置 $m$ 的旋转矩阵作用在前后两半向量 $(x_1, x_2) = (x_{:d/2}, x_{d/2:})$ 上：$y_1 = x_1 \cos(m\theta) - x_2 \sin(m\theta)$，$y_2 = x_2 \cos(m\theta) + x_1 \sin(m\theta)$，同样在 `x.float()` 下计算再转回原精度。
- **`.unsqueeze_(1)` 维度广播**：`cache` 形状为 `[max_position_embeddings, 1, head_size]`。索引 `self.cos_sin_cache[positions]` 后得到 `[T, 1, head_size]`，`chunk(2, dim=-1)` 得到 `cos, sin: [T, 1, head_size/2]`，正好与 `query: [T, num_heads, head_size]` 和 `key: [T, num_kv_heads, head_size]` 沿头数维度自动广播！
- **`persistent=False`**：`cos_sin_cache` 是按配置确定性生成的常量表，不存入也不存在于 HuggingFace `.safetensors` 权重文件中。
- **`@lru_cache(1)` 跨层复用**：Qwen3 有 28–64 层 DecoderLayer，所有层共享同一套 `head_size / max_position / base`。`get_rope` 的缓存确保整张显卡上只分配 **1 份** `cos_sin_cache` 显存（例如 `max_pos=131072, head_dim=128` 约 $64\,\text{MB}$），否则 36 层会重复浪费 $2.3\,\text{GB}$！

### 3.3 `SiluAndMul`：无缝衔接融合门控投影（`layers/activation.py`）

整个文件仅 11 行：

```python
class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
```

回顾 Step 1.2：`MergedColumnParallelLinear` 已经把本卡的 `gate_proj` 输出和 `up_proj` 输出分别排列在输入张量 `x: [T, 2 * intermediate_size // tp_size]` 的前半段和后半段。`x.chunk(2, -1)` 零拷贝切分出视图 `x`（gate）与 `y`（up），`@torch.compile` 将 $\text{SiLU}(x) \odot y = \frac{x}{1 + e^{-x}} \odot y$ 编译为单个逐元素融合内核，输出形状 `[T, intermediate_size // tp_size]`，直接送入 `RowParallelLinear`（`down_proj`）。

### 3.4 `Sampler`：12 行代码的 Gumbel-Max / 指数竞争采样（`layers/sampler.py`）

```python
class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
```

这 3 行执行代码是整套代码库中数学密度最高的一段。为什么不直接调用 `torch.multinomial(probs, num_samples=1)`，而是对每个概率除以独立的标准指数随机变量 $E_i \sim \text{Exp}(1)$ 再取 `argmax`？

<div markdown="1" class="formula-card">

### 数学证明：$\arg\max_i (p_i / E_i)$ 严格服从 $\text{Categorical}(p)$

设词表大小为 $V$，Softmax 输出离散概率分布 $p = (p_1, \dots, p_V)$，满足 $p_i > 0$ 且 $\sum_{i=1}^V p_i = 1$。对每个词独立采样 $E_1, \dots, E_V \stackrel{\text{i.i.d.}}{\sim} \text{Exp}(1)$，其概率密度函数为 $f_E(e) = e^{-e}\ (e > 0)$，生存函数（右尾概率）为 $P(E_i > u) = e^{-u}$。

**等价形式转换**：令 $Z_i = E_i / p_i$。因为 $p_i > 0, E_i > 0$，最大化 $p_i / E_i$ 严格等价于最小化 $Z_i = E_i / p_i$（也等价于经典的 Gumbel-Max 形式 $\arg\max_i (\log p_i + G_i)$，其中 $G_i = -\log E_i \sim \text{Gumbel}(0, 1)$）。

先求 $Z_i$ 的分布：对任意 $t > 0$，

$$
P(Z_i > t) = P\left(\frac{E_i}{p_i} > t\right) = P(E_i > p_i t) = e^{-p_i t}
$$

即 $Z_i \sim \text{Exp}(p_i)$（速率参数 $\lambda_i = p_i$），密度函数为 $f_{Z_i}(t) = p_i e^{-p_i t}$。由于 $Z_1, \dots, Z_V$ 相互独立，计算第 $k$ 个词胜出（成为唯一最小值）的概率：

$$
\begin{aligned}
P\left(\arg\max_{1 \le i \le V} \frac{p_i}{E_i} = k\right)
&= P\left(Z_k < \min_{j \neq k} Z_j\right) \\
&= \int_0^{\infty} f_{Z_k}(t) \prod_{j \neq k} P(Z_j > t)\,dt \\
&= \int_0^{\infty} p_k e^{-p_k t} \left(\prod_{j \neq k} e^{-p_j t}\right) dt \\
&= p_k \int_0^{\infty} \exp\left(-\left(\sum_{j=1}^V p_j\right) t\right) dt \\
&= p_k \int_0^{\infty} e^{-t}\,dt = p_k
\end{aligned}
$$

**工程意义**：
1. **避免 CDF 前缀和与二分查找**：`torch.multinomial` 需要先算前缀和（Prefix Sum）再做二分搜索，且历史上某些分支会隐式校验非法概率导致 CPU-GPU 同步；而指数竞争采样仅由纯逐元素操作（`softmax` → `exponential_` → `clamp_min_` → `div_`）加一次归约 `argmax` 构成，可被 `@torch.compile` 深度融合，全程零主机同步、完美兼容 CUDA Graph。
2. **数值安全护栏 `.clamp_min_(1e-10)`**：FP32 下的 `.exponential_(1)` 极小概率会抽到下溢的 `0.0`，直接做 `probs / 0.0` 会产生 `inf` 甚至 `0 / 0 = nan`；下界截断到 $10^{-10}$ 既杜绝了除零异常，又几乎不改变分布。

</div>

---

## <span class="step-badge">Step 4</span> Qwen3 完整模型装配（`models/qwen3.py`）与流式权重加载器（`utils/loader.py`）

将前面所有算子拼装起来，就构成了完整的 `Qwen3ForCausalLM`（`nanovllm/models/qwen3.py`，216 行）。我们按数据流自底向上审视三个最具代表性的架构细节。

### 4.1 `Qwen3Attention`：Qwen3 标志性的 Per-Head QK-Norm

相比 Llama / Qwen2，Qwen3 架构在 Attention 内部引入了 **QK-Norm**（对每个 Query 头和 Key 头在 `head_dim` 维度单独施加 RMSNorm，位于 RoPE 旋转**之前**），用以抑制深层长上下文训练中的注意力 Logits 尖峰：

```python
class Qwen3Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, max_position=4096*32,
                 head_dim=None, rms_norm_eps=1e-06, qkv_bias=False,
                 rope_theta=10000, rope_scaling=None) -> None:
        ...
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias

        self.qkv_proj = QKVParallelLinear(hidden_size, self.head_dim, self.total_num_heads,
                                          self.total_num_kv_heads, bias=qkv_bias)
        self.o_proj = RowParallelLinear(self.total_num_heads * self.head_dim, hidden_size, bias=False)
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(self.head_dim, rotary_dim=self.head_dim,
                                   max_position=max_position, base=rope_theta)
        self.attn = Attention(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads)
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output
```

阅读第 36–88 行时的三个关键点：
1. **显式 `head_dim` 与解耦**：在 Qwen3-0.6B（`hidden_size=1024, num_heads=16` 但 `head_dim=128`）等模型中，`num_heads * head_dim != hidden_size`！因此第 36 行必须优先读取 `config.head_dim`，且 `o_proj` 的输入维度必须是 `self.total_num_heads * self.head_dim`（第 50 行），而非 `hidden_size`。
2. **`q_norm` / `k_norm` 的作用域与顺序**：`q` 和 `k` 先被 `view` 成 3D 张量 `[T, num_heads, head_dim]` 和 `[T, num_kv_heads, head_dim]`，`RMSNorm(self.head_dim)` 沿最后一维 `dim=-1` 对**每个头独立归一化**（所有头共享长度为 `head_dim` 的 `weight`），**必须发生在 `rotary_emb` 之前**——因为 RoPE 是正交旋转变换，但 `q_norm.weight` 是各向异性缩放向量，二者不可交换！另外，`if not self.qkv_bias:` 这一条件判断巧妙兼容了 Qwen3（无 QKV bias、有 QK-Norm）与 Qwen2（有 QKV bias、无 QK-Norm）。
3. **单卡维度对齐**：`qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)` 使用的是**本卡局部尺寸**（`num_heads * head_dim` 与 `num_kv_heads * head_dim`），与 `QKVParallelLinear` 加载的布局 `[Q_r | K_r | V_r]` 严丝合缝。

紧接其后的 `Qwen3MLP`（第 91–117 行）则是列并行融合到行并行的教科书级组合：

```python
class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(hidden_size, [intermediate_size] * 2, bias=False)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False)
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x
```

`gate_up_proj` 一次 GEMM 产出 `[T, 2 * intermediate_size // tp_size]`，经 `SiluAndMul` 原地折半为 `[T, intermediate_size // tp_size]`，最后由 `down_proj`（`RowParallelLinear`）乘以本卡权重分片并执行该层第 2 次 `dist.all_reduce`，恢复全卡一致的 `[T, hidden_size]`。

### 4.2 `Qwen3DecoderLayer` 与 `Qwen3Model`：跨层传递 `(hidden_states, residual)` 元组

为了把每一层的残差加法彻底融入下一个 `RMSNorm`，`Qwen3DecoderLayer`（第 120–159 行）与 `Qwen3Model`（第 162–183 行）采用了一种“延迟加法”数据流：

```python
class Qwen3DecoderLayer(nn.Module):
    ...
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):
    ...
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states
```

沿着时间轴追踪第 $\ell$ 层（$\ell = 0, \dots, L-1$）：
- **第 0 层入口**：`residual is None`，调用单参数 `rms_forward(hidden_states)`，同时把原始词嵌入保存为 `residual`（未做任何多余加法）。
- **层内 Attention → MLP 过渡**：`self_attn` 输出尚未加回残差，直接把 `(attn_out, residual)` 喂给 `post_attention_layernorm`，触发 `add_rms_forward` 融合内核——既算出了 `residual_new = residual + attn_out`，又算出了归一化后的 MLP 输入！
- **第 $\ell$ 层 MLP → 第 $\ell+1$ 层入口**：第 $\ell$ 层返回 `(mlp_out, residual_new)`，不单独执行 `residual + mlp_out`；而是留给第 $\ell+1$ 层的 `input_layernorm(mlp_out, residual_new)` 一次性融合完成！
- **最终出口（第 182 行）**：最后一层 $L-1$ 返回的 `(mlp_out, residual)` 尚未相加，恰好由模型末尾的 `self.norm(hidden_states, residual)` 完成最后一次 `add_rms_forward` 收尾，丢弃多余的 `residual` 返回最终 `hidden_states`。

整个 $L$ 层 Transformer 从头到尾**零独立的残差加法 Kernel**，总共节省了 $2L$ 次全量 HBM 读写往返。

### 4.3 `Qwen3ForCausalLM` 的权重打包映射与 `utils/loader.py` 流式加载

HuggingFace 发布的 Qwen3 `.safetensors` 权重文件是按未融合名称存储的（`q_proj.weight`、`k_proj.weight`、`v_proj.weight`、`gate_proj.weight`、`up_proj.weight`），而 `Qwen3ForCausalLM` 中对应的融合模块名为 `qkv_proj` 与 `gate_up_proj`。两者之间的桥梁正是 `packed_modules_mapping`（`models/qwen3.py` 第 186–204 行）与 `load_model`（`utils/loader.py` 第 1–28 行）：

```python
# nanovllm/models/qwen3.py
class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config: Qwen3Config) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
```

```python
# nanovllm/utils/loader.py
def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
```

这段仅 28 行的 `loader.py` 蕴含了三个关键系统设计：
1. **基于 `mmap` 的按张量流式加载（避免双倍 RAM/VRAM 峰值）**：`ModelRunner.__init__` 在实例化 `Qwen3ForCausalLM` 前执行了 `torch.set_default_device("cuda")` 与 `torch.set_default_dtype(hf_config.dtype)`，因此 GPU 上只分配了分片后的空参数张量（`torch.empty`）。随后 `safe_open(file, "pt", "cpu")` 通过内存映射打开 `.safetensors` 文件，每次循环仅用 `f.get_tensor(weight_name)` 在 CPU 侧提取**单个权重张量**，立即调用 `weight_loader` 切片后跨 PCIe 拷贝到本卡 GPU 的 `param.data` 分片中，循环迭代后该 CPU 临时张量立即释放。GPU 显存从未持有过完整未切分的模型副本！
2. **Python `for ... else` 精准分流**：
   - 若 `weight_name` 命中 `packed_modules_mapping`（例如 `model.layers.3.self_attn.k_proj.weight` 命中 `"k_proj"`），替换得到 `param_name = "model.layers.3.self_attn.qkv_proj.weight"`，拿到参数后以 3 参数签名 `weight_loader(param, tensor, "k")` 精准写入 `QKVParallelLinear` 的 K 分片偏移区，并 `break` 跳过 `else`。
   - 若未命中任何打包规则（如 `embed_tokens.weight`、`o_proj.weight`、`down_proj.weight`、`q_norm.weight`、`input_layernorm.weight`），进入 `else` 分支：对于 TP 算子，调用其挂载的 2 参数 `weight_loader` 完成切片拷贝；对于未挂载 `weight_loader` 的非并行参数（如 `RMSNorm.weight`），回退到 `default_weight_loader` 做全量拷贝。
3. **`tie_word_embeddings` 零冗余联动**：以 Qwen3-0.6B/1.7B/4B 为例，`config.tie_word_embeddings = True`，其 `.safetensors` 文件中**并不包含 `lm_head.weight`**。由于 `Qwen3ForCausalLM.__init__` 第 203 行已把 `self.lm_head.weight.data` 指向 `self.model.embed_tokens.weight.data` 的同一块 TP 分片显存，当 `loader.py` 把 `model.embed_tokens.weight` 分片写入显存时，`lm_head.weight` 自动就绪，且不额外占用 1 字节 HBM！

---

## <span class="step-badge">Step 5</span> vLLM V1 生产级延伸对比

`nano-vllm` 用 `@torch.compile` 和纯 FP16/BF16 `F.linear` 展现了最清晰的推理架构骨架；而在生产级 `vllm`（V1 引擎）中，为了压榨 Hopper/Blackwell Tensor Core 极限性能、支持 FP8/INT4 量化与多模型生态，算子层、采样层与权重加载层做了大幅工程演进。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <div class="compare-card-title">Nano-vLLM（教学极简实现）</div>
    <ul>
      <li><strong>融合算子</strong>：依赖 <code>@torch.compile</code> 自动生成 Triton 内核（<code>layernorm.py</code> / <code>rotary_embedding.py</code> / <code>activation.py</code>）。</li>
      <li><strong>Qwen3 QK-Norm + RoPE</strong>：拆分为 <code>q_norm</code>、<code>k_norm</code> 与 <code>rotary_emb</code> 三个独立调用。</li>
      <li><strong>VocabParallelEmbedding</strong>：4 条独立 PyTorch 算子（mask、shift、embedding、zero-mask）加 AllReduce。</li>
      <li><strong>Linear 与量化</strong>：仅支持未量化的 <code>F.linear</code>（FP16/BF16），无量化解耦抽象。</li>
      <li><strong>采样器</strong>：12 行温度缩放 + Gumbel-Max，不支持 Top-k/Top-p、惩罚项与 Logprobs。</li>
      <li><strong>权重加载</strong>：28 行 <code>load_model</code>，仅支持单一目录 <code>.safetensors</code> 与静态 <code>packed_modules_mapping</code>。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <div class="compare-card-title">vLLM V1（生产级源码架构）</div>
    <ul>
      <li><strong>自定义 CUDA/C++ 算子</strong>（<code>vllm/_custom_ops.py</code>）：手写 Warp 级归约内核 <code>rms_norm</code>、<code>fused_add_rms_norm</code>（batch-invariant）、<code>rotary_embedding</code>（支持 <code>is_neox</code> 切换 NeoX/GPT-J 布局）。</li>
      <li><strong>极致 QK-Norm + RoPE 融合</strong>：<code>vllm._custom_ops.fused_qk_norm_rope</code> 直接在 <code>qkv</code> 张量上原地单 Kernel 完成逐头 Q/K RMSNorm + RoPE！</li>
      <li><strong>词表并行单核融合</strong>：<code>vllm._custom_ops.vocab_parallel_embedding</code> 把区间掩码、偏移、查表、置零与 LoRA added-vocab padding 融进 1 个 CUDA Kernel。</li>
      <li><strong>激活与在线量化融合</strong>：<code>vllm._custom_ops.silu_and_mul_per_block_quant</code> 将 SwiGLU 与 FP8/INT8 分块量化融合，直接输出量化激活与 scale。</li>
      <li><strong>采样后端矩阵</strong>（<code>vllm/v1/sample/ops/topk_topp_sampler.py</code>）：支持 FlashInfer / Triton（<code>apply_top_k_top_p_triton</code>）融合 Top-k/Top-p、每请求独立 RNG、Speculative Decode 多行过滤及 <code>PROCESSED_LOGPROBS_MODES</code>。</li>
      <li><strong>量化线性层与自动加载</strong>：以 <code>QuantizeMethodBase</code>（<code>create_weights</code> / <code>process_weights_after_loading</code> / <code>apply</code>）解耦 TP 拓扑与底层内核（如 <code>cutlass_scaled_mm</code> FP8/FP4、<code>awq_gemm</code>、<code>gptq_marlin_repack</code>），配合 <code>AutoWeightsLoader</code> 统一处理权重重映射、跳过键、多格式加载与前缀剥离。</li>
    </ul>
  </div>
</div>

<div markdown="1" class="takeaway">
<strong>核心洞察：</strong><code>nano-vllm</code> 与生产级 <code>vLLM V1</code> 在<strong>张量并行通信拓扑</strong>（<code>ColumnParallel</code> / <code>MergedColumnParallel</code> / <code>QKVParallel</code> → <code>RowParallel</code>、<code>VocabParallelEmbedding</code> → <code>ParallelLMHead</code>）以及<strong><code>param.weight_loader</code> 多态加载协议</strong>上高度同构。vLLM V1 真正拉开的工程纵深在于两件事：一是通过 <code>vllm/_custom_ops.py</code> 将多步逐元素操作进一步焊死为原地单 Kernel（如 <code>fused_qk_norm_rope</code>、<code>silu_and_mul_per_block_quant</code>）以消除带宽墙与小图开销；二是通过 <code>QuantizeMethodBase</code> 与 <code>AutoWeightsLoader</code> 把“分布式切分”与“低比特数值格式 / 权重重排（repack）”彻底正交解耦。
</div>

---

## 工程与数学自测思考题

{% details 思考题 1：如果把 `RowParallelLinear.forward` 中的 `self.bias if self.tp_rank == 0 else None` 改成所有 Rank 都传入 `self.bias`，会发生什么？如何在不判断 `tp_rank == 0` 的情况下得到正确结果？ %}
**错误现象**：设张量并行度为 $P$（`tp_size = P`），每个 Rank 都会计算 $y_r = x_r W_r^T + b$。随后 `dist.all_reduce(y)` 对所有 Rank 求和，得到：

$$
y = \sum_{r=0}^{P-1} (x_r W_r^T + b) = \sum_{r=0}^{P-1} x_r W_r^T + P \cdot b
$$

偏置项被放大了 $P$ 倍，且模型不会报错崩溃，只会静默输出乱码或精度严重崩塌（极难排查）。

**替代实现方案**：
1. **AllReduce 之后再加 bias**：先执行 `y = F.linear(x, self.weight, None)` → `dist.all_reduce(y)` → `if self.bias is not None: y = y + self.bias`。缺点是在 Decode 阶段多发射一次逐元素 `add` Kernel（增加 HBM 读写），而放在 Rank 0 的 `F.linear`（cuBLAS GEMM epilogue）里可以直接融合进矩阵乘的写回阶段，零额外显存往返。
2. **加载时把 bias 除以 $P$**（`param.data.copy_(loaded_weight / self.tp_size)`）：数学上求和等于 $b$，但在 BF16/FP16 下先除后加会引入额外的舍入误差，不如 Rank 0 单次融合精度高。
{% enddetails %}

{% details 思考题 2：在 `MergedColumnParallelLinear.weight_loader` 中，如果有人把 `gate_proj` 和 `up_proj` 拼接后的大矩阵按 `tp_size` 连续切分（即 Rank 0 拿全部 `gate_proj`，Rank 1 拿全部 `up_proj`，以 `TP=2` 为例），下游哪个算子会出错？为什么？ %}
下游的 **`SiluAndMul`（以及再下游的 `down_proj`）** 会彻底出错！

设 `intermediate_size = D`，`TP = 2`。正确做法是：
- Rank 0 持有 `[gate[0 : D/2] || up[0 : D/2]]` → `SiluAndMul` 计算 $\text{SiLU}(\text{gate}_{0:D/2}) \odot \text{up}_{0:D/2}$ → 乘以 `down_proj` 的前 $D/2$ 列。
- Rank 1 持有 `[gate[D/2 : D] || up[D/2 : D]]` → `SiluAndMul` 计算 $\text{SiLU}(\text{gate}_{D/2:D}) \odot \text{up}_{D/2:D}$ → 乘以 `down_proj` 的后 $D/2$ 列。

如果错按拼接后整体切分：
- Rank 0 拿到完整的 `gate[0 : D]`，送进 `SiluAndMul` 后 `chunk(2, -1)` 会把 `gate` 的前半段和后半段拿来相乘：$\text{SiLU}(\text{gate}_{0:D/2}) \odot \text{gate}_{D/2:D}$！
- Rank 1 拿到完整的 `up[0 : D]`，`SiluAndMul` 会算出 $\text{SiLU}(\text{up}_{0:D/2}) \odot \text{up}_{D/2:D}$！

这正是 `MergedColumnParallelLinear.weight_loader` 必须先对每个独立投影 `loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]`、再按 `shard_offset = sum(output_sizes[:loaded_shard_id]) // tp_size` 交错写入的根本原因。
{% enddetails %}

{% details 思考题 3：`ParallelLMHead.forward` 仅在 `context.is_prefill` 时对 `x` 做 `last_indices = context.cu_seqlens_q[1:] - 1` 切片，而在 Decode 阶段不做切片；如果未来要为 `nano-vllm` 扩展 Speculative Decoding 或 Chunked Prefill，这两行代码分别会遇到什么问题？ %}
1. **Chunked Prefill 场景**：当一条长 Prompt 被拆成多个 Chunk 分批 Prefill 时，非最后一个 Chunk 的末尾 Token **并不需要**生成新词（它的下一个 Token 已经在 Prompt 里了），只有完成了整个 Prompt 最后一个 Chunk 的序列才需要采样。此外，在 Mixed Batch（同时包含 Prefill Chunk 与 Decode Token）中，`context.is_prefill` 不再是全局二元布尔值，需要像 vLLM V1 那样由调度器显式传入 `logits_indices`（需要计算 Logits 的 Token 下标列表），取代简单的 `cu_seqlens_q[1:] - 1`。
2. **Speculative Decoding（投机解码）验证阶段**：每条请求一次要验证 $1 + K$ 个 Token（原始 Token 加 $K$ 个草稿 Token），这 $1 + K$ 个位置**全部都需要计算 Logits** 并送入拒绝采样器。如果仍只取每条序列的最后 1 个 Token，就无法校验前 $K$ 个草稿 Token 的接受概率。
{% enddetails %}

{% details 思考题 4：`Sampler.forward` 使用 `logits.float().div_(temperatures.unsqueeze(dim=1))`，如果用户传入 `temperature = 0.0`（Greedy Decoding 贪心解码），`nano-vllm` 会发生什么？应如何修改源码支持精确的 Greedy Decoding？ %}
在 `nano-vllm` 当前实现中，若 `temperature = 0.0`：
1. `logits.float().div_(0.0)` 会产生 `+inf` / `-inf`（若某项恰好为 `0.0` 还会产生 `NaN`）；
2. `torch.softmax` 遇到 `+inf` 或 `NaN` 后输出全 `NaN`（因为 $\infty / \infty = \text{NaN}$）；
3. `argmax` 遇到全 `NaN` 时在 PyTorch 中往往退化返回索引 `0`（完全错误！）。因此 `nano-vllm` 在 `SamplingParams` 中约束了 `temperature > 1e-10`。

**工程修复方案**（兼容混合 Batch，即同一批次中部分请求 `T=0`、部分请求 `T>0`，且不引入 CPU-GPU 同步）：
```python
@torch.compile
def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
    greedy_tokens = logits.argmax(dim=-1)
    safe_temps = temperatures.clamp_min(1e-6).unsqueeze(dim=1)
    probs = torch.softmax(logits.float() / safe_temps, dim=-1)
    sample_tokens = probs.div_(
        torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
    ).argmax(dim=-1)
    return torch.where(temperatures == 0, greedy_tokens, sample_tokens)
```
注意不要对原始 `logits` 做原地 `div_`，或者先计算 `greedy_tokens = logits.argmax(dim=-1)`，再用 `torch.where(temperatures == 0, greedy_tokens, sample_tokens)` 无分支选择。全程保持纯 GPU 张量操作，依旧零主机同步且完全兼容 CUDA Graph。
{% enddetails %}
