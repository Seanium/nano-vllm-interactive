---
title: 请求抽象与引擎主循环：Sequence、Config 与 LLMEngine
---

在现代 LLM 推理引擎中，**控制面（Control Plane）**决定了系统如何描述静态资源约束、如何追踪每个请求的逻辑状态与物理显存页表，以及如何把 CPU 调度循环与多卡 GPU 计算进程编排在一起。Nano-vLLM 仅用 **4 个文件、共 209 行代码**就搭建出了完整的控制面骨架，且与生产级 vLLM V1 保持着清晰的一一对应关系。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">nanovllm/config.py（25 行）</div>
    <p>定义引擎全局配置契约 <code>Config</code>，在 <code>__post_init__</code> 中自动加载 HuggingFace <code>AutoConfig</code> 并校验块对齐与上下文上限。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">nanovllm/sampling_params.py（11 行）</div>
    <p>定义单请求采样超参 <code>SamplingParams</code>，通过强制 <code>temperature &gt; 1e-10</code> 保证无分支 Gumbel-Max 采样内核的数值稳定性。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">engine/sequence.py（83 行）</div>
    <p>请求的“进程控制块（PCB）+ 页表”，封装 <code>SequenceStatus</code>、块索引几何计算，以及面向共享内存 IPC 的 <code>__getstate__</code> 裁剪协议。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">engine/llm_engine.py（90 行）</div>
    <p>引擎顶层编排器 <code>LLMEngine</code>：拉起 <code>spawn</code> 张量并行子进程、初始化 Tokenizer 与 Scheduler，并驱动 <code>step()</code> 同步调度闭环。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 引擎全局契约：`Config` 与 `SamplingParams` 逐行精读

### 1.1 `Config`：显存、批处理与并行维度的静态约束

先看 `nanovllm/config.py` 全量源码（仅 25 行）：

```python
import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
```

这 25 行里藏着 5 个关键的推理系统设计约束：

| 字段 | 默认值 | 所属子系统 | 工程含义与约束来源 |
| :--- | :--- | :--- | :--- |
| `max_num_batched_tokens` | `16384` | `Scheduler` / `ModelRunner.warmup_model` | 单步（单次前向）允许打包的最大 Token 预算。同时决定 warmup 阶段激活张量峰值显存的探测规模。 |
| `max_num_seqs` | `512` | `Scheduler` / `capture_cudagraph` | 单步最大并发序列数；`capture_cudagraph` 将 `max_bs = min(max_num_seqs, 512)` 作为静态图捕获上界。 |
| `max_model_len` | `4096` | `ModelRunner` / `BlockManager` | 单序列最大上下文长度（Prompt + Completion），在 `__post_init__` 中被截断至 `hf_config.max_position_embeddings`。 |
| `gpu_memory_utilization` | `0.9` | `ModelRunner.allocate_kv_cache` | 允许引擎占用的单卡 HBM 上限比例（留出 10% 给 CUDA 上下文、NCCL 缓冲区与 PyTorch 分配器碎片）。 |
| `tensor_parallel_size` | `1` | `LLMEngine` / `ModelRunner` | 张量并行度，限制在 `[1, 8]`（单机 8 卡 NVLink/PCIe 域内，不涉及跨机 RDMA）。 |
| `enforce_eager` | `False` | `ModelRunner` | 为 `True` 时跳过 Decode 阶段的 CUDA Graph 捕获与回放，退回 PyTorch Eager 模式（便于调试或 Profiling）。 |
| `kvcache_block_size` | `256` | `Sequence` / `BlockManager` / `Attention` | 每个 PagedAttention 物理块容纳的 Token 数，**必须为 256 的整数倍**。 |
| `eos` / `num_kvcache_blocks` | `-1` | 延迟回填字段 | 两个典型的**两阶段初始化**哨兵值：`num_kvcache_blocks` 在 `ModelRunner.allocate_kv_cache()` 显存探测后回填，`eos` 在 `LLMEngine` 加载 `AutoTokenizer` 后回填。 |

<div markdown="1" class="intuition-box">
<div class="box-label">为什么 __post_init__ 强制四条硬断言？</div>

1. **`@dataclass(slots=True)`**：关闭动态 `__dict__`，把配置属性固化到连续槽位数组，降低对象开销并阻止运行期误拼写字段名。
2. **`assert os.path.isdir(self.model)`**：要求权重已下载至本地目录。若允许在线拉取 HuggingFace Hub，多进程 `spawn` 出的多个 TP Worker 会同时竞争网络和缓存锁。
3. **`assert self.kvcache_block_size % 256 == 0`**：FlashAttention Paged KV 内核与 Triton 写入内核按较大块尺寸做连续访存与 tile 对齐；同时块尺寸设为 256 可将前缀缓存哈希表和 `block_table` 页表长度缩小 16 倍（相比 `block_size=16`），极大压缩共享内存 IPC 载荷。
4. **`self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)`**：防止 RoPE 旋转位置编码缓存越界，同时决定 `capture_cudagraph` 预分配 `block_tables` 静态张量的列数 `max_num_blocks = ceil(max_model_len / block_size)`。

</div>

### 1.2 `SamplingParams`：为什么禁止 `temperature == 0`？

再看 `nanovllm/sampling_params.py`（11 行）与它下游调用的 `nanovllm/layers/sampler.py`（12 行）：

```python
# nanovllm/sampling_params.py
from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
```

```python
# nanovllm/layers/sampler.py
class Sampler(nn.Module):

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        return sample_tokens
```

看到 `Sampler.forward` 后，`assert self.temperature > 1e-10` 的原因立刻水落石出：Nano-vLLM 为了让整个批采样保持为**单条无条件分支的 `@torch.compile` 融合内核**，直接执行原地除法 `logits.float().div_(temperatures.unsqueeze(dim=1))`，没有为 `temperature == 0` 编写单独的贪婪 `argmax` 分支。一旦允许 $T=0$，除法会产生 $\pm\infty$ 或 `NaN`，进而污染 `softmax` 输出。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 · Sampler 第 11 行与精确多项分布采样的等价性（Gumbel-Max 指数竞争证明）</div>

设词表大小为 $V$，经过温度缩放与 Softmax 后的概率向量为 $p = (p_1, \dots, p_V)$，满足 $p_i > 0$ 且 $\sum_{i=1}^V p_i = 1$。代码中生成独立同分布的标准指数随机变量 $E_1, \dots, E_V \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(1)$，并输出：

$$\hat{y} = \arg\max_{i \in \{1,\dots,V\}} \frac{p_i}{E_i}$$

记 $X_i = E_i / p_i$。由指数分布的尺度缩放性质，随机变量 $X_i \sim \mathrm{Exp}(p_i)$（失效率为 $\lambda_i = p_i$），且 $X_1, \dots, X_V$ 相互独立。求 $\arg\max_i (p_i / E_i)$ 等价于求 $\arg\min_i X_i$。利用独立指数随机变量的竞争定理，任一词元 $k$ 胜出的概率为：

$$P(\hat{y} = k) = P\left(X_k < \min_{j \neq k} X_j\right) = \int_0^{\infty} p_k e^{-p_k x} \prod_{j \neq k} e^{-p_j x}\,\mathrm{d}x = \int_0^{\infty} p_k e^{-\left(\sum_{j=1}^V p_j\right) x}\,\mathrm{d}x = \frac{p_k}{\sum_{j=1}^V p_j} = p_k$$

取对数形式亦可看出 $\ln(p_i / E_i) = \ln p_i + (-\ln E_i)$，其中 $G_i = -\ln E_i \sim \mathrm{Gumbel}(0, 1)$，因此该公式正是无需额外计算 `log` 的**指数型 Gumbel-Max Trick**。对 $E_i$ 执行 `.clamp_min_(1e-10)` 则防止极端情况下 $E_i = 0$ 导致除零溢出；若需近似贪婪解码，只需传入极小正温度（如 `temperature=1e-4`）。

</div>

---

## <span class="step-badge">Step 2</span> 请求状态机与块地址模型：`Sequence` 与 `SequenceStatus`

在操作系统中，进程被抽象为 **PCB（进程控制块）+ 页表（Page Table）**；在 PagedAttention 推理引擎中，`Sequence` 承担着完全相同的职责——它把一段变长 Token 序列的**生命周期状态、逻辑/物理显存页表、前缀缓存/分块 Prefill 进度与采样参数**封装在同一个轻量级对象中。

点击下方交互状态机，观察一个 `Sequence` 在 `block_size = 256` 下如何经历入队、前缀缓存命中、Decode 步进、显存不足抢占（Preemption）和完成释放：

<div class="interactive-widget" data-widget="nv-seq-lifecycle"></div>

下面逐行拆解 `nanovllm/engine/sequence.py`（第 1–71 行）：

```python
from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
```

### 2.1 状态枚举与初始化细节

1. **三态机 `SequenceStatus`**：仅有 `WAITING`、`RUNNING`、`FINISHED`。注意 Nano-vLLM **没有**单独定义 `PREEMPTED` 状态——当 Decode 阶段空闲物理块不足时，`Scheduler.preempt(seq)` 直接将 `seq.status` 置回 `SequenceStatus.WAITING`、将 `seq.is_prefill` 置回 `True`、清空 `block_table` 并插回 `waiting` 队首，使其以更高优先级重新进入 Prefill 流程。
2. **类级单调计数器 `counter = count()`**：利用标准库 `itertools.count()` 生成严格递增的整数 `seq_id`（`0, 1, 2, ...`）。因为在 Continuous Batching 中短请求会先于长请求完成，`LLMEngine.generate()` 最终依靠 `sorted(outputs.keys())` 把乱序完成的输出还原为输入 `prompts` 的原始顺序。
3. **防御性浅拷贝 `self.token_ids = copy(token_ids)`**：调用方传入的可能是自己持有的 `list[int]`；若不浅拷贝，后续 `append_token()` 会原地修改调用方列表。
4. **块尺寸同步 `Sequence.block_size = 256`**：默认类属性为 256，但 `LLMEngine.__init__` 第 21 行会执行 `Sequence.block_size = config.kvcache_block_size`，确保用户传入 `512` 等 256 倍数时所有 `Sequence` 实例的块索引计算严格一致。
5. **进度追踪三元组**：
   - `self.num_cached_tokens`：已完成 KV 计算并写入物理块的 Token 数量（既包含 Prefix Caching 命中的历史块，也包含已执行完的 Chunked Prefill 分块与历史 Decode Token）。
   - `self.num_scheduled_tokens`：当前 `step()` 被 `Scheduler` 分配预算的 Token 数（Decode 阶段恒为 `1`，Prefill 阶段为 `min(未计算数, 剩余批次预算)`）。
   - `self.is_prefill`：标记当前序列处于 Prefill 路径还是 Decode 路径；在进入 Decode 时置 `False`，在被 `preempt()` 抢占时重新置 `True`。

### 2.2 块索引属性与边界陷阱

继续看 `Sequence` 的全部属性与操作方法（第 33–70 行）：

```python
    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
```

这里有三个极易被忽略但极其关键的实现细节：

- **为什么 `__len__` 返回 `self.num_tokens` 而不是 `len(self.token_ids)`？** 这不仅是为了 $O(1)$ 缓存，更是为了**兼容多卡 Decode 时的反序列化对象**！在后文的 `__setstate__` 中，Decode 阶段 Rank $>0$ 的 Worker 进程接收到的 `Sequence` 其 `self.token_ids` 是空列表 `[]`，但 `ModelRunner.prepare_decode()` 仍会调用 `len(seq)` 来计算 `positions = len(seq) - 1` 与 `context_lens = len(seq)`。若 `__len__` 写成 `len(self.token_ids)`，多卡 Decode 会立刻算出 `position = -1` 导致 CUDA 非法访存！
- **`num_cached_tokens` 与已缓存块数的关系**：早期无 Chunked Prefill 版本的 Nano-vLLM 提供 `num_cached_blocks = num_cached_tokens // block_size` 属性；在当前支持分块 Prefill 的版本中，`num_cached_tokens` 升级为 **Token 级游标**（在 `Scheduler.postprocess` 中按 `seq.num_cached_tokens += seq.num_scheduled_tokens` 推进），而 `BlockManager.hash_blocks` 按 `seq.num_cached_tokens // self.block_size` 向下取整确定已经填满的完整块索引，从而用同一套字段统一了 Prefix Caching 与 Chunked Prefill。
- **`last_block_num_tokens` 的精确区间**：取值范围必须严格落在 $[1, B]$ 而非 $[0, B-1]$。

<div markdown="1" class="formula-card">
<div class="box-label">块地址几何推导 · num_blocks、last_block_num_tokens 与 slot_mapping</div>

记当前序列总长度为 $N = \text{num\_tokens} \ge 1$，块大小为 $B = \text{block\_size}$（默认 $256$），则：

$$\text{num\_blocks} = \left\lceil \frac{N}{B} \right\rceil = \left\lfloor \frac{N + B - 1}{B} \right\rfloor$$

最后一个逻辑块中已占用的 Token 数为：

$$\text{last\_block\_num\_tokens} = N - (\text{num\_blocks} - 1)\cdot B \in \{1, 2, \dots, B\}$$

在 Decode 阶段（`ModelRunner.prepare_decode` 第 181 行），当前新生成 Token 写入物理 KV Cache 的扁平槽位索引（slot）为：

$$\text{slot} = \text{block\_table}[-1] \times B + \text{last\_block\_num\_tokens} - 1$$

当 $N = 256, B = 256$ 时：$\text{num\_blocks} = 1$，$\text{last\_block\_num\_tokens} = 256$，偏移量为 $256 - 1 = 255$，精准落在该物理块的最后一个槽位。若错误地写成 `N % B`，则会得到 $0 - 1 = -1$，把 KV 写穿到**前一个物理块**的尾部！同理，`BlockManager.can_append` / `may_append` 判断新开物理块的条件是 `len(seq) % block_size == 1`（例如 $N = 257$ 时刚跨入第 2 块的第 1 个槽位）。

</div>

---

## <span class="step-badge">Step 3</span> 零冗余 IPC 密码：`__getstate__` / `__setstate__` 裁剪协议

在单卡推理（`tensor_parallel_size == 1`）时，`Sequence` 对象全程停留在主进程内存中，永远不会触发序列化。但在多卡张量并行（`tensor_parallel_size > 1`）时，每个 `step()` 都会由 Rank 0 执行：

```python
# nanovllm/engine/model_runner.py (lines 76-83)
def write_shm(self, method_name, *args):
    assert self.world_size > 1 and self.rank == 0
    data = pickle.dumps([method_name, *args])
    n = len(data)
    self.shm.buf[0:4] = n.to_bytes(4, "little")
    self.shm.buf[4:n+4] = data
    for event in self.event:
        event.set()
```

注意看 `ModelRunner.__init__` 第 43 行创建的共享内存大小：`SharedMemory(name="nanovllm", create=True, size=2**20)`——**总共只有 1 MiB（1,048,576 字节）**！为了不撑爆这块 1 MiB 缓冲区，同时把每步 Decode 的 CPU 序列化耗时压到几十微秒，`Sequence` 定制了极其精妙的 `__getstate__` 和 `__setstate__`（第 72–83 行）：

```python
    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
```

逐项审视这 12 行代码的**三重裁剪策略**：

1. **只传 Worker 真正读取的字段**：`seq_id`、`status`、`temperature`、`max_tokens`、`ignore_eos` 全部被丢弃。核对 `ModelRunner.run()`（第 215–218 行）即可验证：`prepare_sample(seqs)` 和 `self.sampler(...)` 仅在 `self.rank == 0` 时执行，Rank $>0$ 的 Worker 只负责参与矩阵切分前向（`AllReduce`），从不采样、也不做调度后处理。
2. **Decode 阶段仅传单个 `last_token` 整数**：当 `not self.is_prefill` 时（即 Decode 阶段），Worker 仅调用 `prepare_decode()`，只需要 `seq.last_token`、`len(seq)`（即 `self.num_tokens`）、`seq.block_table` 和 `seq.last_block_num_tokens`。因此 `last_state` 是一个 `int`，反序列化端把 `self.token_ids` 置为 `[]`，彻底消除了 $O(L)$ 的 Token 列表拷贝。
3. **为什么判定条件是 `not self.is_prefill`（而非早期版本的 `num_completion_tokens > 0`）？**
   - 在无抢占、无分块的理想世界里，首次 Prefill 时 `num_completion_tokens == 0`，进入 Decode 后 `num_completion_tokens > 0`。
   - 但一旦启用**抢占重算（Preemption）**，一条已生成 50 个输出 Token 的序列（`num_completion_tokens == 50`）可能因空闲显存不足被 `Scheduler.preempt()` 剥夺全部 `block_table` 并打回 `waiting` 队列重新 Prefill！此时若按 `num_completion_tokens == 0` 判断，`__getstate__` 会错误地只发 `last_token`，导致 Worker 在 `prepare_prefill()` 中执行 `seq[start:end]` 时从空列表切片，输入张量错位甚至崩溃。而 `Scheduler.preempt()` 会显式重置 `seq.is_prefill = True`，用 `not self.is_prefill` 判定同时保证了对**正常 Prefill、Chunked Prefill 和抢占重算**的 100% 正确性。

<div markdown="1" class="formula-card">
<div class="box-label">定量对比 · 512 并发 Decode 步进的 IPC 字节数</div>

假设并发批次 $B_{\text{batch}} = 512$，每条序列当前上下文长度 $L = 4096$，块大小 $B = 256$（每条序列 `block_table` 含 $L/B = 16$ 个整型块号），Python `pickle` 对中等整型约占 $3\text{–}5\text{ B}$：

- **不做 `__getstate__` 裁剪（全量序列化 `token_ids`）**：

$$S_{\text{naive}} \approx 512 \times 4096 \times 4\text{ B} \approx 8.39\text{ MB} \gg 1\text{ MiB}\;(1.05\text{ MB})$$

  直接击穿 `SharedMemory(size=2**20)` 上限抛出缓冲区赋值异常；即便调大共享内存，每步 Decode（GPU 耗时往往仅 5–15 ms）都要白白耗费数毫秒在主线程做 Python `pickle` 序列化。

- **定制 `__getstate__` 后（Decode 仅传元数据 + `last_token`）**：每条序列仅需 5 个标量整数 + 16 个块 ID + 1 个 `last_token`（约 $70\text{–}90\text{ B}$）：

$$S_{\text{opt}} \approx 512 \times 85\text{ B} \approx 43.5\text{ KB} \ll 1\text{ MiB}$$

  体积压缩 **~190 倍**，稳定落在 L2 Cache 与共享内存缓冲范围内，单步跨进程广播延迟压低至百微秒级。

</div>

---

## <span class="step-badge">Step 4</span> 引擎主循环与多进程编排：`LLMEngine` 逐行拆解

`LLMEngine`（`nanovllm/engine/llm_engine.py`，90 行）把 `Config`、`ModelRunner`、`AutoTokenizer` 和 `Scheduler` 粘合为对外暴露的推理入口。我们按“初始化与销毁 → 请求接入与单步执行 → 离线批量生成”三段逐行精读。

### 4.1 `__init__` 与 `exit`：多进程 `spawn` 拓扑与严格初始化次序

```python
import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()
```

这段 25 行的构造与清理代码包含 4 个精巧的系统工程设计：

1. **白名单参数过滤（第 18–20 行）**：通过 `dataclasses.fields(Config)` 提取合法字段名，只将匹配的关键字参数透传给 `Config(model, **config_kwargs)`，避免上层 `LLM` 入口传入额外 kwargs 时触发 `TypeError`。
2. **`mp.get_context("spawn")` 拉起 $\text{TP}-1$ 个 Worker（第 24–31 行）**：
   - 必须使用 `spawn` 而非 Linux 默认的 `fork`，因为 CUDA Driver/Runtime 上下文和多线程状态在 `fork()` 后不可继承，子进程访问 GPU 会直接报 `RuntimeError: Cannot re-initialize CUDA in forked subprocess` 或死锁。
   - Rank $1, \dots, \text{TP}-1$ 作为独立子进程运行 `ModelRunner(config, i, event)`，各持有一个独立的 `ctx.Event()`，初始化完模型、KV Cache、CUDA Graph 后立即阻塞在 `self.loop()` 的 `self.event.wait()` 上。
   - **主进程自身充当 Rank 0**（第 31 行），传入完整的 `self.events` 列表。Rank 0 与所有子进程在 `ModelRunner.__init__` 内通过 `dist.init_process_group("nccl", "tcp://localhost:2333", ...)` 建链，并用 `dist.barrier()` 同步等待 Rank 0 创建好 `SharedMemory(name="nanovllm", create=True)` 后子进程再去 attach。
3. **不可颠倒的三步初始化依赖链（第 31–34 行）**：
   - 第一步：`self.model_runner = ModelRunner(config, 0, self.events)` 内部调用 `allocate_kv_cache()`，通过 `torch.cuda.mem_get_info()` 探测可用显存并**就地写回 `config.num_kvcache_blocks`**（从 `-1` 变为正整数）。
   - 第二步：`self.tokenizer = AutoTokenizer.from_pretrained(...)` 并回填 `config.eos = self.tokenizer.eos_token_id`。
   - 第三步：`self.scheduler = Scheduler(config)` 才会读取已经就绪的 `config.num_kvcache_blocks`（交给 `BlockManager` 建池）和 `config.eos`（用于停止判定）。
4. **`atexit.register(self.exit)` 资源兜底（第 35–41 行）**：程序退出时自动向所有 Worker 广播 `"exit"` RPC（令其跳出 `loop()`、关闭共享内存、执行 `dist.barrier()`、`torch.cuda.synchronize()`、`dist.destroy_process_group()`），Rank 0 再调用 `self.shm.unlink()` 防止 `/dev/shm/nanovllm` 残留孤儿内存段导致下次启动 `FileExistsError`，最后 `p.join()` 回收全部子进程。

### 4.2 `add_request` 与 `step`：六行核心推理闭环

```python
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()
```

`step()` 的 6 行代码完整勾勒出每次推理迭代的数据流：

1. **调度决策（第 50 行）**：`self.scheduler.schedule()` 返回本轮被选中的序列列表 `seqs` 以及阶段标志 `is_prefill`（Nano-vLLM 采用 Prefill 优先的非混合批调度：只要有可准入的 Prefill 序列就运行纯 Prefill 批，否则运行纯 Decode 批）。
2. **有符号吞吐计数（第 51 行）**：
   - Prefill 步：`num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) > 0`，精确统计**实际送入 GPU 计算的新增 Token 数**（扣除了 Prefix Cache 命中的历史块，且准确反映 Chunked Prefill 单次切片长度）。
   - Decode 步：`num_tokens = -len(seqs) < 0`，用负号巧妙复用同一个返回值区分 Prefill 与 Decode 阶段，其绝对值即为本步生成的 Token 数（每条序列 1 个）。
3. **分布式前向与采样（第 52 行）**：`self.model_runner.call("run", seqs, is_prefill)` 在 `world_size > 1` 时先 `write_shm` 广播给所有 Worker，再本地执行 `prepare_prefill/decode` → `run_model`（含 CUDA Graph 回放与 NCCL AllReduce）→ Rank 0 `Sampler` 采样，返回长度为 `len(seqs)` 的 `list[int]`。
4. **状态回写与显存回收（第 53–54 行）**：`scheduler.postprocess` 依次完成三件事：对刚填满的 256-token 块调用 `block_manager.hash_blocks(seq)` 写入前缀缓存表；推进 `seq.num_cached_tokens += seq.num_scheduled_tokens`；若非未完结的 Prefill 分块，则调用 `seq.append_token(token_id)` 并检查 EOS / `max_tokens` 终止条件，完成时立刻 `deallocate(seq)` 归还物理块。

### 4.3 `generate`：离线批量吞吐循环与同步瓶颈

```python
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
```

`generate()` 展示了极简离线批处理引擎的典型结构，同时也暴露出单进程同步架构的三个性能边界：

<div markdown="1" class="intuition-box">
<div class="box-label">工程审视 · Nano-vLLM 同步主循环的三大瓶颈</div>

1. **CPU 调度与 GPU 执行严格串行**：`self.step()` 内部 `self.sampler(...).tolist()` 会隐式触发 **GPU→CPU 同步屏障（CUDA Stream Sync）**。在 GPU 跑满前向的几毫秒里，CPU 只能空等；在 CPU 做 `schedule()`、`prepare_prefill/decode()`、`postprocess()` 与 `tqdm` 刷新时，GPU 又处于气泡空转。
2. **前后端与 GIL 耦合**：若接入在线 HTTP API 服务，Tokenizer 编码、增量流式 Detokenizer 解码、JSON 序列化和请求路由都会与 `Scheduler`/`ModelRunner` 争抢同一个 Python 进程的 GIL，直接拉高每步 TPOT（Time Per Output Token）尾延迟。
3. **无流式增量输出**：`generate()` 必须等到整个批次中所有请求完成，最后统一调用 `self.tokenizer.decode(token_ids)`；在线 Serving 场景需要每产生一个新 Token 就异步推送给客户端。

</div>

---

## <span class="step-badge">Step 5</span> vLLM V1 生产级延伸：多进程 `EngineCore`、ZMQ 通信与细粒度 `Request`

为了彻底消除上述单进程同步瓶颈，生产级 **vLLM V1** 在控制面进行了彻底重写。对照上游源码 `vllm/v1/request.py`、`vllm/v1/engine/core.py`、`vllm/v1/engine/llm_engine.py`、`vllm/v1/engine/core_client.py` 与设计文档 `docs/design/multiprocessing.md`，可以清晰看到 Nano-vLLM 的每一个组件是如何演化为生产架构的：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Nano-vLLM（教学级同步控制面）</h4>
    <ul>
      <li><strong>请求对象</strong>：<code>Sequence</code> + 3 态 <code>SequenceStatus</code>，Token 存为原生 Python <code>list[int]</code>。</li>
      <li><strong>进程模型</strong>：主进程同时承载 API、Tokenizer、Scheduler 与 Rank 0 GPU；仅对 Rank 1..TP-1 硬编码 <code>spawn</code> + 1 MiB <code>SharedMemory</code>。</li>
      <li><strong>执行闭环</strong>：<code>LLMEngine.step()</code> 同步阻塞，无前后端隔离，无异步调度队列。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>vLLM V1（生产级异步解耦控制面）</h4>
    <ul>
      <li><strong>请求对象</strong>：<code>vllm/v1/request.py</code> 中的 <code>Request</code> + 12 态 <code>RequestStatus(IntEnum)</code> + <code>TokenBuffer</code>（<code>int32</code> 底层数组）与 <code>gc_untrack</code>。</li>
      <li><strong>进程模型</strong>：前端进程（<code>InputProcessor</code> / <code>OutputProcessor</code> / <code>EngineCoreClient</code>）与独立后台进程 <code>EngineCoreProc</code> 彻底分离，经 ZMQ + Msgpack 零拷贝异步通信。</li>
      <li><strong>执行闭环</strong>：<code>EngineCore.step()</code> 非阻塞派发 GPU + 后台 I/O 线程重叠反序列化；PP/异步调度下启用 <code>step_with_batch_queue()</code> 流水线隐藏 CPU 调度延迟。</li>
    </ul>
  </div>
</div>

### 5.1 `vllm/v1/request.py`：面向 Chunked Prefill、异步调度与 P/D 分离的 `Request`

相比 Nano-vLLM 的 3 态 `SequenceStatus`，vLLM V1 的 `RequestStatus(enum.IntEnum)` 细化出了 **12 种状态**，并用数值顺序实现了 $O(1)$ 终止判定（`status > RequestStatus.PREEMPTED`）：

- **等待子状态**：`WAITING`、`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（等待后台异步编译结构化输出 DFA 语法）、`WAITING_FOR_REMOTE_KVS`（Prefill/Decode 分离架构下等待远端节点拉取 KV Cache）、`WAITING_FOR_STREAMING_REQ`（流式多轮会话挂起）。
- **运行与抢占态**：`RUNNING`、`PREEMPTED`（显式区分首次等待与抢占重试，并累加 `self.num_preemptions` 指标）。
- **六种终止态**：`FINISHED_STOPPED`、`FINISHED_LENGTH_CAPPED`、`FINISHED_ABORTED`、`FINISHED_IGNORED`、`FINISHED_ERROR`、`FINISHED_REPETITION`，经 `_FINISHED_REASON_MAP` 精确映射为 OpenAI API 的 `FinishReason`。

在数据结构与调度字段上，`Request` 针对高并发长上下文做了三项关键工程优化：

1. **统一进度游标**：核心字段 `self.num_computed_tokens` 记录已计算（含前缀命中与历史分块）的 Token 数，`self.is_prefill_chunk` 标记当前是否为非末尾 Prefill 切片，从而无需区分 Prefill/Decode 两套调度逻辑即可原生支持 **Unified Chunked Prefill**；配合 `self.num_in_flight_tokens` 与 `self.num_output_placeholders`，支持 **Async Scheduling**（GPU 还在算第 $t$ 步时，CPU 乐观推进游标提前调度第 $t+1$ 步）。
2. **`TokenBuffer` + `gc_untrack`**：`self._all_token_ids` 采用紧凑的 `TokenBuffer`（支持从前端传入的 `int32 ndarray` 直接拷贝，避免逐 Token 装箱 Python `int`），并对只含基本类型的 `self._output_token_ids` 与 `self.block_hashes` 调用 `gc_untrack(...)`，将其移出 CPython 循环垃圾回收器的扫描图，消除长上下文场景下的毫秒级 GC STW 抖动。
3. **增量块哈希缓存**：`self.block_hashes` 由 `self.update_block_hashes()` 在每追加满块时增量追加（甚至允许前端通过 `PrefixHashConfig` 预计算 Prompt 块哈希），避免调度器每步重复对整段 Prompt 跑哈希。

### 5.2 `vllm/v1/engine/core.py`：`EngineCoreProc` 进程隔离与 ZMQ 通信架构

在 vLLM V1（`vllm/v1/engine/llm_engine.py`、`core_client.py`、`core.py`）中，前端 `LLMEngine` / `AsyncLLM` **不再直接持有 Scheduler 或模型权重**，而是划分为三层：

1. **前端进程（API Server / `LLMEngine`）**：仅运行 `InputProcessor`（Tokenizer、多模态预处理、Prompt 打包 `_with_packed_prompt` 为 `int32 ndarray`）和 `OutputProcessor`（增量流式 Detokenizer、停止词检测、统计日志），通过 `EngineCoreClient`（`SyncMPClient` 或 `AsyncMPClient`）与后端通信。
2. **后台 `EngineCoreProc` 进程**：独立操作系统进程运行 `run_busy_loop()`，并在初始化末尾调用 `freeze_gc_heap()` 将静态模型权重和 KV 元数据冻结，跳过后续 Gen-2 GC 扫描。进程内部开启两条守护 I/O 线程，通过线程安全队列 `self.input_queue` / `self.output_queue` 与主调度循环解耦：
   - **输入线程 `process_input_sockets`**：通过 `zmq.DEALER` 套接字（与前端 `zmq.ROUTER` 握手建链）接收多帧消息，使用 `MsgpackDecoder`（支持零拷贝 Tensor 帧及 `TensorIpcReceiver` 多模态张量共享）反序列化 `EngineCoreRequest`，并在 I/O 线程内直接执行 `preprocess_add_request()`（触发异步结构化输出语法编译、多模态缓存检索与块哈希预构建）。由于 ZMQ 底层 C++ 库释放了 GIL，网络收包和预处理可与主线程的 GPU 前向完全并行。
   - **输出线程 `process_output_sockets`**：通过 `zmq.PUSH` 套接字与 `MsgpackEncoder` 把每步生成的 `EngineCoreOutputs`（仅含新增 Token ID，不含文本字符串）发回前端做流式 Detokenize，并用 `reuse_buffers` + `zmq.MessageTracker` 复用发送缓冲区实现零拷贝回收。
3. **非阻塞 `EngineCore.step()` 与流水线 `step_with_batch_queue()`**：看 `vllm/v1/engine/core.py` 第 720–742 行的核心步进逻辑：

```python
# vllm/v1/engine/core.py (EngineCore.step)
if not self.scheduler.has_requests():
    return {}, False
scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
future = self.model_executor.execute_model(scheduler_output, non_block=True)
grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
with self.log_error_detail(scheduler_output):
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
self._process_aborts_queue()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

与 Nano-vLLM 的阻塞式 `step()` 相比，这里实现了两级重叠：第一，GPU 执行 `execute_model(..., non_block=True)` 期间，CPU 并发计算结构化输出掩码 `get_grammar_bitmask` 并在 `_wait_for_output(future)` 里趁机消费新到达的 `ADD`/`ABORT` 请求（`_handle_inputs_while_waiting`）；第二，当开启 Pipeline Parallelism 或多步异步调度（`batch_queue_size > 1`）时，引擎自动切换至 `step_with_batch_queue()`，在队列未满时不等上一步 GPU 返回便立即调度并派发下一批，彻底填平多卡流水线气泡。

### 5.3 `docs/design/multiprocessing.md`：为什么生产库不能无脑硬编码 `spawn`？

Nano-vLLM 在 `LLMEngine.__init__` 第 24 行直接写死了 `mp.get_context("spawn")`。这在独立脚本中非常清爽，但 vLLM V1 的官方设计文档 `docs/design/multiprocessing.md` 深刻剖析了将其作为通用 Python 库（`from vllm import LLM`）分发时的两难困境：

- **`fork` 的致命伤**：速度最快，但与多线程依赖和已初始化的 CUDA 上下文不兼容（macOS 上更是直接崩溃）。
- **`spawn` / `forkserver` 的库级痛点**：启动新 Python 解释器时会重新导入调用者的主模块；如果用户脚本没有写 `if __name__ == "__main__":` 保护块，就会触发无限递归创建进程并抛出 `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`。
- **vLLM V1 的“尽力而为（Best-Effort）”混合策略**：
  1. 默认采用 `fork`（最大化兼容未写 `__main__` 守卫的离线脚本和 Notebook 用户）；
  2. 当由官方 CLI（如 `vllm serve`）掌控主进程入口时，主动切换为 `spawn`；
  3. 运行期主动检测主进程是否已提前初始化 CUDA——若检测到 CUDA 已激活（`fork` 必挂），则强制切回 `spawn`（将 `VLLM_WORKER_MULTIPROC_METHOD` 设为 `'spawn'`）并输出明确日志提示用户补齐 `__main__` 守卫。

---

## <span class="step-badge">Step 6</span> 源码自测与工程思考题

{% details 思考题 1：如果删除 `Sequence.__getstate__` / `__setstate__`，或者把判定条件改回 `self.num_completion_tokens == 0`，分别会在什么场景下崩溃？ %}

1. **完全删除定制 `__getstate__` / `__setstate__`**：
   - 在单卡（`tensor_parallel_size == 1`）下不会触发 `write_shm`，暂时无感知；
   - 但在多卡（`tensor_parallel_size > 1`）高并发长上下文 Decode 时，512 条长度 4096 的序列全量 `pickle.dumps(seqs)` 体积超过 8 MB，而 `ModelRunner.__init__` 分配的 `SharedMemory(name="nanovllm", size=2**20)` 仅有 **1 MiB**，在 `self.shm.buf[4:n+4] = data` 时立即越界报错；同时每步传输冗余的 `token_ids` 与 Worker 根本不用的 `temperature`/`status` 也会造成严重的 CPU 序列化瓶颈。
2. **将 `not self.is_prefill` 改成 `self.num_completion_tokens > 0`**：
   - 正常无抢占情况下可以运行；
   - 一旦某条已进入 Decode 并生成了 $\ge 1$ 个 Token 的序列被 `Scheduler.preempt()` 抢占（释放全部 KV 物理块、重置 `num_cached_tokens = 0`、`is_prefill = True`），随后重新被调度执行 **Re-Prefill** 时，由于 `num_completion_tokens > 0`，`__getstate__` 会错误地只发送 `last_token` 整数，Rank $>0$ Worker 反序列化出 `self.token_ids = []`。随后在 `prepare_prefill()` 执行 `input_ids.extend(seq[start:end])` 时切片得到空列表，与 Rank 0 输入张量形状不一致，直接触发 NCCL 通信死锁或 FlashAttention 越界崩溃。

{% enddetails %}

{% details 思考题 2：为什么 `Sequence.last_block_num_tokens` 不能写成 `self.num_tokens % self.block_size`？请代入具体数值追踪 `prepare_decode` 的错误后果。 %}

设 `block_size = 256`，某条序列当前总长度 `num_tokens = 512`（恰好填满第 0 块和第 1 块，`block_table = [4, 9]`）。

- **正确公式**：`num_blocks = (512 + 255) // 256 = 2`，`last_block_num_tokens = 512 - (2 - 1) * 256 = 256`。
  代入 `ModelRunner.prepare_decode()` 第 181 行：
  `slot = seq.block_table[-1] * 256 + 256 - 1 = 9 * 256 + 255 = 2559`，准确指向物理块 #9 的最后一个槽位（索引 255）。
- **错误公式 `num_tokens % block_size`**：`512 % 256 = 0`。
  代入 `prepare_decode()`：`slot = 9 * 256 + 0 - 1 = 2303`，这实际指向**物理块 #8 的最后一个槽位**（索引 `8 * 256 + 255`）！而物理块 #8 极可能正被其他请求占用或作为前缀缓存被共享，导致静默显存踩踏（Silent Data Corruption）和乱码输出。

{% enddetails %}

{% details 思考题 3：在 `LLMEngine.__init__` 中，若把 `self.scheduler = Scheduler(config)` 移到 `self.model_runner = ModelRunner(...)` 之前，会发生哪两个致命 Bug？若在 TP=2 脚本中忘记写 `if __name__ == "__main__":` 会怎样？ %}

1. **把 `Scheduler(config)` 提前会同时触发两个致命 Bug**：
   - **Bug A（显存池大小为负数）**：`config.num_kvcache_blocks` 初始哨兵值为 `-1`，只有在 `ModelRunner.__init__` 执行完 `allocate_kv_cache()` 探测显存后才会回填为真实物理块数。提前构造 `Scheduler` 会把 `num_blocks = -1` 传给 `BlockManager`，导致 `range(-1)` 构造出**空物理块池**，第一条请求就永远无法分配显存而死循环/断言失败。
   - **Bug B（EOS 永远无法触发停止）**：`config.eos` 初始为 `-1`，在加载 `AutoTokenizer` 后才回填为 `tokenizer.eos_token_id`。`Scheduler.__init__` 会拷贝 `self.eos = config.eos`，提前构造会导致 `token_id == self.eos` 永远为 `False`，所有请求都会无视 EOS 一直生成到 `max_tokens` 才被迫截断。
2. **TP=2 且缺少 `if __name__ == "__main__":` 守卫**：
   - `LLMEngine.__init__` 强制使用 `mp.get_context("spawn")`。子进程启动后会重新执行顶层脚本，再次调用 `LLMEngine(...)` 试图创建子进程，被 Python `multiprocessing` 启动阶段保护机制拦截，抛出 `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`。这也是 vLLM V1 在 `docs/design/multiprocessing.md` 中坚持在库模式下默认 `fork`、仅在 CLI 或 CUDA 已初始化时回退 `spawn` 的根本原因。

{% enddetails %}

<div markdown="1" class="takeaway">
**本章核心结论**：Nano-vLLM 用 209 行控制面代码确立了推理引擎的骨架——`Config` 锁定静态对齐与资源契约，`SamplingParams` 以 $T > 10^{-10}$ 护航无分支指数 Gumbel-Max 采样，`Sequence` 以 `block_table` + `num_cached_tokens` + `is_prefill` 感知的 `__getstate__` 裁剪把多卡 Decode IPC 压进 1 MiB 共享内存，`LLMEngine` 则按严格依赖次序编排 `spawn` Worker、Tokenizer 与同步调度循环。进入生产级 vLLM V1 后，这套骨架自然演进为细粒度 12 态 `Request` + 独立进程 `EngineCoreProc` + ZMQ/Msgpack 异步前后端解耦。下一章，我们将深入控制面之下的显存核心——`BlockManager` 如何用引用计数与链式 `xxhash` 实现 PagedAttention 与自动前缀缓存。
</div>
