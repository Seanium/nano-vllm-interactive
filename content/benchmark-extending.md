---
title: 性能基准剖析与 Nano-vLLM 工程扩展实战蓝图
---

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">Part A · 吞吐基准与 Roofline 剖析</div>
    逐行拆解 `bench.py` 测试设计，从硬件带宽视角推导 **Qwen3-0.6B @ RTX 4070 (8GB)** 的理论吞吐上限与有效 HBM 利用率，解释为何 Nano-vLLM 在小模型离线场景以 **1,434.13 tok/s** 反超 vLLM（1,361.84 tok/s），以及该优势在生产负载下为何反转。
  </div>
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">Part B · 五大源码级工程扩展蓝图</div>
    直接锚定 `nano-vllm` 具体文件与函数，给出可直接落地的代码级改造方案：**Top-k/Top-p 采样**、**全统一混合批 Chunked Prefill**、**$O(1)$ 侵入式链表 `BlockManager` + 命中率指标**、**FP8 W8A8 / W4A16 量化**、**FastAPI SSE 流式服务**。
  </div>
  <div markdown="1" class="guide-card">
    <div class="guide-card-title">Capstone · 全栈排障与架构思考题</div>
    4 道横跨 `BlockManager`、`Scheduler`、共享内存 IPC、CUDA Graph 与 Roofline 性能建模的综合工程实战题，检验从底层内核到系统调度的全链路掌控力。
  </div>
</div>

---

## Part A：解剖 `bench.py` 与 Roofline 硬件性能建模

### <span class="step-badge">Step 1</span> 逐行精读 `bench.py`：基准到底测了什么？

在评价任何推理引擎的吞吐数字之前，必须先审查基准脚本对**输入分布、停止条件、计时边界与统计口径**的定义。`upstream/bench.py` 全文仅 32 行，每一行都直接决定了测试结果：

```python
# upstream/bench.py
def main():
    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 1024

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")
```

从系统评测视角拆解这 5 个关键细节：

1. **确定性随机负载与零前缀缓存命中**：`seed(0)` 固定了 256 条请求的长度与内容；输入长度服从离散均匀分布 $L_{\text{in}} \sim \mathcal{U}[100, 1024]$（均值 $\bar{L}_{\text{in}} = 562$，总输入约 $14.39\times 10^4$ tokens），输出长度 $L_{\text{out}} \sim \mathcal{U}[100, 1024]$（实测总输出为 `README.md` 记录的 **133,966 tokens**，均值 $\bar{L}_{\text{out}} \approx 523.3$）。因为所有 token ID 在 `[0, 10000]` 独立均匀采样，任意两条序列在前 256 个 token 完全一致的概率为 $10001^{-256} \approx 0$，即 **Prefix Cache 命中率严格为 0%**。
2. **`ignore_eos=True` 的公平性意义**：随机乱码 token 喂给模型极易提前采样出 `<|im_end|>`/`eos_token_id`，导致不同引擎因浮点舍入或 RNG 差异提前结束、生成量不等。`ignore_eos=True` 强制每条请求精确生成 `sp.max_tokens` 个 token，使 vLLM 与 Nano-vLLM 的总计算量严格对齐（同为 133,966 tokens）。
3. **计时前的 Warmup (`line 22`)**：`llm.generate(["Benchmark: "], SamplingParams())` 在 `t = time.time()` 之前触发了一次完整的 Prefill + Decode 周期。这排除了首次调用的冷启动开销：PyTorch Inductor 对 `@torch.compile` 算子（`Sampler.forward`、`RMSNorm`、`SiluAndMul`、`RotaryEmbedding`）的 JIT 编译、Triton 对 `store_kvcache_kernel` 的编译以及 cuBLAS 算法选择缓存。注意 `enforce_eager=False` 确保 Decode 阶段走 CUDA Graph 回放（已在 `ModelRunner.__init__` 的 `capture_cudagraph()` 完成录制）。
4. **统计口径是端到端输出吞吐（Output Throughput）**：`total_tokens = sum(sp.max_tokens)` 只统计 **生成 token 数**，而分母 `t` 包含**全部 256 条请求的 Prefill + Decode + 可能的 Preemption 重算**总耗时。此外，由于 `prompt_token_ids` 直接传入 `list[list[int]]`，跳过了 HuggingFace Tokenizer 编码；但 `LLMEngine.generate()` 末尾 `line 89` 的 `self.tokenizer.decode(token_ids)` 仍被计入耗时 `t`。
5. **与 `example.py` 的配置差异**：对照 `upstream/example.py`（`enforce_eager=True`、传入字符串走 `apply_chat_template`、2 条短请求），`bench.py` 打开了 CUDA Graph 并一次性注入 256 条并发序列，旨在压满 8 GB 显存的 KV Cache 池并测量稳态 Continuous Batching 吞吐。

---

### <span class="step-badge">Step 2</span> 为什么 Nano-vLLM 能以 1,434 tok/s 击败 vLLM 的 1,361 tok/s？

`upstream/README.md` 给出了在 **RTX 4070 Laptop (8GB) + Qwen3-0.6B** 上的实测结果：

| 推理引擎 | 生成总 Token 数 | 总耗时 (s) | 输出吞吐 (tokens/s) | 相对差异 |
| --- | ---: | ---: | ---: | ---: |
| **vLLM** | 133,966 | 98.37 | 1,361.84 | baseline |
| **Nano-vLLM** | 133,966 | 93.41 | 1,434.13 | **+5.31%** |

<div markdown="1" class="intuition-box">
  <div class="box-label">核心洞察：小模型 Decode 阶段是「CPU 调度延迟 + HBM 带宽」的双重竞赛</div>
  对于 0.6B 参数的小模型，单次 Decode GPU 前向耗时只有十几毫秒甚至几毫秒。此时，每步在 CPU 控制面节省哪怕 **0.3–0.8 ms** 的 Python/IPC 开销，累积到数千个 Decode step 上就能直接转化为 **5%–10%** 的端到端吞吐优势。
</div>

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Nano-vLLM 在 <code>bench.py</code> 领先的 4 个原因</h4>
    1. **极简同步调度控制面**：`Scheduler.schedule()` + `postprocess()` 仅 92 行纯 Python，无多模态预算检查、无结构化输出 FSM、无优先级队列与统计埋点，单步调度耗时处于数十微秒级。<br>
    2. **零 IPC / 零序列化开销（TP=1）**：`bench.py` 单卡运行（`world_size=1`），`ModelRunner.call()` 直接本地函数调用，完全不存在 vLLM V1 跨进程 `EngineCoreClient` ↔ `EngineCore` 的 ZMQ Socket 收发与 Msgpack/Pickle 序列化延迟。<br>
    3. **激进的 Full CUDA Graph 回放**：`capture_cudagraph()` 为 `bs ∈ [1, 2, 4, 8, 16, 32, ..., 512]` 录制了涵盖全部 28 层 DecoderLayer + Attention 的**整图 CUDA Graph**（单次 `graph.replay()` 发射全模型），而 vLLM 为兼容混合批/动态控制流往往默认采用分段 Piecewise CUDA Graph，增加内核发射次数。<br>
    4. **大块 KV（`block_size=256`）降低页表元数据开销**：单条 1024-token 序列仅需 4 个 block，比 `block_size=16`（64 个 block）在 `prepare_block_tables` 和 `flash_attn` 页表寻址上减少 $16\times$ 的元数据搬运。
  </div>
  <div markdown="1" class="compare-card">
    <h4>为什么该优势会在生产负载下彻底反转？</h4>
    1. **超长混合提示与 SLA（TTFT / ITL）**：Nano-vLLM 严格分离 Prefill 与 Decode 批次，新长 Prompt 到来会阻塞所有在线 Decode 请求造成数百毫秒 ITL 毛刺；vLLM V1 的 Unified Chunked Prefill 将长 Prefill 切块与 Decode 混跑。<br>
    2. **高并发 + 高前缀复用**：当单机管理数万个 KV Block 且前缀缓存频繁命中时，Nano-vLLM 的 `free_block_ids.remove(block_id)` 退化为 $O(N)$ 线性扫描，CPU 调度耗时反超 GPU 计算。<br>
    3. **大规模模型、MoE 与量化内核**：在 70B Dense 或 DeepSeek MoE 上，单步计算耗时达数十至上百毫秒，CPU 几百微秒开销可忽略；真正决定吞吐的是 FP8/W4A16 量化算子、FlashAttention-3/FlashInfer、EP/DP 并行与 Async Scheduler 流水线掩盖。<br>
    4. **多租户在线服务**：缺乏异步 HTTP/ZMQ 解耦进程意味着 Tokenizer/JSON 编码会与 GPU 调度争抢 Python GIL。
  </div>
</div>

---

### <span class="step-badge">Step 3</span> Roofline 理论推导：Qwen3-0.6B @ RTX 4070 的带宽极限

我们用精确的 **Memory-Bound Roofline 模型** 验算 Nano-vLLM 的 `1,434.13 tok/s` 究竟压榨出了 RTX 4070 多少硬件极限。

<div markdown="1" class="formula-card">
  <div class="box-label">Step 3.1 · 显存占用与 KV Cache 并发上限</div>
  Qwen3-0.6B 核心架构参数（BF16，每参数 2 字节）：$N \approx 0.596\text{B}$，$L=28$ 层，$H_q=16$，$H_{\text{kv}}=8$，$d_{\text{head}}=128$。
  <ul>
    <li><strong>模型权重显存</strong>：$V_W = 0.596 \times 10^9 \times 2\,\text{B} \approx 1.19\,\text{GB} \approx 1.2\,\text{GB}$。</li>
    <li><strong>单 Token KV Cache 字节数</strong>（K 和 V 各一份，跨 28 层）：</li>
  </ul>

$$
S_{\text{KV,tok}} = 2 \times L \times H_{\text{kv}} \times d_{\text{head}} \times \text{sizeof}(\text{BF16}) = 2 \times 28 \times 8 \times 128 \times 2 = 114{,}688\,\text{B} = 112\,\text{KiB/tok}
$$

  <ul>
    <li><strong>单 Block 字节数</strong>（<code>kvcache_block_size = 256</code>）：$S_{\text{block}} = 256 \times 112\,\text{KiB} = 28\,\text{MiB/block}$。</li>
    <li><strong>可用 KV 显存池</strong>（RTX 4070 8 GB，<code>gpu_memory_utilization = 0.9</code> → 总预算 $7.2\,\text{GB}$，扣除 $1.2\,\text{GB}$ 权重与 $\sim 0.8\,\text{GB}$ 激活峰值/CUDA Graph 内存池/上下文）：剩余约 $5.2\,\text{GB}$，对应约 $185\text{–}190$ 个物理 Block（最多容纳约 $4.8\times 10^4$ tokens）。</li>
    <li><strong>稳态并发 Batch Size $B$</strong>：在 Decode 中段，单序列平均上下文长度为 $\bar{L}_{\text{ctx}} \approx \bar{L}_{\text{in}} + \frac{1}{2}\bar{L}_{\text{out}} = 562 + 262 = 824\,\text{tokens}$。考虑 <code>block_size=256</code> 的末尾内部碎片（平均每序列浪费 $128$ tokens，有效占用约 $952$ tokens/seq）：</li>
  </ul>

$$
B_{\text{steady}} \approx \frac{48{,}000}{952} \approx 48\text{–}50\ \text{条并发序列}
$$

</div>

<div markdown="1" class="formula-card">
  <div class="box-label">Step 3.2 · Decode 单步 HBM 访存量与理论吞吐上界</div>
  在 Decode 阶段，每个 step 生成 $B$ 个新 token，必须从 GDDR6 显存读取<strong>全部模型权重一次</strong>以及<strong>批次内所有序列的全部历史 KV Cache</strong>：

$$
V_{\text{step}}(B) = V_W + B \cdot \bar{L}_{\text{ctx}} \cdot S_{\text{KV,tok}}
$$

  代入 $B = 48$、$\bar{L}_{\text{ctx}} = 824$：

$$
V_{\text{step}}(48) = 1.20\,\text{GB} + 48 \times 824 \times 114{,}688\,\text{B} = 1.20\,\text{GB} + 4.54\,\text{GB} = 5.74\,\text{GB/step}
$$

  以 RTX 4070 8GB GDDR6 标称峰值带宽 $\text{BW}_{\text{peak}} = 288\,\text{GB/s}$（注：128-bit 总线 @ 18 Gbps 为 $288\,\text{GB/s}$；部分 Laptop 16 Gbps 型号为 $256\,\text{GB/s}$）计算单步理论最短耗时与 Decode Roofline 上界：

$$
t_{\text{step}}^{\min}(48) = \frac{5.74\,\text{GB}}{288\,\text{GB/s}} \approx 19.93\,\text{ms}, \qquad \text{TP}_{\text{roofline}}(48) = \frac{48}{0.01993\,\text{s}} \approx 2{,}408\,\text{tok/s}
$$

  即使将批次无限放大（$B \to \infty$，权重读取被完全摊薄），Decode 吞吐仍被<strong>纯 KV Cache 读取带宽</strong>硬锁死在渐近上限：

$$
\text{TP}_{\text{KV-ceiling}} = \frac{\text{BW}_{\text{peak}}}{\bar{L}_{\text{ctx}} \cdot S_{\text{KV,tok}}} = \frac{288 \times 10^9\,\text{B/s}}{824 \times 114{,}688\,\text{B}} \approx 3{,}048\,\text{tok/s}
$$

</div>

现在反推 Nano-vLLM 实测的 **有效硬件带宽利用率**：
- **扣除 Prefill 耗时**：256 条请求的 $\sim 14.39\times 10^4$ 输入 tokens 在 Compute-Bound Prefill 阶段约消耗 $4.5\text{–}5.5\,\text{s}$，故纯 Decode 耗时约 $t_{\text{decode}} \approx 93.41 - 5.0 = 88.4\,\text{s}$，对应纯 Decode 有效吞吐 $\text{TP}_{\text{decode}} \approx \frac{133{,}966}{88.4} \approx 1{,}515\,\text{tok/s}$。
- **有效显存带宽**：在 $B \approx 48$ 下，平均每生成 1 个 token 的显存读写量为 $\frac{5.74}{48} \approx 0.120\,\text{GB/tok}$（计入激活中间态、KV 写入与 LM Head 输出约 $+5\%$，合计 $\sim 0.126\,\text{GB/tok}$），则实际持续有效带宽为：

$$
\text{BW}_{\text{eff}} \approx 1{,}515\,\text{tok/s} \times 0.126\,\text{GB/tok} \approx 191\,\text{GB/s}
$$

- **带宽利用率**：相对于 $288\,\text{GB/s}$ 峰值达到 **~66.3%**（若按 Laptop 16 Gbps 的 $256\,\text{GB/s}$ 计，高达 **~74.6%**）！

剩余约 **25%–34%** 的性能鸿沟并非来自 Python 开销，而是由三大系统因素构成：
1. **尾部批次收缩（Wave Tail Effect）**：256 条请求的长度各不相同，当最后一批长序列收尾时，并发度 $B$ 从 48 跌落至 $16 \to 8 \to 1$，单 token 均摊权重流量 $V_W / B$ 从 $25\,\text{MB}$ 暴涨至 $1.2\,\text{GB}$。
2. **抢占与重算（Preemption Churn）**：`Scheduler.schedule()` 在显存紧张时抢占 `running` 队尾并释放其 KV Block；由于随机 Prompt 无法命中 Prefix Cache，被抢占序列重新进入 Prefill 时必须重算全部历史 token。
3. **CUDA Graph 向上补齐（Padding）**：`ModelRunner.run_model()` 将非对齐批次（如 $B=33$）向上取整到 `graph_bs`（如 $48$），虽然 `slot_mapping=-1` 与 `context_lens=0` 跳过了冗余 KV 写/读，但 QKV/MLP 线性层仍对补齐槽位执行了多余计算。

---

## Part B：Nano-vLLM 五大核心工程扩展实战蓝图

吃透 `nano-vllm` 最好的方式是亲手把它往生产级能力演进。以下 5 个扩展按从外围到核心的工程难度递增，每一项都直接锚定真实源文件与函数签名。

---

### <span class="step-badge">Extension 1</span> 扩展 Top-k / Top-p（Nucleus）采样与 Greedy 支持

**现状诊断**：当前 `nanovllm/sampling_params.py` 仅支持 `temperature > 1e-10`（甚至显式 `assert` 禁止了 greedy 采样），`nanovllm/layers/sampler.py` 仅用 4 行代码完成了温度缩放 + Gumbel-Max 采样。

**改造清单**：
1. `nanovllm/sampling_params.py`：新增 `top_k: int = -1`（`-1` 表示禁用）、`top_p: float = 1.0`，放宽 `temperature >= 0.0`（`0.0` 走贪婪 `argmax`）。
2. `nanovllm/engine/sequence.py`：在 `Sequence.__init__` 中保存 `self.top_k` 与 `self.top_p`。**注意**：无需修改 `Sequence.__getstate__`！因为 `ModelRunner.run()`（`model_runner.py:216-218`）只在 `self.rank == 0` 上执行 `prepare_sample()` 与 `self.sampler()`，非 0 号 TP worker 从不接触采样参数。
3. `nanovllm/engine/model_runner.py`：修改 `prepare_sample(seqs)` 返回三元组 `(temperatures, top_ks, top_ps)`（均使用 `pin_memory=True` + `.cuda(non_blocking=True)`）。
4. `nanovllm/layers/sampler.py`：实现**零 GPU→CPU 同步、完全兼容 `@torch.compile`** 的批量 Top-k + Top-p 采样器。

```python
# 1) nanovllm/sampling_params.py
from dataclasses import dataclass

@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_k: int = -1          # -1 表示不截断（等价于 vocab_size）
    top_p: float = 1.0       # 1.0 表示不截断

    def __post_init__(self):
        assert self.temperature >= 0.0, "temperature must be non-negative"
        assert self.top_k == -1 or self.top_k >= 1, "top_k must be -1 or >= 1"
        assert 0.0 < self.top_p <= 1.0, "top_p must be in (0, 1]"
```

```python
# 2) nanovllm/engine/model_runner.py -> prepare_sample & run
def prepare_sample(self, seqs: list[Sequence]):
    temperatures = torch.tensor([s.temperature for s in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
    top_ks = torch.tensor([s.top_k for s in seqs], dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
    top_ps = torch.tensor([s.top_p for s in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
    return temperatures, top_ks, top_ps

# 在 ModelRunner.run() 中：
# sample_args = self.prepare_sample(seqs) if self.rank == 0 else None
# token_ids = self.sampler(logits, *sample_args).tolist() if self.rank == 0 else None
```

```python
# 3) nanovllm/layers/sampler.py（零 CPU 同步、可编译、在排序空间直接 Gumbel-Max 避免 scatter_）
import torch
from torch import nn

class Sampler(nn.Module):

    @torch.compile
    def forward(
        self,
        logits: torch.Tensor,         # [B, V]
        temperatures: torch.Tensor,   # [B]
        top_ks: torch.Tensor,         # [B], -1 表示禁用
        top_ps: torch.Tensor,         # [B], (0, 1]
    ) -> torch.Tensor:
        vocab_size = logits.size(-1)
        greedy_mask = temperatures <= 1e-6
        safe_temps = torch.where(greedy_mask, torch.ones_like(temperatures), temperatures)
        logits = logits.float().div(safe_temps.unsqueeze(1))

        # 升序排列：最大 logit 在末尾列 [-1]，对齐 vLLM V1 apply_top_k_top_p 的无分支设计
        logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

        # 1) Top-k 过滤：k <= 0 映射为 vocab_size（不截断）
        k = torch.where(top_ks > 0, top_ks.clamp(max=vocab_size), vocab_size)
        k_thresh_idx = (vocab_size - k).unsqueeze(1)                         # [B, 1]
        k_thresh = logits_sort.gather(dim=-1, index=k_thresh_idx)            # [B, 1]
        logits_sort = logits_sort.masked_fill(logits_sort < k_thresh, float("-inf"))

        # 2) Top-p (Nucleus) 过滤：升序累积概率 <= 1 - p 的尾部小概率词被屏蔽
        probs_sort = torch.softmax(logits_sort, dim=-1)
        probs_cumsum = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = probs_cumsum <= (1.0 - top_ps.unsqueeze(1))
        top_p_mask[:, -1] = False                                            # 至少保留概率最大的 1 个 token
        logits_sort = logits_sort.masked_fill(top_p_mask, float("-inf"))

        # 3) 在已排序空间直接重归一化并执行 Gumbel-Max，再 gather 映射回原词表 ID（省去 scatter_）
        probs_filtered = torch.softmax(logits_sort, dim=-1)
        gumbel_noise = torch.empty_like(probs_filtered).exponential_(1).clamp_min_(1e-10)
        sorted_sampled = probs_filtered.div(gumbel_noise).argmax(dim=-1, keepdim=True)
        sampled_tokens = logits_idx.gather(dim=-1, index=sorted_sampled).squeeze(-1)

        # 4) Greedy 路径直接取排序后最后一列（最大值索引），零图断（no graph break）
        greedy_tokens = logits_idx[:, -1]
        return torch.where(greedy_mask, greedy_tokens, sampled_tokens)
```

<div markdown="1" class="takeaway">
  **vLLM V1 生产对照（`vllm/v1/sample/ops/topk_topp_sampler.py`）**：上述升序排序 + `probs_sum <= 1 - p` + `top_p_mask[:, -1] = False` 的核心逻辑与 vLLM V1 的 `apply_top_k_top_p()` 完全一致。不同之处在于，对于 $V = 151{,}936$ 的大词表，全词表 `sort` 具有 $O(V \log V)$ 复杂度；因此 vLLM V1 在生产默认启用 `flashinfer_sample()`，利用 **Rejection Sampling（拒绝采样）** 在无需排序的情况下完成数学等价的 Top-k/Top-p 采样。
</div>

---

### <span class="step-badge">Extension 2</span> 升级为全统一混合批 Chunked Prefill（消除 ITL 队头阻塞）

**现状诊断**：细读 `upstream/nanovllm/engine/scheduler.py` 会发现，当前版本已经实现了**仅限第一条 Prefill 序列的切片**（`line 42: if remaining < num_tokens and scheduled_seqs: break`），但仍存在三大结构性限制：
1. **Prefill / Decode 硬互斥**（`line 54: if scheduled_seqs: return scheduled_seqs, True`）：只要队列里有一条等待 Prefill 的序列，所有正在 Decode 的请求就必须整步挂起，引发严重的 **ITL（Inter-Token Latency）尖刺**。
2. **仅允许第 1 条 Prefill 切片**：第 2 条序列若无法完整塞入 `remaining` 预算就会被丢弃，浪费 Compute-Bound 算力。
3. **语义混用**：`Sequence.num_cached_tokens` 同时承担了「前缀缓存命中数」与「已计算完成数」两个职责，`ModelRunner` 也不得不维护 `prepare_prefill` 与 `prepare_decode` 两套并行逻辑。

**改造蓝图（对齐 vLLM V1 `vllm/v1/core/sched/scheduler.py`）**：

1. **`nanovllm/engine/sequence.py`**：显式新增 `self.num_computed_tokens = 0`，将前缀缓存命中与计算进度解耦；定义 `@property def num_uncomputed_tokens(self): return self.num_tokens - self.num_computed_tokens`。
2. **`nanovllm/engine/scheduler.py`**：重构 `schedule() -> list[Sequence]`（彻底移除 `is_prefill` 布尔值），采用 **Running 优先（保障 Decode ITL）+ Waiting 拼车（填满 `max_num_batched_tokens`）** 的统一 Token 预算循环：

```python
# nanovllm/engine/scheduler.py（统一混合批 Chunked Prefill 调度核心）
def schedule(self) -> list[Sequence]:
    scheduled_seqs: list[Sequence] = []
    token_budget = self.max_num_batched_tokens

    # Pass 1: 优先调度 running（包含 Decode 和未完成的 Chunked Prefill），保障低 ITL
    next_running = deque()
    while self.running and len(scheduled_seqs) < self.max_num_seqs and token_budget > 0:
        seq = self.running.popleft()
        num_new_tokens = min(seq.num_uncomputed_tokens, token_budget)
        # 检查是否需要为新 token 追加 KV Block（Decode 边界或动态按块分配）
        while not self.block_manager.can_append_tokens(seq, num_new_tokens):
            if self.running:
                self.preempt(self.running.pop())
            else:
                self.preempt(seq)
                seq = None
                break
        if seq is None:
            continue
        self.block_manager.may_append_tokens(seq, num_new_tokens)
        seq.num_scheduled_tokens = num_new_tokens
        token_budget -= num_new_tokens
        scheduled_seqs.append(seq)
        next_running.append(seq)
    next_running.extend(self.running)
    self.running = next_running

    # Pass 2: 用剩余 token_budget 从 waiting 吸收任意条 Prefill（允许任意一条被切片）
    while self.waiting and len(scheduled_seqs) < self.max_num_seqs and token_budget > 0:
        seq = self.waiting[0]
        num_cached_blocks = self.block_manager.can_allocate(seq)
        if num_cached_blocks == -1:
            break
        self.block_manager.allocate(seq, num_cached_blocks)
        seq.num_computed_tokens = num_cached_blocks * self.block_size
        num_new_tokens = min(seq.num_uncomputed_tokens, token_budget)
        seq.num_scheduled_tokens = num_new_tokens
        seq.status = SequenceStatus.RUNNING
        self.waiting.popleft()
        self.running.append(seq)
        token_budget -= num_new_tokens
        scheduled_seqs.append(seq)

    assert scheduled_seqs
    return scheduled_seqs
```

3. **`nanovllm/engine/model_runner.py` + `layers/attention.py` + `layers/embed_head.py`**：
   - 将 `prepare_prefill` 与 `prepare_decode` 合并为统一 `prepare_batch(seqs)`：对每条序列（无论 `seqlen_q == 1` 的 Decode 还是 `seqlen_q > 1` 的 Prefill 切片），统一构造 `start = seq.num_computed_tokens`、`end = start + seq.num_scheduled_tokens`、`cu_seqlens_q`、`cu_seqlens_k`、`slot_mapping` 以及 `block_tables`。
   - **纯 Decode 快速通道保留 CUDA Graph**：当 `max_seqlen_q == 1` 时，设置 `is_pure_decode = True`，继续命中 `self.graphs[...].replay()` 与 `flash_attn_with_kvcache`；当 `max_seqlen_q > 1`（纯 Prefill 或混合批）时，走统一的 `flash_attn_varlen_func(q, k_cache, v_cache, ..., block_table=context.block_tables)`——FlashAttention 原生支持在同一 varlen batch 内混合 `seqlen_q = 1` 与 `seqlen_q = 512`！
   - **避免中间 Prefill 切片浪费 LM Head 计算**：在 `ParallelLMHead.forward()`（`embed_head.py:56-66`）中，仅对**本步完成全部 Prompt 或处于 Decode 阶段**的序列（即 `seq.num_computed_tokens + seq.num_scheduled_tokens == seq.num_tokens`）提取末位 hidden state 参与词表投影，中间切片直接跳过 LM Head GEMM 与采样。

---

### <span class="step-badge">Extension 3</span> 修复 `BlockManager` 的 $O(N)$ `deque.remove()` 并加入 Prefix Cache 命中率指标

**瓶颈定位**：在 `upstream/nanovllm/engine/block_manager.py:86-88` 中，当某条新序列的 Prefix Hash 命中了一个 `ref_count == 0` 的已释放块（尚未被 LRU 淘汰）时，需要将其从 `free_block_ids` 队列中间「复活」：

```python
# upstream/nanovllm/engine/block_manager.py:85-88
else:
    block.ref_count = 1
    self.free_block_ids.remove(block_id)   # ⚠️ O(N) 线性扫描！
    self.used_block_ids.add(block_id)
```

在 RTX 4070（~185 blocks）上这行代码几乎无感；但当迁移到 H100 80 GB 并调小 `block_size=16` 时，总物理块数 $N$ 可突破 $10^5$。若一批 64 条共享长系统提示词的请求同时复活数百个缓存块，单步调度就会触发数千万次指针遍历，直接把 Python 主线程卡死在几十毫秒！

**$O(1)$ 侵入式双向链表改造（1:1 复刻 vLLM V1 `FreeKVCacheBlockQueue`）**：
参考 `upstream-vllm/vllm/v1/core/kv_cache_utils.py:248-420`，直接在 `Block` 对象本身挂载 `prev_free` / `next_free` 指针（零额外 Node 对象分配），并使用头尾哨兵节点消除所有空指针分支：

```python
# nanovllm/engine/block_manager.py
from collections import deque

class Block:
    __slots__ = ("block_id", "ref_count", "hash", "token_ids", "prev_free", "next_free")

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids: list[int] = []
        self.prev_free: Block | None = None
        self.next_free: Block | None = None

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class FreeBlockQueue:
    """O(1) popleft / append / remove 侵入式双向链表（对齐 vLLM V1 FreeKVCacheBlockQueue）"""

    def __init__(self, blocks: list[Block]):
        self.num_free_blocks = len(blocks)
        self.fake_head = Block(-1)
        self.fake_tail = Block(-1)
        prev = self.fake_head
        for blk in blocks:
            prev.next_free = blk
            blk.prev_free = prev
            prev = blk
        prev.next_free = self.fake_tail
        self.fake_tail.prev_free = prev

    def __len__(self) -> int:
        return self.num_free_blocks

    def popleft(self) -> Block:
        blk = self.fake_head.next_free
        assert blk is not None and blk is not self.fake_tail, "No free blocks"
        nxt = blk.next_free
        self.fake_head.next_free = nxt
        nxt.prev_free = self.fake_head
        blk.prev_free = blk.next_free = None
        self.num_free_blocks -= 1
        return blk

    def append(self, blk: Block) -> None:
        assert blk.prev_free is None and blk.next_free is None
        last = self.fake_tail.prev_free
        last.next_free = blk
        blk.prev_free = last
        blk.next_free = self.fake_tail
        self.fake_tail.prev_free = blk
        self.num_free_blocks += 1

    def remove(self, blk: Block) -> None:
        prev, nxt = blk.prev_free, blk.next_free
        assert prev is not None and nxt is not None, f"Block {blk.block_id} not in free queue"
        prev.next_free = nxt
        nxt.prev_free = prev
        blk.prev_free = blk.next_free = None
        self.num_free_blocks -= 1
```

同时，参考 `upstream-vllm/vllm/v1/metrics/stats.py:40-100` 的 `CachingMetrics`，在 `BlockManager` 中加入**滑动窗口 Prefix Cache 命中率统计**：

```python
class PrefixCacheMetrics:
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.history: deque[tuple[int, int]] = deque()   # (query_tokens, hit_tokens)
        self.window_queries = 0
        self.window_hits = 0

    def observe(self, query_tokens: int, hit_tokens: int):
        if query_tokens <= 0:
            return
        self.history.append((query_tokens, hit_tokens))
        self.window_queries += query_tokens
        self.window_hits += hit_tokens
        if len(self.history) > self.window_size:
            old_q, old_h = self.history.popleft()
            self.window_queries -= old_q
            self.window_hits -= old_h

    @property
    def hit_rate(self) -> float:
        return self.window_hits / self.window_queries if self.window_queries > 0 else 0.0
```

在 `BlockManager.allocate(seq, num_cached_blocks)` 末尾调用 `self.metrics.observe(seq.num_prompt_tokens, num_cached_blocks * self.block_size)`，并将原 `self.free_block_ids.remove(block_id)` 替换为 `self.free_queue.remove(block)`，时间复杂度即由 $O(N)$ 降至严格 $O(1)$。

---

### <span class="step-badge">Extension 4</span> 为 `LinearBase` 与 `loader.py` 扩展 FP8（W8A8）与 W4A16 量化

**现状诊断**：`nanovllm/layers/linear.py` 中所有线性层均直接继承 `LinearBase`、以 `hf_config.dtype`（BF16）创建权重并调用 `F.linear`；`nanovllm/utils/loader.py` 仅遍历 `*.safetensors` 按名称匹配权重并分发给 `param.weight_loader`。

**核心改造设计（FP8 W8A8 动态激活量化 + `torch._scaled_mm`）**：
RTX 4070（Ada SM89）与 H100（Hopper SM90）原生配备 `float8_e4m3fn` Tensor Core，PyTorch 2.4+ 通过 `torch._scaled_mm` 直接暴露硬件 FP8 GEMM。关键工程要点在于**将量化策略抽象为可插拔的 `quant_method`，并保证 TP 切分与权重/缩放因子加载一致**：

```python
# nanovllm/layers/linear.py（新增 FP8 W8A8 量化方法与 LinearBase 钩子）
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0

class FP8LinearMethod:
    """W8A8 动态 per-token 激活量化 + per-channel 权重量化（兼容 Ada SM89 / Hopper SM90）"""

    def create_weights(self, layer: LinearBase, input_size_per_partition: int, output_size_per_partition: int):
        layer.weight = nn.Parameter(
            torch.empty(output_size_per_partition, input_size_per_partition, dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        # per-channel weight_scale: [output_size_per_partition, 1]
        layer.weight_scale = nn.Parameter(
            torch.empty(output_size_per_partition, 1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.weight.weight_loader = layer.weight_loader
        # RowParallelLinear 沿 input_dim(dim=1) 切分，但 per-channel weight_scale 仅与 output_dim(dim=0) 相关，需广播复制！
        layer.weight_scale.weight_loader = (
            layer.scale_weight_loader if hasattr(layer, "scale_weight_loader") else layer.weight_loader
        )

    def apply(self, layer: LinearBase, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        # 1) 动态 per-token 量化激活：x_scale 形状 [M, 1]，float32
        x_scale = x_2d.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12) / FP8_MAX
        x_fp8 = (x_2d.float() / x_scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        # 2) torch._scaled_mm 要求矩阵 B (weight.t()) 为列主序（即 weight 行主序连续）
        out = torch._scaled_mm(
            x_fp8,
            layer.weight.t(),
            scale_a=x_scale,
            scale_b=layer.weight_scale.t(),
            out_dtype=x.dtype,
            bias=bias,
        )
        return out.reshape(*orig_shape[:-1], -1)
```

在 `loader.py` 与各 TP 线性层中必须同步处理的 3 个易错细节：
1. **打包权重与 `weight_scale` 的联合映射**：Qwen3 FP8 checkpoint 中同时存在 `q_proj.weight` 与 `q_proj.weight_scale_inv`（或 `weight_scale`）。`loader.py` 现有逻辑 `if k in weight_name: param_name = weight_name.replace(k, v)` 会自动将 `q_proj.weight_scale` 映射为 `qkv_proj.weight_scale` 并带上 `shard_id="q"`——只要 `QKVParallelLinear.weight_loader` 和 `MergedColumnParallelLinear.weight_loader` 对 2D 的 `weight_scale`（`[N_local, 1]`）同样按 `tp_dim = 0` 切分拷贝即可！
2. **`RowParallelLinear` 的缩放因子不能按列切分**：`RowParallelLinear` 的 `tp_dim = 1`（输入维切分），但 per-channel `weight_scale` 形状是 `[output_size, 1]`（输出维全量复制）。因此必须给 `RowParallelLinear` 单独提供 `scale_weight_loader` 直接全量 `copy_`，并且 `dist.all_reduce(y)` 必须在 `torch._scaled_mm` 输出的 **BF16 精度**上执行，绝不可在 FP8 空间规约。
3. **W4A16（AWQ / GPTQ）对比**：若目标不是提速 Prefill 而是极限压缩低并发显存占用，可将 `weight` 替换为按 8 个 INT4 打包的 `qweight`（`torch.int32`，形状 `[K // 8, N_local]`）、分组 `scales`（`[K // group_size, N_local]`）和 `qzeros`，在 `apply()` 中调用融合反量化 GEMM（如 Marlin / Triton W4A16 内核）。W4A16 将权重带宽 $V_W$ 砍至 $1/4$（Qwen3-0.6B 权重从 $1.2\,\text{GB}$ 降至 $0.3\,\text{GB}$），但反量化计算本身会增加高算强 Prefill 的开销；而 FP8 W8A8 同时获得 $2\times$ 权重带宽与 $2\times$ Tensor Core 算力。

---

### <span class="step-badge">Extension 5</span> 构建 OpenAI 兼容的流式 HTTP 服务（FastAPI + `asyncio`）

**现状诊断**：`upstream/nanovllm/engine/llm_engine.py` 的 `generate()` 是阻塞式离线接口，仅在请求完全结束（`if seq.is_finished`）后批量返回结果，无法输出增量 SSE（Server-Sent Events）流，也无法在生成中途接收新请求。

**核心改造分三步**：
1. **改造 `LLMEngine.step()` 输出单步增量 Token**：将 `llm_engine.py:54` 从过滤 `seq.is_finished` 改为返回所有本步产生新 token 的 `(seq.seq_id, seq.last_token, seq.is_finished)`，同时新增 `abort_request(seq_id)` 接口，用于在客户端断连时立即从 `waiting`/`running` 移除并调用 `block_manager.deallocate(seq)` 归还 KV Block。
2. **构建单进程异步驱动器 `AsyncLLMEngine` + 增量 UTF-8 安全解码**：在后台 `asyncio.Task` 中驱动 `step()`，每步之间通过 `await asyncio.sleep(0)` 让出事件循环（允许 FastAPI 接收新请求并推送 SSE 帧，同时**完全避免多线程并发修改 `Scheduler` 状态的数据竞争**）。注意中文等多字节 UTF-8 字符可能横跨 2–3 个 BPE token，直接解码单个 `token_id` 会产生乱码 ``，必须通过增量前缀差值并延迟输出尾部不完整字节来保证文本完整性。
3. **暴露 FastAPI `/v1/chat/completions` 流式接口**：

```python
# server.py（可直接挂载在扩展后的 nanovllm 之上）
import asyncio, json, time, uuid
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.sampling_params import SamplingParams


class AsyncLLMEngine:
    def __init__(self, model_path: str, **kwargs):
        self.engine = LLMEngine(model_path, **kwargs)
        self.queues: dict[int, asyncio.Queue[tuple[int, bool]]] = {}
        self.has_work = asyncio.Event()
        self._loop_task: asyncio.Task | None = None

    def start(self):
        self._loop_task = asyncio.create_task(self._background_step_loop())

    async def _background_step_loop(self):
        while True:
            if self.engine.is_finished():
                self.has_work.clear()
                await self.has_work.wait()
            # step_stream() 返回 [(seq_id, new_token_id, is_finished), ...]
            step_deltas = self.engine.step_stream()
            for seq_id, token_id, finished in step_deltas:
                if q := self.queues.get(seq_id):
                    q.put_nowait((token_id, finished))
            await asyncio.sleep(0)  # 让出事件循环，处理新 HTTP 请求入队与 SSE flush

    async def generate_stream(self, prompt_ids: list[int], sp: SamplingParams):
        seq_id = self.engine.add_request_with_id(prompt_ids, sp)
        q: asyncio.Queue[tuple[int, bool]] = asyncio.Queue()
        self.queues[seq_id] = q
        self.has_work.set()
        generated_ids: list[int] = []
        emitted_len = 0
        try:
            while True:
                token_id, finished = await q.get()
                generated_ids.append(token_id)
                full_text = self.engine.tokenizer.decode(generated_ids, skip_special_tokens=True)
                # 若末尾出现 UTF-8 替换符 U+FFFD 且尚未结束，暂缓输出等待下一个 byte token
                if not finished and full_text.endswith("\ufffd"):
                    continue
                delta = full_text[emitted_len:]
                emitted_len = len(full_text)
                if delta or finished:
                    yield delta, finished
                if finished:
                    break
        except asyncio.CancelledError:
            self.engine.abort_request(seq_id)   # 客户端断连立即回收 KV Block
            raise
        finally:
            self.queues.pop(seq_id, None)


class ChatRequest(BaseModel):
    model: str = "Qwen3-0.6B"
    messages: list[dict[str, str]]
    temperature: float = 0.6
    max_tokens: int = 256
    stream: bool = True


app = FastAPI()
async_engine: AsyncLLMEngine | None = None

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, raw_request: Request):
    prompt = async_engine.engine.tokenizer.apply_chat_template(
        req.messages, tokenize=False, add_generation_prompt=True
    )
    prompt_ids = async_engine.engine.tokenizer.encode(prompt)
    sp = SamplingParams(temperature=req.temperature, max_tokens=req.max_tokens)
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    async def event_stream():
        async for delta, finished in async_engine.generate_stream(prompt_ids, sp):
            if await raw_request.is_disconnected():
                break
            chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": req.model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": delta} if delta else {},
                    "finish_reason": "stop" if finished else None,
                }],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
```

<div markdown="1" class="takeaway">
  **vLLM V1 生产对照（`vllm/v1/engine/async_llm.py` + `core.py` + `detokenizer.py`）**：上述单进程方案在并发数十路时非常轻量，但在数百并发下，FastAPI JSON 序列化、Tokenizer 编解码与 `step()` 共享同一个 Python GIL，会导致 GPU Decode 出现微秒到毫秒级的抖动。vLLM V1 因此将架构彻底拆分为多进程：**API Server / `AsyncLLM` 进程**（负责 HTTP、Tokenization 与 `IncrementalDetokenizer`）通过 ZMQ IPC 异步对接独立的 **`EngineCore` 进程**（专心执行纯调度与 GPU 驱动），实现了真正的控制面/数据面隔离。
</div>

---

## Capstone：全栈架构与源码排障综合思考题

{% details 思考题 1（BlockManager 与 Prefix Cache 边界陷阱）：为什么 `can_allocate()` 只匹配前 `seq.num_blocks - 1` 个块？ %}
**问题**：查看 `upstream/nanovllm/engine/block_manager.py:62`：
```python
for i in range(seq.num_blocks - 1):
```
假如我们向引擎连续发送 2 条完全相同的 1,024-token 请求（`block_size = 256`，共 4 个满块），如果把循环边界改成 `range(seq.num_blocks)` 试图命中全部 4 个块，整个前向链路会在哪一行精准崩溃？

**源码级解答**：
1. 若全部 4 个块均命中，则 `num_cached_blocks = 4`，`seq.num_cached_tokens = 1024 == seq.num_tokens`。
2. 在 `Scheduler.schedule()`（`scheduler.py:39`）中计算得出 `num_tokens = seq.num_tokens - 4 * 256 = 0`，进而 `seq.num_scheduled_tokens = 0`。
3. 进入 `ModelRunner.prepare_prefill()`（`model_runner.py:139-146`），该序列向 `input_ids` 添加 0 个 token，`cu_seqlens_q` 中前后两项相等（`seqlen_q = 0`）。如果整个 batch 只有这条序列，`input_ids` 为空张量，直接触发 FlashAttention 异常；即使批次里还有其他序列，进入 `ParallelLMHead.forward()`（`embed_head.py:59`）：
   ```python
   last_indices = context.cu_seqlens_q[1:] - 1
   ```
   当第 0 条序列 `cu_seqlens_q = [0, 0, ...]` 时，`last_indices[0] = -1`——它不会报错，而是**静默地错取批次中最后一条序列的最后一个 token 的 hidden state** 作为当前序列的首个生成 logits！
4. 因此，无论 Nano-vLLM 还是 vLLM V1，都**必须至少保留最后一个未缓存块（至少 1 个 token）重新前向计算**，从而产出用于采样第一个输出 token 的 logits。
{% enddetails %}

{% details 思考题 2（多卡 TP + Preemption 场景下的共享内存溢出排障）：1 MiB `SharedMemory` 何时爆炸？ %}
**问题**：结合 `Sequence.__getstate__()`（`sequence.py:72-74`）、`Scheduler.preempt()`（`scheduler.py:75-79`）以及 `ModelRunner.__init__` / `write_shm()`（`model_runner.py:43, 76-83`），分析当 `tensor_parallel_size = 4` 且发生高并发抢占时，为什么可能突然触发 `ValueError: memoryview assignment: lvalue and rvalue have different structures`？该如何从根源修复？

**源码级解答**：
1. `ModelRunner.__init__` 创建的共享内存固定为 `size = 2**20`（恰好 **1 MiB**）。
2. 正常 Decode 阶段，`seq.is_prefill == False`，`Sequence.__getstate__()` 仅打包 `self.last_token`（单个整数）+ `block_table`，每条序列序列化后仅几十字节，1 MiB 绰绰有余。
3. 但当显存耗尽触发 `Scheduler.preempt(seq)` 时，第 77 行将 `seq.is_prefill = True` 复位并把序列放回 `waiting` 队首。当该序列重新进入 Prefill 时，`Sequence.__getstate__()` 会打包**完整的 `self.token_ids`**（Prompt + 此前已生成的全部 Completion tokens）！
4. 在 Python `pickle` 协议下，一个整数在 `[256, 65535]` 范围内占 3 字节（含操作码），加上列表封装与 `block_table`，若单批聚合了大量长序列（例如调大了 `max_num_batched_tokens` 或多条 32K 历史序列在 Chunked Prefill 首块被同步发送——注意当前 `__getstate__` 甚至没有切片只发 `[start:end]`，而是把整条 `self.token_ids` 全部发给 Worker！），`len(data)` 一旦超过 `1,048,572` 字节，`self.shm.buf[4:n+4] = data` 就会因为超出共享内存缓冲区长度而抛出 `ValueError`。
5. **修复方案**：短期在 `Sequence.__getstate__()` 中仅切片发送当前调度区间 `self.token_ids[start:end]`（并按 `max_num_batched_tokens` 动态计算 SHM 大小）；长期则效仿 vLLM V1 的持久化 `InputBatch` / `CachedRequestState` 设计——Worker 常驻请求状态，每步 IPC 仅传输增量 token diff。
{% enddetails %}

{% details 思考题 3（CUDA Graph 回放的静默精度污染诊断）：删掉 `slot_mapping.fill_(-1)` 和 `context_lens.zero_()` 会发生什么？ %}
**问题**：阅读 `ModelRunner.run_model()`（`model_runner.py:200-212`）与 `store_kvcache_kernel`（`layers/attention.py:21-30`）。假设前一步 Decode 批次大小为 $B_1 = 30$（命中 `graph_bs = 32`），当前步为 $B_2 = 17$（同样命中 `graph_bs = 32`）。若注释掉以下两行，分别会引发什么故障？
```python
graph_vars["slot_mapping"].fill_(-1)   # line 206
graph_vars["context_lens"].zero_()     # line 208
```

**源码级解答**：
1. **删掉 `slot_mapping.fill_(-1)` → 极其隐蔽的 KV Cache 静默破坏**：
   - CUDA Graph 录制时绑定的静态输入长度固定为 `32`。当 $B_2 = 17$ 覆写 `slot_mapping[:17]` 后，索引 `[17:30]` 残留的是上一步 $B_1 = 30$ 中其他序列的**合法物理 KV 槽位号**！
   - 回放 Graph 时，Triton `store_kvcache_kernel[(32,)]` 启动 32 个线程块；索引 17–29 读取到的 `slot != -1`，于是绕过 `if slot == -1: return` 防护，把补齐槽位算出的垃圾 K/V 向量**直接覆盖写入到其他正在运行序列的 KV Cache 中**！程序完全不会崩溃，只会让线上其他用户的输出莫名其妙胡言乱语。
2. **删掉 `context_lens.zero_()` → 非法显存访问或带宽浪费**：
   - `context_lens[17:30]` 残留正长度，`flash_attn_with_kvcache` 会按 `block_tables[17:30]` 去读取历史 KV；若残留的 `block_tables` 中包含 `-1`（来自 `prepare_block_tables` 的填充值）或已被回收重分配的块，轻则白白消耗 GDDR6 带宽读取无用 KV，重则因越界索引 `-1` 直接触发 `CUDA error: an illegal memory access was encountered` 导致整个进程宕机。
{% enddetails %}

{% details 思考题 4（生产 RAG 负载下的 Roofline 瓶颈诊断与扩展优先级排序） %}
**问题**：假设你要将扩展后的 Nano-vLLM 部署在单卡 RTX 4070（8 GB，288 GB/s）上运行 Qwen3-0.6B，服务一个在线 RAG 场景：80% 请求共享同一段 2,048-token 的系统提示词与背景知识，平均输出 128 tokens，稳态并发 32 路，业务对 P99 TTFT 与 ITL 有严格 SLA。
1. 请对 **Extension 2（混合批 Chunked Prefill）**、**Extension 3（$O(1)$ FreeQueue + 缓存指标）**、**Extension 4（FP8 W8A8 量化）**、**Extension 5（SSE 流式服务）** 给出上线优先级排序。
2. 用 Roofline 公式定量证明：在该负载的 Decode 阶段，**仅做 FP8 W8A8 权重量化**为什么提速幅度远不如直觉中的 $2\times$？要想突破 Decode 吞吐瓶颈，下一步该量化什么？

**源码与数学解答**：
1. **优先级排序**：**Extension 5（SSE 流式） ≈ Extension 2（混合批 Chunked Prefill） > Extension 3（命中率监控 & $O(1)$ 队列） > Extension 4（FP8 W8A8）**。
   - SSE 流式将用户感知延迟从整段生成耗时降至首个 token 的 TTFT；混合批 Chunked Prefill 避免 20% 未命中缓存的长 RAG 文档 Prefill 阻塞在线 32 路 Decode 的 ITL；命中率指标用于确认 80% 共享前缀确实按 `block_size=256` 对齐生效。
2. **FP8 W8A8 在大上下文并发 Decode 中收益受限的定量证明**：
   - 在 $B = 32$、平均上下文 $\bar{L}_{\text{ctx}} = 2{,}048 + 64 = 2{,}112$ 下，虽然 80% 的共享前缀在**物理显存容量**上只占一份（使 8 GB 显存能够装下 32 路并发），但标准 `flash_attn_with_kvcache` 在每个 Decode step 对批次内每条序列仍独立扫描其完整逻辑上下文 KV（除非引入 Cascade Attention / 共享前缀融合算子）。
   - 单步 KV Cache 逻辑读取量为 $V_{\text{KV}} = 32 \times 2{,}112 \times 112\,\text{KiB} \approx 7.57\,\text{GB/step}$，而 BF16 权重仅为 $V_W = 1.20\,\text{GB}$，仅占总访存量的 $\frac{1.20}{1.20 + 7.57} = 13.7\%$。
   - 即使 FP8 W8A8 将 $V_W$ 砍半至 $0.60\,\text{GB}$，单步总 HBM 访存量也仅从 $8.77\,\text{GB}$ 降至 $8.17\,\text{GB}$，理论 Decode 提速上限为：

$$
\frac{V_W + V_{\text{KV}}}{\frac{1}{2}V_W + V_{\text{KV}}} - 1 = \frac{8.77}{8.17} - 1 \approx \mathbf{7.3\%}
$$

   - **真正突破瓶颈的方向**：启用 **FP8 KV Cache**（将 `self.kv_cache` 从 BF16 量化为 `float8_e4m3fn`，直接把 $V_{\text{KV}}$ 砍半至 $3.78\,\text{GB}$，理论 Decode 提速近 $1.8\times$ 且翻倍显存并发容量）并结合 **Cascade / Prefix-Shared Attention** 复用 L2 Cache 中的共享前缀 KV！
{% enddetails %}
