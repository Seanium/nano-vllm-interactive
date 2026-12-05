---
title: 从 Nano-vLLM 到生产级 vLLM V1：源码级架构演进
---

前七章我们逐行拆解了 `nano-vllm` 的 ~1,200 行核心代码，它以极低的认知负担完整呈现了现代 LLM 推理引擎的四大基石：Paged KV + 前缀哈希缓存、Continuous Batching、张量并行算子层、以及静态 CUDA Graph 捕获。

但当你把这样一个教学级引擎推入真实的生产环境——面对每秒数百并发的 HTTP SSE 流式请求、128K 超长上下文、Gemma-3 / Llama-4 / Bamba 这类混合注意力与状态空间模型（SSM）、DeepSeek-V3 级别的超大 MoE 专家并行集群，以及严格的 TTFT（首字延迟）与 ITL（词间延迟）SLO——`nano-vllm` 的极简假设会在七个关键位置撞墙。本章直接对照真实 **vLLM V1** 上游源码（`vllm/v1/` 与 `docs/design/`），用源码级视角打通这七次架构跃迁。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card">
    **控制面解耦与零气泡调度**
    从单进程 GIL 串行循环跃迁至 ZMQ 进程隔离 `EngineCoreProc`、统一 Token Budget 的 Chunked Prefill 以及 CPU/GPU 重叠的 `AsyncScheduler`。
  </div>
  <div markdown="1" class="guide-card">
    **内存、编译与解码加速**
    从同构全注意力页表跃迁至 `HybridKVCacheCoordinator` 统一页池、`Piecewise + Full` 分段 CUDA Graph，以及原生融合进调度器的 Speculative Decoding 与 Bitmask 结构化输出。
  </div>
  <div markdown="1" class="guide-card">
    **分布式集群与 MoE 扩展**
    从单机 TP 跃迁至基于 NIXL RDMA 租约的 PD 分离架构、多级 KV Offloading，以及面向 MoE 的 DP+EP、`FusedMoEModularKernel`、DBO 双微批重叠与 EPLB 动态负载均衡。
  </div>
</div>

下面先通过交互式架构对照面板，直观浏览 `nano-vllm` 与生产级 **vLLM V1** 在核心子系统上的逐项演进：

<div class="interactive-widget" data-widget="nv-v1-diff"></div>

---

## <span class="step-badge">Step 1</span> 进程隔离的 EngineCore 与 ZeroMQ 异步流式管线

### 1.1 Nano-vLLM 的单进程 GIL 瓶颈

回顾 `nanovllm/engine/llm_engine.py` 的 `LLMEngine`：在它的单进程主循环里，`AutoTokenizer.encode()`、`Scheduler.schedule()`、Rank 0 的 `ModelRunner.call("run", ...)` 与 `AutoTokenizer.decode()` 全部挤在同一个 Python 进程里同步执行：

```python
# nanovllm/engine/llm_engine.py (L49-55)
def step(self):
    seqs, is_prefill = self.scheduler.schedule()
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    return outputs, num_tokens
```

在离线批量评测中这毫无问题；但在线服务（Online Serving）下，HTTP 请求解析、OpenAI API JSON 序列化、SSE 增量反分词（Detokenization）、多模态图像解码以及 Python 垃圾回收（GC）会与 GPU 调度循环剧烈争抢同一把 **Python GIL**。假设单步 Decode 的 GPU 计算时间 $T_{\text{gpu}} = 12\text{ ms}$，而前端处理 200 路并发 SSE 输出的 CPU + GIL 抖动为 $T_{\text{cpu\_api}} = 6\text{ ms}$，则 GPU 有效利用率直接跌落至：

$$\eta_{\text{gpu}} = \frac{T_{\text{gpu}}}{T_{\text{gpu}} + T_{\text{cpu\_api}}} = \frac{12}{12 + 6} \approx 66.7\%$$

### 1.2 vLLM V1 的四类进程拓扑与 ZMQ 通信

根据 `docs/design/arch_overview.md` 与 `vllm/v1/engine/core.py`、`async_llm.py`、`core_client.py`，vLLM V1 将引擎彻底拆分为职责隔离的多进程架构。设部署总卡数为 $N = \text{DP} \times \text{PP} \times \text{TP}$，API Server 进程数为 $A$（默认 $A = \text{DP}$），则进程总数精确为：

$$P_{\text{total}} = A + \text{DP} + N + \mathbb{I}[\text{DP} > 1]$$

- **API Server Process（$A$ 个，`AsyncLLM`）**：运行 FastAPI/Uvicorn 事件循环、Tokenizer 编解码与多模态媒体加载线程（默认 8 线程），通过 `EngineCoreClient` 的多进程子类（`SyncMPClient` / `AsyncMPClient` / `DPAsyncMPClient` / `DPLBAsyncMPClient`，见 `vllm/v1/engine/core_client.py`）以 **ZeroMQ many-to-many 拓扑**连接所有 EngineCore。
- **EngineCore Process（$\text{DP}$ 个，`EngineCoreProc` / `DPEngineCoreProc`）**：每个 DP rank 独占一个无 HTTP 负载的纯调度进程。它在初始化尾部显式调用 `freeze_gc_heap()`（`vllm/v1/engine/core.py` L291）冻结启动期常驻对象，消除老年代 GC 停顿；随后进入 `run_busy_loop()` 持续泵送 GPU。
- **GPU Worker Process（$N$ 个）**：每卡一进程，持有模型权重、KV Cache 与 `GPUModelRunner`，接收来自所属 `EngineCore` 的 RPC 指令。
- **DP Coordinator Process（$\text{DP} > 1$ 时 1 个，`vllm/v1/engine/coordinator.py`）**：汇总各 DP rank 上报的负载计数与 KV Cache 使用率，并协调 MoE 同步前向步进。

看 `EngineCoreProc.run_busy_loop()`（`vllm/v1/engine/core.py` L1879–1958）如何做到“CPU 零闲置且不被前端阻塞”：

```python
# vllm/v1/engine/core.py (L1879-1890, 1947-1957)
@fault_tolerant_wrapper
def run_busy_loop(self):
    """Core busy loop of the EngineCore."""
    while self._handle_shutdown():
        # 1) Poll the input queue until there is work to do.
        self._process_input_queue()
        # Publish request counts before and after GPU step to ensure freshness.
        self._maybe_publish_request_counts()
        # 2) Step the engine core and return the outputs.
        self._process_engine_step()
        self._maybe_publish_request_counts()
    raise SystemExit
```

后台独立的输入线程通过 `zmq.DEALER` 套接字（与可选的 `zmq.XSUB` 协调套接字）配合 `zmq.Poller` 接收前端发来的 `EngineCoreRequest`，经 `MsgpackDecoder` 零拷贝反序列化后推入本地 `self.input_queue`；主线程完成 `self.step_fn()` 后，将 `EngineCoreOutputs` 非阻塞写入 `self.output_queue`，由独立输出线程经 `MsgpackEncoder` 与 `zmq.PUSH` 套接字（支持 `zmq.SNDMORE` 多帧发送）流式回推给对应的 API Server。

<div markdown="1" class="intuition-box">
**为什么 V1 用 `msgspec` + ZMQ 替代 `pickle`？**
在 `nano-vllm` 中，Rank 0 通过 `pickle.dumps()` 把整个 `Sequence` 对象列表写入共享内存。在生产高并发下，每步序列化数百条请求的完整状态会产生毫秒级 CPU 开销。vLLM V1 一方面用 `MsgpackEncoder` / `MsgpackDecoder`（底层基于 C 实现的 `msgspec`）替代 `pickle`，另一方面让 GPU Worker 持久化维护请求状态表（`InputBatch`），每次调度只发送**增量 diff**（新请求元数据 + 已缓存请求的调度 token 数），把跨进程载荷压缩了一个数量级。
</div>

---

## <span class="step-badge">Step 2</span> 统一 Token Budget、Chunked Prefill 与 Async Scheduling

### 2.1 消除 Prefill 引起的 Decode ITL 尖刺

在 `nanovllm/engine/scheduler.py`（L30–55）中，调度器存在硬性的**阶段二分**：只要 `self.waiting` 队列里有新请求，调度器就会优先做 Prefill 并直接 `return scheduled_seqs, True`，**完全跳过所有正在运行的 Decode 请求**；并且只在 `scheduled_seqs` 为空时才允许第一条请求做切块。

设有一条长度为 $L_p = 16{,}384$ 的长 Prompt 到达，且 `max_num_batched_tokens = 16384`，在单卡 Prefill 算力 $\text{TPS}_{\text{prefill}} = 40{,}000\text{ tok/s}$ 下，该次 Prefill 独占 GPU 长达：

$$T_{\text{stall}} = \frac{L_p}{\text{TPS}_{\text{prefill}}} \approx 410\text{ ms}$$

所有正在流畅流式输出的 Decode 用户都会同时遭遇一次 410 ms 的 **ITL 冻结尖刺（Head-of-Line Blocking）**。

vLLM V1 在 `vllm/v1/core/sched/scheduler.py` 中彻底删除了 “Prefill 阶段” 与 “Decode 阶段” 的概念。源码开头的注释（L744–753）一语道破整个 V1 调度器的数学统一性：

```python
# vllm/v1/core/sched/scheduler.py (L744-753, L816-856)
# NOTE(woosuk) on the scheduling algorithm:
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. num_tokens_with_spec =
# len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.

token_budget = self.max_num_scheduled_tokens
input_budget = self.scheduler_config.max_num_batched_tokens

# First, schedule the RUNNING requests.
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]
    num_new_tokens = (
        request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens
    )
    if 0 < long_prefill_token_threshold < num_new_tokens:
        num_new_tokens = long_prefill_token_threshold
    num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)
```

调度逻辑变成一个极其干净的**统一 Token 预算填充循环**：

1. **优先服务 `self.running`**：每条正在 Decode 的请求仅消耗 1（或含投机草稿的 $1+K$）个 token 预算，优先拿到计算槽位，确保已有用户的 ITL 稳定。
2. **剩余预算切分 `self.waiting`（Chunked Prefill）**：若 `token_budget` 仍有富余（例如总预算 2,048，128 条 Decode 请求只用了 128 tokens，剩余 1,920 tokens），立即从 `waiting` 取新请求，将长 Prompt 按 `min(num_new_tokens, request_token_budget)` 切块，与 Decode 请求**混排在同一个 Forward Batch** 中执行。
3. **防止单条长请求饿死同伴**：通过 `long_prefill_token_threshold` 限制单步内单条长 Prefill 最多占用的 token 数；而当系统中只有这一条请求时（`num_running + num_waiting == 1`），`_effective_long_prefill_threshold` 会自动放开上限让其吃满整个预算。

<div markdown="1" class="formula-card">
**Chunked Prefill 的算力-延迟折中推导**
设单步总预算为 $B$（如 $B=2048$），当前有 $N_d$ 条 Decode 请求（每条 1 token），则新 Prefill 分到的 chunk 大小为 $C = B - N_d$。单步耗时 $T_{\text{step}}(B)$ 近似受限于 GEMM 计算与权重读取的较大值：

$$T_{\text{step}}(B) \approx \max\!\left(\frac{2 P \cdot B}{\text{FLOPS}_{\text{gpu}}},\; \frac{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{kv}}}{\text{BW}_{\text{hbm}}}\right)$$

当 $B$ 选在 GPU 算术强度拐点（Roofline Ridge Point，如 H100 FP16 下约 256–1024 tokens）附近时，**在几乎不增加 Decode 单步耗时（权重读取时间已被 Prefill 计算掩盖）的前提下，白嫖了剩余全部 Tensor Core 算力来推进长 Prompt**，同时把 Decode 的最大 ITL 严格封顶在 $T_{\text{step}}(B)$ 内。
</div>

### 2.2 Async Scheduling：CPU 调度与 GPU 执行的流水线重叠

即便隔离了 API Server，同步模式下 `EngineCore.step()` 仍存在串行气泡：CPU 必须等待 step $N$ 的 GPU 采样结果返回，才知道新生成的 `token_id` 是什么、有没有命中 EOS，才能开始调度 step $N+1$。

vLLM V1 通过 `AsyncScheduler`（`vllm/v1/core/sched/async_scheduler.py`）与 `EngineCore.step_with_batch_queue()`（`vllm/v1/engine/core.py` L774–860）把 CPU 调度和 GPU 执行彻底重叠。其核心机制是**占位符（Placeholder）推进**：

```python
# vllm/v1/core/sched/async_scheduler.py (L18-56)
class AsyncScheduler(Scheduler):
    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        spec_token_placeholders = [-1] * scheduler_output.num_spec_tokens_to_schedule
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            request.num_output_placeholder_steps += 1
            # 占位符将在 Worker GPU 侧用上一步真实采样出的 token 原地覆盖
            request.spec_token_ids = spec_token_placeholders
            request.next_decode_eligible_step = self.current_step + self.decode_stagger
```

整个异步流水线如何闭环？
1. 在 `step_with_batch_queue()` 中，维护一个长度为 `batch_queue_size` 的双端队列 `self.batch_queue`（存放 `(sample_future, scheduler_output, exec_future)`）。
2. 只要队列未满（`len(batch_queue) < batch_queue_size`），CPU 不等待 step $N$ 返回，而是直接认为 step $N$ 会产出 `num_sampled_tokens_per_step + cur_num_spec_tokens` 个新 token，累加到 `request.num_output_placeholders`，并立即调度 step $N+1$、异步下发 `execute_model(..., non_block=True)` 与 `sample_tokens(..., non_block=True)`。
3. GPU Worker 端在执行 step $N+1$ 的输入准备前，通过 GPU 侧的异步缓冲把 step $N$ 刚采样出的真实 token ID 直接填入 step $N+1$ 对应的输入槽位（无需 CPU 同步回传！）。
4. 在流水线并行（$\text{PP} > 1$）下，`self.decode_stagger = pipeline_parallel_size` 强制同一条请求两次 Decode 至少间隔 $\text{PP}$ 个 microbatch step，完美消除 PP 气泡。

---

## <span class="step-badge">Step 3</span> 混合注意力与统一物理页池：Hybrid KV Cache Manager

### 3.1 为什么 Nano-vLLM 的同构 BlockManager 无法支撑现代混合模型

`nanovllm/engine/block_manager.py` 假设模型所有 Transformer 层都是相同的 Full Attention：一个 `block_id` 对应所有 $L$ 层里的一整片 KV 显存，长度与序列长度线性同步增长。但现代主流模型早已打破“全层同构”假设：

- **Sliding Window + Full Attention**：Gemma-2（1 SWA : 1 Full）、Gemma-3-27B（52 SWA : 10 Full）、Ministral；SWA 层只需保留最近 `sliding_window_size` 个 token 的 KV，滑出窗口的旧 block 必须立即回收，否则显存会被白白锁死。
- **Chunked Local + Full Attention**：Llama-4（3 Local : 1 Full）。
- **Mamba / SSM + Full Attention**：Bamba、Minimax；Mamba 层的循环状态（conv state + ssm state）不随序列长度线性增长，但其单 token 状态字节数远大于 Attention 层的单 token KV 字节数。
- **MLA（Multi-Head Latent Attention）与 Cross-Attention**：DeepSeek-V2/V3 仅缓存压缩后的低秩潜在向量 $c_t^{KV}$（`MLAAttentionSpec`），而多模态编码器-解码器模型需要跨注意力缓存（`CrossAttentionManager`）。

### 3.2 三层架构与 KV Cache Groups 页大小统一算法

阅读 `docs/design/hybrid_kv_cache_manager.md`、`vllm/v1/core/kv_cache_coordinator.py` 与 `single_type_kv_cache_manager.py`，vLLM V1 将 KV 管理重构为清晰的三层架构，并全部共享**同一个物理块池 `BlockPool`**：

1. **`KVCacheManager`**：对 `Scheduler` 暴露的统一入口。
2. **`KVCacheCoordinator`**：根据配置自动实例化三个子类之一：
   - `KVCacheCoordinatorNoPrefixCache`（关闭前缀缓存时）；
   - `UnitaryKVCacheCoordinator`（仅 1 个 KV Cache Group，无需跨组求交）；
   - `HybridKVCacheCoordinator`（含 1 个 Full Attention 组 + 另一类高效注意力组，负责前缀命中求交与跨组分配）。
3. **`SingleTypeKVCacheManager`**：每个 KV Cache Group 对应一个专用管理器实例，包括 `FullAttentionManager`、`SlidingWindowManager`、`ChunkedLocalAttentionManager`、`MambaManager`、`CrossAttentionManager` 等。

为了能从同一个 `BlockPool` 分配出任意层类型的块，所有 **KV Cache Group 必须拥有完全相同的物理页大小（`page_size`）**，同时同一 Group 内的所有层必须具有相同注意力类型（从而共享同一份 `block_ids` 列表，极大减少分配器调用次数）。

<div markdown="1" class="formula-card">
**Hybrid KV Cache 统一页大小（Page Size）的分组与对齐公式**
设每层单 token 的 KV 字节数为 $h_{\text{kv}}$（`kv_hidden_size`），单组包含 $m$ 层，逻辑块大小为 $b$（`block_size`），则每组物理页大小为：

$$\text{page\_size} = m \times b \times h_{\text{kv}}$$

- **规整比例分组（Case 2）**：如 20 层 SWA + 10 层 Full（比例 2:1），取 $m = \gcd(20, 10) = 10$，划分为 3 个 Group（1 个 Full Group + 2 个 SWA Group），底层仅开辟 $m = 10$ 块物理缓冲张量 `KVCacheTensor[0..9]`，每个 `KVCacheTensor` 被 3 层（如 `full.0`, `sw.0`, `sw.10`）通过不同的 `block_id` 偏移共享！
- **非规整比例启发式分组（Case 3，如 Gemma-3-27B 的 52 SWA + 10 Full）**：若按 $\gcd(52,10)=2$ 会产生 31 个碎组导致调度开销飙升。vLLM V1 取 $m = \min(52, 10) = 10$，划分出 1 个 Full Group + 5 个满载 SWA Group + 1 个含 `2 SWA + 8 padding layers` 的尾组（共 7 组），用极小的可控 padding 换取 4.4 倍的组数压缩。
- **异构隐藏维对齐（Case 4，Mamba + Full Attention）**：因为单层 Mamba 状态尺寸 $S_{\text{mamba}}$ 远大于 Attention 单 token KV 尺寸 $h_{\text{att}}$，算法调大 Attention 的 `block_size` $b_{\text{att}}$ 直至满足：

$$b_{\text{att}} \times h_{\text{att}} \ge S_{\text{mamba}}$$

随后将 Mamba 层状态零填充至 $b_{\text{att}} \times h_{\text{att}}$，再套用 Case 3 分组。同时 `HybridKVCacheCoordinator` 要求所有参与前缀缓存的组满足 `group.block_size % hash_block_size == 0`（`kv_cache_coordinator.py` L618–624），且调度粒度 `scheduler_block_size` 取所有组 `block_size` 的最小公倍数（LCM）。
</div>

### 3.3 混合前缀缓存求交与三层淘汰队列

当 Full Attention 与 SWA / Mamba 共存时，前缀缓存命中规则完全不同：
- **Full Attention** 要求从第 0 个 block 到第 $k$ 个 block **全部命中**，因此**从左向右扫描**，遇 miss 即停，得到最大全注意力命中前缀 $L_{\text{full}}$。
- **Sliding Window / Mamba** 只需窗口尾部最后 `sliding_window_size - 1` 个 token（或边界处的 Mamba 循环状态快照）在缓存中即可继续向后推理，哪怕更早的块已被淘汰！因此 `HybridKVCacheCoordinator` 先用 Full Attention 算出上界 $L_{\text{full}}$，再让 SWA / Mamba **从 $L_{\text{full}}$ 出发从右向左扫描**，找到第一个满足窗口完整命中的位置即提前退出——如果 $L_{\text{full}} = 0$，无需做任何 SWA 反向扫描。

在块淘汰策略上，`BlockPool` 里的 `FreeKVCacheBlockQueue` 并非简单的单一 LRU，而是**三层优先级淘汰队列**：
1. 队头：**Uncached blocks**（无哈希的脏块，最先复用）；
2. 中段：**Deprioritized FIFO tier**（如多轮对话中 Mamba 产生新 checkpoint 后，比前两轮更老的过期状态 $t-2, t-3, \dots$ 会被降级到此层，保留哈希以备回溯，但优先于正常缓存被淘汰，同时保留 $t-1$ 在正常 LRU 中供单步回滚）；
3. 队尾：**Normal LRU-cached blocks**（活跃的 Full Attention 与最新状态缓存，最后淘汰）。

---

## <span class="step-badge">Step 4</span> 分段 CUDA Graph 与 `torch.compile` 融合

### 4.1 为什么 Static Full CUDA Graph 搞不定 Chunked Prefill

在 `nanovllm/engine/model_runner.py` 中，CUDA Graph 只能覆盖**纯 Decode 阶段**（每个请求固定 1 token，提前捕获 `bs = [1, 2, 4, 8, 16, ..., 512]`）；一旦进入 Prefill，就必须退回 PyTorch Eager 模式。但在 vLLM V1 的 Unified Chunked Prefill 下，**几乎每一步都是 Prefill Chunk + Decode 混合的变长 Batch**！Attention 算子（FlashAttention / FlashInfer）的元数据和内部切分随每个请求的 `query_len`、`seq_len` 与 `block_table` 动态变化，若强行捕获整图（Full CUDA Graph），要么必须对请求数和查询长度做严格 Padding，要么根本无法捕获。

### 4.2 Piecewise CUDA Graph + `torch.compile` 的解耦艺术

检查 `vllm/v1/worker/gpu/cudagraph_utils.py`，vLLM V1 引入了 `CudaGraphManager`、`ModelCudaGraphManager` 与精细的 `BatchExecutionDescriptor`：

```python
# vllm/v1/worker/gpu/cudagraph_utils.py (L74-89)
@dataclass(frozen=True)
class BatchExecutionDescriptor:
    cg_mode: CUDAGraphMode
    num_tokens: int
    num_reqs: int | None  # None means no request padding is needed (PIECEWISE graphs)
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_active_loras: int = 0
    # Number of microbatches the batch is split into (DBO). 1 means no splitting.
    num_ubatches: int = 1
```

vLLM V1 的核心洞察是：**Transformer 前向计算中 90% 以上的算子（RMSNorm、QKV Linear、RoPE、O-Proj、SwiGLU MLP、Residual Add）都是纯粹的 Token-wise 操作，只取决于总 token 数 $T$，完全不关心这些 token 来自几条请求、是 Prefill 还是 Decode！** 唯一依赖变长请求元数据的是中间的 Attention 算子。

因此，vLLM V1 通过 `@support_torch_compile`（`TorchCompileWithNoGuardsWrapper`）或无需编译器的 `BreakableCUDAGraphWrapper`（`VLLM_USE_BREAKABLE_CUDAGRAPH=1`），**在 Attention 算子处插入图切分点（Graph Break）**：
- **非 Attention 子图**：用 `torch.compile` 做一次符号形状（Symbolic Shape）融合编译（消除零碎的 Elementwise kernel 发射，如融合 RMSNorm + Quantization / Residual），并按分桶的 `num_tokens`（如 1, 2, 4, 8, ..., 512, 1024）捕获为 **Piecewise CUDA Graph**。由于 `desc.num_reqs = None`，**完全不需要对请求数做 Padding**，任意 Prefill + Decode 混合批只要总 token 数落在桶内就能命中！
- **Attention 算子本身**：在两个 Piecewise CUDA Graph 之间以 Eager 模式极速发射单个融合 Attention Kernel，自由读取当前步的动态 `attn_metadata`。
- **纯 Decode 极速路径（`FULL` 模式）**：对于均匀 Decode 批（`uniform_token_count = q`，例如普通解码 $q=1$ 或固定 $K$ 步投机验证 $q=1+K$）或变长投机解码（`varlen_decode`），当 Attention 后端支持静态元数据缓冲区（如 FA3 / FlashInfer CUDA Graph wrapper）时，直接命中端到端 **Full CUDA Graph**，连 Attention 发射开销也彻底归零。

看 `CudaGraphManager.capture()`（`cudagraph_utils.py` L476–543）中一个非常巧妙的显存复用细节：

```python
# vllm/v1/worker/gpu/cudagraph_utils.py (L476-481)
# Capture in order: PIECEWISE first, then FULL. FULL graphs no wider
# than the widest PIECEWISE graph fit in its already allocated
# buffers in the graph pool.
for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]:
    ...
    descs.sort(key=lambda d: d.num_tokens, reverse=True)
```

先按 `num_tokens` **从大到小**捕获 `PIECEWISE` 图，再捕获 `FULL` 图，且全程共享同一个全局内存池 `self.pool = current_platform.get_global_graph_pool()`。最大的图先把所需的峰值中间激活显存划进内存池，后续所有较小的 Piecewise 图和 Full 图全部零新增显存复用这块池空间！

---

## <span class="step-badge">Step 5</span> 投机解码（Speculative Decoding）与结构化输出（Structured Output）

### 5.1 投机解码如何“零入侵”融入 V1 调度器

Decode 阶段是典型的 HBM 内存带宽受限（Memory-Bound）：batch size 较小时，每次读一遍几十 GB 模型权重只算 1 个 token，Tensor Core 算力利用率不足 5%。**投机解码**用一个极轻量的草稿器（Drafter）先一口气猜出 $K$ 个草稿 token，再让目标大模型（Target Model）在**一次前向传播**中并行验证这 $1 + K$ 个位置（1 个已确认 token + $K$ 个草稿 token）。

<div markdown="1" class="formula-card">
**投机解码期望加速比推导**
设每个草稿 token 被目标模型独立接受的概率为 $\alpha \in (0, 1)$，草稿步数为 $K$。在标准无损拒绝采样（Rejection Sampling）下，单次验证至少产出 1 个 bonus/修正 token，最多产出 $K+1$ 个 token，期望接受总 token 数为几何级数截断和：

$$\mathbb{E}[\tau] = 1 + \alpha + \alpha^2 + \dots + \alpha^K = \frac{1 - \alpha^{K+1}}{1 - \alpha}$$

设目标模型验证 1 次耗时 $T_{\text{verify}}(K) \approx T_{\text{target}}$（在带宽受限区几乎与 $K$ 无关），草稿器生成 $K$ 个 token 耗时 $K \cdot c_{\text{draft}} \cdot T_{\text{target}}$，则净加速比为：

$$S(K, \alpha) = \frac{\mathbb{E}[\tau]}{1 + K \cdot c_{\text{draft}}} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(1 + K \cdot c_{\text{draft}})}$$

例如 EAGLE-3 / MTP 达到 $\alpha = 0.8$、$K = 4$、$c_{\text{draft}} = 0.05$ 时，$\mathbb{E}[\tau] \approx 3.36$，单步延迟仅增 $20\%$，实现约 **$2.8\times$ 的无损 Decode 加速**。
</div>

在 vLLM V0 时代，投机解码需要一套极其复杂的独立 `SpecDecodeWorker` 包装器；而在 **vLLM V1** 中，由于调度器只认 `num_tokens_with_spec = len(prompt) + len(output) + len(spec_token_ids)`，**投机验证在调度器眼里和普通的 Chunked Prefill 没有任何本质区别——不过是给该请求多分配了 $K$ 个待计算 token 和对应的 KV 块！**

看 `vllm/v1/core/sched/scheduler.py`（L1042–1057）的核心代码，简洁到令人惊叹：

```python
# vllm/v1/core/sched/scheduler.py (L1042-1057)
if request.spec_token_ids:
    num_scheduled_spec_tokens = (
        num_new_tokens
        + request.num_computed_tokens
        - request.num_tokens
        - request.num_output_placeholders
    )
    if num_scheduled_spec_tokens > 0:
        spec_token_ids = request.spec_token_ids
        if len(spec_token_ids) > num_scheduled_spec_tokens:
            spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
        scheduled_spec_decode_tokens[request.request_id] = spec_token_ids
    request.spec_token_ids = []
```

在 Worker 侧（`vllm/v1/worker/gpu/spec_decode/`），vLLM V1 抽象出了统一的 `BaseSpeculator` / `DraftModelSpeculator` 接口（`speculator.py`），原生支持四大类草稿器：
- **N-gram 匹配**（`NgramGPUSpeculator`）：零额外显存、纯 GPU 侧前缀匹配，极适合代码补全与 RAG 摘要；
- **EAGLE / EAGLE-3**（`EagleSpeculator`）：复用目标模型提取的 `last_hidden_states` 与多层 `aux_hidden_states` 进行轻量自回归草稿预测；
- **MTP（Multi-Token Prediction）**（`MTPSpeculator`）：直接加载 DeepSeek-V3 等模型原生训练的 MTP 预测头；
- **无损拒绝采样与自适应验证**（`RejectionSampler` in `rejection_sampler.py` + `OnlineAcceptanceEstimator`）：支持严格分布等价的拒绝采样、Block Verification 及动态调节草稿长度（`enable_adaptive_verification`）。

### 5.2 Bitmask 约束解码与 GPU 重叠计算（Structured Output）

生产级 Agent / Tool Calling 广泛要求模型严格输出合法 JSON Schema 或正则文法。如果每次生成都在 Python 侧遍历 150K 词表做正则匹配，延迟会直接爆炸。

vLLM V1 在 `vllm/v1/structured_output/__init__.py` 中通过 `StructuredOutputManager` 构建了一套零停顿的位掩码（Bitmask）管线：

1. **后台异步文法编译**：请求到达时，`grammar_init()` 将 JSON Schema / EBNF 编译任务提交到 CPU 线程池 `self.executor`（`ThreadPoolExecutor`，最多半数 CPU 核），支持 `XgrammarBackend`、`GuidanceBackend`、`OutlinesBackend` 三大 C++/Rust 高性能后端。编译期间请求暂留等待状态，绝不阻塞 EngineCore 主循环。
2. **与 GPU 前向传播完美重叠**：看 `EngineCore.step()`（`vllm/v1/engine/core.py` L725–730）的三行绝妙编排：
   ```python
   # vllm/v1/engine/core.py (L725-730)
   future = self.model_executor.execute_model(scheduler_output, non_block=True)
   grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
   with self.log_error_detail(scheduler_output):
       model_output = self._wait_for_output(future)
       if model_output is None:
           model_output = self.model_executor.sample_tokens(grammar_output)
   ```
   GPU 正在跑几十层 Transformer 前向计算的同时，CPU 并行执行 `get_grammar_bitmask()`（当 batch 超过 `fill_bitmask_parallel_threshold = 128` 时还启用多线程池 `executor_for_fillmask`），把合法词表压缩进 `int32` 位掩码张量 `_grammar_bitmask`（每 token 仅占 1 bit，通过 `row[token_id >> 5]` 和 `1 << (token_id & 31)` 精确操作，150K 词表每条请求不到 19 KB！）。前向算完 logits 后，GPU 采样内核直接按位屏蔽非法 token（置为 $-\infty$）。
3. **推理模型（Reasoning）与投机解码的协同**：面对带 `<think>...</think>` 思考链的模型，`_get_constraint_bounds()` 在思考阶段放行全部 token，仅屏蔽会意外触发非法首字符的隐式结束符（`_masked_reasoning_ends`），一旦检测到思考结束立即无缝切入文法状态机；面对投机解码，`trim_spec_tokens()` 会在调度前直接截断不符合文法的草稿后缀，避免把必然被拒的 token 送进 GPU 浪费算力。

---

## <span class="step-badge">Step 6</span> PD 分离架构与分层 KV Offloading

### 6.1 为什么 Chunked Prefill 仍不是终极解？

即使有了 Chunked Prefill，把 Prefill 与 Decode 放在同一组 GPU 上（Colocated）依然存在两个根本矛盾：
1. **硬件配比冲突**：Prefill 是 **Compute-Bound**，适合小 TP（减少通信）、高算力配置；Decode 是 **Memory-Bandwidth-Bound**，为了放大并发 Batch Size 和 KV 容量，往往需要大 DP/EP 或高 HBM 带宽配置。混部迫使两者共用一套并行切分。
2. **尾延迟耦合**：长上下文突发流量涌入时，即便切块，Decode 的 ITL 仍会被持续拉高 2–3 倍。

**PD 分离（Disaggregated Prefill-Decode）** 将集群拆分为专职 Prefill 实例池（**P**，`kv_producer`）与专职 Decode 实例池（**D**，`kv_consumer`）：P 算完 Prompt 的 KV Cache 后，直接通过 RDMA（InfiniBand / RoCE / NVLink）把物理块零拷贝传输到 D 的 HBM 中，D 跳过全部 Prefill 直接开始流式 Decode。

### 6.2 `KVConnector` 钩子与 NIXL KV Cache 租约（Lease Renewal）协议

在 Worker 侧，`vllm/v1/worker/gpu/kv_connector.py` 定义了 `KVConnector` / `ActiveKVConnector` 生命周期接口：
- 初始化时调用 `register_kv_caches(kv_caches_dict)` 向底层传输引擎（如 NVIDIA **NIXL**）注册 GPU HBM 显存区域以支持 RDMA Direct 访问；
- 每步前向之前 `pre_forward()` 绑定调度器发来的 `kv_connector_metadata`，同步加载走 `_start_load_kv()`，异步加载则推迟到前向之后以避开关键路径；
- 后台/每步轮询（`_POLL_INTERVAL_S = 0.0004` s）收集 `KVConnectorOutput`（含 `finished_sending`、`finished_recving`、`failed_recving`、`invalid_block_ids`）并汇报给调度器释放块或触发状态转移。

然而，在真实生产分布式环境中，P 算完 Prefill 后必须先“钉住（Pin）”这些 KV 块等 D 来拉取。这里潜伏着一个极经典的分布式系统难题（详见 `docs/design/nixl_kv_cache_lease.md`）：
- **超时设太大（旧默认 480s）**：一旦某个 D 实例宕机，P 会把几 GB 的“僵尸块”死死锁住长达 8 分钟，导致 P 显存枯竭。
- **超时设太小**：一旦 D 遇到流量洪峰，请求在 D 的 `waiting` 队列排了 40 秒才被调度，P 早已提前释放了块，导致拉取失败、被迫重算。

vLLM V1 的解法是**基于心跳的按请求租约续期（Per-Request Lease Renewal）+ 过期读防护（Stale Read Protection）**：

1. **短初始租约 + 批量心跳续期**：P 完成 Prefill 后仅授予 `kv_lease_duration = 30s` 的短租约。请求**一进入 D 的调度器**（通过 `NixlConnectorScheduler.on_new_request()`，而非等到被调度执行！），D 就按 `remote_engine_id` 分组，在每步前向循环内（避免多线程锁复杂度）按 `interval = duration // 6`（约 5s）的节流频率，复用 NIXL 原生通知通道（`send_notif` / `get_new_notifs`，前缀 `"HB:"`）发送一条批量心跳消息。P 收到后按 `max(old_expiry, now + lease_extension)` 将租约延长 `duration * 2 // 3`（约 20s）。若 D 宕机，约 20s 内 P 即可秒级回收显存；若 D 只是过载排队，心跳可无限保活。
2. **Stale Read Protection（防止静默读脏数据）**：如果路由代理（Router）在 P 完成后把请求扣留了超过 30 秒才转发给 D，期间无人发心跳，P 已经把这些物理块复写成了**其他请求**的 KV 或 Mamba SSM 状态——而底层 RDMA Read 根本不会报错，直接把脏数据读进 D 导致乱码或 `NaN` logits！为此，P 在 `kv_transfer_params` 中导出 `remote_blocks_expiry_time`（P 的 `perf_counter` 域）与 `remote_lease_extension`。D 利用握手阶段测得的双机时钟偏移（clock offset）将到期时间重基准化到本地时钟，并在本地精确模拟 P 的续租规则；**无论是在发起 RDMA 读之前，还是在读完成瞬间**，只要剩余时间落在安全边界（5s 或 `duration / 6`）以内，D 立即拒绝或丢弃该传输（上报 `failed_recving`，按 `kv_load_failure_policy` 决定报错 `fail` 还是本地重算 `recompute`）。

### 6.3 多级 KV Offloading（HBM → CPU RAM → NVMe/远端存储）

当单机 HBM 容量装不下长上下文多轮对话的 Prefix Cache 时，`vllm/v1/kv_offload/`（`base.py`, `cpu/`, `fs/`, `tiering/`）提供了统一的分层卸载抽象：
- 使用紧凑的 `OffloadKey = block_hash + group_idx.to_bytes(4, "big")`（`base.py` L36–41），故意将 `(hash, group_id)` 打包成单个 `bytes` 对象而非 Python `tuple`，以消除数百万级缓存键带来的 Python GC 扫描开销；
- 通过 `Medium`（`CPU` / `STORAGE`）与 `Locality`（`LOCAL` / `REMOTE`）以及按请求的 `TierFilter` 统一编排本地 DRAM、GPUDirect Storage（`fs/gds`）与分布式对象/P2P 缓存层（`tiering/obj`, `tiering/p2p`），把冷前缀异步卸载到更便宜的大容量介质并在命中时预取回 HBM。

---

## <span class="step-badge">Step 7</span> MoE 与大规模分布式并行：DP+EP、Modular Kernel、DBO 与 EPLB

### 7.1 为什么超大 MoE 必须从 TP 转向 DP Attention + EP Experts

在 `nano-vllm` 中，所有并行都是 Tensor Parallelism（TP）。对于 671B 参数、256 专家（每 token 仅激活 8 专家）的 DeepSeek-V3 类 MoE 模型，若跨 32 卡硬做 TP=32：
- 每层都要做 2 次跨机 32 卡 AllReduce，网络延迟成为致命瓶颈；
- 注意力头数（尤其是 MLA 的共享潜在维度 $c_t^{KV}$）无法按 32 路无损切分，导致每张卡被迫**复制 32 份完全相同的 KV Cache**，白白浪费 $32\times$ 显存！

生产级 vLLM V1 采用 **DP Attention + EP Experts（DP+EP）** 架构：
- **Attention 部分走 Data Parallelism（DP）**：每个 DP rank 独立运行自己的 `DPEngineCoreProc`（`core.py` L2691），服务不同的用户请求批次，**KV Cache 完全不冗余**，总 KV 吞吐随 DP 线性扩展；
- **MoE FFN 部分走 Expert Parallelism（EP）**：256 个专家均匀分散在全部 $\text{DP} \times \text{TP}$ 张卡上，每卡只存 $256 / \text{EP}$ 个专家权重，通过高速 **All2All Dispatch / Combine** 把各 DP rank 的 token 动态路由到目标专家所在 GPU，算完再路由回原 DP rank。

### 7.2 `FusedMoEModularKernel` 三段式解耦与通信隐藏

阅读 `docs/design/fused_moe_modular_kernel.md`，不同硬件、量化精度（FP8 / NVFP4 / BF16）与 All2All 后端（DeepEP 高吞吐 Prefill 核 vs DeepEP 低延迟 Decode 核）的笛卡尔积会导致代码组合爆炸。vLLM V1 用 `FusedMoEModularKernel` 将 MoE 前向严格解耦为三个正交组件：

```python
# docs/design/fused_moe_modular_kernel.md (L99-126 架构骨架)
class FusedMoEModularKernel:
    def forward(self, DP_A):
        # 1. 激活量化 + All2All Dispatch（支持 Contiguous (M,K) 或 Batched (E,max_tok,K)）
        Aq, A_scale, _, _, _ = self.prepare_finalize.prepare(DP_A, ...)
        workspace13_shape, workspace2_shape, _, _ = self.fused_experts.workspace_shapes(...)
        workspace_13 = torch.empty(workspace13_shape, ...)
        workspace_2 = torch.empty(workspace2_shape, ...)
        # 2. 本地专家计算：Permute → W1 GEMM → Act+Mul → Quant → W2 GEMM → Unpermute
        fe_out = self.fused_experts.apply(Aq, A_scale, workspace_13, workspace_2, ...)
        # 3. 决定 TopK 加权归约在 Experts 内部做（NoOp）还是在 Finalize 中做，再执行 All2All Combine
        war_impl = self.fused_experts.finalize_weight_and_reduce_impl()
        output = self.prepare_finalize.finalize(fe_out, war_impl, ...)
        return output
```

其底层针对 Prefill 与 Decode 区分了两种激活布局与通信核：
- **Contiguous / Standard 布局 `(M, K)`**（如 `DeepEPHTPrepareAndFinalize`）：面向高吞吐大 Batch（Prefill），需显式 Permute / Unpermute；
- **Batched 布局 `(num_local_experts, max_tokens, K)`** + `expert_num_tokens`（如 `DeepEPLLPrepareAndFinalize`）：面向低延迟小 Batch（Decode），All2All 直接将各专家 token 排布到固定槽位，省去 Permute/Unpermute，极适合捕获进 Full CUDA Graph。

更妙的是 `prepare_no_receive()` 接口：它发出 All2All Dispatch 后不阻塞等待，而是返回一个 receiver 回调（thunk），允许引擎在等待跨机 All2All 网络传输的同时**把 Shared Experts（共享专家）的计算完美穿插重叠进来**！

### 7.3 DP 步调同步、双微批重叠（DBO）与动态专家负载均衡（EPLB）

DP+EP 引入了两个在单机 TP 中从未出现过的分布式系统难题：

1. **DP 跨卡同步与死锁避免（`vllm/v1/worker/gpu/dp_utils.py`）**：
   既然 Attention 走各自独立的 DP 调度器，如果 Rank 0 这一步有 64 个 token、Rank 1 空闲有 0 个 token，Rank 0 冲进 MoE 层的 All2All 集合通信而 Rank 1 根本没进前向，整个集群立刻永久死锁！因此 `sync_cudagraph_and_dp_padding()`（`dp_utils.py` L49–229）在每一步前向之前，对一个 **`(7, dp_size)` 的 int32 CPU 张量**做一次极轻量的 `get_dp_group().cpu_all_reduce_(tensor)`，一次性就七项状态达成全局共识并封装成 `DPSyncState`：
   - 第 0 行：`num_tokens`（若全为 0 则全部跳过；否则将空闲 rank 注入 dummy batch 并对齐到最大 `num_tokens`）；
   - 第 1 行：`cg_mode`（取所有 rank 的 `min`，只要任意 rank 必须走 `NONE` Eager，全体同步走 Eager）；
   - 第 2–3 行：`uniform_token_count` 与 `max_query_len`（确保所有 rank 选到兼容的 CUDA Graph 桶）；
   - 第 4–6 行：`allow_ubatching`（全体同意才开启微批）、`num_reqs` 与 `allow_skip_drafts`（全体无需草稿才跳过）。

2. **双微批重叠（DBO, Dual-Batch Overlap，`vllm/v1/worker/gpu/ubatch_utils.py`）**：
   即便用了共享专家掩盖部分通信，跨机 RDMA All2All 仍可能占满 30%–40% 的单步时间。当所有 DP rank 达成 `allow_ubatching` 共识且最小 rank 的 token 数超过阈值 `check_ubatch_thresholds()` 时，`UBatchRunner` 通过 `create_ubatch_slices()` 将当前 Batch 切分为 2 个微批（`num_ubatches = 2`），在独立通信优先级流（`dbo_comm_stream_priority`）上交替调度：**Microbatch 0 做 All2All Dispatch/Combine 通信时，GPU SM 正在全力算 Microbatch 1 的 Attention / MoE GEMM**，反之亦然，实现计算与通信的双向掩盖！

3. **在线专家负载均衡（EPLB, Expert Parallel Load Balancing，`vllm/v1/worker/gpu/eplb_utils.py`）**：
   真实流量下，MoE 路由分布极不均匀——少数“热门专家”可能承接数倍于平均值的 token，导致长尾木桶效应拖垮全集群吞吐。`EPLBController`（包装 `EplbState`）配合 `@step_eplb_after` 装饰器在每次前向中记录各逻辑专家的路由负载，周期性计算最优的**冗余专家副本分配与物理-逻辑专家重排映射（`expanded_physical_to_logical`）**，并通过后台异步线程 `start_async_loop()` 在不中断线上服务的前提下完成热专家跨卡复制与权重热迁移（并支持在 Elastic EP 扩缩容时用 `preserve_serving_state` 将预热写入重定向到 null block 保护线上 KV Cache）。

---

## 全景对比：Nano-vLLM → 生产级 vLLM V1 工程权衡矩阵

| 演进维度 | Nano-vLLM 教学基线 | 生产级 vLLM V1 核心实现 | 消除的核心瓶颈 | 引入的工程代价 / 权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 引擎进程模型** | 单进程同步循环（`LLMEngine`）+ `pickle` SHM | `AsyncLLM` ↔ ZMQ (`DEALER`/`PUSH`) ↔ `EngineCoreProc` + `msgspec` + `freeze_gc_heap()` | HTTP/分词/GC 与 GPU 争抢 Python GIL | 引入进程间 IPC 序列化延迟与多进程生命周期管理（Watchdog / 故障容错） |
| **2. 调度与流水线** | Prefill 优先二分阶段；同步等待采样 | 统一 `token_budget` Chunked Prefill + `AsyncScheduler` 占位符 + `batch_queue` | 长 Prompt 冻结 Decode ITL；CPU 调度气泡 | 异步占位符增加了抢占丢弃与结构化输出延迟采样（`deferred_step`）的复杂度 |
| **3. KV 显存管理** | 单一均质 `BlockManager`（仅 Full Attention） | `HybridKVCacheCoordinator` + `SingleTypeKVCacheManager` + 统一 `page_size` 物理池 | SWA 内存泄漏、Mamba/MLA 异构状态无法混部 | 非规整层数比（如 Gemma-3-27B）与 Mamba 对齐会引入少量 Padding 显存浪费 |
| **4. 静态图与编译** | 仅纯 Decode 静态 `CUDAGraph`；Prefill 全 Eager | `Piecewise` + `Full` CUDA Graph（`ModelCudaGraphManager`）+ `torch.compile` | 混合批与 Prefill 下的 Python Kernel 发射开销 | 启动期编译/捕获耗时增加；Elastic EP 扩容需 `release_graphs()` 重捕 |
| **5. 解码加速与约束** | 无投机解码；仅纯温度 Gumbel 采样 | 调度器原生 `scheduled_spec_decode_tokens` + `Eagle`/`MTP`/`Ngram` + `StructuredOutputManager` 位掩码 | 小 Batch 带宽瓶颈（Memory-Bound）；合法 JSON 生成慢 | 草稿器占额外显存/算力；`enable_in_reasoning` 与投机需裁剪非法后缀 |
| **6. 集群拓扑与存储** | 单机同构混部；仅 GPU HBM 缓存 | PD 分离 + `NixlConnector` RDMA 零拷贝 + 租约心跳 + `kv_offload` 多级存储 | TTFT 与 ITL 算力/带宽配比冲突；HBM 容量上限 | 需高速 RDMA 网络、跨节点时钟偏移估算与 Stale Read 防护机制 |
| **7. MoE 大规模并行** | 纯 TP 切分（`Column`/`RowParallelLinear`） | DP+EP + `FusedMoEModularKernel` + `dp_utils` 7 行同步 + DBO 双微批 + `EPLBController` | 超大 MoE 的 TP AllReduce 墙、KV 冗余与热点专家长尾 | 全 DP 步调强耦合（空闲需跑 dummy batch）；EPLB 需要冗余专家显存预算 |

<div markdown="1" class="takeaway">
**架构演进的本质洞察**：回看这七次跃迁，vLLM V1 并不是在 Nano-vLLM 上随意堆砌功能补丁，而是围绕三条一以贯之的系统公理展开重构——**一切前向皆 Token 预算**（统一了 Prefill、Decode、Chunked Prefill、Prefix Cache 与 Speculative Decoding）、**一切状态皆统一物理页**（用 `KVCacheGroup` 统一了 Full / SWA / Local / Mamba / MLA），以及**一切 CPU/网络开销皆与 GPU 算力异步重叠**（ZMQ 进程隔离、`AsyncScheduler`、Bitmask 重叠、`prepare_no_receive` 与 DBO）。
</div>

---

## 系统设计思考题（源码级自测）

{% details 思考题 1：在 Async Scheduling 模式下，为什么带 Structured Output 的请求可能会触发 `self.deferred_step` 而无法提前下发 `sample_tokens()`？ %}
查看 `vllm/v1/core/sched/async_scheduler.py`（L39–44）和 `vllm/v1/engine/core.py`（L815–834）：

1. 在普通无约束解码下，step $N+1$ 的 GPU 前向和采样都不需要 CPU 知道 step $N$ 的真实输出 token（Worker 端 GPU 缓冲区直接衔接即可），因此 CPU 可以在 step $N$ 还在 GPU 上跑时就把 step $N+1$ 的 `execute_model` **和** `sample_tokens` 一并异步下发。
2. 但对于启用了 Structured Output 的请求，文法状态机（如 XGrammar / Guidance 的自动机状态）维护在 **CPU 侧的 `StructuredOutputManager`** 中。如果 `request.num_output_placeholders > 0`，说明 step $N$ 产出的 token 还没有回到 CPU，文法状态机无法执行 `accept_tokens()` 向前推进一步，也就**算不出 step $N+1$ 合法的 `grammar_bitmask`**！
3. 因此 `AsyncScheduler` 会把 `scheduler_output.pending_structured_output_tokens` 置为 `True`。`EngineCore.step_with_batch_queue()` 看到该标记后，**仍会提前下发 `execute_model(..., non_block=True)` 让 GPU 先把几十层 Transformer 算完**，但把采样阶段挂起在 `self.deferred_step = (scheduler_output, exec_future)`，等到 step $N$ 的结果返回、CPU 推进文法状态机并算出最新 bitmask 后，再立即执行 step $N+1$ 的 `sample_tokens(grammar_output)`——把同步代价降到了仅剩采样前的最小窗口。
{% enddetails %}

{% details 思考题 2：在 Gemma-3-27B（52 层 SWA + 10 层 Full Attention）与 Bamba（Mamba + Full Attention）模型中，Hybrid KV Cache Manager 的页大小对齐分别会产生怎样的显存 Padding 开销？ %}
依据 `docs/design/hybrid_kv_cache_manager.md` 的推导：

1. **Gemma-3-27B（Case 3：非规整层数比）**：
   - 最小层数类型是 Full Attention（10 层），因此每个 `KVCacheGroup` 固定包含 $m = 10$ 层，底层分配 10 块 `KVCacheTensor` 缓冲。
   - 分组结果：Group 0（10 层 Full），Group 1–5（各 10 层 SWA，共 50 层），Group 6（2 层 SWA + **8 个 Padding 空层**）。
   - 注意 Padding 并不是按整模型 62 层算，而是只在分配给 Group 6 的 SWA 块上浪费 $8/10 = 80\%$！由于 SWA 只需极少的窗口块（如 `sliding_window_size = 1024` 远小于长上下文的 64K Full Attention 块数），实际总显存 Padding 占比非常小；若未来出现如 20 Full + 30 SWA 的架构，则应按 $\gcd = 10$ 分组避免 10 层空洞。
2. **Bamba / Minimax（Case 4：异构隐藏维）**：
   - 单层 Mamba 循环状态大小 $S_{\text{mamba}}$ 往往相当于数百个 Attention token 的 KV 字节数。
   - 当前策略要求单块页大小满足 $b_{\text{att}} \times h_{\text{att}} \ge S_{\text{mamba}}$，并把 Mamba 状态补齐到 $b_{\text{att}} \times h_{\text{att}}$。这可能迫使 Attention 层的 `block_size` $b_{\text{att}}$ 膨胀到超过 400 tokens，进而增大短请求尾块内部碎片和前缀缓存命中粒度（必须对齐到 `scheduler_block_size`）。因此设计文档中也明确指出了后续优化方向：跨所有注意力层合并计算 $b_{\text{att}} \times h_{\text{att}} \times N_{\text{attn}} \ge S_{\text{mamba}}$ 以压低 $b_{\text{att}}$。
{% enddetails %}

{% details 思考题 3：在 NIXL PD 分离部署中，若路由代理（Router）在 P 完成 Prefill 后把请求滞留了 35 秒才转发给 D（默认 `kv_lease_duration = 30s`），没有与有 Stale Read Protection 分别会发生什么？ %}
结合 `docs/design/nixl_kv_cache_lease.md` 分析：

- **没有 Stale Read Protection 时**：
  1. P 完成 Prefill 后给该请求的 KV 块授予 30s 租约并返回 `kv_transfer_params`（含物理块地址）。
  2. 请求在 Router 排队 35s，期间尚未进入 D 的调度器，所以 D 的 `on_new_request()` 从未触发，**没有任何心跳发往 P**。
  3. 第 30s 时 P 的租约过期，P 将这些物理块释放回空闲池，并在第 31–35s 间分配给新到达的另一个请求并写入了全新的 KV（以及混合模型的 SSM 状态）。
  4. 第 35s 请求抵达 D，D 直接按旧地址发起 RDMA Read。RDMA 网卡只认物理内存地址合法性，**读取静默成功**，D 将别人的 KV/SSM 拼接到当前请求上，最终输出完全胡言乱语甚至产生 `NaN` logits，极难排查！
- **启用 Stale Read Protection 后**：
  1. P 在 `kv_transfer_params` 中附带了 `remote_blocks_expiry_time`（P 的 `perf_counter`）和 `remote_lease_extension`。
  2. 第 35s D 准备发起 RDMA Read 前，用握手阶段测得的双机时钟偏移把到期时间换算到本地时钟，发现已过期（甚至只要剩余时间小于安全边界 5s 就会拦截），**直接拒绝发起读操作**并递增指标 `vllm:nixl_num_declined_expired_reads`，向调度器上报 `failed_recving`。
  3. 根据 `kv_load_failure_policy`：设为 `fail` 时快速失败返回错误；设为 `recompute` 时 D 自动退化为本地执行 Prefill，彻底杜绝静默数据损坏。
{% enddetails %}

{% details 思考题 4：在 DP=4 + EP 部署 MoE 模型时，为什么 `dp_utils.py` 每一步都必须做一次 7 行整数张量的 `cpu_all_reduce_`，如果其中 1 个 DP rank 当前完全没有请求（`num_tokens == 0`），引擎如何避免集合通信死锁？ %}
对照 `vllm/v1/worker/gpu/dp_utils.py`（L69–229）与 `vllm/v1/engine/core.py`（`DPEngineCoreProc`）：

1. **为什么必须每步同步这 7 个状态**：在 DP+EP 中，MoE 层的 All2All Dispatch / Combine 要求所有 DP rank **同时进入同一通信原语**，且若使用 Full CUDA Graph 或 DBO（`num_ubatches = 2`），所有 rank 必须对齐到兼容的图模式（`cg_mode` 取全局 `min`，任意 rank 退回 Eager 则全员 Eager）、相同的最大 padding token 数（`num_tokens_across_dp.max()`）以及一致的微批开关（`all(allow_ubatching == 1)`）。缺少任何一项共识都会导致部分 rank 走 Full Graph、部分走 Eager 或微批数不一致，直接引发 NCCL/DeepEP 永久挂死（Hang）。
2. **当 1 个 DP rank 空闲（`num_tokens == 0`）而其他 3 个 rank 有请求时**：
   - `cpu_all_reduce_` 汇总后，`torch.all(num_tokens_across_dp == 0)` 为 `False`，说明集群仍有活要干。
   - 空闲的那个 DP rank（在 `DPEngineCoreProc` 的 busy loop 中）**绝不能跳过前向**，而是必须调用 `execute_dummy_batch()`（构造虚拟输入，并对齐到全局同步后的 `synced_desc.num_tokens`），陪同其他 3 个活跃 rank 一起走进 MoE 层的 All2All 通信——它在 Dispatch 时发出的有效 token 数为 0，但仍需作为专家宿主接收并计算其他 3 个 rank 路由过来的 token，再在 Combine 时把专家计算结果送回对方！只有当全部 4 个 rank 的 `num_tokens` 同时为 0 时，`sync_cudagraph_and_dp_padding()` 才返回 `sync = None`，全员一起休眠。
{% enddetails %}
