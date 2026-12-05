---
title: Continuous Batching 调度器与抢占恢复（Preemption）
---

如果说 `BlockManager` 是推理引擎的**页式显存管理单元（MMU）**，那么 `Scheduler` 就是它的**进程调度器（OS Scheduler）**：在每一个推理步（step）开始前，它必须在有限的 **KV 物理块配额**、**单步计算 Token 预算**与**最大并发序列槽位**三维约束下，决定本步将哪些请求打包送入 GPU、如何处理长提示词分块，以及在显存耗尽时牺牲哪一条请求来避免死锁。

<div markdown="1" class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">1. 双队列状态机</div>

剖析 `waiting` / `running` 双 `deque`、三维预算约束与 `SequenceStatus` 流转，理解为什么传统静态批处理（Static Batching）必然浪费 GPU 算力。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">2. Prefill 优先与首序列分块</div>

逐行拆解 `scheduler.py` 前 55 行：前缀缓存探测、`max_num_batched_tokens` 预算控制、首序列 Chunked Prefill 防止活锁，以及严格的 P/D 分离返回。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">3. Decode 推进与 LIFO 抢占</div>

精读 `while ... else` 抢占闭环、`preempt()` 重算回退与 `extendleft(reversed(...))` 队列保序，配合交互式调度器模拟器验证边界条件。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">4. vLLM V1 统一混批与异步重叠</div>

直通 `vllm/v1/core/sched/scheduler.py` 与 `async_scheduler.py`：彻底消除二元 `is_prefill` 标志、RUNNING 优先的统一 Chunked Prefill，以及占位符驱动的 CPU/GPU 流水线重叠。
</div>
</div>

---

## <span class="step-badge">Step 1</span> 从 Static Batching 到 Continuous Batching：队列与约束建模

在离线批处理框架（Static Batching）中，一个 batch 里的 $B$ 条请求必须同时进入 GPU，并等待**输出最长的那条请求**生成 `EOS` 后，整批才能退出。设第 $i$ 条请求的输出长度为 $L_i$，则该批次因短序列空等产生的解码槽位浪费率为：

$$
\eta_{\text{waste}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot \max_{1 \le i \le B} L_i}
$$

当请求长度服从长尾分布（例如 15 条请求输出 64 tokens，1 条请求输出 2048 tokens）时，Static Batching 的有效算力与显存带宽利用率会暴跌至不足 $10\%$。**Continuous Batching（Iteration-Level Scheduling）** 将调度粒度从“请求级”下沉到“单次前向迭代（Step）级”：每完成一步前向采样，已触发终止条件的序列立即释放其 KV 块并退出 `running`，空闲出的并发槽位与显存块在下一步立刻分配给 `waiting` 队列中的新请求。

打开 `upstream/nanovllm/engine/scheduler.py`，整个调度器只有 **92 行**，先看它的初始化与外部入口（第 1–24 行）：

```python
from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)
```

<div markdown="1" class="intuition-box">
<div class="box-label">数据结构与三维硬约束</div>

- **双端队列 `deque` 而非 `list`**：`waiting` 与 `running` 都需要 $O(1)$ 的头部出队（`popleft`）、尾部入队（`append`）、尾部抢占（`pop`）以及头部优先重插（`appendleft` / `extendleft`）。如果换成 Python `list`，每次 `pop(0)` 或 `insert(0, x)` 都会触发 $O(N)$ 数组搬移。
- **约束 1 — 并发序列上限 `max_num_seqs`**（默认 `512`）：限制单步最大批大小，同时决定 `ModelRunner.capture_cudagraph()` 捕获静态图时的最大 batch 维度（`min(max_num_seqs, 512)`）。
- **约束 2 — 单步 Token 预算 `max_num_batched_tokens`**（默认 `16384`）：限制单次前向传播送入 GPU 的总 token 数，用于封顶 Prefill 阶段中间激活显存峰值与单步计算延迟。
- **约束 3 — 物理块配额 `block_manager`**：由 `ModelRunner.allocate_kv_cache()` 显存探测结果决定总块数 `num_kvcache_blocks`，每块固定容纳 `block_size = 256` 个 token。
</div>

---

## <span class="step-badge">Step 2</span> `schedule()` Phase 1：Prefill 优先、前缀感知预算与首序列分块

在 `LLMEngine.step()` 中，每一轮迭代固定执行“调度 → 模型前向与采样 → 后处理”三步：

```python
seqs, is_prefill = self.scheduler.schedule()
token_ids = self.model_runner.call("run", seqs, is_prefill)
self.scheduler.postprocess(seqs, token_ids, is_prefill)
```

调度器 `schedule()` 返回二元组 `(scheduled_seqs, is_prefill)`。先看它的前半段——**Prefill 准入循环**（第 25–55 行）：

```python
    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True
```

这段 30 行代码浓缩了四个极易踩坑的调度语义，我们逐行拆解：

### 1. 前缀缓存感知的未计算 Token 核算（第 35–41 行）

当队首序列 `seq = self.waiting[0]` 尚未分配物理页表（`not seq.block_table`）时，调度器先调用 `self.block_manager.can_allocate(seq)`。该函数会沿链式 `xxhash` 探测可复用的满块前缀数 `num_cached_blocks`，并检查剩余空闲块 `len(self.free_block_ids)` 是否足够覆盖未命中的新块：
- 若物理块不足，返回 `-1`，直接 `break` 停止继续扫描 `waiting`（严格保持 FCFS 队首顺序，避免小请求无限插队饿死大请求）。
- 若物理块充足，**真正需要 GPU 计算的 token 数**是：

$$
\text{num\_tokens} = L_{\text{seq}} - N_{\text{cached\_blocks}} \cdot B_{\text{block}}
$$

<div markdown="1" class="intuition-box">
<div class="box-label">工程细节：为什么不能直接用 `len(seq)` 做预算检查？</div>

在早期简化版的 Nano-vLLM 中，曾出现过先用 `num_batched_tokens + len(seq) <= max_num_batched_tokens` 检查预算、在 `allocate(seq)` 之后再执行 `num_batched_tokens += len(seq) - seq.num_cached_tokens` 的写法。这种写法的微妙偏差在于：
1. **检查阶段过于保守**：若一条长度 10,000 tokens 的请求有 8,192 tokens 命中了前缀缓存（实际仅需算 1,808 tokens），但 `remaining` 只有 4,096，按 `len(seq)` 判错会将其误拒到下一步；
2. **累加阶段才扣除缓存**：`allocate(seq)` 写入 `seq.num_cached_tokens` 后再扣除，导致“准入判断口径”与“实际预算扣减口径”不一致。

当前上游实现通过让 `can_allocate(seq)` 直接返回 `num_cached_blocks`，在分配前就算出精确的未缓存长度 `num_tokens`，彻底消除了上述口径偏差；而当 `seq.block_table` 已非空（说明它是一个正在继续执行分块 Prefill 的序列）时，直接走 `else` 分支用 `seq.num_tokens - seq.num_cached_tokens` 计算剩余未计算量。
</div>

### 2. 为什么只允许“第一个序列”触发分块（第 42–43 行）？

看第 42 行的注释：`if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq`。
- **当 `scheduled_seqs` 为空时**（本步的第一个等待请求）：即使 `num_tokens > remaining`（例如一条 32K prompt 超过 `max_num_batched_tokens = 16384`），也**必须**放行并截断为 `seq.num_scheduled_tokens = min(num_tokens, remaining)`。如果不允许首序列分块，超长请求将永远无法通过预算检查，整个队列陷入**活锁（Livelock）**。
- **当 `scheduled_seqs` 非空时**：如果队列中第二条请求的未缓存长度大于剩余预算 `remaining`，调度器选择直接 `break`，留到下一步再整条计算。这样保证 `waiting` 队列里**至多只有队首一条序列**处于“已分配 `block_table` 但尚未完成 Prefill”的中间态，极大简化了 `waiting` 状态管理与页表回收逻辑。

### 3. 全量预分配页表 vs 延迟入队 `running`（第 44–52 行）

注意一个关键设计取舍：
- **首次分块即分配完整页表**：第 44–45 行 `self.block_manager.allocate(seq, num_cached_blocks)` 会一次性为 `seq.num_blocks` 分配好所有物理块。这避免了分块 Prefill 中途因块耗尽而被迫半途抢占，但代价是在前几个 chunk 期间会提前占住尚未写入数据的尾块。
- **仅在最后一个 chunk 才迁出 `waiting`**：只有当 `seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens` 成立时，调度器才会把 `seq.status` 置为 `RUNNING`，执行 `self.waiting.popleft()` 并移入 `self.running`。如果还有后续 chunk 未算完，`seq` 继续留在 `self.waiting[0]`，在下一轮 `schedule()` 开始时由于 `remaining` 已被本步打满（`remaining == 0` 触发 `break` 退出本步循环），下一步仍会第一时间继续调度它的下一块！

### 4. 严格 Prefill-Decode 分离（第 54–55 行）

只要本步准入了**哪怕一条** Prefill 请求（`if scheduled_seqs:`），`schedule()` 立刻返回 `(scheduled_seqs, True)`，**本步完全不推进 `running` 队列中的 Decode 请求**。这种策略称为 **Prefill-First 严格分离调度**：实现极其简洁（`ModelRunner` 只需两套完全独立的入口 `prepare_prefill` 与 `prepare_decode`，后者可直接走静态 CUDA Graph），但我们稍后会在 Step 5 中量化它带来的 Decode 延迟抖动代价。

---

## <span class="step-badge">Step 3</span> `schedule()` Phase 2：Decode 推进、LIFO 抢占与保序归还

只有当 `waiting` 为空，或队首请求因物理块不足（`can_allocate(seq) == -1`）无法准入 Prefill 时，执行流才会落入第 57–79 行的 **Decode 阶段**与 `preempt()`：

```python
        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
```

这段 23 行代码是整个引擎应对**显存超卖死锁**的免疫系统。以下四个细节缺一不可：

1. **为什么 Decode 阶段会显存不足？**
   每个正在生成的序列在每一步都会新产生 1 个 token。在 `BlockManager.can_append(seq)` 中，只有当 `len(seq) % self.block_size == 1`（即旧尾块刚满，新 token 恰好跨入新块边界）时，才要求 `len(self.free_block_ids) >= 1`。由于多条序列同时增长，可能在本步突然出现多条序列同时跨块而 `free_block_ids` 耗尽。
2. **为什么采用 LIFO 抢占（`self.running.pop()`）而非 FIFO？**
   `running` 队列头部是最早进入、通常已生成较多 token、离结束最近的序列；尾部是最新加入、已付出计算沉没成本最少的序列。当 `seq` 无法追加新块时，循环执行 `self.preempt(self.running.pop())`——**从队尾逐个牺牲最新请求**，立刻将其占用的物理块归还 `free_block_ids`，集中资源让队首的老请求尽快跑到 `EOS` 并释放大批物理块，避免全体请求在显存天花板下互相锁死（Thrashing）。
3. **Python `while ... else` 的精妙语义**：
   在 Python 中，`while` 的 `else` 分支**仅在循环条件正常变为 `False`（没有被 `break` 中断）时执行**。
   - 若通过驱逐队尾请求凑够了空闲块，`can_append(seq)` 变为 `True`，循环正常退出并进入 `else:`：设置 `seq.num_scheduled_tokens = 1`、`seq.is_prefill = False`，调用 `may_append(seq)` 正式分配新块，加入 `scheduled_seqs`。
   - 若 `self.running` 已被掏空仍无法满足 `seq`，则不得不走 `else: self.preempt(seq); break` 牺牲 `seq` 自身，跳过 `while-else` 块。注意第 71 行紧接着有 `assert scheduled_seqs`：如果连单条请求都塞不进整个 KV 池（即 `num_kvcache_blocks < ceil(max_model_len / block_size)`），系统会在配置校验或此处直接暴露不可行状态。
4. **队列保序 `extendleft(reversed(scheduled_seqs))`**：
   Decode 循环通过 `popleft()` 按顺序取出 `[s0, s1, s2]`。若直接 `extendleft([s0, s1, s2])`，`deque` 会依次把 `s0`、`s1`、`s2` 压到左端，导致顺序反转为 `[s2, s1, s0, ...]`——这会破坏 FCFS 语义，使最老的请求被移到后面、更容易在下一次抢占中被误杀！先 `reversed()` 再 `extendleft()` 才能无损还原 `[s0, s1, s2, ...]`。

<div markdown="1" class="intuition-box">
<div class="box-label">深挖 `preempt()` 中的隐藏关键行：`seq.is_prefill = True`</div>

如果不写第 77 行的 `seq.is_prefill = True` 会发生什么严重 Bug？查看 `upstream/nanovllm/engine/sequence.py` 第 72–74 行的序列化钩子（用于多卡 Tensor Parallel 的共享内存 IPC）：

```python
def __getstate__(self):
    last_state = self.last_token if not self.is_prefill else self.token_ids
    return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)
```

在 Decode 阶段，为节省 IPC 带宽，`__getstate__` 只传输 1 个整型 `self.last_token`。一旦请求被抢占并释放了全部 KV 块，它重回 `waiting` 队首（`waiting.appendleft(seq)` 避免饥饿）后需要**把 prompt 加上已生成的 completion token 整体重算（Recompute）**。如果忘记把 `is_prefill` 复位为 `True`，TP 从进程（rank > 0）反序列化时只能收到一个标量 `last_token`，`prepare_prefill` 切片 `seq[start:end]` 会立刻抛出 `IndexError`！
</div>

下面通过交互式调度器模拟器，动态调整等待请求数、单请求未缓存长度、`max_num_batched_tokens` 与空闲块数，直观观察 Prefill 独占准入边界与 Decode 抢占触发条件：

<div class="interactive-widget" data-widget="nv-scheduler-sim"></div>

---

## <span class="step-badge">Step 4</span> `postprocess()`：哈希落盘顺序、中间分块丢弃与终结清理

当 `ModelRunner.run(seqs, is_prefill)` 完成前向与采样并返回 `token_ids` 后，`LLMEngine.step()` 调用 `scheduler.postprocess(seqs, token_ids, is_prefill)`（第 81–92 行）：

```python
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
```

这 12 行代码包含三条必须严格维护的不变量（Invariants）：

1. **`hash_blocks(seq)` 必须在更新 `num_cached_tokens` 之前调用**（第 83–84 行）：
   查看 `block_manager.py` 第 110–113 行可知，`hash_blocks(seq)` 通过 `start = seq.num_cached_tokens // block_size` 与 `end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // block_size` 界定本步刚填满的完整块区间 `[start, end)`，并为它们写入链式 `xxhash` 与 `hash_to_block_id` 索引。若把第 83、84 行顺序调换，由于此时 `num_scheduled_tokens` 还未清零，或者清零后 `start == end`，将导致新填满的块永远无法进入前缀缓存或越界索引 `seq.block_table`！
2. **丢弃非末尾分块的采样结果**（第 86–87 行）：
   当一条超长 prompt 处于 Chunked Prefill 的前几个 chunk 时，`ModelRunner` 仍会对每个序列最后一个 hidden state 采样并返回一个 `token_id`。此时 `seq.num_cached_tokens < seq.num_tokens`，说明整条 prompt 还没看完，采样出的 token 只是基于不完整前缀的无效预测，必须 `continue` 丢弃，不能调用 `seq.append_token(token_id)`。
3. **终止条件与资源回收**（第 88–92 行）：
   - 正常完成 Prefill（最后一个 chunk）或 Decode 一步后，调用 `seq.append_token(token_id)`，将新 token 追加进 `token_ids`、更新 `last_token` 并使 `num_tokens += 1`。
   - 满足 `(not seq.ignore_eos and token_id == self.eos)` 或 `seq.num_completion_tokens == seq.max_tokens` 时，标记 `FINISHED`，释放 KV 块（引用计数递减至 0 后回收到 `free_block_ids` 尾部，且保留 `hash` 以供后续请求前缀缓存命中），并从 `self.running` 中移除。

---

## <span class="step-badge">Step 5</span> 系统建模与数学分析：HoL 阻塞、重算 vs 换出、显存封顶

理解了 92 行源码后，我们从系统性能建模角度回答三个核心架构问题。

### 1. 严格 Prefill-First 为什么会制造 Decode ITL 毛刺（Head-of-Line Blocking）？

在线服务有两个核心延迟 SLA：**TTFT（Time To First Token）** 取决于 Prefill 排队与计算时间；**ITL / TPOT（Inter-Token Latency）** 取决于相邻两次 Decode 步骤的间隔。

在 Nano-vLLM 严格 P/D 分离的策略下，假设当前有 $B_d$ 条正在稳定生成的 Decode 请求（单步 Decode 耗时约 $t_{\text{dec}} \approx 15\text{ ms}$）。突然到达一批共 $T_p = 16384$ tokens 的 Prefill 请求，记单步满预算 Prefill 耗时为 $t_{\text{prefill}}(T_p)$（例如在 7B–8B 模型单卡 H100/A100 上可达 $150\text{–}400\text{ ms}$）。因为 `schedule()` 总是先耗尽 `waiting` 并立即返回 `(scheduled_seqs, True)`，所有正在生成的 Decode 请求会被强制挂起，直到 Prefill 队列清空或显存打满为止：

$$
\text{ITL}_{\text{spike}} = t_{\text{dec}} + \sum_{k=1}^{K_{\text{prefill}}} t_{\text{prefill}}(T_p^{(k)})
$$

即便单次 Prefill 仅消耗 1 步，Decode 用户的瞬时 ITL 也会从 $15\text{ ms}$ 骤增 10–25 倍；若新请求连续涌入且显存充裕，更会出现严重的**队头阻塞（Head-of-Line Blocking）**，导致 P99 ITL 彻底失控。

### 2. 抢占恢复的数学权衡：Recompute（重算）vs Swap（CPU 换出）

当发生抢占时，系统有两种恢复策略：Nano-vLLM 与 vLLM V1 均默认采用 **Recompute（丢弃物理块，恢复时当新 Prefill 重算）**，而早期 vLLM V0 还提供 **Swap（通过 PCIe 将 KV 块拷贝到 Host DRAM，恢复时拷回）**。用硬件带宽与算力建模对比两者的时间开销：

<div markdown="1" class="formula-card">
<div class="box-label">Recompute vs Swap 耗时推导（单条长度为 $S$ 的被抢占序列）</div>

设模型有 $L$ 层、总参数量 $P$（近似满足单 token 前向计算量 $2P$ FLOPs，忽略短序列下 $O(S^2)$ 注意力项）、每层 KV 头数为 $H_{kv}$、头维度 $d$、元素字节数为 $b$（BF16 取 $b=2$）。

1. **Swap 往返时间（GPU HBM $\leftrightarrow$ CPU DRAM）**：需要经 PCIe 拷出再拷入 $2$ 次，总 KV 数据量为 $M_{\text{KV}}(S) = 2 \cdot L \cdot H_{kv} \cdot d \cdot b \cdot S$ 字节。设有效 PCIe 带宽为 $\text{BW}_{\text{PCIe}}$，则：

$$
T_{\text{swap}}(S) = \frac{2 \cdot M_{\text{KV}}(S)}{\text{BW}_{\text{PCIe}}} = \frac{4 L H_{kv} d b \cdot S}{\text{BW}_{\text{PCIe}}}
$$

2. **Recompute 重算时间（GPU Tensor Core Prefill）**：将 $S$ 个 token 作为整段 Prefill 重算，在计算受限区有效算力为 $F_{\text{GPU}}$，额外加上一次权重读取开销，其随 $S$ 增长的线性斜率为：

$$
T_{\text{recomp}}(S) \approx \frac{2 P \cdot S + 4 L H_q d \cdot S^2}{F_{\text{GPU}}}
$$

以 **Qwen3-8B / Llama-3-8B（GQA 压缩，$L=32, H_{kv}=8, d=128, b=2, P=8\times 10^9$）运行在单卡 A100-80G / PCIe Gen4（$F_{\text{GPU}} \approx 200\text{ TFLOPS}$, $\text{BW}_{\text{PCIe}} \approx 25\text{ GB/s}$）** 为例，代入计算每 1000 tokens 的开销：
- **Swap 往返**：$M_{\text{KV}}(1000) = 2 \times 32 \times 8 \times 128 \times 2 \times 1000 \approx 131\text{ MB}$，往返 $262\text{ MB} \implies T_{\text{swap}} \approx 10.5\text{ ms}$，且必须额外占用 Host 锁页内存并维护复杂的跨设备页表与同步流。
- **Recompute**：$2 \times 8 \times 10^9 \times 1000 / (2 \times 10^{14}) = 80\text{ ms}$——看似比 Swap 慢，但在现代推理引擎中，**Recompute 有三大压倒性优势**：
  1. **前缀缓存二次挽救**：`deallocate()` 释放块时仅将块放回 `free_block_ids` 尾部而保留哈希映射；只要恢复前这些块未被覆写，前缀缓存命中可以直接跳过绝大部分重算！
  2. **MLA / 高倍 GQA 趋势下 KV 虽小，但重算可与正常 Decode 混批（Chunked Prefill）**，几乎不占用额外 PCIe 通道与 Host 内存配额；
  3. **极简状态机**：无需维护 CPU BlockAllocator、GPU$\leftrightarrow$CPU 异步拷贝栅栏（fence）与换入换出死锁检测——这也是 vLLM V1 最终完全移除 CPU Swap、统一采用 Recompute 的核心原因。
</div>

### 3. `max_num_batched_tokens` 如何封顶激活显存峰值？

为什么必须同时限制 `max_num_seqs` 和 `max_num_batched_tokens`？因为在 Prefill 阶段，哪怕只有 1 条序列，若一次送入 $T$ 个 tokens，Transformer 单层中间激活（隐藏态、QKV 投影、SwiGLU MLP 的中间门控张量 $d_{\text{ff}}$ 以及词表投影 Logits）的显存占用均与 $T$ 呈严格线性关系：

$$
M_{\text{act}}(T) \approx T \cdot b \cdot \Big( c_1 \cdot d_{\text{model}} + c_2 \cdot d_{\text{ff}} + |\mathcal{V}| \cdot \mathbb{I}_{\text{full\_logits}} \Big)
$$

（Nano-vLLM 在 `ParallelLMHead` 中只对每条序列最后一个 token 计算 logits，避开了 $T \times |\mathcal{V}|$ 爆炸，但 MLP 中间激活 $2 \cdot T \cdot d_{\text{ff}} \cdot b$ 依然随 $T$ 线性膨胀。）将单步总 token 数锁死在 `max_num_batched_tokens` 以下，既能让启动时的 `warmup_model()` 精确测得最大激活显存峰值、避免运行时 OOM，又直接决定了单步最大延迟与算力饱和点（Roofline 拐点）。

---

## <span class="step-badge">Step 6</span> vLLM V1 生产级延伸：统一 Chunked Prefill 与异步调度重叠

Nano-vLLM 的 92 行 `Scheduler` 清晰地展示了 Continuous Batching 的骨架，但在高并发在线服务场景下，它面临两大瓶颈：
1. **Prefill/Decode 二元割裂导致的 HoL 阻塞**；
2. **同步循环造成的 CPU/GPU 串行空泡**：每一步都必须等 GPU 采样结果同步拷回 CPU 后，CPU 才能开始下一轮 `schedule()` 与输入张量构建。

现在打开生产级 vLLM V1 源码 `upstream-vllm/vllm/v1/core/sched/scheduler.py` 与 `async_scheduler.py`，看看它是如何用两项核心重构彻底击穿这两个瓶颈的。

### 1. 消除二元 `is_prefill`：统一的 Token 追赶模型

在 `vllm/v1/core/sched/scheduler.py` 第 744–753 行，作者 Woosuk 写下了 vLLM V1 调度器的“第一性原理”注释：

```python
# NOTE(woosuk) on the scheduling algorithm:
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. num_tokens_with_spec =
# len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec. This is general enough to cover
# chunked prefills, prefix caching, speculative decoding,
# and the "jump decoding" optimization in the future.
```

这是一个极其优雅的统一抽象：**调度器不再区分“Prefill 阶段”还是“Decode 阶段”**，每条 `Request` 只有两个核心进度标量——已计算进度 `num_computed_tokens` 与目标总长度 `num_tokens_with_spec`。调度器每步只需输出一个字典 `num_scheduled_tokens: dict[str, int]`，告诉执行器“本步为每条请求推进多少个 token”：
- 普通 Decode 请求：`num_tokens_with_spec - num_computed_tokens == 1`，本步推进 `1` 个 token；
- 带 $K$ 个草稿 token 的投机解码（Speculative Decoding）请求：一次推进 `1 + K` 个 token；
- 处于 Chunked Prefill 中的请求：一次推进 `min(剩余未算 token, token_budget, long_prefill_token_threshold)` 个 token。

### 2. 调度优先级反转：先 `RUNNING`，再用剩余预算切块接纳 `WAITING`

与 Nano-vLLM 截然相反，vLLM V1 的 `Scheduler.schedule()` 将顺序彻底反转为 **RUNNING 优先 + 单步混批**：

```python
# First, schedule the RUNNING requests.  (vllm/v1/core/sched/scheduler.py:815)
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]
    num_new_tokens = (
        request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens
    )
    if 0 < long_prefill_token_threshold < num_new_tokens:
        num_new_tokens = long_prefill_token_threshold
    num_new_tokens = min(
        num_new_tokens, token_budget, input_budget - draft_slots
    )
    ...
    while True:
        new_blocks = self.kv_cache_manager.allocate_slots(
            request, num_new_tokens, num_lookahead_tokens=self.num_lookahead_tokens
        )
        if new_blocks is not None:
            break
        # Preempt lowest-priority (PRIORITY) or newest LIFO (FCFS: self.running.pop())
        preempted_req = self.running.pop()  # FCFS path
        self._preempt_request(preempted_req, scheduled_timestamp, ...)
        preempted_reqs.append(preempted_req)
        if preempted_req == request:
            break
    ...
    num_scheduled_tokens[request_id] = num_new_tokens
    token_budget -= num_new_tokens

# Next, schedule the WAITING requests.  (vllm/v1/core/sched/scheduler.py:1087)
if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
    while True:
        ...
        # 1. 查询本地前缀缓存 + 可选外部 KVConnector 命中
        # 2. num_new_tokens = min(request.num_tokens - num_computed_tokens, request_token_budget)
        # 3. 仅当 enable_chunked_prefill 为 True 时允许切块混入当前 step
        # 4. allocate_slots() 按本步实际推进量按需分配物理块
        num_scheduled_tokens[request_id] = num_new_tokens
        token_budget -= num_new_tokens
```

这种设计直接带来三重生产级收益：
1. **消除 Decode ITL 尖峰**：正在生成的 Decode 请求永远优先拿到预算（每条只占 1 个 token 预算），剩余的大块 `token_budget` 自动切片喂给 `waiting` 里的 Prefill 请求，在**同一个 GPU 前向 step 内完成 Prefill+Decode 混批**；
2. **提升 Decode 阶段算术强度（Arithmetic Intensity）**：纯 Decode 属于严重 Memory-Bound（每次读取整套模型权重只算 $B_d$ 个 token），将 Prefill 的数百/数千个 token 拼进同一次权重读取中，让 GEMM 算子“免费”搭便车进入 Compute-Bound 区间；
3. **差分通信载荷 `SchedulerOutput`**：`schedule()` 将新准入请求打包为 `scheduled_new_reqs: list[NewRequestData]`，而持续运行请求仅发送增量 `scheduled_cached_reqs: CachedRequestData`（只传新增的 `new_block_ids` 与 `num_computed_tokens`，常规模式下甚至不重传 token IDs），大幅降低跨进程序列化开销。

### 3. `AsyncScheduler`：用占位符让 CPU 调度与 GPU 执行流水线重叠

在同步模式下，单步耗时为 $T_{\text{step}}^{\text{sync}} = T_{\text{CPU\_sched}} + T_{\text{GPU\_exec}} + T_{\text{D2H\_sync}}$。当小模型搭配高并发 Decode（如 $T_{\text{GPU\_exec}} \approx 3\text{ ms}$）时，Python 侧的调度与元数据准备（$0.5\text{–}1.5\text{ ms}$）会造成高达 20%–35% 的 GPU 空泡。

vLLM V1 通过 `upstream-vllm/vllm/v1/core/sched/async_scheduler.py` 的 `AsyncScheduler` 与 `vllm/v1/engine/core.py` 的 `EngineCore.step_with_batch_queue()` 实现了 **CPU/GPU 异步重叠**：

```python
# vllm/v1/core/sched/async_scheduler.py:10-56 (核心片段)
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
            request.spec_token_ids = spec_token_placeholders
            request.next_decode_eligible_step = self.current_step + self.decode_stagger
```

它的核心机制可以拆解为“**先乐观占位，后异步对账**”三步闭环：
1. **非阻塞入队（`EngineCore.step_with_batch_queue`）**：调度完 step $t$ 后，调用 `execute_model(scheduler_output, non_block=True)` 和 `sample_tokens(..., non_block=True)`，立刻把 `Future` 压入 `batch_queue`；只要队列未满（`len(batch_queue) < batch_queue_size`），CPU 不阻塞等待 GPU，直接进入 step $t+1$ 的 `schedule()`。
2. **乐观推进与占位符（`AsyncScheduler._update_after_schedule`）**：
   - 基类 `_update_after_schedule()` 先把 `request.num_computed_tokens += num_scheduled_token` 与 `request.num_in_flight_tokens += num_scheduled_token` 提前推进；
   - `AsyncScheduler` 再为非分块请求追加 `request.num_output_placeholders += 1 (+ cur_num_spec_tokens)`——相当于在 CPU 侧先记一笔“GPU 正在算出的这 1 个未知 token，下一步也要被当作输入 token 调度”。在 step $t+1$ 调度时，`num_new_tokens = num_tokens_with_spec + num_output_placeholders - num_computed_tokens` 正好算出 1，而真实 token ID 则由 Worker 端在 GPU 显存里直接用上一步采样输出张量就地替换，全程零 D2H 同步等待！
3. **异步回填与陈旧输出排水（`Scheduler.update_from_output`）**：
   - 当 step $t$ 的 `Future` 返回 `ModelRunnerOutput` 时，`update_from_output()` 扣减 `num_in_flight_tokens`、调用 `_update_request_with_output()` 追加真实生成的 `new_token_ids` 并扣除 `num_output_placeholders`；
   - 若投机解码有 $r$ 个草稿被拒绝，回滚 `num_computed_tokens -= r` 和 `num_output_placeholders -= r`；
   - 若某请求在 step $t$ 在途期间于 step $t+1$ 被抢占（`_preempt_request` 将其 `num_stale_output_tokens = request.num_in_flight_tokens` 记账），旧批次返回时通过 `output_is_stale` 安全排空，不污染已重置的进度计数器。

在稳态下，异步调度将单步吞吐节拍从串联变为并联：

$$
T_{\text{step}}^{\text{async}} \approx \max\!\Big(T_{\text{CPU\_sched}},\; T_{\text{GPU\_exec}}\Big)
$$

<div markdown="1" class="compare-grid">
<div markdown="1" class="compare-card">
<h4>Nano-vLLM <code>Scheduler</code>（92 行）</h4>

- **调度范式**：严格二元分离 `(seqs, is_prefill)`，**Prefill 绝对优先**，仅首条等待请求允许分块。
- **预算与页表**：首次 Prefill 一次性分配整条序列所需的全部物理块；Decode 仅在 `len(seq) % block_size == 1` 时追加 1 块。
- **抢占机制**：仅支持 FCFS + LIFO 尾抢占（`self.running.pop()`），触发后全部释放并 `waiting.appendleft()` 重算。
- **执行节拍**：同步阻塞 `schedule() → run() → postprocess()`，每步等待采样结果回传 CPU。
- **元数据通信**：通过共享内存 pickle 整个 `Sequence` 对象状态（Decode 仅发 `last_token`）。
</div>
<div markdown="1" class="compare-card">
<h4>vLLM V1 <code>Scheduler</code> / <code>AsyncScheduler</code></h4>

- **调度范式**：消除 `is_prefill`，**RUNNING 优先 + 统一 Chunked Prefill 混批**，通过 `num_scheduled_tokens` 统一表示 Decode / Prefill / Spec Decode。
- **预算与页表**：按每步实际推进量 `allocate_slots()` 增量分配物理块，支持 `long_prefill_token_threshold` 防长请求垄断预算。
- **抢占机制**：支持 FCFS（LIFO）与 `SchedulingPolicy.PRIORITY`（最低优先级抢占，含同步回滚已分配预算），配合 `num_stale_output_tokens` 处理在途输出。
- **执行节拍**：`AsyncScheduler` 注入 `num_output_placeholders`，与 `batch_queue` 配合实现 CPU/GPU 全流水线重叠。
- **元数据通信**：`SchedulerOutput` 差分传输（`NewRequestData` + `CachedRequestData`），热路径零全量重传。
</div>
</div>

---

## <span class="step-badge">Step 7</span> 源码自测与工程思考题

{% details 思考题 1：为什么 `schedule()` 第 42 行要加 `and scheduled_seqs`？如果删掉它会出什么问题？ %}
查看 `upstream/nanovllm/engine/scheduler.py` 第 42–43 行：
```python
if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
    break
```
- **如果删掉 `and scheduled_seqs`**（即改成 `if remaining < num_tokens: break`）：当 `waiting[0]` 是一条未缓存长度大于 `max_num_batched_tokens`（例如 `max_num_batched_tokens = 4096`，但 prompt 长度为 `6000` 且未命中缓存）的请求时，即便 `scheduled_seqs` 为空、`remaining == 4096`，条件 `4096 < 6000` 依然为真，循环直接 `break`！如果此时 `running` 也为空，程序会继续落入第 71 行触发 `assert scheduled_seqs` 崩溃；如果 `running` 非空，这条超长请求将在 `waiting[0]` 永远卡死（队头活锁），并阻挡其后所有正常短请求。
- **保留 `and scheduled_seqs` 的含义**：只有当它作为本步首条请求时才允许被截断分块（`min(num_tokens, remaining)`）；一旦本步已经装入了至少 1 条请求，遇到放不下的下一条就停止打包，保证 `waiting` 中最多只有一条处于分块进行中的请求。
{% enddetails %}

{% details 思考题 2：把 `postprocess()` 第 83 行和第 84 行互换位置，或者删掉第 86–87 行，分别会导致什么 Bug？ %}
原代码（`upstream/nanovllm/engine/scheduler.py` 第 83–88 行）：
```python
self.block_manager.hash_blocks(seq)
seq.num_cached_tokens += seq.num_scheduled_tokens
seq.num_scheduled_tokens = 0
if is_prefill and seq.num_cached_tokens < seq.num_tokens:
    continue
seq.append_token(token_id)
```
1. **互换第 83 行与第 84 行**：`BlockManager.hash_blocks(seq)` 内部计算新填满的块区间为：
   - `start = seq.num_cached_tokens // self.block_size`
   - `end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size`
   如果先执行了 `seq.num_cached_tokens += seq.num_scheduled_tokens`，`start` 会跳过本步刚计算完的块，而 `end` 会超前偏移 `num_scheduled_tokens`，直接导致两个灾难：要么对尚未写入 KV 值的物理块错误注册哈希（后续请求前缀缓存命中后读到脏显存），要么 `end > len(seq.block_table)` 直接触发 `IndexError`。
2. **删掉第 86–87 行**：当一条长 prompt 分两步 Prefill（例如总长 20000，`max_num_batched_tokens = 16384`）时，第一步结束后就会错误地把中间位置（第 16384 个 token 处）采样出的垃圾 token `append_token` 到 `seq.token_ids` 末尾！这不仅破坏了 prompt 内容、使 `seq.num_tokens` 多出 1 个非法 token，还会让后续生成结果完全错乱。
{% enddetails %}

{% details 思考题 3：为什么 Decode 循环结束时要写 `self.running.extendleft(reversed(scheduled_seqs))` 而不是 `self.running.extend(scheduled_seqs)`？ %}
设 `self.running` 在本步开始前共有 5 条按到达先后排列的请求 `[R0, R1, R2, R3, R4]`，且 `max_num_seqs = 3`：
- 本步 `popleft()` 依次取出并调度了 `scheduled_seqs = [R0, R1, R2]`，此时 `self.running` 中还剩 `[R3, R4]`。
- 若使用 `self.running.extendleft(reversed([R0, R1, R2]))`，队列还原为 `[R0, R1, R2, R3, R4]`——**严格保持老请求在前、新请求在后**，下次显存不足触发 LIFO 抢占 `self.running.pop()` 时，优先牺牲的仍是最新请求 `R4`。
- 若错误改用 `self.running.extend(scheduled_seqs)`，队列会变成 `[R3, R4, R0, R1, R2]`：虽然表面上变成了轮转调度（Round-Robin），但会导致**最老的请求 `R2`、`R1` 跑到了队尾**，一旦发生显存紧张，`self.running.pop()` 会把已经辛苦生成了上千个 token 的老请求先抢占掉，造成最大化的重算浪费。
{% enddetails %}

{% details 思考题 4：在 vLLM V1 `AsyncScheduler` 中，如果一条请求在 step $t$ 刚刚生成了 `EOS`，CPU 为什么可能会多调度出一次 step $t+1$？系统如何保证正确性？ %}
在 `AsyncScheduler` 下，当 GPU 正在执行 step $t$ 时，CPU 尚未拿到 step $t$ 的采样结果（因此不知道它是否命中了 `EOS`），于是根据 `num_output_placeholders` 乐观地把该请求也排进了 step $t+1$（仅当 `min_num_output_tokens >= request.max_tokens` 时，`_needs_no_more_steps()` 才能提前确定不再多排一步）。
- 当 step $t$ 的结果返回 `update_from_output()` 时，`_update_request_with_output()` 中的 `check_stop()` 检测到 `EOS`，将请求标记为 `FINISHED_STOPPED`，通过 `_free_request()` 释放资源并将其加入 `finished_req_ids`（同时若启用了 `defer_block_free`，还会按 `sched_step_seq` 延迟归还块，防止 step $t+1$ 在途写入发生数据竞争）。
- 当已经发出的 step $t+1$ 结果随后到达 `update_from_output()` 时，第 2580 行检查 `if request is None or request.is_finished(): continue`，**直接静默丢弃**这多算出来的一步输出，对外严格保证不泄漏 `EOS` 之后的任何多余 token。
{% enddetails %}

<div markdown="1" class="takeaway">
<strong>本章核心收束</strong>：Nano-vLLM 的 `Scheduler` 用 92 行代码实现了 Continuous Batching 的四大支柱——双 `deque` 状态流转、前缀感知的 Token 预算与首序列分块、基于 `while-else` 的 LIFO 抢占重算，以及严格保序的后处理哈希落盘；而生产级 vLLM V1 则在此基础上通过<strong>消除二元阶段（Unified Chunked Prefill）</strong>解决 Decode ITL 毛刺，通过<strong>占位符驱动的异步流水线（`AsyncScheduler`）</strong>隐藏 CPU 调度开销。下一章我们将进入执行层 `ModelRunner`，看调度器输出的 `seqs` 如何跨越进程边界转化为 GPU 上的张量与页表。
</div>
