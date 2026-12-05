---
title: 多卡执行器、共享内存 IPC 与 KV Cache 显存探测
---

前面三章我们走完了控制面（Control Plane）的全部逻辑：`LLMEngine` 负责请求生命周期，`BlockManager` 负责逻辑块到物理块的映射与前缀缓存，`Scheduler` 决定每一步调度哪些 `Sequence`。但到目前为止，这些逻辑全部运行在 CPU 上，还没有一行代码触碰 GPU 显存、多卡通信或张量打包。

本章进入执行面（Execution Plane）的核心枢纽——`nanovllm/engine/model_runner.py`（全文仅 257 行）。它承担四项关键职责：

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. 分布式初始化与 SHM IPC</div>
    <p>拉起 NCCL 通信组，Rank 0 创建 1 MiB <code>SharedMemory</code> + <code>Event</code> 控制通道，将方法名与参数广播给全部 Worker 进程。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 显存探测与 KV 池分配</div>
    <p>通过 <code>warmup_model()</code> 压测真实激活峰值，按物理显存余额精确反推 <code>num_kvcache_blocks</code> 并一次分配 6D 连续 KV 张量。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. Ragged 批打包与异步 H2D</div>
    <p><code>prepare_prefill</code> / <code>prepare_decode</code> 展平变长序列、跳过已缓存槽位，用锁页内存与 <code>non_blocking=True</code> 异步送入 GPU。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. vLLM V1 持久化演进</div>
    <p>对比生产级 <code>GPUModelRunner</code> 的持久化 <code>RequestState</code> / <code>BlockTables</code> 增量协议与 <code>ShmTensorArena</code> 零拷贝传输。</p>
  </div>
</div>

> **章节分工说明**：`model_runner.py` 末尾的 `capture_cudagraph()` 与 `run_model()` 中的 CUDA Graph 回放细节，将在 [Part 6：CUDA Graph 捕获与回放](../cuda-graph-capture/) 做独立深度剖析；本章聚焦初始化、多进程 IPC、KV 显存探测与批张量打包全链路。

---

## <span class="step-badge">Step 1</span> 进程拓扑、初始化顺序与默认上下文陷阱

在单机多卡张量并行（Tensor Parallelism, TP）场景下，一个推理引擎需要同时驱动 $P = \text{tensor\_parallel\_size}$ 张 GPU。Python 受 GIL 限制且每个进程绑定一个独立 CUDA 上下文最稳妥，因此 `LLMEngine.__init__`（`nanovllm/engine/llm_engine.py:24-31`）使用 `mp.get_context("spawn")` 为 Rank $1 \dots P-1$ 启动子进程，并将当前主进程作为 Rank 0：

```python
# nanovllm/engine/llm_engine.py:24-31
ctx = mp.get_context("spawn")
for i in range(1, config.tensor_parallel_size):
    event = ctx.Event()
    process = ctx.Process(target=ModelRunner, args=(config, i, event))
    process.start()
    self.ps.append(process)
    self.events.append(event)
self.model_runner = ModelRunner(config, 0, self.events)
```

注意参数 `event` 的多态类型：`event: Event | list[Event]`。Rank 0 持有**全部** Worker 的事件列表 `list[Event]`（用于一次唤醒所有从卡），而每个 Worker（Rank $r > 0$）只持有属于自己的单个 `Event`。接下来精读 `ModelRunner.__init__`（`nanovllm/engine/model_runner.py:17-49`）：

```python
# nanovllm/engine/model_runner.py:17-49
class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()
```

这段 33 行的构造函数暗藏 5 条严格的工程因果链，任意打乱顺序都会触发崩溃或隐蔽 Bug：

1. **`dist.init_process_group("nccl", "tcp://localhost:2333", ...)` 即便 `world_size == 1` 也执行**：后续 TP 算子层（`ColumnParallelLinear` / `RowParallelLinear`）统一通过 `dist.get_world_size()` 与 `dist.get_rank()` 查询并行拓扑，单卡也初始化 1-rank 进程组可避免在每一层写 `if dist.is_initialized()` 分支。
2. **`torch.cuda.set_device(rank)` 必须在任何 CUDA 分配之前**：保证当前进程的默认设备与后续 NCCL Communicator 精确绑定到物理卡 `cuda:{rank}`。
3. **临时切换全局默认设备 `"cuda"` 与 `hf_config.dtype`（第 28–30 行）**：
   - `Qwen3ForCausalLM(hf_config)` 在构造时直接以 `bfloat16`/`float16` 在 GPU 上分配参数，避免先在 CPU 创建双倍体积的 `float32` 权重再搬运，大幅降低启动峰值内存与耗时。
   - 紧随其后的 `allocate_kv_cache()` 中的 `torch.empty(...)` 与 `capture_cudagraph()` 中的 `torch.zeros(...)` 都隐式继承了 `device="cuda"` 与 `dtype=hf_config.dtype`。
4. **第 38–39 行必须恢复 `default_device="cpu"` 与 `default_dtype`**：如果删掉这两行，后续 `prepare_prefill()` 中 `torch.tensor(input_ids, dtype=torch.int64, pin_memory=True)` 会立即抛出 `RuntimeError: cannot pin 'torch.cuda.LongTensor' only dense CPU tensors can be pinned`——因为只有主机内存张量才能被页锁定（page-locked）。
5. **三阶段初始化顺序不可颠倒**：`warmup_model()` $\rightarrow$ `allocate_kv_cache()` $\rightarrow$ `capture_cudagraph()`。必须先压测激活峰值再算 KV 块数，必须先分配好 `self.kv_cache` 并绑定到各层 `Attention` 后才能录制 CUDA Graph（否则图内捕获的 KV 指针仍是空张量）。

---

## <span class="step-badge">Step 2</span> 多进程 SharedMemory IPC 与双边同步协议

TP 推理中，**数据面**（层间 `AllReduce`、`Gather`）走 NVLink / PCIe 上的 NCCL 集合通信，而**控制面**（每步通知所有 Worker 执行 `run(seqs, is_prefill)` 或 `exit()`）必须由 Rank 0 分发给 Rank $1 \dots P-1$。

为什么不用 `dist.broadcast_object_list` 走 NCCL 或 Gloo？因为 `dist.broadcast_object_list` 在 NCCL 后端下需要把序列化后的字节先拷到 GPU 再广播再拷回 CPU，平白引入同步与显存抖动；而 `multiprocessing.Queue` 底层经由 OS Pipe 拷贝且带全局锁。Nano-vLLM 选择了 Linux `/dev/shm` 上一块固定 **1 MiB（`2**20` 字节）** 的 POSIX 共享内存段，配合每 Worker 一个内核级 `Event` 信号量（`model_runner.py:41-89`）：

```python
# nanovllm/engine/model_runner.py:50-89
    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)
```

### 帧格式与三道防竞态屏障

共享内存缓冲区 `self.shm.buf` 采用最简定长头帧布局（Length-Prefixed Framing）：

| 字节偏移 | 长度 | 内容 | 编码格式 |
| :--- | :--- | :--- | :--- |
| `[0 : 4]` | 4 B | 载荷字节数 $n$ | 32 位小端无符号整数 (`little`) |
| `[4 : 4+n]` | $n$ B | `[method_name, *args]` 序列化流 | Python `pickle.dumps` |
| `[4+n : 1048576]` | 剩余空间 | 未使用（保留至 1 MiB 上界） | — |

<div markdown="1" class="intuition-box">
<p class="box-label">源码精微处：每一道同步原语防的是什么 Bug？</p>

1. **启动时的 `dist.barrier()`（第 44 / 46 行）**：Rank 0 先 `SharedMemory(name="nanovllm", create=True, size=2**20)` 再进入屏障，Worker 先进入屏障再 `SharedMemory(name="nanovllm")` 挂载。如果去掉该屏障，启动更快的 Worker 会抢在 Rank 0 创建 `/dev/shm/nanovllm` 之前执行 `shm_open`，直接抛出 `FileNotFoundError`。
2. **退出时的 `dist.barrier()`（第 52–55 行）**：所有进程必须先 `self.shm.close()` 再跨越屏障，最后才由 Rank 0 执行 `self.shm.unlink()` 删除 `/dev/shm/nanovllm` 名称链接，同时在 `dist.destroy_process_group()` 前显式 `del self.graphs, self.graph_pool` 与 `torch.cuda.synchronize()`，避免 CUDA Graph 析构时引用已被销毁的 NCCL 通信器而导致进程退出段错误或死锁。
3. **`self.event.clear()`（第 73 行）**：`multiprocessing.Event` 是**水平触发（level-triggered）**的布尔标志。如果 Worker 读完消息后不调用 `clear()`，下一次循环进入 `self.event.wait()` 会立刻穿透，在 Rank 0 尚未写入新指令时**重复反序列化并执行上一轮的旧指令**，导致多卡之间进入不同的执行步而永久卡死在 NCCL 集合通信上。
4. **为什么 Rank 0 连续调用 `write_shm()` 不会覆盖慢 Worker 尚未读完的 SHM？** 在 `run()` 路径上，每层 Transformer 的 `RowParallelLinear` 和末层 `ParallelLMHead` 都包含 NCCL `all_reduce` / `gather`，它们天然充当了跨卡隐式同步点——Rank 0 必须在所有 Worker 都完成 `read_shm()` 并跑完前向集合通信后，才能返回并开启下一步 `write_shm()`。但需要注意，对于**不含集合通信**的连续两次 RPC，单槽 SHM 并无读确认（ACK）机制；且若单次 `pickle.dumps` 超过 `1 MiB - 4 B`（例如极大 batch 的超长 Prompt Prefill），`self.shm.buf[4:n+4] = data` 会抛出 `ValueError`——这正是后文 vLLM V1 引入 `ShmRingBuffer` 与状态持久化的直接动因。
</div>

顺便一提，Nano-vLLM 为缩小 `write_shm("run", seqs, is_prefill)` 的序列化体积，在 `nanovllm/engine/sequence.py:72-83` 定制了 `Sequence.__getstate__`：

```python
# nanovllm/engine/sequence.py:72-74
def __getstate__(self):
    last_state = self.last_token if not self.is_prefill else self.token_ids
    return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)
```

在 Decode 阶段（`is_prefill == False`），它只传 `last_token` 一个整数而不是整段历史 `token_ids` 列表，极大降低了每步 IPC 的拷贝与反序列化开销。

---

## <span class="step-badge">Step 3</span> 显存峰值探测（`warmup_model`）与 KV Cache 精确分配

部署大语言模型时，物理显存被五类对象瓜分：

1. **非 PyTorch 固定开销**：CUDA Driver Context、NCCL 通信环缓冲、cuBLAS / FlashAttention 工作区（Workspace）。
2. **模型权重**：固定常驻显存（由 TP 均分）。
3. **动态激活峰值（Activation Peak）**：前向传播中残差流、MLP 中间态、Attention 临时张量与 `lm_head` logits 在最大 Token 预算下冲出的瞬时显存峰值。
4. **CUDA Graph 静态缓冲与图内存池**（Decode 阶段）。
5. **KV Cache 物理块池**：目标是把**扣除上述四项后剩余的全部可用显存**都吃满，以最大化并发吞吐。

静态公式很难精确预测第 1 项与第 3 项（不同算子库、FlashAttention 版本、cuBLAS heuristic 的 workspace 差异巨大）。因此 Nano-vLLM 沿用了 vLLM 的经典做法——**先跑一次最坏情况的 Dummy Prefill 实测峰值，再用实测值反推 KV 块数**。

### 3.1 `warmup_model()`：构造最坏情况的 Prefill 压力测试

```python
# nanovllm/engine/model_runner.py:91-101
    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()
```

逐行拆解这里的巧思：
- **第 92–93 行**：先清空 PyTorch Caching Allocator 的空闲缓存，再调用 `reset_peak_memory_stats()`，保证接下来的峰值计数器只统计本次最大预算前向传播。
- **第 95–96 行**：构造总 Token 数逼近 `max_num_batched_tokens` 且单条序列尽量长（达 `min(max_num_batched_tokens, max_model_len)`）的伪造请求。例如默认 `max_num_batched_tokens=16384, max_model_len=4096` 时，`seq_len=4096, num_seqs=4`，总计 16,384 个 token。
- **此时尚未分配 `self.kv_cache`，为什么 `self.run(seqs, True)` 不会崩溃？**
  - 构造出的 `Sequence` 的 `block_table` 为空列表 `[]`；在 `prepare_prefill()` 第 149 行，代码显式检查 `if not seq.block_table: continue`，跳过 `slot_mapping` 计算。
  - 在 `Attention.forward()`（`nanovllm/layers/attention.py:62`）中，代码检查 `if k_cache.numel() and v_cache.numel():` 才调用 `store_kvcache`，由于此时 `module.k_cache` 还是初始化时的空张量 `torch.tensor([])`，KV 写入被安全跳过，直接执行 `flash_attn_varlen_func`。
- **第 101 行 `torch.cuda.empty_cache()` 不可或缺**：将 warmup 期间 PyTorch Caching Allocator 向驱动申请、但现已释放的临时块归还给 CUDA 驱动，使紧接着的 `torch.cuda.mem_get_info()` 能看到真实的剩余物理显存；与此同时，`allocated_bytes.all.peak` 统计指标仍保留着刚才测得的最高水位。

### 3.2 `allocate_kv_cache()`：显存余额公式的严格推导

```python
# nanovllm/engine/model_runner.py:103-121
    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
```

这里最核心、也是阅读源码时最容易困惑的一行是第 113 行：

<div markdown="1" class="formula-card">
<p class="box-label">核心推导 · KV 块字节数与最大可分配块数公式</p>

**第一步：单个物理块在单张 GPU 上横跨全部层的字节数**

对于总层数 $L$、块大小 $B_{\text{blk}}$、模型总 KV 头数 $H_{\text{kv}}$、张量并行度 $TP$、单头维度 $d_{\text{head}}$ 与数据类型字节宽度 $\text{sizeof}(\text{dtype})$，系数 $2$ 对应 Key 与 Value 两份缓存：

$$\text{block\_bytes} = 2 \times L \times B_{\text{blk}} \times \frac{H_{\text{kv}}}{TP} \times d_{\text{head}} \times \text{sizeof}(\text{dtype})$$

**第二步：为什么显存余额公式必须写作 `total * u - used - peak + current`？**

明确三个内存读数的口径边界：
- $\text{used} = \text{total} - \text{free}$（来自驱动级 `cudaMemGetInfo`）：包含**当前常驻的 PyTorch 活跃张量**（权重等，即 $\text{current}$）$+$ CUDA Context / NCCL / cuBLAS 工作区 $+$ Allocator 内部碎片。
- $\text{peak}$（来自 PyTorch 统计 `allocated_bytes.all.peak`）：等于 warmup 峰值瞬间的所有活跃 PyTorch 张量之和，即 $\text{current} + \Delta_{\text{act}}$（其中 $\Delta_{\text{act}}$ 是激活与临时张量的瞬时增量）。
- $\text{current}$（来自 PyTorch 统计 `allocated_bytes.all.current`）：当前仍存活的 PyTorch 张量字节数（主要是模型权重）。

将非 KV 显存的最坏峰值拆解为“当前已占物理显存”加上“运行期激活增量”：

$$M_{\text{non-KV}} = \text{used} + \Delta_{\text{act}} = \text{used} + (\text{peak} - \text{current})$$

用目标显存上限 $\text{total} \cdot u$（其中 $u = \text{gpu\_memory\_utilization}$，默认 $0.9$）减去 $M_{\text{non-KV}}$，得到可供 KV Cache 独占的字节预算：

$$M_{\text{KV}} = \text{total} \cdot u - \bigl(\text{used} + \text{peak} - \text{current}\bigr) = \text{total} \cdot u - \text{used} - \text{peak} + \text{current}$$

最终向下取整得到全局物理块总数：

$$\text{num\_kvcache\_blocks} = \left\lfloor \frac{\text{total} \cdot u - \text{used} - \text{peak} + \text{current}}{\text{block\_bytes}} \right\rfloor$$

</div>

**如果漏掉 `+ current` 会发生什么？** 模型权重（约占数十 GB）既被算进了 `used`，又被算进了 `peak`，会被**双重扣减**！在 24 GiB 显存上部署 8B 模型（权重约 15.3 GiB）时，双重扣减会直接把 $M_{\text{KV}}$ 算成负数，触发第 114 行 `assert config.num_kvcache_blocks > 0` 失败。

另外注意两个实现细节：
- **第 111 行 `getattr(hf_config, "head_dim", ...)`**：Qwen3 系列在 `config.json` 中显式指定 `head_dim = 128`（例如 Qwen3-0.6B 的 `hidden_size = 1024, num_attention_heads = 16`，若硬算 `1024 // 16 = 64` 会严重算错 KV 维度！）。优先读取 `hf_config.head_dim` 避免此坑。
- **第 115–121 行单一连续 6D 张量 + 视图绑定**：`self.kv_cache` 一次申请连续显存，形状为：

$$[2,\; L,\; N_{\text{blocks}},\; B_{\text{blk}},\; H_{\text{kv}}/TP,\; d_{\text{head}}]$$

随后遍历 `self.model.modules()`，把 `self.kv_cache[0, layer_id]` 和 `self.kv_cache[1, layer_id]` 作为零拷贝切片视图分别挂到每一层 `Attention` 的 `module.k_cache` 与 `module.v_cache` 上（形状均为 $[N_{\text{blocks}}, B_{\text{blk}}, H_{\text{kv}}/TP, d_{\text{head}}]$）。由于单一物理块在最内侧维度 $(B_{\text{blk}}, H_{\text{kv}}/TP, d_{\text{head}})$ 上内存完全连续，[Part 5](../attention-triton-kv/) 中的 Triton `store_kvcache_kernel` 只需用标量槽位号 `slot * D` 就能一次向量化写入整条 K/V 向量。

---

## <span class="step-badge">Step 4</span> 批张量打包：`prepare_prefill`、`prepare_decode` 与异步 H2D

调度器 `Scheduler.schedule()` 返回的是一组 Python `Sequence` 对象。`ModelRunner` 必须把这批变长请求转换成 FlashAttention 与 Triton 算子所需的紧凑 GPU 张量，并注入全局上下文 `Context`（`nanovllm/utils/context.py`）。

### 4.1 为什么采用 1D Ragged 展平而非 2D Padding？

假设同一 Prefill 批次中有两条序列，未缓存长度分别为 32 token 与 4,096 token。若打包为 2D 张量 `[2, 4096]` 并补零，近 50% 的矩阵乘与激活显存都会浪费在无效 `<pad>` token 上。Nano-vLLM 与 FlashAttention-2 的 `flash_attn_varlen_func` 对齐，将整个批次的所有有效 token 首尾拼接成 **1D Ragged（参差展平）张量**，总长度为 $T = \sum_i L_q^{(i)}$，再用前缀和数组 `cu_seqlens_q` / `cu_seqlens_k` 标记每条序列的起止边界。

### 4.2 逐行解剖 `prepare_prefill()`（支持 Prefix Cache 与 Chunked Prefill）

```python
# nanovllm/engine/model_runner.py:123-170
    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions
```

这段逻辑把**无缓存全量 Prefill**、**前缀缓存命中（Prefix Cache Hit）**与**分块预填充（Chunked Prefill）**统一进了同一套索引计算，重点盯住四个关键不变量：

1. **`cu_seqlens_q` 与 `cu_seqlens_k` 的本质差异（第 139–146 行）**：
   - `start = seq.num_cached_tokens` 是已经写入 KV Cache 的历史前缀长度；
   - `seqlen_q = seq.num_scheduled_tokens` 是本步实际要过 QKV 投影与 MLP 的新 token 数量，因此 `input_ids` 和 `positions` 只取半开区间 `[start, end)`；
   - 但因果注意力计算时，区间 `[start, end)` 内的每个 Query 必须能够看到**从 0 到 `end` 的全部历史 Key/Value**，所以 `seqlen_k = end = start + seqlen_q`！
   - 当没有前缀缓存也没有前序分块时（`start == 0`），`seqlen_k == seqlen_q`；只要存在任意缓存前缀（`start > 0`），就有 `seqlen_k > seqlen_q`，此时 FlashAttention 的 `causal=True` 会自动将因果掩码对齐到右下角（即第 $j$ 个 Query 的逻辑位置为 $\text{start} + j$，可看到 $[0, \text{start} + j]$ 的所有 Key）。
2. **`slot_mapping` 精确跳过已缓存区间（第 151–161 行）**：
   - 仅遍历覆盖 `[start, end)` 的物理块范围 `range(start_block, end_block)`：当 `start` 块对齐（前缀缓存命中整块）时，`start_block` 即为已缓存块数、`start % block_size == 0`；当分块预填充从块内中途恢复时，`start % block_size` 精确补足首块起始偏移。
   - 末块（`i == end_block - 1`）的结束偏移为 `end - i * self.block_size`，而非整块大小。
   - 最终严格满足不变量：$\text{len}(\text{slot\_mapping}) = \text{cu\_seqlens\_q}[-1] = \text{len}(\text{input\_ids})$，确保 Triton 写入内核绝不会覆盖只读共享的前缀缓存块！
3. **`cu_seqlens_k[-1] > cu_seqlens_q[-1]` 触发 `block_tables`（第 162–163 行）**：
   - 只有当批次中**至少一条序列**拥有已缓存前缀（`start > 0`）时，总 Key 长度才严格大于总 Query 长度。
   - 此时才构建用 `-1` 右填充的 2D `block_tables`，指示 [Part 5](../attention-triton-kv/) 中的 `Attention.forward` 将 `k, v` 切换为全局分页池 `k_cache, v_cache`，通过页表读取历史与刚写入的全部 KV。反之若全无缓存（`block_tables is None`），`flash_attn_varlen_func` 直接读取刚刚投影出的连续 `k, v` 张量，省去页表间接寻址开销。
4. **`pin_memory=True` + `.cuda(non_blocking=True)` 异步 H2D（第 164–168 行）**：
   - 普通 Python 列表转成的 CPU 张量位于**可分页内存（pageable memory）**中，操作系统随时可能换出其物理页，GPU DMA 引擎无法直接访问。如果对可分页张量调用 `.cuda(non_blocking=True)`，CUDA 驱动不得不在主机端同步拷贝到临时锁页缓冲中，导致 `non_blocking=True` 退化为同步阻塞。
   - 配合 `pin_memory=True` 锁定物理页后，五个元数据张量可通过 PCIe DMA 流水化异步发射到当前 CUDA Stream，CPU 无需等待拷贝结束即可继续往下推进。

### 4.3 `prepare_decode()` 与 `prepare_sample()`

进入 Decode 阶段后，每条活跃序列每步只推进 **1 个新 token**（`model_runner.py:172-193`）：

```python
# nanovllm/engine/model_runner.py:172-193
    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures
```

注意第 179–181 行的三个索引关系（假设 `seq` 刚追加完上一步采样结果，当前总长为 `len(seq)`）：
- `positions = len(seq) - 1`：0-indexed 位置编码，对应这个最新 token 的 RoPE 位置。
- `context_lens = len(seq)`：FlashAttention `flash_attn_with_kvcache` 所需的有效上下文总长（包含即将写入的当前 token）。
- `slot_mapping = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1`：由于 `Scheduler` 在 Decode 前已通过 `may_append()` 保证尾块存在且 `last_block_num_tokens` $\in [1, B_{\text{blk}}]$，减 1 即为当前 token 在最后一块内的精确物理槽位。

---

## <span class="step-badge">Step 5</span> 执行闭环：`run_model()` 与 `run()`

所有准备工作汇聚于 `run_model()` 与 `run()`（`model_runner.py:195-220`）：

```python
# nanovllm/engine/model_runner.py:195-220
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids
```

梳理完整单步数据流中的四个设计要点：
1. **`@torch.inference_mode()` 而非 `torch.no_grad()`**：彻底关闭 Autograd 版本计数器与 View 追踪，单算子 Python 调度开销更低，且禁止任何意外的就地梯度追踪。
2. **Eager vs CUDA Graph 分流**：Prefill、强制 Eager 或 Decode 批大小超过 512 时走 Eager 路径；其余纯 Decode 批次把张量拷贝进预分配静态缓冲 `graph_vars` 后执行 `graph.replay()`（注意 `slot_mapping.fill_(-1)` 与 `context_lens.zero_()` 如何屏蔽填充槽位，完整机制见 [Part 6：CUDA Graph 捕获与回放](../cuda-graph-capture/)）。
3. **非对称采样（Rank 0 独占）**：`ParallelLMHead` 在前向末尾把切分后的词表 logits 聚合到 Rank 0（非零 Rank 返回 `None`），因此 `prepare_sample()` 与 `self.sampler(logits, temperatures).tolist()` 只在 `self.rank == 0` 上执行。注意 `.tolist()` 是整步唯一一次显式 D2H 同步点，它将本步采样出的 `bs` 个整数带回 CPU 交给 `Scheduler.postprocess()`。
4. **`reset_context()` 防止显存滞留**：每步结束后立即重置全局 `_CONTEXT = Context()`，释放对本步临时 GPU 张量（`cu_seqlens_*`, `slot_mapping`, `block_tables`）的强引用。

---

## <span class="step-badge">Step 6</span> vLLM V1 生产级延伸：持久化 Batch 状态与零拷贝 Tensor Arena

对照真实生产代码 `vllm/v1/worker/gpu/model_runner.py`、`vllm/v1/worker/gpu/states.py`、`vllm/v1/worker/gpu/block_table.py`、`vllm/v1/worker/gpu/input_batch.py` 与 `docs/design/shm_tensor_arena.md`，可以看到 Nano-vLLM 的 `ModelRunner` 在高并发与多模态 TP 生产场景下面临两大瓶颈，而 vLLM V1 给出了系统级重构：

### 6.1 瓶颈一：每步重传与重建全量状态 → 持久化状态表 + 增量 Diff

在 Nano-vLLM 中，即便有 256 个长序列正在 Decode（每个序列的 `block_table` 长达上百项），每一步 Rank 0 仍要把这 256 个 `Sequence` 全部 `pickle.dumps` 塞进 SHM，Worker 再全量重建二维 `block_tables` 并重新 H2D 拷贝整张页表。

vLLM V1 的 `GPUModelRunner`（`vllm/v1/worker/gpu/model_runner.py`）将活跃请求状态**持久化常驻在 Worker 侧**：

- **`RequestState`（`vllm/v1/worker/gpu/states.py`）**：预分配最大并发槽位 `max_num_reqs`，维护 `req_id_to_index` 映射以及 `all_token_ids`（默认使用 UVA 统一虚拟寻址的 `StagedWriteTensor`，避免数 GB 的 token 历史占用宝贵 GPU 显存）、`prompt_len`、`prefill_len`、`num_computed_tokens` 与 `last_sampled_tokens`。
- **`BlockTables`（`vllm/v1/worker/gpu/block_table.py`）**：按 KV Cache 分组（支持全注意力 + 滑动窗口 + Mamba 混合架构）持久化维护 `StagedWriteTensor` 页表与 128 字节对齐的 `slot_mappings`。
- **`InputBuffers` 与 `InputBatch`（`vllm/v1/worker/gpu/input_batch.py`）**：预分配最大 Token 预算的静态 GPU 缓冲区，单步可同时混装 Prefill 切片与 Decode 请求。

于是每一步 `Scheduler` 发给 Worker 的 `SchedulerOutput`（`vllm/v1/core/sched/output.py`）只包含**轻量增量 Diff**：
- 已完成/被抢占请求只传 ID 集合（`finished_req_ids` / `preempted_req_ids`）$\rightarrow$ `finish_requests()` 按 `sorted()` 确定性顺序释放槽位（保证所有 TP Rank 槽位索引严格一致）；
- 新准入请求传 `scheduled_new_reqs: list[NewRequestData]` $\rightarrow$ `add_requests()` 写入新槽位与采样参数；
- 仍在运行的老请求仅传 `scheduled_cached_reqs: CachedRequestData`（仅含本步**新追加的** `new_block_ids` 与更新后的 `num_computed_tokens`，不再重发整张页表和历史 token！）$\rightarrow$ `update_requests()` 增量追加，最后统一 `apply_staged_writes()` 批量提交到 GPU。

### 6.2 瓶颈二：单槽 1 MiB In-Band Pickle → `MessageQueue` 与 `ShmTensorArena`

Nano-vLLM 的 `write_shm` 把对象整体 `pickle.dumps` 到 1 MiB 共享内存。对于纯文本 Decode 这已经足够快，但一旦遇到多模态模型（例如 4K×4K 原生分辨率图像约 **200 MB** 的 BF16 `pixel_values` 张量），传统 in-band pickle 会造成灾难性停顿：

vLLM V1 的 IPC 传输层（`vllm/distributed/device_communicators/shm_broadcast.py` 与 `docs/design/shm_tensor_arena.md`）经历了三代演进：

1. **无锁环形缓冲 `ShmRingBuffer`**：取代单槽缓冲，支持单写多读（Single-Writer / N-Reader）流水并发，通过内存屏障与每读者完成标志（per-reader done flags）避免阻塞。
2. **协议 5 带外通道（`_reduce_tensor`）**：通过 `PickleBuffer` 将 CPU 张量字节剥离出 pickle 流，避免约 1.3 秒的序列化字节拷贝；但大载荷溢出走 ZMQ `send_multipart` 时，在 TP=$N$ 节点上仍产生 **$N$ 次跨进程传输拷贝**，且读者拿到的 ZMQ 帧是**可分页内存**，H2D 拷贝仍要付出首次缺页中断与 staging 代价。
3. **零拷贝锁页共享内存池 `ShmTensorArena`（`--enable-shm-tensor-arena`，实验性特性）**：
   - 预留固定槽位（默认 **8 slots × 256 MB**，延迟分页且经 `check_shm_free_space` 保护防止 `SIGBUS`）。
   - 写端 `_ArenaPickler.reducer_override` 拦截 $\ge 8\text{ MB}$ 的连续 CPU `Tensor`/`Parameter`，执行**唯一一次**多线程 `memcpy` 写入空闲槽位，并在 pickle 流里只留下约 100 字节的重构存根；若槽位满或张量过大，写端**永不阻塞**，无缝回退到 `_reduce_tensor` 通道。
   - 读端通过 `_rebuild_arena_tensor` 建立共享内存的**零拷贝视图**，并在首次使用时对整块 Arena 映射一次性调用 `cudaHostRegister` 锁页——把 TP=4 下的 200 MB 图像传输从 **4 次拷贝 + 可分页 H2D** 压缩为 **1 次拷贝 + 真 DMA 锁页 H2D（~10 ms）**，在多模态基准中将单图全卡空闲停顿从旧版 in-band pickle 的 **1,318 ms** 降至 **351 ms** 量级。
   - **槽位安全回收**：借助 `weakref.finalize` 绑定底层存储生命周期，并在锁页异步 DMA 路径上叠加 `flush_releases` 的 CUDA Event 非阻塞查询（`event.query()`），确保所有读者的异步 H2D 均已彻底完成后才允许写端复用该槽位。

<div class="compare-grid">
  <div class="compare-card">
    <h4>Nano-vLLM · <code>ModelRunner</code></h4>
    <ul>
      <li><strong>IPC 通道</strong>：固定 1 MiB 单槽 <code>SharedMemory</code> + <code>pickle.dumps</code> + <code>Event</code>。</li>
      <li><strong>状态管理</strong>：无状态 Worker，每步重新序列化并打包全部 <code>Sequence</code> 的 <code>block_tables</code>。</li>
      <li><strong>批形态</strong>：Prefill 与 Decode 分离，各自通过全局 <code>Context</code> 传递元数据。</li>
      <li><strong>显存探测</strong>：<code>warmup_model()</code> 单次满载 Prefill + <code>mem_get_info</code> 反推单一均匀 KV 池。</li>
    </ul>
  </div>
  <div class="compare-card">
    <h4>vLLM V1 · <code>GPUModelRunner</code></h4>
    <ul>
      <li><strong>IPC 通道</strong>：无锁 <code>ShmRingBuffer</code> + 带外 <code>_reduce_tensor</code> + 锁页零拷贝 <code>ShmTensorArena</code>。</li>
      <li><strong>状态管理</strong>：持久化 <code>RequestState</code> / <code>BlockTables</code>（UVA + <code>StagedWriteTensor</code>），每步仅传增量 Diff。</li>
      <li><strong>批形态</strong>：统一 <code>InputBatch</code> 支持 Chunked Prefill + Decode 混批、投机采样与混合注意力。</li>
      <li><strong>显存探测</strong>：<code>profile_run()</code> 支持多模态 Encoder 预算、<code>ExtensibleKVCache</code> 与多组 KV 配置。</li>
    </ul>
  </div>
</div>

---

## 工程自测与源码思考题

{% details 思考题 1：精确计算 Qwen3-8B 在 24 GiB 与 80 GiB GPU 上的 `num_kvcache_blocks` %}

**已知条件**：Qwen3-8B 配置为 $L = 36$ 层、$H_q = 32$、$H_{\text{kv}} = 8$、$d_{\text{head}} = 128$、$\text{dtype} = \text{bfloat16}$（2 B）、$B_{\text{blk}} = 256$、$TP = 1$、$u = 0.9$。假设 `warmup_model()` 结束后测得：`current = 15,630 MiB`（权重常驻）、`used = 16,384 MiB`（含 CUDA/cuBLAS 开销）、`peak = 17,430 MiB`（含 1,800 MiB 激活峰值）。

1. 计算单块 KV 缓存字节数 `block_bytes`（以 MiB 表示）。
2. 分别计算在 24 GiB（`24,576 MiB`）与 80 GiB（`81,920 MiB`）显存下 `config.num_kvcache_blocks` 与可容纳的总 KV Token 数。
3. 如果代码误将第 113 行写成 `int(total * u - used - peak) // block_bytes`（漏掉 `+ current`），在 24 GiB 卡上会发生什么？

**解答与推导**：

1. **单块字节数**：

$$\text{block\_bytes} = 2 \times 36 \times 256 \times \frac{8}{1} \times 128 \times 2 = 37{,}748{,}736\text{ B} = 36\text{ MiB}$$

（若采用 $TP = 2$，单卡 $H_{\text{kv}}/TP = 4$，则单块降为 $18\text{ MiB}$。）

2. **24 GiB GPU（`total = 24,576 MiB`）**：
   - 目标上限：$24{,}576 \times 0.9 = 22{,}118.4\text{ MiB}$
   - KV 预算：$M_{\text{KV}} = 22{,}118.4 - 16{,}384 - 17{,}430 + 15{,}630 = 3{,}934.4\text{ MiB}$
   - 物理块数：$\lfloor 3{,}934.4 / 36 \rfloor = \mathbf{109\text{ blocks}}$，可存 $109 \times 256 = \mathbf{27{,}904\text{ tokens}}$。

   **80 GiB GPU（`total = 81,920 MiB`）**：
   - 目标上限：$81{,}920 \times 0.9 = 73{,}728\text{ MiB}$
   - KV 预算：$M_{\text{KV}} = 73{,}728 - 16{,}384 - 17{,}430 + 15{,}630 = 55{,}544\text{ MiB}$
   - 物理块数：$\lfloor 55{,}544 / 36 \rfloor = \mathbf{1{,}542\text{ blocks}}$，可存 $1{,}542 \times 256 = \mathbf{394{,}752\text{ tokens}}$。

3. **漏掉 `+ current` 的后果**：24 GiB 卡上 $M_{\text{KV}} = 22{,}118.4 - 16{,}384 - 17{,}430 = -11{,}695.6\text{ MiB} < 0$，模型权重被双重扣除，直接触发 `assert config.num_kvcache_blocks > 0` 启动崩溃。

{% enddetails %}

{% details 思考题 2：手动追踪前缀缓存命中时 `prepare_prefill()` 的全部输出张量 %}

**场景**：`block_size = 256`，本步 Prefill 批次包含两条序列：
- **Seq A**：总长 600 token，前 2 块命中前缀缓存（`num_cached_tokens = 512`，`num_scheduled_tokens = 88`），`block_table = [4, 9, 12]`。
- **Seq B**：总长 300 token，未命中缓存（`num_cached_tokens = 0`，`num_scheduled_tokens = 300`），`block_table = [15, 20]`。

请写出 `prepare_prefill()` 产出的 `cu_seqlens_q`、`cu_seqlens_k`、`max_seqlen_q`、`max_seqlen_k`、`len(input_ids)`、`slot_mapping` 区间以及 `block_tables` 矩阵内容。

**解答**：
- **Seq A**：`start = 512`, `seqlen_q = 88`, `end = 600`, `seqlen_k = 600`。`start_block = 512 // 256 = 2`, `end_block = (600 + 255) // 256 = 3`。仅处理 `i = 2`（物理块 `12`）：`slot_start = 12 * 256 + 0 = 3072`，`slot_end = 12 * 256 + (600 - 512) = 3160`（共 88 个槽位，跳过块 `4` 和块 `9`！）。
- **Seq B**：`start = 0`, `seqlen_q = 300`, `end = 300`, `seqlen_k = 300`。`start_block = 0`, `end_block = 2`。
  - `i = 0`（物理块 `15`）：`[3840, 4096)`（256 个槽位）；
  - `i = 1`（物理块 `20`）：`[5120, 5164)`（44 个槽位）。
- **汇总元数据**：
  - `cu_seqlens_q = [0, 88, 388]`，`max_seqlen_q = 300`，`len(input_ids) = len(slot_mapping) = 388`；
  - `cu_seqlens_k = [0, 600, 900]`，`max_seqlen_k = 600`；
  - 因为 `cu_seqlens_k[-1] (900) > cu_seqlens_q[-1] (388)`，触发 `prepare_block_tables(seqs)`，最大页表宽为 3，产出：

$$\text{block\_tables} = \begin{bmatrix} 4 & 9 & 12 \\ 15 & 20 & -1 \end{bmatrix}$$

{% enddetails %}

{% details 思考题 3：如果删掉 `ModelRunner.__init__` 第 38 行 `torch.set_default_device("cpu")` 会报什么错？ %}

**解析**：第 30 行为了直接在 GPU 上实例化权重、KV 缓存与 CUDA Graph 静态缓冲，将进程全局默认设备切成了 `"cuda"`。如果初始化结束时不切回 `"cpu"`，首次调用 `prepare_prefill()` 第 164 行：

```python
input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
```

时，`torch.tensor(...)` 会在当前默认设备 `"cuda"` 上构造张量，而同时又传入了 `pin_memory=True`（锁页内存仅适用于 CPU 主机张量），PyTorch 会立即抛出 `RuntimeError: cannot pin 'torch.cuda.LongTensor' only dense CPU tensors can be pinned`。同样，第 39 行恢复 `default_dtype` 也避免了后续隐式创建的浮点张量被锁定为低精度 `bfloat16`。

{% enddetails %}

{% details 思考题 4：为什么 vLLM V1 的 `ShmTensorArena` 在释放槽位时既需要 `weakref.finalize` 又需要 CUDA Event？ %}

**解析**：两者各自封堵了一个不同的并发重用窗口：
1. **为什么不能在 `dequeue()` 返回后立即释放槽位？** 多模态或 `prompt_embeds` 场景下，在 Chunked Prefill 期间同一个 CPU 张量会被 Worker 跨多个推理步持续引用；若按固定步数释放，写端会提前覆写仍在读取的槽位。用 `weakref.finalize` 挂载到该槽位底层 NumPy 数组上，只有当所有引用该存储的 `Tensor`、切片视图与 `Parameter` 全部销毁时，才将其标记为待回收。
2. **为什么光靠 Python 对象析构（`weakref.finalize`）还不够？** 在 `cudaHostRegister` 锁页路径下，Worker 发起的是真正的异步 DMA `cudaMemcpyAsync`，CPU 函数返回并释放 Python `Tensor` 引用时，PCIe 上的 DMA 搬运可能尚未结束！因此 `flush_releases` 在计算流上记录 CUDA Event，并通过非阻塞的 `event.query()` 确认 GPU 端拷贝彻底完成后，才置位该读者的 `done` 标志，彻底消除写端覆盖在途 DMA 数据的竞态。

{% enddetails %}

<div markdown="1" class="takeaway">
**本章核心收获**：`ModelRunner` 用 257 行代码打通了控制面到 GPU 执行面的最后一公里——用 `SharedMemory` + `Event` + `dist.barrier()` 实现极简零依赖的多卡广播；用 `warmup_model()` 实测激活峰值配合 `total * u - used - peak + current` 避免重复扣减常驻显存；用 1D Ragged `cu_seqlens_q` / `cu_seqlens_k` 与锁页异步 H2D 把 Prefix Cache 与变长批无缝喂给底层内核。下一章 [Part 5：注意力内核与 Triton KV 写入](../attention-triton-kv/) 将直击 `store_kvcache_kernel` 与 FlashAttention 是如何消费这份 `Context` 的。
</div>
