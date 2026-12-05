---
title: CUDA Graph 静态图捕获、回放与内存池复用
---

在现代 LLM 推理引擎中，**Decode 阶段的小/中批量延迟**往往并不取决于 GPU 的浮点算力，甚至在中小模型上连 HBM 显存带宽都尚未打满——真正的瓶颈藏在 CPU 侧逐个向 GPU 发射 CUDA Kernel 的调度链路里。Nano-vLLM 仅用不到 60 行核心代码（`nanovllm/engine/model_runner.py` 中的 `capture_cudagraph()` 与 `run_model()`），就完整实现了静态分桶、逆序共享内存池捕获与零分配就地回放。本章将从底层硬件时序出发，逐行拆解这 60 行代码背后的每一项工程契约，并进一步延伸至生产级 vLLM V1 的 **Piecewise CUDA Graphs** 与 `torch.compile` 分段编译体系。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">Launch-Bound 瓶颈</div>
    单步 Decode 触发 340+ 个微小 Kernel，Python → ATen → CUDA 驱动的 CPU 发射开销达数毫秒，导致 GPU SM 长时间空转。
  </div>
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">逆序捕获 + 共享内存池</div>
    `for bs in reversed(self.graph_bs):` 从最大桶开始捕获并复用同一个 `graph.pool()`，将 36 张图的激活显存压回单张最大图水平。
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">零分配回放与槽位防护</div>
    静态地址切片覆写 + `slot_mapping.fill_(-1)` + `context_lens.zero_()`，在不破坏运行中序列 KV Cache 的前提下一键 `graph.replay()`。
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">vLLM V1 分段静态图</div>
    通过 `torch.compile` 按 Attention 算子切图与 `CudaGraphManager` 双模式调度，让 Chunked Prefill 混批与多注意力后端同样消除发射开销。
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 第一性原理：为什么 Decode 阶段是 CPU Launch-Bound？

先沿着 `nanovllm/models/qwen3.py` 统计一次标准 Decode 前向传播（每个请求只处理 1 个新 Token）究竟要向 GPU 发射多少个独立的 CUDA Kernel：

1. **输入嵌入层**：1 次 `VocabParallelEmbedding`（`embed_tokens`）。
2. **$L$ 个 `Qwen3DecoderLayer`**（以 Qwen3-0.6B 为例 $L=28$，Qwen3-8B 为 $L=36$），每层包含：
   - `input_layernorm`（1 次 fused `RMSNorm`）
   - `qkv_proj`（1 次 `QKVParallelLinear` GEMM）
   - `q_norm` + `k_norm`（2 次 `RMSNorm`，当 `qkv_bias=False` 时激活）
   - `rotary_emb`（1 次 `@torch.compile` 融合 RoPE）
   - `store_kvcache_kernel`（1 次 Triton Paged KV 写入内核）
   - `flash_attn_with_kvcache`（1 次 Decode Paged Attention 内核）
   - `o_proj`（1 次 `RowParallelLinear` GEMM；若 TP > 1 再加 1 次 NCCL `all_reduce`）
   - `post_attention_layernorm`（1 次 fused Residual-Add + `RMSNorm`）
   - `gate_up_proj`（1 次 `MergedColumnParallelLinear` GEMM）
   - `SiluAndMul`（1 次 `@torch.compile` 融合激活内核）
   - `down_proj`（1 次 `RowParallelLinear` GEMM；若 TP > 1 再加 1 次 NCCL `all_reduce`）
3. **输出归一化**：1 次最终 `RMSNorm`。

单卡（TP = 1）下每层约 11–12 个 Kernel，多卡（TP > 1）每层约 13–14 个 Kernel。对 28 层模型而言，仅仅生成一个 Token 就需要主线程串行穿越 **Python 解释器 → PyTorch ATen Dispatcher → C++ Wrapper → CUDA Runtime (`cudaLaunchKernel`)** 约 $N_k \approx 340$ 次；对 36 层模型则超过 430 次。

<div markdown="1" class="formula-card">
<div class="box-label">延迟模型推导 · Launch-Bound 与 Memory-Bound 的交叉点</div>

设单步 Decode 需发射 $N_k$ 个 Kernel，CPU 侧单次发射开销为 $t_{\text{launch}}$（典型值 $5\text{–}15\,\mu\text{s}$），GPU 侧流式执行总耗时为 $T_{\text{gpu}}(B)$。在理想 CPU-GPU 异步流水线重叠下，Eager 模式单步壁钟延迟受限于两者较大值：

$$T_{\text{eager}}(B) \approx \max\Big(N_k \cdot t_{\text{launch}},\; T_{\text{gpu}}(B)\Big)$$

由于小/中批量 Decode 的算术强度极低（每个权重元素只乘以 $B$ 个向量），GPU 执行耗时主要由从 HBM 读取模型权重 $W_{\text{bytes}}$ 与读取全部活跃序列的 KV Cache 决定：

$$T_{\text{gpu}}(B) \approx \frac{W_{\text{bytes}} + B \cdot \bar{S} \cdot \text{KV}_{\text{tok}}}{\text{BW}_{\text{HBM}}}$$

其中 $\bar{S}$ 为平均上下文长度，$\text{KV}_{\text{tok}}$ 为单 Token 的全层 KV 字节数，$\text{BW}_{\text{HBM}}$ 为有效显存带宽。代入一组典型实测参数（Qwen3-0.6B BF16，$W_{\text{bytes}} \approx 1.2\text{ GB}$，$N_k = 340$，$t_{\text{launch}} = 8\,\mu\text{s}$，$\text{BW}_{\text{HBM}} \approx 3.0\text{ TB/s}$）：

- **CPU 发射下界**：$N_k \cdot t_{\text{launch}} = 340 \times 8\,\mu\text{s} = 2.72\text{ ms}$
- **GPU HBM 读取耗时**（$B=16, \bar{S}=1024$）：$T_{\text{gpu}} \approx \frac{1.2\text{ GB} + 0.46\text{ GB}}{3.0\text{ TB/s}} \approx 0.55\text{ ms}$

此时 $N_k \cdot t_{\text{launch}} \gg T_{\text{gpu}}(B)$，**GPU 有接近 80% 的时间处于空闲饥饿状态**，完全是在等待 CPU 逐个提交指令。只有当批量足够大（或模型极大，如 70B 权重读取本身需要 $\sim 45\text{ ms}$）超过交叉点 $B^*$ 时，引擎才会摆脱 Launch-Bound：

$$B^* \approx \frac{N_k \cdot t_{\text{launch}} \cdot \text{BW}_{\text{HBM}} - W_{\text{bytes}}}{\bar{S} \cdot \text{KV}_{\text{tok}}}$$

</div>

**CUDA Graph 的本质解法**：通过 CUDA Stream Capture 机制，在初始化阶段预先录制一次完整前向传播期间提交到 CUDA Stream 上的所有 Kernel 节点及其依赖边（DAG），将其固化为驻留在 GPU 驱动层的可执行图实例 `cudaGraphExec_t`。推理运行时，CPU 不再逐个调用 Python 与 `cudaLaunchKernel`，而是通过**单次** `graph.replay()`（底层即一次 `cudaGraphLaunch` 系统调用，耗时约 $20\text{–}40\,\mu\text{s}$）将整张包含数百个 Kernel 的计算图一次性提交给 GPU 命令处理器：

$$T_{\text{graph}}(B) \approx t_{\text{replay}} + T_{\text{gpu}}(B_{\text{bucket}}), \qquad t_{\text{replay}} \approx 0.03\text{ ms} \ll N_k \cdot t_{\text{launch}}$$

CPU 发射开销被压缩近 **100 倍**，单步延迟立即贴合 GPU 真实硬件带宽上限。

<div markdown="1" class="intuition-box">
<div class="box-label">硬件契约 · CUDA Graph 的三条刚性静态约束</div>

CUDA Graph 之所以快，是因为它在录制阶段就把所有动态控制流彻底“焊死”在了硬件命令缓冲里，因此要求捕获（Capture）与回放（Replay）之间必须满足三条铁律：

1. **拓扑与网格尺寸不变**：Kernel 数量、调用顺序以及每个 Kernel 的 Grid / Block 维度（取决于 Tensor Shape）必须完全固定——不能出现依赖数据值的 CPU `if` 分支或动态形状。
2. **显存虚拟地址不变**：每个 Kernel 参数中记录的是输入/输出/中间激活张量的裸指针（`data_ptr()`）。回放前只能向同一块预分配显存**就地写入新数据（in-place copy）**，绝不能传入新分配的张量对象。
3. **禁止主机同步与延迟初始化**：捕获期间严禁 `cudaStreamSynchronize`、`.item()`（D2H 同步读取）以及会触发首次编译或句柄创建的懒加载操作（如首次 cuBLAS/Triton 初始化）。

</div>

---

## <span class="step-badge">Step 2</span> 静态分桶、逆序捕获与共享内存池：`capture_cudagraph()` 逐行精读

由于 Decode 的实际并发请求数 `bs` 每一步都在动态变化，而单张 CUDA Graph 只能绑定一个固定的输入形状，Nano-vLLM 采用经典方案：**离散分桶（Bucketing）+ 静态缓冲切片 + 逆序共享内存池**。

先看 `ModelRunner.__init__`（`nanovllm/engine/model_runner.py` 第 28–39 行）中调用 `capture_cudagraph()` 的上下文环境：

```python
# nanovllm/engine/model_runner.py (L28-L39)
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
```

注意两个极其关键的初始化顺序细节：
- **默认设备与精度上下文**：第 29–30 行把 PyTorch 全局默认设备和默认 dtype 设为了 `"cuda"` 与 `hf_config.dtype`（如 `bfloat16`），直到第 38 行才恢复回 `"cpu"`。因此 `capture_cudagraph()` 中所有裸写的 `torch.zeros(...)` 都**直接分配在 GPU 显存**上，且未显式指定 `dtype` 的 `outputs` 会自动继承 `hf_config.dtype`。
- **必须在 `allocate_kv_cache()` 之后捕获**：因为 Attention 层的 `module.k_cache` 和 `module.v_cache` 指针是在第 35 行才挂载的，CUDA Graph 录制时会把 KV Cache 的基址直接烘焙进 `store_kvcache_kernel` 与 `flash_attn_with_kvcache` 的参数表中。

接下来逐行解剖 `capture_cudagraph()`（`nanovllm/engine/model_runner.py` 第 222–257 行）：

```python
# nanovllm/engine/model_runner.py (L222-L257)
@torch.inference_mode()
def capture_cudagraph(self):
    config = self.config
    hf_config = config.hf_config
    max_bs = min(self.config.max_num_seqs, 512)
    max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
    input_ids = torch.zeros(max_bs, dtype=torch.int64)
    positions = torch.zeros(max_bs, dtype=torch.int64)
    slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
    context_lens = torch.zeros(max_bs, dtype=torch.int32)
    block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
    outputs = torch.zeros(max_bs, hf_config.hidden_size)
    self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
    self.graphs = {}
    self.graph_pool = None

    for bs in reversed(self.graph_bs):
        graph = torch.cuda.CUDAGraph()
        set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
        outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
        with torch.cuda.graph(graph, self.graph_pool):
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
        if self.graph_pool is None:
            self.graph_pool = graph.pool()
        self.graphs[bs] = graph
        torch.cuda.synchronize()
        reset_context()

    self.graph_vars = dict(
        input_ids=input_ids,
        positions=positions,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        outputs=outputs,
    )
```

这短短 35 行代码里藏着五个教科书级别的工程设计，逐一拆解：

### 1. 静态缓冲区与首地址不变性（L226–L233）

六个静态 GPU 张量均按最大捕获批量 `max_bs = min(self.config.max_num_seqs, 512)` 一次性分配，其中 `max_num_blocks = ceil(max_model_len / block_size)` 覆盖最长序列的块表宽度。

后续循环中每次传入模型的都是前缀切片，例如 `input_ids[:bs]`、`block_tables[:bs]`、`outputs[:bs]`。在 PyTorch 的 Strided Tensor 布局下，**对第 0 维做从 0 开始的切片不会触发任何内存拷贝，且返回的视图共享完全相同的底层 `storage` 与 `data_ptr()` 首地址**。这意味着全部 36 张图共用同一组输入/输出静态地址，彻底消除了按每个分桶分别预分配 I/O 缓冲区的显存浪费。

### 2. 混合步长分桶策略（L234）

```python
self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
```

当 `max_bs = 512` 时，总共捕获 $4 + 32 = 36$ 张静态图：
- **极小批量 `[1, 2, 4, 8]`**：采用 2 的幂次递增，保证低并发交互场景下的低填充率与精细对齐；
- **中高批量 `[16, 32, 48, ..., 512]`**：采用线性步长 $\Delta = 16$，兼顾 Tensor Core 对 $M$ 维度的 16 对齐需求（FP16/BF16 MMA 瓦片友好），同时把总捕获图数严格控制在 36 张以内，避免启动耗时过长与驱动元数据膨胀。

### 3. 核心技巧：逆序捕获（`reversed(self.graph_bs)`）与共享 `graph_pool`（L238–L246）

如果每张 CUDA Graph 都独立向 PyTorch CUDA Caching Allocator 申请专属私有内存池（Private Memory Pool），那么 36 张图在捕获过程中分配的中间激活张量（QKV 投影、Attention 输出、MLP 中间态 `gate_up` 等）就会各自占据互不重叠的显存段。由于**同一时刻 GPU 只会回放其中某一张图**，其余 35 张图的中间激活池在运行期永远处于闲置状态。

Nano-vLLM 用三行代码彻底解决了这个显存灾难：
1. `for bs in reversed(self.graph_bs):` —— **先捕获最大批量 `bs = 512`，再依次降序捕获 `496, 480, ..., 2, 1`**；
2. 第一次循环（`bs = 512`）时 `self.graph_pool` 为 `None`，`torch.cuda.graph(graph, None)` 会创建一个全新的私有内存池并按最大批量的峰值激活需求向 CUDA 驱动申请 Segment；
3. 第 244–245 行捕获 `self.graph_pool = graph.pool()`，并在后续全部 35 次较小批量的捕获中作为 `pool` 参数传入 `with torch.cuda.graph(graph, self.graph_pool):`。

<div markdown="1" class="formula-card">
<div class="box-label">显存池节省推导 · 独立池 vs 逆序共享池</div>

设批量 $b$ 单次前向传播所需的峰值中间激活显存为 $M_{\text{act}}(b) \propto b \cdot H_{\text{mid}}$，单张图在 CUDA 驱动侧固化的指令元数据开销为常数 $\delta_{\text{meta}}$（通常仅数百 KB 至 1–2 MB）。记分桶集合为 $\mathcal{B} = \{1, 2, 4, 8, 16, 32, \dots, 512\}$：

- **独立内存池总显存**：每张图独占自己的激活显存段

  $$M_{\text{indep}} = \sum_{b \in \mathcal{B}} \Big(M_{\text{act}}(b) + \delta_{\text{meta}}\Big) \approx \frac{16 + 512}{2} \cdot 32 \cdot \alpha + 15\alpha + 36\,\delta_{\text{meta}} \approx 8463\,\alpha + 36\,\delta_{\text{meta}}$$

- **逆序共享 `graph_pool` 总显存**：最大图 $b_{\max} = 512$ 一次性奠定池容量，其余 35 张图的所有中间张量直接复用池内已释放的空闲块（高水位线单调不增）

  $$M_{\text{shared}} = M_{\text{act}}(b_{\max}) + |\mathcal{B}| \cdot \delta_{\text{meta}} = 512\,\alpha + 36\,\delta_{\text{meta}}$$

仅中间激活显存一项，逆序共享池就实现了 **$\frac{8463}{512} \approx 16.5\times$** 的显存压缩！为什么必须**逆序（从大到小）**？因为若按正序 `1 → 2 → ... → 512` 捕获，小图先在私有池中切分出细碎的小块 Segment，后续更大批量申请大块连续显存时无法复用这些小块，只能不断向底层驱动追加新 Segment，导致严重的外碎片与高水位膨胀；而从 `512` 逆序向下捕获，第一次就建立起完整的大块连续池，所有更小批量的分配都能 100% 落在已有大块内零扩张复用。

</div>

### 4. Warmup Pass 与 Dummy Context 的边界考量（L240–L248）

第 241 行在 `with torch.cuda.graph(...)` 之前执行了一次看似“多余”的 Eager 前向传播：

```python
outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
with torch.cuda.graph(graph, self.graph_pool):
    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
```

这一行绝对不能省：
- **驱逐懒初始化与 JIT 编译**：PyTorch 的 `RMSNorm` / `SiluAndMul` / `RotaryEmbedding` 带有 `@torch.compile`，`store_kvcache_kernel` 是 Triton JIT 内核，cuBLASLt 也可能针对特定 `(M=bs, N, K)` 形状首次搜索 GEMM 算法并分配 Workspace。如果把这些操作放进 `torch.cuda.graph` 上下文，它们内部的 CPU-GPU 同步或全局内存分配会立即触发 `RuntimeError: CUDA error: operation not permitted when stream is capturing`。
- **Dummy Buffers 的合法性**：捕获发生在 `allocate_kv_cache()` 之后、引擎接收任何真实请求之前。此时 `slot_mapping`、`block_tables`、`context_lens` 均初始化为全 0：
  - `slot_mapping` 全 0 意味着捕获时 `store_kvcache_kernel` 会向物理块 0 的第 0 槽位写入哑数据——因为物理块 0 已真实分配，不会越界，且随后业务请求分配块 0 时会直接覆盖该槽位；
  - `context_lens` 全 0 在 `flash_attn_with_kvcache`（FlashAttention v2）中能够安全启动内核并跳过 KV 块读取。但在部分其他注意力后端（如 FlashInfer、早期版本变体或需要强制走满 KV 读取路径的内核）中，常需在捕获前显式设置 `context_lens.fill_(1)`，以防止后端针对 `seqlen == 0` 在 Host 侧直接跳过内核发射，导致真正回放 `context_lens > 0` 时图内缺少该算子。
- **循环末尾同步**：第 247 行 `torch.cuda.synchronize()` 确保当前图的捕获与内部流状态完全收敛，随后 `reset_context()` 清理全局 `_CONTEXT`。

### 5. 多卡环境下的安全析构：`exit()`（L50–L59）

```python
# nanovllm/engine/model_runner.py (L50-L59)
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
```

第 56–57 行特意在 `torch.cuda.synchronize()` 和 `dist.destroy_process_group()` **之前**显式删除 `self.graphs, self.graph_pool`。当 `tensor_parallel_size > 1` 时，每张 CUDA Graph 内部都录制了依赖 NCCL 通信器句柄的 `dist.all_reduce` 节点；如果先销毁进程组再由 Python GC 异步回收 `self.graphs`，NCCL 通信器析构阶段极易因悬空图引用而死锁或段错误。先显式销毁图对象与私有池，再同步流、最后销毁 NCCL 进程组，是分布式 CUDA Graph 生命周期管理的标准范式。

---

## <span class="step-badge">Step 3</span> 分桶对齐、零分配回放与槽位防护：`prepare_decode()` 与 `run_model()`

先用下面的交互模拟器直观感受不同 Decode 实际批量 `bs` 与每步 Kernel 数下，分桶对齐的填充比例与 CPU 发射延迟的断崖式下降：

<div class="interactive-widget" data-widget="nv-cudagraph-sim"></div>

<div markdown="1" class="formula-card">
<div class="box-label">数学界定 · 分桶填充浪费上界（Padding Overhead Upper Bound）</div>

给定分桶表 $\mathcal{B} = \{1, 2, 4, 8\} \cup \{16k \mid k = 1, 2, \dots, 32\}$，运行时对实际批量 $b \in [1, 512]$ 选取最小覆盖桶 $b_{\text{graph}} = \min\{x \in \mathcal{B} \mid x \ge b\}$：

- **线性分桶区（$b > 16$，步长 $\Delta = 16$）**：$b_{\text{graph}} = 16 \lceil b / 16 \rceil$，填充槽位数 $p = b_{\text{graph}} - b \in [0, 15]$。因此额外算力与填充槽位相对于有效批量的比例严格满足：

  $$\frac{b_{\text{graph}} - b}{b} \le \frac{15}{b}$$

  而填充槽位占整张图宽度的比例为 $\frac{p}{b_{\text{graph}}} \le \frac{15}{b_{\text{graph}}}$。例如在 $b = 17$（命中 $b_{\text{graph}} = 32$）的最坏临界点，相对浪费为 $15/17$（占图宽 $46.9\%$）；但当 $b = 241$（命中 $b_{\text{graph}} = 256$）时，相对浪费已迅速衰减至 $15/241 = 6.2\%$。
- **关键洞察**：在小批量区（如 $b = 5 \to 8$ 或 $b = 17 \to 32$），虽然名义填充率看起来偏高，但线性层 GEMM 此时处于极度 **Memory-Bound** 状态——主要耗时来自从 HBM 读取固定大小的权重矩阵 $W$，多算 3 个或 15 个填充行的额外延迟微乎其微，远小于消除 340+ 次 CPU Kernel 发射所省下的 $2\text{–}4\text{ ms}$！

</div>

接下来联合阅读 `prepare_decode()`（L172–L188）与 `run_model()`（L195–L212），看清数据如何从调度器流向静态图，再安全返回 Logits：

```python
# nanovllm/engine/model_runner.py (L172-L212)
def prepare_decode(self, seqs: list[Sequence]):
    input_ids = []
    positions = []
    slot_mapping = []
    context_lens = []
    for seq in seqs:
        input_ids.append(seq.last_token)
        positions.append(len(seq) - 1)
        context_lens.append(len(seq))
        slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
    input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
    positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
    slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
    context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
    block_tables = self.prepare_block_tables(seqs)
    set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
    return input_ids, positions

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
```

请重点审视 `run_model()` 的每一行，理解**删掉任何一行会导致什么灾难性 Bug**：

### 1. Eager 回退分支（L197–L198）

当满足 `is_prefill`、`self.enforce_eager` 或 `input_ids.size(0) > 512` 任一条件时，直接走 Eager 执行：
- **Prefill 阶段**：变长打包后的总 Token 数与 `cu_seqlens_q` / `max_seqlen_q` 组合空间极大，且 Prefill 是高度 Compute-Bound 的大矩阵乘法，GPU 耗时动辄数十毫秒，CPU 发射开销占比不足 1%，完全不需要为 Prefill 捕获全图；
- **`bs > 512`**：当单步 Decode 并发超过 512 条序列时，读取数百条序列的 KV Cache 加上大批量 GEMM 耗时已经远高于 CPU 发射耗时（跨过 Step 1 中的交叉点 $B^*$），回退 Eager 既省下巨幅静态缓冲显存又几乎不损失吞吐。

### 2. 就地覆写与双保险防护（L204–L210）

`prepare_decode()` 为当前批次动态创建了长度为 `bs` 的 GPU 张量（以及宽度为当前批次最大块数 `max_len` 的 `block_tables`），而静态图在捕获时绑定的是 `self.graph_vars` 中最大尺寸的固定显存地址。因此第 204–210 行执行零分配的 D2D 就地切片拷贝，其中藏着两道至关重要的**填充行隔离防线**：

1. **KV 写入防护：`graph_vars["slot_mapping"].fill_(-1)`（L206–L207）**
   对照 `nanovllm/layers/attention.py` 第 21–23 行的 Triton 内核：
   ```python
   # nanovllm/layers/attention.py (L21-L23)
   idx = tl.program_id(0)
   slot = tl.load(slot_mapping_ptr + idx)
   if slot == -1: return
   ```
   当静态图按 `graph_bs` 回放时，`store_kvcache_kernel` 会启动 `graph_bs` 个 Triton Program，覆盖索引 `0` 到 `graph_bs - 1`。对于有效行 `0..bs-1`，第 207 行写入真实物理槽位；对于填充行 `bs..graph_bs-1`，第 206 行已将其全部置为 `-1`，使对应线程块在首条判断即直接 `return`，**绝不触碰任何物理 KV Cache 槽位**！
2. **KV 读取防护：`graph_vars["context_lens"].zero_()`（L208–L209）**
   将填充行 `bs..graph_bs-1` 的上下文长度清零后，`flash_attn_with_kvcache` 对填充行看到 `cache_seqlens == 0`，不会按历史残留的 `block_tables` 去索引物理块，彻底杜绝越界读或向无效块读取产生的 NaN 污染。
3. **为何 `block_tables` 不必清零（L210）**？
   `graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables` 只覆写了左上角有效子矩阵。对有效行 `0..bs-1`，每个序列最多访问前 $\lceil \text{context\_lens}[i] / \text{block\_size} \rceil \le \text{context.block\_tables.size(1)}$ 列，右侧残留旧值永不被访问；对填充行 `bs..graph_bs-1`，由于 `context_lens` 已被置 0，整行块表均不被读取。这省下了一次大二维矩阵清零的显存带宽。

### 3. 为何 `compute_logits()` 刻意留在静态图之外？（L212）

```python
graph.replay()
return self.model.compute_logits(graph_vars["outputs"][:bs])
```

`self.model(...)`（即 `Qwen3Model.forward`）输出的是 `[graph_bs, hidden_size]` 的隐状态，而 `ParallelLMHead`（`compute_logits`）在 `graph.replay()` 结束后才对裁剪后的 `outputs[:bs]` 执行。这样做有两重收益：
- **巨幅节省静态显存**：以 Qwen3 词表 $V = 151{,}936$、$b_{\max} = 512$、BF16 计算，若把 Logits 留在图内作为静态输出缓冲，仅这一块张量就会永久锁死 $512 \times 151{,}936 \times 2\text{ B} \approx 155.6\text{ MB}$（FP32 则高达 $311\text{ MB}$）；放在图外后，仅按实际 `bs` 动态分配瞬时输出。
- **避免填充行的大词表 GEMM 浪费**：`lm_head` 的计算与访存量随行数线性增长，放在图外只对真实 `bs` 行计算，而代价仅仅是增加 **1 次** Kernel 发射（约 $8\,\mu\text{s}$），性价比极高。

---

## <span class="step-badge">Step 4</span> vLLM V1 生产级延伸：Piecewise CUDA Graphs、`torch.compile` 与 `CudaGraphManager`

Nano-vLLM 的整图捕获（Full Decode CUDA Graph）在纯 Decode 批次下已经非常高效，但在生产级 **vLLM V1** 中，调度器采用了 **Unified Chunked Prefill**（同一个 Step 的批次里同时混排了 Prefill Chunk 与 Decode 请求），且需要兼容 FlashAttention v2/v3、FlashInfer、FlashMLA、Mamba 等十余种底层注意力后端。此时纯 Decode 全图架构会立刻撞上两堵墙：

1. **混批无法走纯 Decode 图**：一旦批次中混入哪怕一个 Prefill Chunk，整批退回 Eager 模式，并发的数十条 Decode 序列重新遭受数百次 CPU 发射拖累；
2. **注意力后端能力参差不齐**：并非所有注意力算子都支持在变长/混批甚至多 Token Speculative Decode 下直接被 CUDA Graph 捕获。

为此，vLLM V1 在 `docs/design/torch_compile.md`、`docs/design/cuda_graphs.md` 与 `vllm/v1/worker/gpu/cudagraph_utils.py` 中构建了一套 **编译与静态图解耦、支持分段与全图共存** 的统一体系。

### 1. Piecewise Compilation + Piecewise CUDA Graphs 原理

在 vLLM V1 默认开启的 `torch.compile` 链路中，PyTorch Dynamo 首先将整张模型前向追踪为一个完整的 FX 计算图，其中仅 `input_ids` 与 `positions` 带有符号动态形状（Batch Token 数 $T$，由 `DynamicShapesType` 控制：`BACKED` / `UNBACKED` / `BACKED_SIZE_OBLIVIOUS`），其余权重与缓冲均为静态形状。

关键一步在于**如何处理极其复杂的 Paged Attention**：
- vLLM 将整个注意力计算封装为一个不透明的 PyTorch Custom Op：`torch.ops.vllm.unified_attention_with_output`，并且把**输出张量作为参数传入该算子**。Dynamo 不会深入追踪其内部逻辑，而是将其视为单个节点。
- 接着，编译后端按 `splitting_ops`（即该 Attention 自定义算子）把整张 FX 计算图**切分为交替排列的子图段（Submodules）**：
  - 子图 0：Embedding + 第 1 层 Attention 之前的 RMSNorm / QKV 投影 / RoPE；
  - 断点（Eager）：第 1 层 `unified_attention_with_output`；
  - 子图 $1 \dots L-1$：上一层 Attention 之后（O 投影 / AllReduce / Residual+RMSNorm / MLP）无缝衔接到下一层 Attention 之前（RMSNorm / QKV 投影 / RoPE）；
  - 断点（Eager）：第 $L$ 层 `unified_attention_with_output`；
  - 子图 $L$：末层 O 投影 + MLP + Final RMSNorm。

这种切法带来两个惊人的工程红利：
1. **编译复用率极高**：尽管模型有几十层，但所有中间层子图（子图 $1 \dots L-1$）结构完全同构，Inductor 实际只需编译 **3 个唯一子图模板**（首段、中段、尾段），并将编译产物哈希缓存至 `~/.cache/vllm/torch_compile_cache`，二次启动直接秒加载。
2. **Piecewise CUDA Graph（分段静态图）**：所有 Attention 之间的非注意力子图都是纯粹的 **Token-wise 规整张量运算**（只依赖总 Token 数 `num_tokens`，完全不关心批内哪些 Token 属于 Prefill、哪些属于 Decode！）。因此 vLLM 对每个非注意力子图段分别捕获 CUDA Graph 并由 Inductor 融合算子，仅把 Attention 节点留在 Eager 模式下读取动态 `attn_metadata` 执行——既保留了 Chunked Prefill 混批与任意注意力后端的 100% 灵活性，又将每层十余次小 Kernel 发射压缩为 **1 次分段图回放 + 1 次 Attention 发射**！（注：在 `torch>=2.9` 下，vLLM 还在演进 `use_inductor_graph_partition=True`，把切图推迟到 Inductor 阶段，从而同时兼容需要全局视野的融合 Pass 如 `AttnQuantFusionPass`。）

### 2. 五种 `CUDAGraphMode` 与嵌套 `CUDAGraphWrapper` 调度

对于纯 Decode 或 Speculative Decode（所有请求具有相同的 Query 长度 $q = 1 + \text{num\_spec\_tokens}$，vLLM 称之为 **Uniform Decode**）批次，如果当前注意力后端支持，将 Attention 也包进同一张整图能进一步消除每层的 Eager 断点开销。vLLM V1 通过 `CUDAGraphMode` 枚举统一管控五种模式，并依据注意力后端声明的 `AttentionCGSupport` 能力等级（`ALWAYS` > `UNIFORM_BATCH` > `UNIFORM_SINGLE_TOKEN_DECODE` > `NEVER`）自动降级：

| `CUDAGraphMode` | Uniform Decode 批次 | Prefill / 混批（Non-Uniform） | 典型适用场景与依赖 |
| :--- | :--- | :--- | :--- |
| `NONE` | Eager | Eager | 调试排错、禁用静态图 |
| `PIECEWISE` | 分段静态图 | 分段静态图 | 通用兜底；要求开启分段编译，兼容所有注意力后端（含 `NEVER`） |
| `FULL` | 复用非均匀全图 | 完整静态图（含 Attention） | 仅限支持 `ALWAYS` 的后端（如 FlashAttention v3），适合小模型/短提示词 |
| `FULL_DECODE_ONLY` | 完整静态图（含 Attention） | Eager（无图） | P/D 分离部署中的纯 Decode 实例，省去 Piecewise 图显存 |
| `FULL_AND_PIECEWISE`（V1 默认） | 完整静态图（含 Attention） | 分段静态图 | 综合性能最强；Uniform Decode 零断点、混批享受分段加速，显存与捕获耗时最高 |

为了避免在 `FULL_AND_PIECEWISE` 双模式下编译两份模型，vLLM 设计了精妙的**嵌套 `CUDAGraphWrapper` 架构**：
- 模型最外层包裹一个绑定 `runtime_mode=FULL` 的 `CUDAGraphWrapper`；
- 编译图内部每个非注意力子图各自包裹一个绑定 `runtime_mode=PIECEWISE` 的 `CUDAGraphWrapper`；
- 每次推理前，中央控制器 `CudaGraphManager.dispatch()` 根据当前批次的 `BatchExecutionDescriptor` 选定本次的 `cudagraph_runtime_mode` 并写入全局 `ForwardContext`：
  - 命中 `FULL` 时，外层 Wrapper 捕获/回放整图，内层 `PIECEWISE` Wrapper 检测到模式不匹配直接透传；
  - 命中 `PIECEWISE` 时，外层 `FULL` Wrapper 透传，内层各个 `PIECEWISE` Wrapper 按 `num_tokens` 分段回放，Attention 节点走 Eager；
  - 命中 `NONE` 时，内外层全部透传，自然退回 Eager（包括 Warmup 阶段）。

### 3. `CudaGraphManager` 源码级特性（`vllm/v1/worker/gpu/cudagraph_utils.py`）

细读 `vllm/v1/worker/gpu/cudagraph_utils.py` 可以看到生产引擎在 Nano-vLLM 基础上补齐的四项关键机制：

1. **多维分派描述符 `BatchExecutionDescriptor`（L74–L89）**：不再仅靠单一整数 `bs` 查表，而是同时编码 `(cg_mode, num_tokens, num_reqs, uniform_token_count, max_query_len, num_active_loras, num_ubatches)`，天然覆盖 Speculative Decode、Adaptive Verification（变长验证）、多 LoRA 与微批重叠（DBO）。
2. **双套独立分桶网格（L285–L378）**：将混批分桶 `prefill_cudagraph_capture_token_sizes`（按 Token 数）与均匀解码分桶 `decode_cudagraph_capture_request_sizes`（按请求数 $n$，图宽 $n \times q$）彻底解耦——例如 P/D 分离中的 Prefill 实例可以直接把 `decode_cudagraph_capture_request_sizes` 设为空列表 `[]` 来跳过全部 Decode 图捕获。
3. **跨模式池复用与捕获序（L384–L386, L476–L479）**：`CudaGraphManager.capture()` **先捕获 `PIECEWISE`、再捕获 `FULL`**，且每个模式内部同样执行 `descs.sort(key=lambda d: d.num_tokens, reverse=True)` 逆序捕获，全部共享全局 `current_platform.get_global_graph_pool()`——所有宽度不超过最大 Piecewise 图的 FULL Decode 图都能直接复用前者已经在池里分配好的中间缓冲！
4. **KV Cache 分配前的显存外推探测 `profile_cudagraph_memory()`（L1018–L1136）**：Nano-vLLM 先把剩余显存全部分配给 KV Cache 再捕获 CUDA Graph，在显存利用率接近 1.0 时可能因图捕获本身需要显存而 OOM。vLLM V1 则在正式分配 KV Cache **之前**，先用临时 `throwaway_pool` 和极小 KV Cache 仅采样 `_FULL_GRAPH_PROFILING_SAMPLES = 2` 个最大 FULL 图，通过 `_extrapolate_full_graph_memory()` 用第一张图的基准池大小 + 第二张图的单图增量线性外推全部 FULL 图开销，再把精确预留空间扣减后分配给真正的 KV Cache！

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Nano-vLLM（教学极简实现）</h4>
    <ul>
      <li><strong>捕获模式</strong>：仅支持纯 Decode 整图（等价于 `FULL_DECODE_ONLY`）</li>
      <li><strong>分桶策略</strong>：单一 `graph_bs`（`[1,2,4,8] + range(16, 513, 16)`）</li>
      <li><strong>输入同步</strong>：`prepare_decode` 每步新建动态 GPU 张量，再于 `run_model` 拷贝进 `graph_vars`</li>
      <li><strong>编译融合</strong>：仅对单算子（`RMSNorm`、`RoPE`、`SiluAndMul`）加 `@torch.compile`</li>
      <li><strong>显存预算</strong>：先 `allocate_kv_cache()` 后 `capture_cudagraph()`，依赖 `gpu_memory_utilization` 留白</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>vLLM V1（生产级引擎）</h4>
    <ul>
      <li><strong>捕获模式</strong>：五态 `CUDAGraphMode`，默认 `FULL_AND_PIECEWISE` 嵌套双模式</li>
      <li><strong>分桶策略</strong>：`prefill`（按 Token）与 `decode`（按 Request）双网格 + LoRA/SpecDecode 多维匹配</li>
      <li><strong>输入同步</strong>：持久化 `InputBuffers` 原地更新，消除每步动态 Tensor 分配与二次 D2D 拷贝</li>
      <li><strong>编译融合</strong>：全图 Dynamo 追踪 + 按 `unified_attention_with_output` 分段 Inductor 融合与磁盘缓存</li>
      <li><strong>显存预算</strong>：`profile_cudagraph_memory()` 前置采样外推，精准预留图池显存再分配 KV Cache</li>
    </ul>
  </div>
</div>

---

## 工程自测与思考题

{% details 思考题 1：如果删掉 `run_model()` 第 206 行的 `graph_vars["slot_mapping"].fill_(-1)`，会发生什么？ %}

**现象预测**：程序**不会崩溃也不会抛出 CUDA 越界异常**，但在线服务会出现极其隐蔽的**跨请求上下文污染（Silent KV Corruption）**——某些正常运行的序列会突然输出乱码或答非所问。

**根因追踪**：
1. 假设第 $t$ 步 Decode 批次大小 $bs = 12$，命中分桶 `graph_bs = 16`。此时 `graph_vars["slot_mapping"][0:12]` 写入了 12 条活跃序列的新物理槽位（例如索引 8、9、10、11 分别指向物理槽位 $s_8, s_9, s_{10}, s_{11}$）。
2. 第 $t+1$ 步，其中 4 条序列生成完毕或被抢占，当前批次缩小到 $bs = 8$（或 $bs = 9$，依然命中 `graph_bs = 16`）。
3. 如果删掉 `.fill_(-1)`，只执行 `graph_vars["slot_mapping"][:9] = context.slot_mapping`，那么下标 `9, 10, 11` 中依然**残留着上一轮的合法物理槽位号** $s_9, s_{10}, s_{11}$！而这些物理块可能正被其他仍在运行（或刚复用了该前缀缓存块）的序列持有。
4. `graph.replay()` 启动 16 个 `store_kvcache_kernel` 线程块，下标 `9, 10, 11` 读取的 `slot != -1`，于是把垃圾填充行的 Key/Value **静默覆写**到了正在服役的合法 KV Cache 槽位里！整个过程没有任何合法性报错，极难排查。

{% enddetails %}

{% details 思考题 2：把 `capture_cudagraph()` 第 238 行改为正序 `for bs in self.graph_bs:` 会怎样？ %}

**结论**：程序逻辑仍可运行，但**极易导致共享内存池显存占用显著上升、甚至在剩余显存紧张时触发 OOM**。

**底层机理**：
- PyTorch CUDA Caching Allocator 为 CUDA Graph 维护的私有池（`MempoolId`）按需向 CUDA 驱动申请大块连续虚拟显存（Segment，常见粒度 2 MB / 20 MB+），并在同一图生命周期内把中间激活切分出去。
- 若按**正序** `bs = 1 → 2 → 4 → 8 → 16 → ... → 512` 捕获：捕获 `bs = 1` 时分配的极小 Segment 无法容纳 `bs = 16` 的大张量，`bs = 16` 申请的新 Segment 又无法容纳 `bs = 128` 或 `bs = 512` 的连续激活张量，导致缓存分配器沿着阶梯不断向驱动新开 Segment，旧的小粒度 Segment 产生大量无法合并的碎片。
- 而**逆序** `bs = 512 → 496 → ... → 1` 捕获时，第 1 次捕获就按全局峰值需求建立好了足够大的连续 Segment，且图捕获结束后所有临时激活块立刻归还为该私有池的“空闲块”；后续 35 次更小批量的捕获直接从这些已存在的空闲大块中切分复用，几乎不再向驱动申请任何新显存，真正做到 $O(\sum M(b)) \to O(M(b_{\max}))$。

{% enddetails %}

{% details 思考题 3：为什么 `model.compute_logits()` 要放在 `graph.replay()` 外部？请定量估算收益与代价。 %}

以 Qwen3（词表大小 $V = 151{,}936$、隐层维度 $H = 4096$、BF16 精度 2 字节）和 `max_bs = 512` 为例：

1. **静态显存节省**：
   - 若 `lm_head` 放进 CUDA Graph，静态输出缓冲 `logits` 至少需要永久占用：

     $$512 \times 151{,}936 \times 2\text{ B} \approx 155.6\text{ MB}$$

     （若为采样数值稳定转为 FP32 则翻倍至 $311.2\text{ MB}$），这会直接挤占原本可用于 KV Cache 的显存池。
   - 放在图外时，静态 `outputs` 缓冲仅占用 $512 \times 4096 \times 2\text{ B} = 4.0\text{ MB}$，仅为前者的 **2.5%**。
2. **避免填充行计算浪费**：
   - 当真实批量 $bs = 17$（命中分桶 $b_{\text{graph}} = 32$）时，放在图外只需计算 `[17, 4096] @ [4096, 151936]`，而非对 15 个无用填充行也做巨型词表投影并写出 $15 \times 151{,}936 \times 2\text{ B} \approx 4.5\text{ MB}$ 的无效输出。
3. **新增延迟代价**：
   - 移出图外只增加了 **1 次** GEMM Kernel 发射（TP > 1 时再加 1 次 AllGather），CPU 发射开销仅 $\sim 8\text{–}15\,\mu\text{s}$，相对整步毫秒级延迟几乎可以忽略不计。

{% enddetails %}

{% details 思考题 4：vLLM V1 的 Piecewise CUDA Graph 为何要把输出张量作为入参传给 `unified_attention_with_output`？ %}

核心原因在于 **维持相邻分段图之间的显存地址契约与零拷贝衔接**：

1. **把内存分配留在静态图内部**：Piecewise 模式的初衷是**仅仅把 Attention Kernel 本身排除在静态图之外**，而尽可能保留其前后的算子与中间张量缓冲分配在编译/图池管理之下。
2. 如果 Attention 算子在 Eager 执行时内部自己调用 `torch.empty(...)` 动态分配并返回 `output` 张量，那么每次运行返回的 `output.data_ptr()` 地址都可能变化——这会直接破坏**下一段 Piecewise CUDA Graph** 对输入张量地址必须静态不变的硬性契约，迫使引擎在每层 Attention 后额外插入一次 D2D 拷贝！
3. 通过将预先由编译图管理（且地址固定在图内存池内）的 `output` 张量作为参数传入 `unified_attention_with_output(q, k, v, output=...)`，Eager 执行的 Attention Kernel 直接把结果**就地写回下一段静态图绑定的固定地址**，实现“分段图 $i$ → Eager Attention（就地写固定缓冲）→ 分段图 $i+1$”的无缝零拷贝流转。

{% enddetails %}

<div markdown="1" class="takeaway">

**本章核心要点回顾**

1. **Decode 性能瓶颈的本质**：中小批量下每步 340+ 个微算子的 CPU 发射延迟远超 GPU 实际访存时间，CUDA Graph 通过一次性提交静态 DAG 将发射开销从毫秒级降至 $\sim 30\,\mu\text{s}$。
2. **Nano-vLLM 捕获三要素**：前缀切片共享静态首地址（`graph_vars`）、捕获前 Eager Warmup 消除懒初始化与 JIT 同步、**逆序捕获 + 共享 `graph.pool()`** 将多桶激活显存压缩一个数量级以上。
3. **安全回放的双保险**：回放前必须先 `slot_mapping.fill_(-1)` 再写 `[:bs]`（保护物理 KV 写入不串槽），先 `context_lens.zero_()` 再写 `[:bs]`（保护 FlashAttention 不读无效块表），且将大词表 `compute_logits` 置于图外节省显存与带宽。
4. **跃迁至 vLLM V1**：通过 `torch.compile` 按 `unified_attention_with_output` 切图实现 **Piecewise CUDA Graphs**，再借助嵌套 `CUDAGraphWrapper` 与 `CudaGraphManager` 统一调度 `FULL_AND_PIECEWISE` 双模式，并引入 `profile_cudagraph_memory()` 在 KV Cache 分配前精准外推图显存预算。

</div>
