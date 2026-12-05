---
title: PagedAttention 显存池与自动前缀缓存（Prefix Caching）
---

在现代 LLM 推理引擎中，决定系统最大并发度与首字延迟（TTFT）上限的并非浮点算力，而是 **KV Cache 的显存管理效率**。传统静态连续分配策略必须按 `max_model_len` 为每个请求预留整段连续显存，导致 60%–80% 的 HBM 浪费在内部预留空洞与外部显存碎片上。

Nano-vLLM 用仅仅 **120 行 Python**（`nanovllm/engine/block_manager.py`），完整实现了操作系统虚拟内存分页式的 **PagedAttention 物理块池** 与基于链式 `xxhash64` 的 **自动前缀缓存（Automatic Prefix Caching, APC）**。本章将逐行剖析这 120 行源码的每一个状态不变量、边界模运算与并发陷阱，推导碎片率、前缀加速与哈希碰撞的概率界，并横向对接生产级 **vLLM V1** 的 `FreeKVCacheBlockQueue`、`BlockPool` 与 `HybridKVCacheCoordinator` 源码架构。

<div class="guide-hero-grid">
<div class="guide-card accent-blue">
  <div class="guide-card-title">OS 分页式显存映射</div>
  <p><code>Sequence.block_table</code> 充当页表，将逻辑连续的 Token 块映射到非连续物理帧 <code>Block</code>，彻底消除外部碎片与最大长度预留。</p>
</div>
<div class="guide-card accent-green">
  <div class="guide-card-title">链式 xxhash64 前缀指纹</div>
  <p>每个满块的哈希串联前驱块哈希与当前块 <code>token_ids</code> 字节流，确保因果自注意力（Causal Attention）上下文完全等价时才命中。</p>
</div>
<div class="guide-card accent-amber">
  <div class="guide-card-title">惰性驱逐与零拷贝复活</div>
  <p><code>_deallocate_block()</code> 归还空闲队列时保留哈希索引；新请求命中空闲块可直接“复活”复用，彻底省去 Prefill 重复计算。</p>
</div>
<div class="guide-card accent-red">
  <div class="guide-card-title">vLLM V1 生产级演进</div>
  <p>从 <code>deque.remove()</code> 的 $O(N)$ 隐患进化为侵入式双向链表 $O(1)$ 摘除，并通过 <code>HybridKVCacheCoordinator</code> 统一管理 Full / SWA / Mamba / MLA。</p>
</div>
</div>

---

## <span class="step-badge">Step 1</span>第一性原理：从连续显存碎片到 PagedAttention 页表

在自回归解码中，单个序列的 KV Cache 随生成步数动态增长，且最终输出长度在 Prefill 阶段未知。若要求每条序列的 KV Tensor 在 HBM 中物理连续，系统必然面临三类显存浪费：

1. **预留浪费（Reservation Waste）**：按 `max_tokens` 或 `max_model_len` 提前占坑，但实际序列可能在遇到 `eos` 时提前终止。
2. **内部碎片（Internal Fragmentation）**：连续缓冲区的尾部未填满槽位无法借给其他并发序列使用。
3. **外部碎片（External Fragmentation）**：不同长度的请求交替释放后，HBM 中残留大量离散空洞，总空闲容量足够却无法分配大块连续 Tensor。

PagedAttention 直接借鉴操作系统**虚拟内存分页（Virtual Memory Paging）**机制：

- **物理页帧（Physical Page Frame）**：将预分配的全局 KV Cache 显存池切分为 $N_{\text{blocks}}$ 个等长物理块，每块容纳固定数量的 $B$ 个 Token（在 `nanovllm/engine/sequence.py` 第 15 行默认 `block_size = 256`）。
- **页表（Page Table）**：每条序列维护一个整数列表 `seq.block_table: list[int]`，将逻辑块索引 $i$ 映射到物理块号 `block_id = seq.block_table[i]`。
- **硬件寻址（Slot Mapping）**：第 $t$ 个 Token 对应的物理槽位号为 $\text{slot} = \text{block\_table}[\lfloor t / B \rfloor] \cdot B + (t \bmod B)$。物理上非连续的页帧通过 Attention Kernel（如 FlashAttention Paged KV 或 vLLM 的 `TritonAttentionImpl`）在读取 K/V 时按页表动态寻址。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 1 · PagedAttention 内部碎片上界与单块 HBM 字节容量</div>

设物理块大小为 $B$（tokens/block），某序列当前长度为 $L \ge 1$。系统为其按需分配的物理块数为：

$$
N(L) = \left\lceil \frac{L}{B} \right\rceil = \left\lfloor \frac{L + B - 1}{B} \right\rfloor
$$

这正是 `Sequence.num_blocks`（`sequence.py` 第 57 行）的精确整数表达式 `(self.num_tokens + self.block_size - 1) // self.block_size`。

由于仅最后一个物理块可能未填满，浪费的尾部槽位数为 $W = N(L) \cdot B - L \in [0, B-1]$。因此**内部碎片率**严格受限于：

$$
\rho_{\text{int}}(L, B) = \frac{N(L)\cdot B - L}{N(L)\cdot B} \le \frac{B - 1}{L + B - 1} < \frac{B - 1}{L}
$$

- 当 $L = kB + 1$（刚跨入新块）时取到最坏浪费 $W = B - 1$：对于 $B = 256, L = 513$，碎片率为 $255 / 768 \approx 33.2\%$；但当 $L = 4097$ 时迅速降至 $255 / 4352 \approx 5.86\%$。
- 对标准 MHA/GQA 模型，单个逻辑块跨全部 $N_{\text{layers}}$ 层的物理显存占用（即 `hybrid_kv_cache_manager.md` 定义的 `page_size`）为：

$$
\text{PageSize}_{\text{bytes}} = 2 \times N_{\text{layers}} \times B \times H_{\text{kv}} \times d_{\text{head}} \times s_{\text{dtype}}
$$

其中系数 $2$ 对应 K 与 V 两份缓存，$H_{\text{kv}}$ 为单卡分片后的 KV Head 数（`num_kv_heads // tp_size`），$s_{\text{dtype}}$ 为元素字节数（BF16/FP16 为 $2\text{ B}$，FP8 为 $1\text{ B}$）。

**权衡直觉**：`nano-vllm` 选用较大的 `block_size = 256` 是为了摊薄页表元数据与 FlashAttention Paged 寻址的索引开销；而生产级 `vLLM V1` 默认 `block_size = 16`，以换取更低的短序列内部碎片率和更细粒度的前缀缓存命中对齐边界。
</div>

---

## <span class="step-badge">Step 2</span>`Block` 与 `BlockManager` 状态容器全解（Lines 1–34）

下面直接读入 `nanovllm/engine/block_manager.py` 的前 34 行源码。整个控制面显存池只依赖四个容器和两个极简类：

```python
# upstream/nanovllm/engine/block_manager.py (lines 1-34)
from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
```

逐字段拆解其工程语义与不变量（Invariants）：

- **`Block.block_id`**：不可变物理帧编号，范围 $[0, N_{\text{blocks}} - 1]$，直接对应 GPU KV Cache Tensor 的第 0 维（或按层索引后的块维）。所有 `Block` 对象在 `__init__` 时一次性预构造完毕，推理循环中**零对象创建开销**。
- **`Block.ref_count`**：当前正在运行（`RUNNING` 或分块 Prefill 中）且引用该物理块的序列数。当 `ref_count > 1` 时，说明多个并发序列通过 Prefix Caching 共享同一份只读 KV 物理帧；当 `ref_count == 0` 时，该块必在 `free_block_ids` 中（可能是从未用过的空块，也可能是等待被复用或淘汰的缓存块）。
- **`Block.hash` 与 `Block.token_ids`**：
  - `hash == -1` 表示该块尚未填满 $B$ 个 Token 或尚未完成 GPU 前向计算，**不可被前缀缓存索引**。
  - 一旦填满且计算完成，`update(h, token_ids)` 会同时写下 64 位链式指纹 `h` 和该块对应的完整 `token_ids` 切片。
- **`Block.reset()`**：注意它把 `self.ref_count` 直接置为 **`1`**（而不是 `0`），因为 `reset()` 仅在 `_allocate_block()` 将物理帧分配给新序列时调用；同时把 `hash` 清回 `-1`、`token_ids` 清空，确保旧数据的残留元数据不会被误认。
- **`BlockManager` 的三组索引容器**：
  1. `self.blocks: list[Block]`：通过 `block_id` 实现 $O(1)$ 随机定位元数据。
  2. `self.hash_to_block_id: dict[int, int]`：前缀缓存核心倒排表，实现 $O(1)$ 从链式哈希查到物理块号。
  3. `self.free_block_ids: deque[int]` 与 `self.used_block_ids: set[int]`：构成所有物理块编号的**互斥划分（Disjoint Partition）**：

$$
\text{set}(\text{free\_block\_ids}) \cap \text{used\_block\_ids} = \varnothing, \qquad |\text{free\_block\_ids}| + |\text{used\_block\_ids}| = N_{\text{blocks}}
$$

<div markdown="1" class="intuition-box">
<div class="box-label">设计洞察 · 为什么同时维护 used_block_ids (set) 与 ref_count？</div>

表面上看，`block_id in self.used_block_ids` 等价于 `self.blocks[block_id].ref_count > 0`。`nano-vllm` 额外维护一个 `used_block_ids` 集合，一方面让成员判定与计数查询语义显式分离，另一方面在 `can_allocate()` / `allocate()` 中只需一次 `set` 查表就能区分“正在被活跃请求共享的命中块”与“正躺在 `free_block_ids` 中等待复活的惰性缓存块”。不过注意：这个小设计也为 `allocate()` 中的 `free_block_ids.remove(block_id)` 埋下了 $O(N)$ 的性能隐患（我们会在 Step 7 对比 vLLM V1 如何根除它）。
</div>

---

## <span class="step-badge">Step 3</span>链式 `xxhash64` 前缀指纹与碰撞数学证明（Lines 35–41）

自动前缀缓存（APC）的核心前提是：**两个物理块能够复用同一份 KV Tensor，当且仅当它们的 Key/Value 数值在数学上完全一致**。在 Decoder-only Transformer 的因果自注意力（Causal Self-Attention）中，第 $\ell$ 层在位置 $t$ 生成的 $K_t^{(\ell)}, V_t^{(\ell)}$ 依赖于隐藏状态 $h_t^{(\ell - 1)}$，而 $h_t^{(\ell - 1)}$ 又通过前面所有层的注意力加权聚合了全部历史 Token $(x_0, x_1, \dots, x_t)$。

因此，**哪怕两个请求的第 2 个块包含完全相同的 256 个 Token，只要第 1 个块有哪怕 1 个 Token 不同，第 2 个块的 KV 数值就截然不同，绝对不能复用！**

`nano-vllm` 通过**链式哈希（Merkle-style Prefix Chaining）**在 7 行代码内严格刻画了这一因果依赖：

```python
# upstream/nanovllm/engine/block_manager.py (lines 35-41)
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()
```

逐行剖析设计细节：

1. **`xxhash.xxh64()`**：非加密级超高速 64 位哈希算法（吞吐可达数十 GB/s），比 Python 内置 `hash()` 稳定（跨调用无随机盐抖动），比 `hashlib.sha256` 在 CPU 侧延迟低一个数量级。
2. **`if prefix != -1: h.update(prefix.to_bytes(8, "little"))`**：
   - 第 0 块没有前驱，传入默认 `prefix = -1`，跳过前驱注入。
   - 第 $k \ge 1$ 块传入第 $k-1$ 块的 64 位无符号整数摘要（`intdigest()` 返回 $[0, 2^{64}-1]$），按小端序编码为定长 8 字节馈入哈希状态。由此形成归纳链：

$$
H_0 = \text{xxh64}(T_0), \qquad H_k = \text{xxh64}\big(\text{le64}(H_{k-1}) \mathbin{\|} T_k\big)
$$

   - 若删除这两行，不同前缀后紧跟相同块文本的请求会发生灾难性的跨上下文 KV 串扰，模型输出彻底崩坏。
3. **`np.array(token_ids).tobytes()`**：将 Python `list[int]` 转为连续的 C 内存缓冲区（64 位平台上为 `int64` 数组，256 个 Token 即 2048 字节）一次性喂给 C 扩展 `xxhash`，避免在 Python 循环中逐元素序列化。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 2 · 64 位 xxhash 生日碰撞概率与等值校验的意义</div>

设显存池与历史缓存中累计存在 $K$ 个不同的满块前缀。在理想均匀 64 位哈希空间（$M = 2^{64} \approx 1.84 \times 10^{19}$）下，由**生日悖论（Birthday Bound）**，至少出现一次哈希碰撞的概率为：

$$
P_{\text{collision}}(K) = 1 - \prod_{j=0}^{K-1}\left(1 - \frac{j}{2^{64}}\right) \approx 1 - \exp\!\left(-\frac{K(K-1)}{2 \cdot 2^{64}}\right) \approx \frac{K^2}{2^{65}}
$$

代入典型工作负载规模：
- 单卡 80 GB HBM（$B=256$）：通常 $N_{\text{blocks}} \approx 10^3 \sim 10^4$，当前池内碰撞概率仅为 $P(10^4) \approx 2.7 \times 10^{-12}$。
- 集群长周期多租户服务（若累计 $K = 10^7$ 块）：$P(10^7) \approx 2.7 \times 10^{-6}$，已达到不可忽视的工程量级。

因此 `can_allocate()` 第 66 行做了显式的二次防线：

```python
if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
    break
```

**这条校验能挡住什么、挡不住什么？**
- 当两个不同内容的块发生单步 64 位哈希碰撞时（$H(T_a) = H(T_b)$ 但 $T_a \ne T_b$），比对 `token_ids` 会立刻发现不相等并强制 `break` 判定为 Cache Miss，**避免静默 KV 污染**。
- **残余边界**：若两段完全不同的前缀在块 $k-1$ 恰好发生 64 位碰撞（$H_{k-1}(A) = H_{k-1}(B)$），而块 $k$ 的 `token_ids` 又恰好相同，则块 $k$ 的单块比对仍会通过（除非整链从块 0 一直走到块 $k$——因为块 $k-1$ 早已因 `token_ids` 不等而触发 `break`，只有在前驱块已被驱逐但后继块神奇存活的极端情况才会漏网，而按逆序释放策略前驱块比后继块寿命更长）。即便如此，面对多租户恶意构造碰撞攻击，非加密 64 位哈希仍存在理论风险——这正是 **vLLM V1 自 v0.11 起将默认算法切换为 `SHA-256`（256 位，生日界 $2^{128}$）并对非加密算法强制随机化 `NONE_HASH` 种子**的根本原因。
</div>

---

## <span class="step-badge">Step 4</span>物理块池分配、惰性驱逐与逆序归还（Lines 43–56, 94–101）

再看底层原语 `_allocate_block()`、`_deallocate_block()` 以及序列完成/抢占时的 `deallocate()`：

```python
# upstream/nanovllm/engine/block_manager.py (lines 43-56, 94-101)
    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()
```

这段不到 25 行的代码凝聚了 Prefix Caching 显存池最精妙的三个机制：

### 1. 惰性驱逐（Lazy Eviction）
观察 `_deallocate_block(block_id)`：**它既没有调用 `block.reset()`，也没有从 `self.hash_to_block_id` 中删除 `block.hash`！**
- 物理块仅仅是从 `used_block_ids` 移入 `free_block_ids` 的队尾。
- 只要显存池尚未紧张到需要把该块从 `free_block_ids` 队首 `popleft()` 出来覆写，它在 GPU HBM 里的 K/V 数值以及它在 CPU 侧的 `block.hash`、`block.token_ids`、`hash_to_block_id` 映射就**全部保持完好**。
- 一旦后续有相同前缀的新请求到来，可以直接把这块 `ref_count == 0` 的空闲块从 `free_block_ids` 里捞回来“复活”，实现跨时间窗口的零计算复用！

### 2. 防误删守卫：`self.hash_to_block_id.get(block.hash) == block_id`
第 47 行真正的驱逐发生在 `_allocate_block()` 即将覆写该物理帧的最后一刻。但这里为什么要写 `and self.hash_to_block_id.get(block.hash) == block_id` 而不是直接 `del self.hash_to_block_id[block.hash]`？

考虑**并发重复块（Duplicate Block）**场景：
1. 请求 A 与请求 B 同期都在 Decode 阶段独立生成了完全相同的满块内容（例如都生成了同一段模板代码），分别落在物理块 #5 和物理块 #9。
2. 块 #5 先填满，`hash_to_block_id[H] = 5`。随后块 #9 也填满，第 120 行直接覆盖写入 `hash_to_block_id[H] = 9`。此时块 #5 的 `block.hash` 仍是 `H`，但全局字典已经指向块 #9！
3. 请求 A 结束，块 #5 归还到 `free_block_ids` 并随后被 `_allocate_block()` 弹出复用。若不检查 `== block_id` 而盲目 `del self.hash_to_block_id[H]`，就会把**仍在活跃使用的块 #9 的哈希入口给误删掉**！

### 3. 为什么 `deallocate()` 必须按 `reversed(seq.block_table)` 逆序归还？
`free_block_ids` 是一个 FIFO 队列（队首 `popleft()` 最先被驱逐，队尾 `append()` 最晚被驱逐）。
- 一条序列的页表为 `[b_0, b_1, ..., b_{k-1}]`，其中 `b_0` 对应公共前缀根部（如 System Prompt），而 `b_{k-1}` 对应最长上下文尾部（通常是该请求独有的对话或生成内容）。
- 按前缀树（Prefix Trie）的拓扑复用概率，必有 $P(\text{hit } b_0) \ge P(\text{hit } b_1) \ge \dots \ge P(\text{hit } b_{k-1})$。
- `reversed(seq.block_table)` 先将尾块 `b_{k-1}` 压入队尾，最后才压入根块 `b_0`。当其他块相继消耗后，**尾块排在根块前面，因此会被 `popleft()` 优先淘汰，而高价值的公共前缀根块留在最接近队尾的安全区**。这一设计与 `upstream-vllm/docs/design/prefix_caching.md` 中对 Free Queue 逆序归还的原则完全一致。

---

## <span class="step-badge">Step 5</span>前缀匹配、准入判定与块分配：`can_allocate` & `allocate`（Lines 58–93）

在深入代码之前，先通过下面的交互模拟器单步观察 `BlockManager` 在并发共享、惰性驱逐与空闲块复活时的状态流转：

<div class="interactive-widget" data-widget="nv-block-manager"></div>

现在逐行对照 `can_allocate()` 与 `allocate()` 的真实源码（Lines 58–93）：

```python
# upstream/nanovllm/engine/block_manager.py (lines 58-93)
    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size
```

这里暗藏 **5 个决定系统正确性的核心行级不变量**，删掉任何一行都会引发严重 Bug：

1. **为什么循环边界是 `range(seq.num_blocks - 1)` 而不是 `range(seq.num_blocks)`？（Line 62）**
   - 当最后一个块未满（`len(seq) % block_size != 0`）时，尾块本来就没有哈希，无法命中。
   - **更关键的是当 Prompt 长度恰好是 `block_size` 的整数倍时**：即使所有块都在缓存中，Prefill 阶段也**必须至少保留最后一个块（至少 1 个 Token）送入模型前向计算**，才能拿到末尾位置的 `logits` 来采样第一个生成 Token！如果不留出尾块，`seq.num_tokens - num_cached_blocks * block_size == 0`，Prefill 将出现 0 Token 前向输入的崩溃。这与 vLLM V1 `KVCacheManager.get_computed_blocks()` 中强制 `max_cache_hit_length = prompt_length - 1` 的设计原因完全相同。
2. **Miss 锁存器：`break` 立即终止（Lines 66–67）**
   - 一旦第 $i$ 块未命中或 `token_ids` 碰撞校验失败，循环立刻 `break`。即使后续块 $j > i$ 的局部文本碰巧相同，其链式前置依赖已经断裂，绝不可能命中。
3. **最容易写错的容量记账：`if block_id in self.used_block_ids: num_new_blocks -= 1`（Lines 69–70）**
   - 很多工程师直觉上会认为“只要命中缓存块就不用扣减 `free_block_ids`”，这是**致命错误**！
   - 若命中的 `block_id` 正在被其他活跃请求引用（`block_id in self.used_block_ids`），`allocate()` 只做 `block.ref_count += 1`，确实消耗 **0 个** `free_block_ids` 槽位，因此 `num_new_blocks -= 1`。
   - 若命中的 `block_id` 处于惰性驱逐态（`ref_count == 0`，正躺在 `free_block_ids` 中），`allocate()` 复活它时必须执行 `self.free_block_ids.remove(block_id)`——它**仍然会消耗 1 个 `free_block_ids` 名额**！因此绝不能减 `num_new_blocks`！
   - 否则当 `free_block_ids` 刚好只剩 1 块而请求需要复活 1 块 + 新配 1 块时，`can_allocate` 会误放行，随后 `_allocate_block()` 的 `popleft()` 直接抛出 `IndexError: pop from an empty deque`。
4. **空闲块复活的顺序至关重要（Lines 78–91）**
   - `allocate()` 先执行复活循环（`0 .. num_cached_blocks - 1`），把所有命中的空闲块从 `free_block_ids` 中摘出锁定，**然后**再循环调用 `self._allocate_block()` 分配新块。
   - 若把两个循环颠倒，`_allocate_block()` 可能会把本请求自己即将命中的缓存块从 `free_block_ids` 队首弹出去覆盖掉！
5. **为何 `allocate()` 此时不把新块写入 `hash_to_block_id`？**
   - 注意 `nano-vllm` 已支持 Chunked Prefill（见 `scheduler.py` 第 42–52 行）：`allocate()` 一次性为整个序列分配好 `block_table`，但本步前向计算可能只执行前 `seq.num_scheduled_tokens` 个 Token，后面的块尚未写入真实 KV！因此哈希注册被推迟到 GPU 前向完成后的 `hash_blocks(seq)` 中统一执行。

<div markdown="1" class="formula-card">
<div class="box-label">数学推导 3 · Prefix Caching 显存压缩率与 Prefill TTFT 理论加速比</div>

设系统同时服务 $M$ 个共享公共系统提示词（System Prompt）的请求，公共前缀对齐长度为 $L_{\text{sys}} = k \cdot B$，每个请求独有的用户后缀长度为 $L_{\text{usr}}$，总长度 $L = L_{\text{sys}} + L_{\text{usr}}$，令共享比例 $\alpha = L_{\text{sys}} / L \in [0, 1)$。

**1. KV Cache HBM 显存占用压缩比**

无前缀缓存时，$M$ 个请求共占用 $M \cdot (L_{\text{sys}} + L_{\text{usr}})$ 个 Token 槽位；启用 Prefix Caching 后，公共前缀仅存 1 份（`ref_count = M`）：

$$
\text{Memory Ratio}(M, \alpha) = \frac{L_{\text{sys}} + M \cdot L_{\text{usr}}}{M (L_{\text{sys}} + L_{\text{usr}})} = \frac{\alpha}{M} + (1 - \alpha)
$$

当 $M \to \infty$ 且 $\alpha = 0.8$（例如 4096 Token 系统提示 + 1024 Token 用户问题）时，KV 显存占用降至原来的 **20%**，并发容量提升 **5 倍**。

**2. Prefill 计算量与 TTFT 加速比**

单条请求在 Prefill 阶段的计算量由两部分构成：线性投影（QKV / Output / FFN GEMM，与待计算 Token 数成正比 $c_1 \cdot n$）与因果注意力（与有效 Query-Key 交互面积成正比 $c_2 \cdot A_{\text{attn}}$）：
- **未命中（冷启动）**：需计算全部 $L$ 个 Token，投影量 $c_1 L$，注意力交互面积 $\frac{1}{2} L^2$。
- **命中前缀 $L_{\text{sys}}$（热命中）**：仅计算 $L_{\text{usr}} = (1-\alpha)L$ 个新 Token 的投影量 $c_1 (1-\alpha) L$；注意力只需计算新 Query 对全部历史 Key 的交互（矩形 $L_{\text{usr}} \cdot L_{\text{sys}}$）与新后缀内部因果三角（$\frac{1}{2} L_{\text{usr}}^2$），总面积为：

$$
A_{\text{hit}} = L_{\text{usr}} L_{\text{sys}} + \frac{1}{2} L_{\text{usr}}^2 = \frac{1}{2} L^2 \big(1 - \alpha^2\big)
$$

因此，当短/中等长度受 GEMM 主导时，TTFT 加速比趋近 $\frac{1}{1-\alpha}$；当超长上下文受 Attention $O(L^2)$ 主导时，加速比趋近 $\frac{1}{1-\alpha^2}$。以 $\alpha = 0.8$ 为例：GEMM 耗时降低 **5.0×**，Attention 耗时降低 $1/(1-0.64) \approx \mathbf{2.78\times}$。
</div>

---

## <span class="step-badge">Step 6</span>Decode 跨块边界与统一延迟哈希：`can_append`、`may_append` 与 `hash_blocks`（Lines 103–120）

序列进入 Decode 阶段后，每步前向只推进 1 个 Token，但在块边界处需要精确协同“分配新物理帧”与“将刚填满的块发布到前缀缓存”。来看 `block_manager.py` 最后 18 行源码：

```python
# upstream/nanovllm/engine/block_manager.py (lines 103-120)
    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
```

结合 `scheduler.py` 的调用时序，我们可以把整个模运算边界状态机看得一清二楚：

1. **时刻 $t$ 结束（`Scheduler.postprocess`）**：
   - 第 83 行先调用 `self.block_manager.hash_blocks(seq)`——此时 `seq.num_cached_tokens` 是本步前向**之前**已计算的 Token 数，`seq.num_scheduled_tokens` 是本步刚刚在 GPU 上完成 KV 计算的 Token 数。
   - 第 84 行更新 `seq.num_cached_tokens += seq.num_scheduled_tokens`。
   - 第 88 行调用 `seq.append_token(token_id)`，将新采样出的 Token 追加到 `seq.token_ids`（`len(seq)` 递增 1），等待**下一步** Decode 计算它的 KV！
2. **时刻 $t+1$ 开始（`Scheduler.schedule` 的 Decode 循环）**：
   - 检查 `self.block_manager.can_append(seq)`；若返回 `False`，按 LIFO 抢占队尾序列释放物理块（`self.preempt(self.running.pop())`），直到腾出空块。
   - 调用 `self.block_manager.may_append(seq)` 为新 Token 备好槽位。

现在把 `len(seq) % B`（$B = \text{block\_size} = 256$）的三种模边界全部对齐验证：

| 当前阶段（`schedule()` 进入时） | `len(seq)` | `len(seq) % B` | `can_append` / `may_append` 动作 | 本步 `postprocess()` 中 `hash_blocks(seq)` 行为 |
| :--- | :--- | :--- | :--- | :--- |
| **刚跨入新块第 1 槽** | $kB + 1$ | **`1`** | 需 1 空块（`True == 1`）；`may_append` 追加 `_allocate_block()` | `num_cached = kB`, `scheduled = 1` $\Rightarrow$ `start = k, end = k`，立即返回，新尾块保持 `hash = -1` |
| **块内推进（中间槽）** | $kB + r$ ($2 \le r \le B-1$) | $r$ | 需 0 空块（`False == 0`）；`may_append` 无操作 | `start = k, end = k`，立即返回，尾块未满保持 `hash = -1` |
| **填满当前尾块最后一槽** | $(k+1)B$ | **`0`** | 需 0 空块；`may_append` 无操作（物理帧早于 $kB+1$ 时分好） | `num_cached = (k+1)B - 1`, `scheduled = 1` $\Rightarrow$ `start = k, end = k+1`！从 `block_table[k-1].hash` 链式算出 $H_k$，注册到 `hash_to_block_id` |

<div markdown="1" class="intuition-box">
<div class="box-label">源码演进细节 · 为什么把哈希注册统一收拢进 hash_blocks()？</div>

在早期仅支持整段 Prefill 的 Nano-vLLM 版本中，满块哈希被拆散在 `allocate()`（处理 Prefill 满块）和 `may_append()` 的 `len(seq) % block_size == 0` 分支（处理 Decode 满块）两处。而在当前引入 Chunked Prefill 的上游版本中，作者将两处逻辑彻底统一为 `hash_blocks(seq)` 并放到 GPU 计算完成后的 `postprocess()` 执行：
- **Prefill（含 Chunked Prefill）**：例如 `num_cached_tokens = 512`（命中 2 块）、本步 `num_scheduled_tokens = 300`，则 `start = 2, end = 812 // 256 = 3`，恰好只哈希刚刚算完的第 2 块（`[512:768]`），未满的第 3 块（`[768:812]`）自动保持 `hash = -1`。
- **Decode**：仅在计算第 $(k+1)B$ 个 Token 的那一步，`start` 与 `end` 恰好差 1，自动触发单块链式哈希注册。
- **安全性提升**：所有进入 `hash_to_block_id` 的块都保证已在 GPU 上完成了 KV 写入，杜绝了分块 Prefill 场景下“未算先缓存”的竞态 Bug。
</div>

---

## <span class="step-badge">Step 7</span>vLLM V1 生产级延伸对比：`BlockPool`、`KVCacheManager` 与 `HybridKVCacheCoordinator`

理解了 `nano-vllm` 的 120 行骨架后，我们直接切入生产级 **vLLM V1** 源码（`vllm/v1/core/kv_cache_utils.py`、`block_pool.py`、`kv_cache_manager.py`、`kv_cache_coordinator.py`），看工业引擎为了支撑高吞吐、多租户安全与异构混合架构，做了哪三大决定性演进。

### 演进 1：根除 `deque.remove()` 的 $O(N)$ 隐患 —— `FreeKVCacheBlockQueue` 侵入式双向链表

回头看 `nano-vllm/engine/block_manager.py` 第 87 行：

```python
self.free_block_ids.remove(block_id)  # Python collections.deque.remove(): O(N) 线性扫描！
```

当单卡或 FP8 KV Cache 拥有 $N = 100{,}000$ 个空闲块（`block_size = 16`），且一个 32K 上下文的请求命中并需要复活 $2{,}000$ 个空闲缓存块时，`deque.remove()` 的总操作量高达 $2{,}000 \times 100{,}000 = 2 \times 10^8$ 次指针遍历，直接将 Python 调度线程卡死数十毫秒！

vLLM V1 在 `vllm/v1/core/kv_cache_utils.py`（Lines 159–215, 248–525）中采用**侵入式双向链表（Intrusive Doubly Linked List）**彻底消除该瓶颈：

```python
# upstream-vllm/vllm/v1/core/kv_cache_utils.py (excerpt)
@dataclass(slots=True)
class KVCacheBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: BlockHashWithGroupId | None = None
    block_hash_num_tokens: int | None = None
    # 直接将链表前驱/后继指针内嵌到块元数据对象中，避免额外节点封装分配
    prev_free_block: "KVCacheBlock | None" = None
    next_free_block: "KVCacheBlock | None" = None
    is_null: bool = False
```

在 `FreeKVCacheBlockQueue` 中：
- **`remove(block)` 严格 $O(1)$**：通过哈希表直接拿到 `KVCacheBlock` 对象引用，只需 4 行指针改写（`prev_block.next_free_block = next_block; next_block.prev_free_block = prev_block`）即可将任意中间节点摘出，并借助哨兵节点 `fake_free_list_head` / `fake_free_list_tail` 消除边界 `if` 分支。
- **三层驱逐优先级队列（Three-Tier Eviction）**：`FreeKVCacheBlockQueue` 额外维护了一个分界指针 `self._cached_head`，在单条链表内划分出三个区域：
  1. **队首无缓存区（`prepend_n`）**：`BlockPool.free_blocks()` 把未哈希的块（`block.block_hash is None`）头插到队首，优先 LIFO 复用以获得更好的 GPU L2 缓存局部性，同时保护后方的已缓存块不被过早淘汰。
  2. **中间降权区（`insert_before_cached`）**：位于 `_cached_head` 之前，供 `deprioritize_blocks()` 存放过期的 Mamba 历史状态快照（FIFO 淘汰，早于普通 Full Attention 缓存块）。
  3. **队尾 LRU 缓存区（`append_n`）**：普通满块逆序尾插，保持标准 LRU 淘汰次序。

### 演进 2：加密级前缀哈希、多租户隔离与 Append-Only 重复块表

对比 `nano-vllm` 的 `dict[int, int]`，vLLM V1 的 `BlockPool`（`vllm/v1/core/block_pool.py`）和 `kv_cache_utils.py` 解决了三个生产级刚需：

- **抗碰撞与跨进程可复现哈希**：默认启用 `sha256`（以及跨语言确定性的 `sha256_cbor`）；若用户显式开启更快的 128 位 `xxhash`，`init_none_hash()` 会自动注入每进程 32 字节随机种子 `os.urandom(32).hex()`（除非显式设置 `PYTHONHASHSEED`），防止攻击者离线预计算碰撞块窃取他人的 Prefix Cache。
- **多模态与多租户 `extra_keys`**：每个块的哈希不仅包含 `(parent_hash, token_ids)`，还融合了图片/音频的特征哈希（`mm_features` 解决 `<IMG>` 占位符 token ID 完全相同却对应不同图像的难题）、LoRA `adapter_id` 以及多租户隔离用的 `cache_salt`（注入第 0 块哈希，防止侧信道计时攻击）。
- **`BlockHashToBlockMap` 与 GC 零开销优化**：由于 vLLM V1 强制要求请求的 `block_table` 是 **Append-Only** 的（不因发现重复块而回改已分配块号，从而极大简化 Worker 增量同步协议），同一哈希下允许同时挂多个物理块。`BlockHashToBlockMap` 将单块快路径 `_cache: dict[BlockHashWithGroupId, int]` 与多块慢路径 `_dup_ids` 分离，且对 `_cache` 调用 `gc_untrack({})`——因为字典只含 `bytes` 和 `int` 原子值，将其移出 Python 循环垃圾回收器追踪可消除百毫秒级 GC Stop-the-World 抖动！

### 演进 3：三层解耦与异构混合架构（`KVCacheManager` → `KVCacheCoordinator` → `SingleTypeKVCacheManager`）

现代大模型（如 Gemma-2/3、Llama-4、Bamba、DeepSeek-V3/MLA）往往在同一个模型内混用多种注意力或状态空间层，不同层对 KV 槽位与前缀缓存的语义截然不同：
- **Full Attention（`FullAttentionManager`）**：保留全历史所有 Token；前缀匹配必须**从左到右**连续命中（向下封闭，Downward-Closed）。
- **Sliding Window Attention（`SlidingWindowManager`）**：只保留最近 `sliding_window_size` 个 Token，滑出窗口的旧块立刻释放并填占位符 `null_block`（`block_id = 0`）；前缀匹配只需最后窗口覆盖，因此**从右向左**扫描。
- **Mamba SSM（`MambaManager`）**：每层维护定长循环状态而非按 Token 线性增长的 KV，需在块边界打 Checkpoint；其单层状态字节数远大于标准 Attention 单 Token KV，通过放大 Attention 的 `block_size` 并对 Mamba 状态做 Padding，使异构层对齐到**统一 `page_size`** 共享同一个 `BlockPool`！
- **KV Cache Grouping**：例如 Gemma-3-27B 含 52 层滑动窗口 + 10 层全局注意力，按最小层数 $\min(52, 10) = 10$ 划为 7 个 KV Cache Group（Group 0 为 10 层 Full，Group 1–5 各 10 层 SWA，Group 6 为 2 层 SWA + 8 层 Padding），每个 Group 的单块物理大小完全一致，从而共用单一物理显存池。

<div class="compare-grid">
<div markdown="1" class="compare-card">
<h4>Nano-vLLM `BlockManager`（120 行）</h4>

- **单层抽象**：直接面向纯 Full Attention（GQA/MHA）模型，所有层共享同一套 `block_table`。
- **空闲队列**：Python `collections.deque`，复活空闲块调用 `.remove(block_id)` 为 $O(N)$。
- **缓存哈希**：64 位 `xxhash.xxh64()` + `token_ids` 显式比对防单步碰撞；不支持多模态/LoRA/Salt。
- **哈希表结构**：`dict[int, int]` 一对一映射，重复块会覆盖旧映射（靠 `_allocate_block` 的 `== block_id` 守卫防止误删）。
- **驱逐策略**：单层 FIFO + 逆序归还近似 LRU，无缓存块与有缓存块混在同一队列尾部。
</div>
<div markdown="1" class="compare-card">
<h4>vLLM V1 `KVCacheManager` + `BlockPool`</h4>

- **三层解耦**：`KVCacheManager`（调度器接口 + Watermark）→ `KVCacheCoordinator`（`Unitary` / `Hybrid` / `NoPrefixCache`）→ `SingleTypeKVCacheManager`（`Full` / `SWA` / `Mamba` / `CrossAttn`）。
- **空闲队列**：`FreeKVCacheBlockQueue` 侵入式双向链表，中间摘除严格 **$O(1)$**，零对象分配。
- **缓存哈希**：默认 `SHA-256`（抗多租户碰撞），支持 `extra_keys`（MM / LoRA / `cache_salt`）与跨节点 KV Events（`BlockStored` / `BlockRemoved`）。
- **哈希表结构**：`BlockHashToBlockMap` 一对多映射 + `gc_untrack({})`，严格保证 `block_table` Append-Only。
- **异构前缀交集**：`HybridKVCacheCoordinator.find_longest_cache_hit()` 用不动点迭代求交集——先 Full 从左到右定上界，再 SWA/Mamba 从右到左收敛。
</div>
</div>

---

## 源码级自检思考题

{% details 思考题 1：如果把 `can_allocate()` 第 69 行的 `if block_id in self.used_block_ids:` 删掉，改为只要缓存命中就执行 `num_new_blocks -= 1`，会触发什么崩溃？请构造最小反例。 %}

**最小反例**：设 `num_blocks = 3`，`block_size = 256`。

1. 请求 A（长度 300，占 2 块）先完成并全部 `deallocate()`：此时 `free_block_ids = deque([2, 1, 0])`（共 3 块空闲），其中块 0 有有效缓存哈希 `H0`，`used_block_ids = set()`。
2. 请求 B（无共享前缀，长度 500，占 2 块）进入并运行，弹出块 2、块 1：此时 `free_block_ids = deque([0])`（仅剩 **1 块**空闲，正是缓存了 `H0` 的块 0），`used_block_ids = {2, 1}`。
3. 此时请求 C 到达，长度 300（`seq.num_blocks = 2`），且第 0 块与请求 A 完全一致（命中 `H0 -> block_id = 0`）。
   - **正确逻辑**：块 0 不在 `used_block_ids` 中，所以 `num_new_blocks` 保持为 `2`。检查 `len(free_block_ids) = 1 < 2`，`can_allocate` 返回 `-1`，拒绝准入等待空闲块。
   - **错误逻辑（删掉判断）**：命中块 0 后把 `num_new_blocks` 误减为 `1`。检查 `len(free_block_ids) = 1 >= 1`，误放行！随后进入 `allocate()`：先执行 `self.free_block_ids.remove(0)`（队列瞬间变空），接着为第 1 块调用 `self._allocate_block()` 执行 `self.free_block_ids.popleft()`，直接抛出 **`IndexError: pop from an empty deque`** 导致整个推理引擎崩溃！

{% enddetails %}

{% details 思考题 2：在 `_allocate_block()` 第 47 行中，为什么要同时判断 `self.hash_to_block_id.get(block.hash) == block_id`？若只写 `if block.hash != -1: self.hash_to_block_id.pop(block.hash, None)` 会出现什么隐蔽 Bug？ %}

设两条并发序列 S1 和 S2 在 Decode 阶段各自独立生成了完全相同的满块内容（链式哈希均为 `H`）：
1. S1 的块 #4 先填满，`hash_blocks(S1)` 执行 `hash_to_block_id[H] = 4`，`blocks[4].hash = H`。
2. 几步后 S2 的块 #7 也填满，`hash_blocks(S2)` 直接覆盖 `hash_to_block_id[H] = 7`，`blocks[7].hash = H`。注意此时 `blocks[4].hash` 依然等于 `H`。
3. S1 结束，块 #4 进入 `free_block_ids`；随后显存紧张，块 #4 被 `_allocate_block()` 弹出准备分配给新序列 S3。
4. 若第 47 行没有 `== block_id` 校验而直接 `pop(H)`，就会把**当前仍在活跃服务 S2 的块 #7 在全局索引 `hash_to_block_id` 中的入口删掉**，造成本可命中的热点前缀突然大面积 Cache Miss。

更深层地看，这也解释了为什么 vLLM V1 的 `BlockHashToBlockMap` 需要用 `_dup_ids` 显式维护一对多映射，而不是像 `nano-vllm` 那样用单值覆盖。

{% enddetails %}

{% details 思考题 3：当 `block_size = 256` 时，先后发送两条**完全相同**且长度为 512 Token 的 Prompt（刚好 2 个满块），第二次请求能命中几个 cached block？为什么？如果强行将 `can_allocate()` 第 62 行改为 `range(seq.num_blocks)` 会引发什么错误？ %}

**答案**：第二次请求只能命中 **1 个** cached block（`num_cached_tokens = 256`），而不是 2 个！

- **逐行追踪**：`seq.num_blocks = (512 + 255) // 256 = 2`。
  - 第一次请求完成后，块 0 和块 1 都已通过 `hash_blocks()` 注册进 `hash_to_block_id`。
  - 第二次相同请求进入 `can_allocate()` 时，第 62 行 `for i in range(seq.num_blocks - 1):` 即 `range(1)`，只检查 `i = 0`（块 0），**刻意跳过最后一个块（块 1）**，因此返回 `num_cached_blocks = 1`，需要重算后 256 个 Token。
- **强行改为 `range(seq.num_blocks)` 的后果**：
  - `can_allocate()` 会返回 `num_cached_blocks = 2`，于是 `scheduler.py` 第 39 行算出 `num_tokens = 512 - 2 * 256 = 0`，`seq.num_scheduled_tokens = 0`！
  - 在模型执行阶段，该序列没有任何 Token 被送入前向计算，无法产出最后一个位置的 `hidden_states` 与 `logits`，导致 `ModelRunner.prepare_prefill()` 和 `Sampler` 产生空张量或越界索引崩溃。
  - **优化思路（vLLM V1 对比）**：vLLM V1 在 `KVCacheManager.get_computed_blocks()` 中同样把最大命中长度限制在 `prompt_length - 1`（见源码注释："When all tokens hit the cache, we must recompute the last token to obtain logits"），且当 `block_size = 16` 时，重算尾块只需算 16 个 Token 而非 256 个 Token，代价低 16 倍。

{% enddetails %}

{% details 思考题 4：结合 `block_manager.py` 与 `scheduler.py`，追踪一条 Prompt 长度为 255 的序列（`block_size = 256`）在完成 Prefill 并连续 Decode 2 步期间，`len(seq)`、`num_cached_tokens`、`block_table` 以及 `block.hash` 在每一步的精确变化。 %}

设空闲块按 `[0, 1, 2, ...]` 顺序弹出：

1. **Prefill 步（初始 `len = 255`, `num_blocks = 1`）**：
   - `can_allocate(seq)`：`range(0)` 不扫描，返回 `num_cached_blocks = 0`。
   - `allocate(seq, 0)`：分配块 0，`block_table = [0]`，`num_cached_tokens = 0`，`num_scheduled_tokens = 255`。
   - GPU 完成 255 个 Token 的 Prefill，采样出第 256 个 Token $t_{255}$。
   - `postprocess()`：
     - `hash_blocks(seq)`：`start = 0 // 256 = 0`，`end = (0 + 255) // 256 = 0`，`start == end` 直接返回，块 0 保持 `hash = -1`。
     - `num_cached_tokens` 更新为 `255`；`seq.append_token(t_255)` 后 `len(seq) = 256`。
2. **Decode 第 1 步（进入时 `len = 256`, `num_cached_tokens = 255`）**：
   - `can_append(seq)`：`256 % 256 == 0 != 1`，无需新块；`may_append(seq)` 不分配，`block_table` 仍为 `[0]`。
   - GPU 计算第 256 个 Token $t_{255}$ 的 KV 并写入块 0 的最后一槽（offset 255），采样出 $t_{256}$。
   - `postprocess()`：
     - `hash_blocks(seq)`：`start = 255 // 256 = 0`，`end = (255 + 1) // 256 = 1`！**块 0 刚满，立刻计算 $H_0 = \text{xxh64}(T_0)$ 并注册 `hash_to_block_id[H_0] = 0`**！
     - `num_cached_tokens` 更新为 `256`；`seq.append_token(t_256)` 后 `len(seq) = 257`。
3. **Decode 第 2 步（进入时 `len = 257`, `num_cached_tokens = 256`）**：
   - `can_append(seq)`：`257 % 256 == 1`，需要 1 个空闲块；`may_append(seq)` 弹出块 1 追加到页表，`block_table = [0, 1]`。
   - GPU 计算 $t_{256}$ 的 KV 写入块 1 的第 0 槽，采样出 $t_{257}$。
   - `postprocess()`：`start = 256 // 256 = 1`，`end = 257 // 256 = 1`，直接返回，块 1 保持 `hash = -1`；`num_cached_tokens = 257`，`len(seq) = 258`。

可见：**`may_append` 在 `% B == 1` 时刚好早于 GPU 写入前分配新块，`hash_blocks` 在前向刚刚凑满 `k * B` 个已算 Token 时立刻发布满块哈希**，两者严丝合缝，零槽位越界、零未算先缓存。

{% enddetails %}

<div markdown="1" class="takeaway">
**核心总结**：`BlockManager` 用 120 行代码实现了现代推理引擎显存控制面的全部核心不变量——页表非连续寻址将显存碎片压缩至 $(B-1)/L$ 以下；链式 `xxhash64` 叠加 `token_ids` 比对实现了因果安全的自动前缀复用；惰性驱逐 + 逆序释放以零拷贝代价大幅延长热点前缀存活时间；延迟到 GPU 计算后的 `hash_blocks()` 统一了 Chunked Prefill 与 Decode 边界。在迈向生产级 **vLLM V1** 时，这套骨架通过侵入式双向链表（$O(1)$ 摘除）、`SHA-256` + `extra_keys` 安全隔离、`BlockHashToBlockMap` Append-Only 映射以及 `HybridKVCacheCoordinator` 异构分组，无缝扩展到了多租户、多模态与 Full/SWA/Mamba 混合架构。
</div>
