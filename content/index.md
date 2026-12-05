---
title: Nano-vLLM 源码精读与 vLLM V1 进阶指南
---

现代大语言模型推理引擎（如 vLLM V1、SGLang、TensorRT-LLM）动辄数十万行工程代码，初学者很容易迷失在分布式 RPC、多模态流水线与后端适配层中，难以看清推理加速的第一性原理。**Nano-vLLM**（[GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)）将现代 LLM 推理引擎的核心骨架完整提炼到了极简规模：核心包 `nanovllm/` 仅 **19 个 Python 文件、1,385 行代码**（计入根目录 `example.py` 与 `bench.py` 全仓共 **21 个 `.py` 文件、1,450 行**），却完整实现了 **Continuous Batching、PagedAttention、自动前缀缓存（Prefix Caching）、Triton KV 写入内核、CUDA Graph 静态图回放、`torch.compile` 算子融合与张量并行（TP）**，并在单卡离线吞吐基准上达到与生产级 vLLM 相当甚至略胜一筹的实测表现。

本交互式指南以 **“第一性原理 → Nano-vLLM 逐行源码 → vLLM V1 生产级源码演进”** 为主线，带你先在 1,400 行可读代码中彻底打通控制面、显存池、执行器、注意力内核与并行算子，再逐模块映射到 `vllm/v1/` 真实生产实现。

<div class="guide-hero-grid">
<div markdown="1" class="guide-card">
<div class="guide-card-title">1,385 行核心源码全景</div>

覆盖 `nanovllm/` 全部 19 个模块与 2 个入口脚本，每一行调度逻辑、张量形状、Triton 内核与 TP 权重分片均有源码级拆解。
</div>
<div markdown="1" class="guide-card">
<div class="guide-card-title">1,434.13 tok/s 实测吞吐</div>

RTX 4070 Laptop（8GB）运行 Qwen3-0.6B、256 并发请求（输出 133,966 tokens），实测耗时 **93.41s**，对比 vLLM（98.37s / 1,361.84 tok/s）。
</div>
<div markdown="1" class="guide-card">
<div class="guide-card-title">完整优化栈无阉割</div>

Prefix Caching（链式 `xxhash`）、PagedAttention、FlashAttention Varlen/KV-Cache、CUDA Graph 内存池复用、SharedMemory TP 协同一个不落。
</div>
<div markdown="1" class="guide-card">
<div class="guide-card-title">直通 vLLM V1 生产架构</div>

每一章均对照 `vllm/v1/` 真实源码：`EngineCore`、`BlockPool`、统一 Token 预算 `Scheduler`、`AsyncScheduler`、`GPUModelRunner` 与 `CudaGraphManager`。
</div>
</div>

<div class="interactive-widget" data-widget="nv-roadmap"></div>

## <span class="step-badge">Step 1</span> 为什么 1,385 行代码能追平生产级 vLLM？

在朴素的 PyTorch `model.generate()` 实现中，GPU 算力与显存带宽通常被四类系统瓶颈严重浪费：

1. **静态批处理空泡（Static Batching Bubble）**：同批次内所有请求必须等待最长序列完成才能释放显存槽位，早结束的请求持续占用 HBM 与计算资源。
2. **连续 KV Cache 显存碎片**：按 `max_model_len` 预分配连续显存会导致严重的内部碎片，限制最大并发批大小（Batch Size），进而压低 Decode 阶段的算术强度（Arithmetic Intensity）。
3. **重复前缀冗余计算**：多轮对话与共享 System Prompt 反复对完全相同的 token 前缀执行 Prefill，浪费矩阵乘（GEMM）算力。
4. **Decode 阶段的 CPU 发射瓶颈（Kernel Launch Overhead）**：Decode 每步每条请求仅计算 1 个新 token，单次矩阵向量乘（GEMV）在 GPU 上仅耗时数微秒，若由 Python 逐算子提交 CUDA Kernel，CPU 侧调度与发射耗时将直接主导端到端延迟。

Nano-vLLM 精准切除了生产框架中面向多模态、LoRA、在线 HTTP 网关与异构硬件的适配层，**完整保留了击穿上述四大瓶颈的 6 项核心机制**。`upstream/README.md` 与 `upstream/bench.py` 记录了在 **RTX 4070 Laptop (8GB) + Qwen3-0.6B** 上的实测基准（256 条请求，输入长度均匀随机采样自 $[100, 1024]$，输出长度随机采样自 $[100, 1024]$，开启 `ignore_eos=True` 以确保两引擎生成完全一致的 133,966 个输出 token）：

| 推理引擎 | 模型与硬件 | 总输出 Tokens | 总耗时 (s) | 吞吐量 (tokens/s) | 相对变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| **vLLM** | Qwen3-0.6B / RTX 4070 Laptop 8GB | 133,966 | 98.37 | 1,361.84 | 基准 |
| **Nano-vLLM** | Qwen3-0.6B / RTX 4070 Laptop 8GB | 133,966 | **93.41** | **1,434.13** | **+5.31%** |

<div markdown="1" class="formula-card">
**系统吞吐模型：为什么极简引擎在单卡离线场景甚至略快？**

将单步迭代（iteration）的墙钟耗时拆解为控制面、进程通信、内核发射与 GPU 计算四部分：

$$T_{\text{step}} = T_{\text{sched}} + T_{\text{ipc}} + T_{\text{launch}} + T_{\text{gpu}}$$

对于参数量仅 0.6B 的轻量模型，单步 Decode 的 $T_{\text{gpu}}$ 极短（亚毫秒级）。当双方均开启 **CUDA Graph**（大幅压缩 $T_{\text{launch}}$）并使用相同的 **FlashAttention** 内核（$T_{\text{gpu}}$ 基本持平）时，Nano-vLLM 在 `TP=1` 下采用单进程同步调用（$T_{\text{ipc}} = 0$）且无 ZMQ 序列化与复杂采样管线开销，使得 $T_{\text{sched}} + T_{\text{ipc}}$ 显著小于多进程常驻的 vLLM，从而在单卡离线吞吐测试中取得了约 **5.3%** 的领先。

但需明确工程边界：当模型扩大到 70B/405B、进入在线流式服务（Online Serving）或需要支持 Chunked Prefill、结构化输出与异步调度时，vLLM V1 的多进程隔离与异步管线就成为决定尾延迟（TTFT / TPOT P99）的关键——这正是本书第 8 章深入对比的主题。
</div>

## <span class="step-badge">Step 2</span> 端到端数据流全景：从 `LLM.generate()` 到下一个 Token

Nano-vLLM 的所有运行期行为都收敛在一个清晰的同步事件循环中。下面这张架构图严格对应 `nanovllm/` 中的真实类与方法调用链，展示了从用户传入 Prompt 到输出最终文本的完整控制流与数据流：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  用户入口层  nanovllm/llm.py: class LLM(LLMEngine)                           │
│  outputs = llm.generate(prompts, sampling_params, use_tqdm=True)             │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ 1. tokenize (若为 str) → 构造 Sequence
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  控制面引擎  nanovllm/engine/llm_engine.py: LLMEngine                        │
│  while not self.is_finished():                                               │
│      seqs, is_prefill = self.scheduler.schedule()                            │
│      token_ids        = self.model_runner.call("run", seqs, is_prefill)      │
│      self.scheduler.postprocess(seqs, token_ids, is_prefill)                 │
└──────────────────┬───────────────────────────────────┬───────────────────────┘
                   │ 2. Prefill优先 / Decode抢占       │ 4. Rank 0 主控调用
                   ▼                                   │    (TP>1 经 SharedMemory
┌──────────────────────────────────────────┐           │     + mp.Event 广播)
│  调度器  engine/scheduler.py: Scheduler  │           ▼
│  waiting deque ──▶ running deque         │  ┌────────────────────────────────┐
│       │ (can_allocate / can_append)      │  │ 执行器 engine/model_runner.py  │
│       ▼                                  │  │ ModelRunner.run(seqs, ...)     │
│  显存池  engine/block_manager.py         │  │  ├─ prepare_prefill / decode   │
│  BlockManager (256-tok 物理块 + xxhash   │  │  │  (构造 cu_seqlens /         │
│  链式哈希表 + ref_count 引用计数)        │  │  │   slot_mapping / block_table│
└──────────────────────────────────────────┘  │  ├─ set_context(...) 全局上下文│
                                              │  └─ run_model(...)             │
                   ┌──────────────────────────┘     ├─ Prefill/Eager: 直接前向 │
                   │ 5. 进入模型前向                └─ Decode+Graph: 回放静态图│
                   ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  模型与算子层  models/qwen3.py: Qwen3ForCausalLM                             │
│  VocabParallelEmbedding                                                      │
│   └─ N × Qwen3DecoderLayer:                                                  │
│       ├─ RMSNorm (@torch.compile)                                            │
│       ├─ QKVParallelLinear ──▶ QK-RMSNorm ──▶ RotaryEmbedding (RoPE)         │
│       ├─ Attention (layers/attention.py):                                    │
│       │    ├─ Triton store_kvcache_kernel (按 slot_mapping 散列写入 KV 池)   │
│       │    ├─ Prefill: flash_attn_varlen_func (变长打平，免 Padding)         │
│       │    └─ Decode : flash_attn_with_kvcache (查 block_tables 页表读取)    │
│       ├─ RowParallelLinear (TP>1 执行 dist.all_reduce)                       │
│       └─ MergedColumnParallelLinear ──▶ SiluAndMul ──▶ RowParallelLinear     │
│   └─ ParallelLMHead (仅对每序列最后一个 token 计算 logits，减少显存峰值)      │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ 6. 仅 Rank 0 执行采样
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  采样与回写  layers/sampler.py: Sampler (Gumbel-Max: logits/T + Exp(1) 噪声) │
│  ──▶ 返回 token_ids ──▶ Scheduler.postprocess() 追加 token、检测 EOS/max_tok │
│  ──▶ 已完成序列释放 BlockManager 引用计数 ──▶ LLMEngine 解码并返回结果       │
└──────────────────────────────────────────────────────────────────────────────┘
```

<div markdown="1" class="intuition-box">
**架构设计的关键收敛点**：请留意图中两条极易被忽略、但对性能至关重要的数据通道：
1. **隐式全局上下文 `utils/context.py`**：`ModelRunner` 并不把 `cu_seqlens_q`、`slot_mapping`、`block_tables` 沿着 `Qwen3Model -> Qwen3DecoderLayer -> Qwen3Attention -> Attention` 逐层作为函数参数透传，而是在前向开始前通过 `set_context(...)` 写入模块级 `_CONTEXT`，让深埋在每一层里的 `Attention.forward` 直接通过 `get_context()` 读取，前向结束后 `reset_context()` 清空。这使得模型代码保持与 HuggingFace 几乎一致的极简签名。
2. **控制面与数据面职责严格隔离**：`Scheduler` 与 `BlockManager` **永远只操作整型 `block_id` 列表与 `xxhash` 整数**，完全不碰任何 PyTorch GPU Tensor；真正的大块连续显存张量 `kv_cache` 只在 `ModelRunner.allocate_kv_cache()` 中按 `torch.cuda.mem_get_info()` 一次性静态申请，并把各层切片指针直接绑定到每个 `Attention` 模块的 `k_cache` / `v_cache` 属性上。
</div>

## <span class="step-badge">Step 3</span> 全仓库逐文件清单与 vLLM V1 生产模块对照

为了让你在阅读任意一章时都能随时定位“当前代码处于整座引擎的哪一块砖”，下表按**实测行数**完整收录了 Nano-vLLM 仓库中的全部 **21 个 Python 文件**（`nanovllm/` 核心包 19 个文件共 1,385 行，剔除 2 行导出入口 `__init__.py` 后为 18 个核心源码文件；加上根目录 `example.py` 与 `bench.py` 共计 1,450 行），并标明每个模块在生产级 **vLLM V1** 中的精确对应路径与本书精读章节。

### 一、入口脚本与全局配置（6 个文件 · 108 行）

| 文件路径 | 行数 | 核心类 / 函数与职责 | vLLM V1 生产级对应模块 | 精读章节 |
| --- | ---: | --- | --- | --- |
| `example.py` | 33 | 最小离线推理示例：Chat Template 构造与 `LLM.generate()` 调用 | `examples/offline_inference/` | 本章（Part 0） |
| `bench.py` | 32 | 吞吐基准测试：256 请求随机长度、`ignore_eos=True`、预热与计时 | `benchmarks/benchmark_throughput.py` | [Part 9: 基准剖析与扩展](benchmark-extending/) |
| `nanovllm/__init__.py` | 2 | 包顶层导出 `LLM` 与 `SamplingParams` | `vllm/__init__.py` | 本章（Part 0） |
| `nanovllm/llm.py` | 5 | 极简门面 `class LLM(LLMEngine): pass` | `vllm/entrypoints/llm.py`（`LLM`） | 本章（Part 0） |
| `nanovllm/config.py` | 25 | `@dataclass Config`：批上限、显存利用率、TP 大小、`kvcache_block_size` 校验 | `vllm/config.py`（`VllmConfig` 全局配置树） | [Part 1: Sequence 与引擎](sequence-and-engine/) |
| `nanovllm/sampling_params.py` | 11 | `@dataclass SamplingParams`：`temperature`、`max_tokens`、`ignore_eos` | `vllm/sampling_params.py`（支持 Top-p/k、惩罚项等） | [Part 1: Sequence 与引擎](sequence-and-engine/) |

### 二、引擎控制、显存池与执行器（5 个文件 · 642 行）

| 文件路径 | 行数 | 核心类 / 函数与职责 | vLLM V1 生产级对应模块 | 精读章节 |
| --- | ---: | --- | --- | --- |
| `nanovllm/engine/sequence.py` | 83 | `SequenceStatus`、`Sequence`：单请求生命周期、分块视图与 `pickle` 精简序列化 | `vllm/v1/request.py`（`Request`、`RequestStatus`） | [Part 1: Sequence 与引擎](sequence-and-engine/) |
| `nanovllm/engine/llm_engine.py` | 90 | `LLMEngine`：TP 子进程拉起、`add_request`、`step`、`generate` 主循环 | `vllm/v1/engine/llm_engine.py`、`vllm/v1/engine/core.py`（`EngineCore`） | [Part 1: Sequence 与引擎](sequence-and-engine/) |
| `nanovllm/engine/block_manager.py` | 120 | `Block`、`BlockManager`：物理块空闲队列、链式 `xxhash` 自动前缀缓存、引用计数 | `vllm/v1/core/kv_cache_manager.py`（`KVCacheManager`）、`vllm/v1/core/block_pool.py`（`BlockPool`） | [Part 2: BlockManager 与前缀缓存](block-manager-prefix-cache/) |
| `nanovllm/engine/scheduler.py` | 92 | `Scheduler`：Prefill 优先调度、Token/Seq 预算控制、Decode 尾部抢占（Preemption） | `vllm/v1/core/sched/scheduler.py`（`Scheduler`）、`async_scheduler.py`（`AsyncScheduler`） | [Part 3: Continuous Batching 调度](scheduler-batching/) |
| `nanovllm/engine/model_runner.py` | 257 | `ModelRunner`：SharedMemory IPC、`nccl` 初始化、显存探测与 KV 池分配、CUDA Graph 捕获与回放 | `vllm/v1/executor/multiproc_executor.py`、`vllm/v1/worker/gpu_worker.py`、`vllm/v1/worker/gpu/model_runner.py`、`cudagraph_utils.py` | [Part 4: ModelRunner 与 IPC](model-runner-ipc/) & [Part 6: CUDA Graph](cuda-graph-capture/) |

### 三、算子内核、模型实现与工具模块（10 个文件 · 700 行）

| 文件路径 | 行数 | 核心类 / 函数与职责 | vLLM V1 生产级对应模块 | 精读章节 |
| --- | ---: | --- | --- | --- |
| `nanovllm/utils/context.py` | 27 | `Context`、`get_context` / `set_context` / `reset_context` 全局前向元数据 | `vllm/v1/attention/backend.py`（`CommonAttentionMetadata`、`AttentionMetadata`） | [Part 5: Attention 与 Triton KV](attention-triton-kv/) |
| `nanovllm/layers/attention.py` | 75 | `store_kvcache_kernel`（Triton）、`store_kvcache`、`Attention`（FlashAttn Varlen/KV） | `vllm/v1/attention/backend.py`、`vllm/v1/attention/backends/`（FA3/FlashInfer） | [Part 5: Attention 与 Triton KV](attention-triton-kv/) |
| `nanovllm/layers/sampler.py` | 12 | `Sampler`：`@torch.compile` Gumbel-Max 温度采样 | `vllm/v1/worker/gpu/sample/sampler.py`（`Sampler`） | [Part 5: Attention 与 Triton KV](attention-triton-kv/) |
| `nanovllm/layers/linear.py` | 156 | `LinearBase`、`ReplicatedLinear`、`ColumnParallelLinear`、`MergedColumnParallelLinear`、`QKVParallelLinear`、`RowParallelLinear` | `vllm/model_executor/layers/linear.py`（含 FP8/AWQ/GPTQ 量化后端） | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |
| `nanovllm/layers/embed_head.py` | 66 | `VocabParallelEmbedding`（词表切分 + AllReduce）、`ParallelLMHead`（Prefill 末位 gather） | `vllm/model_executor/layers/vocab_parallel_embedding.py` | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |
| `nanovllm/layers/layernorm.py` | 50 | `RMSNorm`：`@torch.compile` 融合残差加法与 RMS 归一化（FP32 累乘保精度） | `vllm/model_executor/layers/layernorm.py`（CUDA/Triton 融合内核） | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |
| `nanovllm/layers/activation.py` | 11 | `SiluAndMul`：`@torch.compile` SwiGLU 门控激活（`chunk(2, -1)`） | `vllm/model_executor/layers/activation.py` | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |
| `nanovllm/layers/rotary_embedding.py` | 59 | `apply_rotary_emb`、`RotaryEmbedding`、`get_rope`（`@lru_cache(1)` 复用 cos/sin 表） | `vllm/model_executor/layers/rotary_embedding/` | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |
| `nanovllm/models/qwen3.py` | 216 | `Qwen3Attention`、`Qwen3MLP`、`Qwen3DecoderLayer`、`Qwen3Model`、`Qwen3ForCausalLM` + `packed_modules_mapping` | `vllm/model_executor/models/qwen3.py`（统一 `vllm_config` 构造） | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |
| `nanovllm/utils/loader.py` | 28 | `default_weight_loader`、`load_model`：读取 `*.safetensors`，通过 `packed_modules_mapping` 路由权重分片 | `vllm/model_executor/model_loader/`（Safetensors/Sharded/RunAI Streamer） | [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) |

> **总计校验**：入口与配置（108 行）+ 引擎与执行器（642 行）+ 算子模型与工具（700 行）= **1,450 行**（21 个 Python 文件）。除去根目录的 `example.py`（33 行）与 `bench.py`（32 行），整个可安装推理引擎包 `nanovllm/` 精确为 **1,385 行**。

## <span class="step-badge">Step 4</span> 入口源码走读：`example.py`、`bench.py` 与 5 行 `llm.py`

理解一个代码库最好的起点，是看清它如何对外暴露 API，以及第一行调用如何触发底层状态机。先看 `nanovllm/__init__.py` 与 `nanovllm/llm.py`：

```python
# nanovllm/__init__.py (2 lines)
from nanovllm.llm import LLM
from nanovllm.sampling_params import SamplingParams
```

```python
# nanovllm/llm.py (5 lines)
from nanovllm.engine.llm_engine import LLMEngine


class LLM(LLMEngine):
    pass
```

`LLM` 类本体甚至只有一句 `pass`——它直接继承了 `LLMEngine` 的全部方法。为什么 Nano-vLLM 敢如此精简，而生产级 vLLM 却把 `LLM`、`LLMEngine`、`AsyncLLM`、`EngineCore` 拆成数千行分层结构？先看完调用侧 `example.py` 与 `bench.py` 的真实细节，我们再来做架构级对照。

### 1. 最小调用流：`example.py`（33 行）

```python
# example.py
import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")
```

请留意其中 **4 处隐含的工程设计**：

- **关键字参数自动路由到 `Config`**：`LLM(path, enforce_eager=True, tensor_parallel_size=1)` 实际执行 `LLMEngine.__init__(self, model, **kwargs)`，内部通过 `fields(Config)` 过滤出合法配置字段构造 `Config` 实例（见 `nanovllm/engine/llm_engine.py:18-20`），同时校验 `kvcache_block_size % 256 == 0` 与 `1 <= tensor_parallel_size <= 8`。
- **为何示例开启 `enforce_eager=True`**：关闭 CUDA Graph 捕获可跳过针对多种 Batch Size 的预热与录图（数秒耗时），让两条短提示词的演示脚本快速冷启动；但在吞吐压测中必须设为 `False`。
- **为何 `temperature=0.6` 而非 `0.0`**：查看 `nanovllm/sampling_params.py:11`，`SamplingParams.__post_init__` 显式断言 `assert self.temperature > 1e-10, "greedy sampling is not permitted"`。这是因为 `Sampler` 通过 `logits.div_(temperatures)` 实现温度缩放，若传入 `0` 会触发除零产生 `NaN/Inf`。
- **返回值结构与 vLLM 的微小差异**：`LLMEngine.generate()` 返回 `list[dict]`（每项包含 `"text"` 与 `"token_ids"`，见 `llm_engine.py:89`），而非 vLLM 的 `RequestOutput` 对象（`output.outputs[0].text`）。

### 2. 吞吐压测的工程严谨性：`bench.py`（32 行）

```python
# bench.py (核心片段, lines 8-28)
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

这段 32 行压测脚本藏着 4 个教科书级的基准测试要点：
1. **`enforce_eager=False`**：激活 `ModelRunner.capture_cudagraph()`，将 Decode 阶段的小算子序列固化为 CUDA Graph。
2. **正式计时前的 Warmup 调用（第 22 行）**：`llm.generate(["Benchmark: "], SamplingParams())` 强制触发 `@torch.compile`（`RMSNorm`、`SiluAndMul`、`Sampler`）与 Triton `store_kvcache_kernel` 的 JIT 编译和 CUDA 上下文初始化，防止冷启动编译耗时污染吞吐统计。
3. **直接传入随机 `prompt_token_ids` 与 `ignore_eos=True`**：既绕过 Tokenizer CPU 编码差异，也避免了随机 token 序列提前命中 EOS 导致两个引擎生成总长度不一致——确保 `total_tokens = sum(sp.max_tokens)` 严格等于 `133,966`。
4. **第 19-20 行注释揭示的接口差异**：Nano-vLLM 的 `LLMEngine.add_request` 原生接受 `str | list[int]`，因此可以直接把 `list[list[int]]` 传给 `llm.generate()`；而切换到 vLLM 对比时，需要包装为 `dict(prompt_token_ids=p)`。

### 3. 主循环入口速览：`LLMEngine.step()` 与 `generate()`

`LLM` 直接复用 `LLMEngine` 的调度-执行主循环（`nanovllm/engine/llm_engine.py:49-90`），仅用 40 行就把批量提交、吞吐实时统计与结果重排串联起来：

```python
# nanovllm/engine/llm_engine.py (lines 49-55 & 73-90)
def step(self):
    seqs, is_prefill = self.scheduler.schedule()
    num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
    token_ids = self.model_runner.call("run", seqs, is_prefill)
    self.scheduler.postprocess(seqs, token_ids, is_prefill)
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    return outputs, num_tokens
```

注意三个精炼的工程细节：
- **符号位复用区分阶段**：`num_tokens` 用正值表示本步 Prefill 实际计算的未命中前缀 token 总数（`seq.num_scheduled_tokens`），用负值 `-len(seqs)` 表示 Decode 阶段并发生成的 token 数；外层 `generate()` 仅凭 `if num_tokens > 0:` 即可分别刷新进度条上的 `Prefill tok/s` 与 `Decode tok/s`。
- **乱序完成、按 `seq_id` 有序返回**：Continuous Batching 下短请求会早于长请求完成，因此 `generate()` 先以 `outputs[seq_id] = token_ids` 暂存，循环结束后通过 `[outputs[seq_id] for seq_id in sorted(outputs.keys())]` 恢复与输入 `prompts` 严格对齐的顺序再做 Detokenize。
- **确定性资源回收**：`LLMEngine.__init__` 注册了 `atexit.register(self.exit)`，进程退出时向所有 TP 子进程广播 `"exit"` 信号并 `join()`，防止共享内存段（`SharedMemory`）与 NCCL 进程组泄漏。

### 4. vLLM V1 生产级延伸对比：为什么生产引擎绝不能只有 5 行 `LLM`？

在 `upstream-vllm/docs/design/arch_overview.md` 中，vLLM V1 将 Nano-vLLM 塞在单进程 `LLMEngine` 里的功能彻底拆解为**四类松耦合进程**，并围绕全局 `VllmConfig` 建立了统一的类层次体系：

<div class="compare-grid">
<div markdown="1" class="compare-card">
**Nano-vLLM 极简进程与入口架构**

- **入口门面**：`class LLM(LLMEngine): pass`，仅支持同步离线批处理（Offline Batch Inference），无 HTTP/流式异步 API。
- **进程拓扑**：主进程同时承担 Tokenization、`Scheduler`、`BlockManager` 与 **Rank 0 `ModelRunner`**；当 `TP > 1` 时通过 `mp.get_context("spawn")` 拉起 `TP - 1` 个子进程运行 Rank $1\dots \text{TP}-1$ 的 `ModelRunner`。
- **进程总数**：严格等于 $\text{TP}$（单卡即 1 进程，4 卡即 4 进程）。
- **配置传递**：扁平的 10 字段 `Config` dataclass；仅支持单个硬编码模型类 `Qwen3ForCausalLM`。
</div>
<div markdown="1" class="compare-card">
**vLLM V1 生产级多进程架构（`arch_overview.md`）**

- **入口双轨**：离线通过 `vllm/entrypoints/llm.py`（`LLM`）+ `vllm/v1/engine/llm_engine.py`（`LLMEngine`）；在线服务通过 `vllm serve` 与 `vllm/v1/engine/async_llm.py`（`AsyncLLM`）。
- **四类独立进程**：
  1. **API Server**（$A$ 个，默认等于 $\text{DP}$）：处理 HTTP、Tokenization 与多线程多模态加载（`VLLM_MEDIA_LOADING_THREAD_COUNT`），通过 ZMQ 与所有 EngineCore 多对多互联。
  2. **Engine Core**（$\text{DP}$ 个，`vllm/v1/engine/core.py` 的 `EngineCore` / `EngineCoreProc`）：运行独立忙循环，专职 `Scheduler`（无分离 Prefill/Decode 的统一 Token 预算调度）与 `KVCacheManager`；外部经 `core_client.py` 的 `InprocClient` / `SyncMPClient` / `AsyncMPClient` 交互。
  3. **GPU Worker**（$N = \text{DP} \times \text{PP} \times \text{TP}$ 个，`multiproc_executor.py` + `gpu_worker.py`）：每张 GPU 独占一进程，内置 `GPUModelRunner` 管理权重、显存与 CUDA Graph。
  4. **DP Coordinator**（仅 $\text{DP} > 1$ 时 1 个，`coordinator.py`）：负责跨 DP 负载均衡与 MoE 同步前向。
- **进程总数公式**：$\text{Total} = A + \text{DP} + N + \mathbb{I}[\text{DP} > 1]$（如 `vllm serve -tp=4` 共 **6 进程**；`vllm serve -tp=2 -dp=4` 共 **17 进程**）。
</div>
</div>

此外，`arch_overview.md` 强调了 vLLM 生产级类层次的**三项核心设计原则**，它们直接回答了“当支持 50+ 模型家族和 405B 超大模型时，Nano-vLLM 的哪些简化会遇到天花板”：

1. **单一全局状态树 `VllmConfig`**：所有层级组件（Engine、Worker、ModelRunner、Model）统一接收同一个 `VllmConfig` 对象，新增底层优化配置项无需改动中间层构造函数签名。
2. **统一模型构造函数签名**：所有模型强制使用关键字参数 `def __init__(self, *, vllm_config: VllmConfig, prefix: str = "")`，使 `GPUModelRunner` 无需针对不同架构编写特判逻辑，同时便于将 Vision Encoder 与 Language Model 组合成多模态模型。
3. **初始化期即分片与量化（Sharding & Quantization at Initialization）**：以 405B 模型（FP16 权重约 810 GB）部署在 16 张 80 GB H100 为例，单卡理想仅需承载 ~50 GB；如果先完整实例化再切分，每张卡都会立即 OOM。Nano-vLLM 在这一点上与 vLLM 保持了一致的设计哲学——它的 `ColumnParallelLinear`、`RowParallelLinear` 等层在 `__init__` 时就已经按 `tp_size` 仅申请本卡分片张量，并在 `load_model` 时按 `weight_loader` 切片拷入。

## <span class="step-badge">Step 5</span> 推荐阅读路线与开篇自检

本书后续 9 章按照**自顶向下（控制面 → 显存池 → 调度器 → 执行器 → GPU 内核 → 并行算子 → 生产演进）**的顺序编排，你可以按目标选择对应路线：

- **完整源码通关路线（推荐）**：依次阅读 [Part 1: Sequence 与引擎](sequence-and-engine/) → [Part 2: BlockManager 与前缀缓存](block-manager-prefix-cache/) → [Part 3: Continuous Batching 调度](scheduler-batching/) → [Part 4: ModelRunner 与 IPC](model-runner-ipc/) → [Part 5: Attention 与 Triton KV](attention-triton-kv/) → [Part 6: CUDA Graph 捕获与回放](cuda-graph-capture/) → [Part 7: TP 算子层与 Qwen3](tp-layers-loader/) → [Part 8: 跃迁至 vLLM V1](vllm-v1-production/) → [Part 9: 基准剖析与扩展蓝图](benchmark-extending/)。
- **聚焦调度与显存系统**：精读 [Part 2](block-manager-prefix-cache/) + [Part 3](scheduler-batching/) + [Part 8](vllm-v1-production/)，吃透 PagedAttention、链式前缀缓存、抢占恢复与 vLLM V1 统一 Chunked Prefill / Async Scheduler。
- **聚焦 GPU 执行与内核优化**：精读 [Part 4](model-runner-ipc/) + [Part 5](attention-triton-kv/) + [Part 6](cuda-graph-capture/) + [Part 7](tp-layers-loader/)，打通显存探测公式、Triton KV 散列写、FlashAttention、CUDA Graph 内存池复用与张量并行 AllReduce 通信。

{% details 思考题 1：观察 `bench.py` 中的三项配置（`enforce_eager=False`、第 22 行预热调用、`ignore_eos=True`），如果分别移除它们，测试结果会失真在哪里？ %}
1. **移除 `enforce_eager=False`（改为 `True`）**：关闭 CUDA Graph 后，Qwen3-0.6B 在 Decode 阶段每生成一个 token 都要由 Python 逐层发射上百个极小的 CUDA Kernel，CPU 侧 kernel-launch 延迟将成为主导瓶颈，吞吐量会断崖式下跌。
2. **移除第 22 行 `llm.generate(["Benchmark: "], SamplingParams())`**：计时区间将混入首次执行 `@torch.compile`（Inductor 编译 `RMSNorm`、`SiluAndMul`、`Sampler`）与 Triton 编译 `store_kvcache_kernel` 的一次性冷启动开销，严重拉低短压测测得的稳态吞吐。
3. **移除 `ignore_eos=True`**：由于压测输入是随机整数序列，模型极可能在生成少量 token 后提前采样出 EOS，且两个引擎因随机数实现差异提前终止的步数不同，导致总生成 token 数不一致，同时让 `sum(sp.max_tokens)` 计算出的分子虚高，吞吐对比失去公平性。
{% enddetails %}

{% details 思考题 2：在 4 卡机器上部署单副本 TP=4 服务时，Nano-vLLM 启动几个进程？vLLM V1 的 `vllm serve -tp=4` 启动几个进程？vLLM V1 为什么要额外拆分出 API Server 与 EngineCore 进程？ %}
- **Nano-vLLM**：共 **4 个进程**。主进程同时负责分词、调度、显存块管理与 Rank 0 模型推理；额外 `spawn` 出 3 个子进程运行 Rank 1、2、3 的 `ModelRunner`。
- **vLLM V1（`vllm serve -tp=4`）**：按 `arch_overview.md` 的公式 $\text{Total} = A + \text{DP} + N + \mathbb{I}[\text{DP} > 1]$，其中 $A=1$（API Server）、$\text{DP}=1$（EngineCore）、$N=1 \times 1 \times 4=4$（GPU Worker），共 **6 个进程**。
- **拆分原因**：在线服务场景下，HTTP 解析、Tokenizer 编码解码、多模态图片/视频预处理以及 SSE 流式输出都是 CPU 密集型任务。若与调度器和 GPU 发射混在同一 Python 进程中，GIL 争用与 CPU 抖动会直接拖慢 `EngineCore` 的调度忙循环，在 GPU 计算间隙制造大量空泡（GPU Bubble）。将 API Server 剥离为独立进程并通过 ZMQ 异步通信，才能让 `EngineCore` 持续以最低延迟向 GPU Worker 喂送批次。
{% enddetails %}

<div markdown="1" class="takeaway">
**Part 0 核心收获**：Nano-vLLM 用 **1,385 行核心代码（全仓 21 文件 1,450 行）** 构建了一个零删减核心算法的现代 LLM 推理引擎。记住全链路的主干节奏——**`LLMEngine.step()` 驱动 `Scheduler` 与 `BlockManager` 决定“算什么与存哪里”，`ModelRunner` 通过 `set_context` + CUDA Graph 驱动 `Qwen3ForCausalLM` 与 Triton/FlashAttention 完成 GPU 计算，最后 `Sampler` 产出新 token 回写状态**。接下来，我们正式进入 [Part 1: Sequence、Config 与 LLMEngine](sequence-and-engine/)，从第一行控制面代码开始逐行精读。
</div>
