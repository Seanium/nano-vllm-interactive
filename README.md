# Nano-vLLM 源码精读与 vLLM V1 进阶指南（交互精学版）

基于 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 全部 20 个源码文件与 [vllm-project/vllm](https://github.com/vllm-project/vllm) V1 生产源码逐层对照编写的交互式学习指南。

## 在线阅读

- 交互精学版：https://seanium.github.io/nano-vllm-interactive/

## 内容特点

- **全量源码拆解**：逐行覆盖 `nano-vllm` 控制面、显存块池、调度器、多进程 IPC、Triton KV 写入、CUDA Graph 捕获、TP 算子层、Qwen3 模型与权重加载器。
- **生产级 vLLM V1 延伸**：每一章均基于 `vllm/v1/` 真实源码与设计文档，对照演进至 `EngineCore`（ZeroMQ）、Unified Chunked Prefill、`AsyncScheduler`、`HybridKVCacheCoordinator`、Piecewise CUDA Graph、`torch.compile`、Speculative Decoding、NIXL PD 分离与 DP+EP。
- **8 个交互实验室**：源码路线图、`Sequence` 状态机、`BlockManager` 与 `xxhash` 前缀缓存模拟、调度预算与抢占诊断、Triton `slot_mapping` 寻址、CUDA Graph 分桶测算、Qwen3 TP 张量切分与 `nano-vllm` vs `vLLM V1` 架构对照器。

## 章节结构

| 章节 | 核心主题 | 涉及源码 |
| --- | --- | --- |
| Part 0 | 全景地图与源码总览 | `README.md`, `example.py`, `llm.py` |
| Part 1 | 请求抽象与引擎主循环 | `config.py`, `sampling_params.py`, `sequence.py`, `llm_engine.py` |
| Part 2 | PagedAttention 显存池与前缀缓存 | `block_manager.py` vs `vllm/v1/core/block_pool.py` |
| Part 3 | Continuous Batching 调度与抢占 | `scheduler.py` vs `vllm/v1/core/sched/scheduler.py` |
| Part 4 | 多卡执行器与共享内存 IPC | `model_runner.py` vs `vllm/v1/worker/gpu/model_runner.py` |
| Part 5 | 注意力内核与 Triton KV 写入 | `layers/attention.py`, `utils/context.py` |
| Part 6 | CUDA Graph 捕获、回放与内存池 | `capture_cudagraph` vs Piecewise CUDA Graphs |
| Part 7 | TP 算子层、Qwen3 模型与权重加载 | `linear.py`, `embed_head.py`, `layernorm.py`, `rotary_embedding.py`, `activation.py`, `sampler.py`, `qwen3.py`, `loader.py` |
| Part 8 | 跃迁至生产级 vLLM V1 | `vllm/v1/` 七大生产子系统源码对照 |
| Part 9 | 基准剖析与工程扩展蓝图 | `bench.py` Roofline 剖析与 5 项代码级扩展方案 |

## 本地构建

```bash
npm install
node build.mjs
```

生成产物位于 `docs/` 目录。

## 致谢与许可

原仓库版权归 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) 与 [vLLM 社区](https://github.com/vllm-project/vllm) 所有，本仓库仅作中文源码解析与交互教学呈现，采用 MIT 许可。
