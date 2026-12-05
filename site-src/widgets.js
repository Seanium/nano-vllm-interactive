// Interactive Source-Code Simulators for Nano-vLLM & vLLM V1
(function () {
  const REGISTRY = {
    'nv-roadmap'(el) {
      const TRACKS = [
        { k: 'all', t: '全部 9 章' },
        { k: 'ctrl', t: '控制面 & 显存调度' },
        { k: 'exec', t: '执行器 & 内核 & CUDA Graph' },
        { k: 'model', t: 'TP 模型层 & vLLM V1 演进' }
      ];
      const MODS = [
        { tr: 'ctrl', u: 'sequence-and-engine/', n: 'Part 1 · Sequence 与 LLMEngine', d: 'sequence.py、llm_engine.py、config.py 与多进程驱动主循环' },
        { tr: 'ctrl', u: 'block-manager-prefix-cache/', n: 'Part 2 · BlockManager 与 Prefix Cache', d: 'block_manager.py 物理块池、引用计数与 xxhash 链式前缀复用' },
        { tr: 'ctrl', u: 'scheduler-batching/', n: 'Part 3 · Continuous Batching 调度', d: 'scheduler.py Prefill 优先准入、Token 预算与 LIFO 抢占恢复' },
        { tr: 'exec', u: 'model-runner-ipc/', n: 'Part 4 · ModelRunner 与共享内存 IPC', d: 'model_runner.py 零拷贝 SharedMemory 同步与 KV 显存自动探测' },
        { tr: 'exec', u: 'attention-triton-kv/', n: 'Part 5 · Attention 与 Triton KV 写入', d: 'attention.py store_kvcache_kernel、slot_mapping 与 FlashAttention' },
        { tr: 'exec', u: 'cuda-graph-capture/', n: 'Part 6 · CUDA Graph 捕获与回放', d: 'capture_cudagraph 静态池复用与 Decode 阶段零发射开销' },
        { tr: 'model', u: 'tp-layers-loader/', n: 'Part 7 · TP 算子层与 Qwen3 模型', d: 'linear.py、embed_head.py、qwen3.py、loader.py 切分与权重打包' },
        { tr: 'model', u: 'vllm-v1-production/', n: 'Part 8 · 跃迁至生产级 vLLM V1', d: 'Chunked Prefill、Async Scheduler、Hybrid KV 与 Speculative Decoding' },
        { tr: 'model', u: 'benchmark-extending/', n: 'Part 9 · 基准剖析与工程扩展', d: 'bench.py 性能拆解与扩展 Chunked Prefill / Top-p / FP8 的蓝图' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互源码地图 · 按推理引擎层次浏览 Nano-vLLM 全部 20 个文件</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.86rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.78rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'nv-seq-lifecycle'(el) {
      const BS = 256;
      const STATES = [
        { st: 'WAITING', toks: 540, cached: 0, blocks: [], note: '新请求入队 waiting：尚未分配物理块，num_blocks = ceil(540/256) = 3。' },
        { st: 'RUNNING (Prefill 命中 2 块)', toks: 540, cached: 512, blocks: [12, 19, 31], note: 'BlockManager.allocate() 前 2 块前缀哈希命中 (num_cached_tokens=512)，仅计算最后 28 个未缓存 token！' },
        { st: 'RUNNING (Decode +1)', toks: 541, cached: 540, blocks: [12, 19, 31], note: 'Prefill 结束采样出第 1 个新 token，仍在 block 31 内 (541 % 256 != 1)，无需分配新块。' },
        { st: 'PREEMPTED → WAITING', toks: 769, cached: 0, blocks: [], note: '当第 769 个 token 跨块且空闲块不足时，Scheduler.preempt() 释放全部 block_table，重置 num_cached_tokens=0 并塞回 waiting 队首！' },
        { st: 'FINISHED', toks: 812, cached: 811, blocks: [], note: '命中 eos 或达到 max_tokens，deallocate() 递减 ref_count（不清空哈希表，留作后续前缀缓存！）。' }
      ];
      let idx = 0;
      function render() {
        const s = STATES[idx];
        const numBlocks = Math.ceil(s.toks / BS);
        const lastToks = s.toks - (numBlocks - 1) * BS;
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互状态机 · Sequence 生命周期与块属性（block_size = 256）</div>
            <div class="w-btn-group">
              ${STATES.map((_, i) => `<button type="button" class="w-btn ${i === idx ? 'active' : ''}" data-i="${i}">阶段 ${i + 1}</button>`).join('')}
            </div>
          </div>
          <div class="w-kpis" style="margin-bottom:0.6rem;">
            <div class="w-kpi"><div class="w-kpi-label">SequenceStatus</div><div class="w-kpi-val" style="font-size:0.86rem;color:var(--primary)">${s.st}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">num_tokens / cached</div><div class="w-kpi-val">${s.toks} / ${s.cached}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">num_blocks / last_blk</div><div class="w-kpi-val">${numBlocks} / ${lastToks}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">block_table</div><div class="w-kpi-val" style="font-size:0.88rem;">[${s.blocks.join(', ')}]</div></div>
          </div>
          <div style="font-size:0.82rem;color:var(--text-muted);padding:0.55rem 0.75rem;border-radius:6px;background:var(--bg);border:1px solid var(--border);">${s.note}</div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { idx = +b.dataset.i; render(); }));
      }
      render();
    },

    'nv-block-manager'(el) {
      let step = 0;
      const STEPS = [
        {
          title: '初始状态（6 个物理块全空）',
          desc: 'free_block_ids = [0,1,2,3,4,5]，hash_to_block_id = {}。',
          blocks: [
            { id: 0, rc: 0, h: '-', tag: 'FREE' }, { id: 1, rc: 0, h: '-', tag: 'FREE' },
            { id: 2, rc: 0, h: '-', tag: 'FREE' }, { id: 3, rc: 0, h: '-', tag: 'FREE' },
            { id: 4, rc: 0, h: '-', tag: 'FREE' }, { id: 5, rc: 0, h: '-', tag: 'FREE' }
          ]
        },
        {
          title: 'Req A 入队（System Prompt 2 满块 + 1 尾块）',
          desc: '分配块 0(h=H1, rc=1)、块 1(h=H2, rc=1)、块 2(尾块未满 h=-1, rc=1)。注意：只有满 256 token 的块才计算链式 xxhash！',
          blocks: [
            { id: 0, rc: 1, h: 'H1', tag: 'A[0]' }, { id: 1, rc: 1, h: 'H2', tag: 'A[1]' },
            { id: 2, rc: 1, h: '-1', tag: 'A[2]' }, { id: 3, rc: 0, h: '-', tag: 'FREE' },
            { id: 4, rc: 0, h: '-', tag: 'FREE' }, { id: 5, rc: 0, h: '-', tag: 'FREE' }
          ]
        },
        {
          title: 'Req B 入队（共享相同 System Prompt，不同问题）',
          desc: '链式哈希命中块 0(H1) 与块 1(H2)！直接复用块 0、1（ref_count 递增为 2，num_cached_tokens=512），仅新分配块 3 存 B 的独有尾块。',
          blocks: [
            { id: 0, rc: 2, h: 'H1', tag: 'A,B[0]' }, { id: 1, rc: 2, h: 'H2', tag: 'A,B[1]' },
            { id: 2, rc: 1, h: '-1', tag: 'A[2]' }, { id: 3, rc: 1, h: '-1', tag: 'B[2]' },
            { id: 4, rc: 0, h: '-', tag: 'FREE' }, { id: 5, rc: 0, h: '-', tag: 'FREE' }
          ]
        },
        {
          title: 'Req A 完成释放（惰性驱逐 Lazy Eviction）',
          desc: 'deallocate(A)：块 0、1 的 ref_count 降为 1；块 2 的 ref_count 降为 0 回到 free_block_ids 队尾。即便未来 B 也释放、块 0/1 变为 rc=0，它们的哈希仍留在 hash_to_block_id 中等待“复活”！',
          blocks: [
            { id: 0, rc: 1, h: 'H1', tag: 'B[0]' }, { id: 1, rc: 1, h: 'H2', tag: 'B[1]' },
            { id: 2, rc: 0, h: '-1', tag: 'FREE' }, { id: 3, rc: 1, h: '-1', tag: 'B[2]' },
            { id: 4, rc: 0, h: '-', tag: 'FREE' }, { id: 5, rc: 0, h: '-', tag: 'FREE' }
          ]
        },
        {
          title: 'Req B 也释放后，Req C 再次命中（LRU 队尾复活）',
          desc: '当 B 释放后块 0/1 处于 free 但保留 H1/H2；Req C 到来查询 hash_to_block_id 命中块 0/1，将其从 free_block_ids 移回 used_block_ids，实现零计算 Prefill！',
          blocks: [
            { id: 0, rc: 1, h: 'H1', tag: 'C[0] 命中' }, { id: 1, rc: 1, h: 'H2', tag: 'C[1] 命中' },
            { id: 2, rc: 0, h: '-1', tag: 'FREE' }, { id: 3, rc: 0, h: '-1', tag: 'FREE' },
            { id: 4, rc: 1, h: '-1', tag: 'C[2]' }, { id: 5, rc: 0, h: '-', tag: 'FREE' }
          ]
        }
      ];
      function render() {
        const s = STEPS[step];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互模拟 · BlockManager 物理块池与 xxhash 前缀缓存（步骤 ${step + 1}/${STEPS.length}）</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn" data-d="-1" ${step === 0 ? 'disabled' : ''}>← 上一步</button>
              <button type="button" class="w-btn active" data-d="1" ${step === STEPS.length - 1 ? 'disabled' : ''}>下一步 →</button>
            </div>
          </div>
          <div style="font-weight:700;font-size:0.86rem;margin-bottom:0.35rem;">${s.title}</div>
          <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:0.7rem;">${s.desc}</div>
          <div style="display:grid;grid-template-columns:repeat(6,1fr);gap:0.45rem;">
            ${s.blocks.map(b => `
              <div style="padding:0.5rem 0.4rem;border-radius:7px;text-align:center;border:1px solid ${b.rc > 0 ? 'var(--primary)' : 'var(--border)'};background:${b.rc > 1 ? 'var(--primary-soft)' : (b.rc === 1 ? 'var(--bg)' : 'var(--bg-soft)')};">
                <div style="font-weight:700;font-size:0.8rem;">Blk #${b.id}</div>
                <div style="font-size:0.72rem;color:var(--text-muted);">rc=${b.rc} · h=${b.h}</div>
                <div style="font-size:0.74rem;font-weight:600;color:${b.rc > 0 ? 'var(--primary)' : 'var(--text-muted)'};margin-top:2px;">${b.tag}</div>
              </div>
            `).join('')}
          </div>
        `;
        el.querySelectorAll('[data-d]').forEach(b => b.addEventListener('click', () => { step = Math.max(0, Math.min(STEPS.length - 1, step + (+b.dataset.d))); render(); }));
      }
      render();
    },

    'nv-scheduler-sim'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互诊断 · Nano-vLLM 调度预算与抢占（Preemption）触发器</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>waiting 队列请求数</span><span class="w-val" data-vw>4</span></span><input type="range" min="0" max="8" step="1" value="4" data-w /></label>
          <label class="w-field"><span class="w-field-row"><span>单请求未缓存长度 (tokens)</span><span class="w-val" data-vl>1024</span></span><input type="range" min="256" max="4096" step="256" value="1024" data-l /></label>
          <label class="w-field"><span class="w-field-row"><span>max_num_batched_tokens</span><span class="w-val" data-vb>4096</span></span><input type="range" min="1024" max="16384" step="1024" value="4096" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>当前空闲 KV 块数 (free_blocks)</span><span class="w-val" data-vf>10</span></span><input type="range" min="0" max="32" step="1" value="10" data-f /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const wEl = el.querySelector('[data-w]'), lEl = el.querySelector('[data-l]'), bEl = el.querySelector('[data-b]'), fEl = el.querySelector('[data-f]');
      const vw = el.querySelector('[data-vw]'), vl = el.querySelector('[data-l-val]') || el.querySelector('[data-vl]'), vb = el.querySelector('[data-vb]'), vf = el.querySelector('[data-vf]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const W = +wEl.value, L = +lEl.value, B = +bEl.value, F = +fEl.value;
        vw.textContent = W; vl.textContent = L; vb.textContent = B; vf.textContent = F;
        const blocksPerReq = Math.ceil(L / 256);
        let admitted = 0, usedToks = 0, usedBlks = 0;
        for (let i = 0; i < W; i++) {
          if (usedToks + L <= B && usedBlks + blocksPerReq <= F) {
            admitted++; usedToks += L; usedBlks += blocksPerReq;
          } else break;
        }
        const phase = admitted > 0 ? 'PREFILL（独占本步）' : (F === 0 ? 'DECODE + 触发 LIFO 抢占' : 'DECODE（推进 running）');
        badge.textContent = phase;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">本步准入 Prefill 数</div><div class="w-kpi-val">${admitted} / ${W}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">本步批处理 Token 数</div><div class="w-kpi-val">${admitted > 0 ? usedToks : 'running 批大小'}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">消耗 / 剩余 KV 块</div><div class="w-kpi-val">${usedBlks} / ${F - usedBlks}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">与 vLLM V1 差异</div><div class="w-kpi-val" style="font-size:0.78rem;">V1 可切块混批 Prefill+Decode</div></div>
        `;
      }
      [wEl, lEl, bEl, fEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'nv-kv-slot-map'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互寻址 · slot_mapping 与 Triton store_kvcache_kernel 线性槽位映射</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>物理块号 block_id</span><span class="w-val" data-vb>7</span></span><input type="range" min="0" max="63" step="1" value="7" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>块内偏移 offset (0..255)</span><span class="w-val" data-vo>19</span></span><input type="range" min="0" max="255" step="1" value="19" data-o /></label>
          <label class="w-field"><span class="w-field-row"><span>单卡 KV 维度 D = H_kv × d_head</span><span class="w-val" data-vd>1024</span></span><input type="range" min="256" max="2048" step="256" value="1024" data-d /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const bEl = el.querySelector('[data-b]'), oEl = el.querySelector('[data-o]'), dEl = el.querySelector('[data-d]');
      const vb = el.querySelector('[data-vb]'), vo = el.querySelector('[data-vo]'), vd = el.querySelector('[data-vd]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const blk = +bEl.value, off = +oEl.value, D = +dEl.value;
        vb.textContent = blk; vo.textContent = off; vd.textContent = D;
        const slot = blk * 256 + off;
        const elemOffset = slot * D;
        const byteOffsetKB = (elemOffset * 2) / 1024;
        badge.textContent = `slot = ${blk} × 256 + ${off} = ${slot}`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">物理槽位号 slot</div><div class="w-kpi-val">${slot}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Triton 起始元素偏移</div><div class="w-kpi-val">${elemOffset.toLocaleString()}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">BF16 字节偏移</div><div class="w-kpi-val">${byteOffsetKB.toFixed(1)} KiB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">写入宽度 (每 token K+V)</div><div class="w-kpi-val">${(D * 4 / 1024).toFixed(1)} KiB</div></div>
        `;
      }
      [bEl, oEl, dEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'nv-cudagraph-sim'(el) {
      const BUCKETS = [1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512];
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互测算 · CUDA Graph 分桶（Bucket）对齐与 Decode CPU 发射开销消除</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>当前 Decode 实际 Batch Size</span><span class="w-val" data-vb>25</span></span><input type="range" min="1" max="512" step="1" value="25" data-b /></label>
          <label class="w-field"><span class="w-field-row"><span>每步 Kernel 数（~28 层 × 12）</span><span class="w-val" data-vk>340</span></span><input type="range" min="100" max="800" step="20" value="340" data-k /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const bEl = el.querySelector('[data-b]'), kEl = el.querySelector('[data-k]');
      const vb = el.querySelector('[data-vb]'), vk = el.querySelector('[data-vk]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const bs = +bEl.value, kernels = +kEl.value;
        vb.textContent = bs; vk.textContent = kernels;
        const graphBs = BUCKETS.find(x => x >= bs) || 512;
        const padRatio = ((graphBs - bs) / graphBs * 100).toFixed(1);
        const eagerCpuMs = (kernels * 0.008).toFixed(2); // ~8 us/kernel Python + CUDA dispatch
        const graphCpuMs = '0.03';
        badge.textContent = `命中静态图 bs=${graphBs}（填充浪费 ${padRatio}%）`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">命中图分桶 graph_bs</div><div class="w-kpi-val">${graphBs}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">有效槽位 / 填充槽位</div><div class="w-kpi-val">${bs} / ${graphBs - bs}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">Eager CPU 发射耗时</div><div class="w-kpi-val" style="color:#dc2626">~${eagerCpuMs} ms</div></div>
          <div class="w-kpi"><div class="w-kpi-label">CUDA Graph 回放耗时</div><div class="w-kpi-val" style="color:#16a34a">~${graphCpuMs} ms</div></div>
        `;
      }
      [bEl, kEl].forEach(i => i.addEventListener('input', draw));
      draw();
    },

    'nv-tp-sharding'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互解剖 · Qwen3-8B 在不同 TP 度下的张量切分与 AllReduce 通信</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>张量并行度 TP Size</span><span class="w-val" data-vt>4</span></span><input type="range" min="0" max="3" step="1" value="2" data-t /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const TPS = [1, 2, 4, 8];
      const tEl = el.querySelector('[data-t]'), vt = el.querySelector('[data-vt]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const tp = TPS[+tEl.value];
        vt.textContent = `TP = ${tp}`;
        // Qwen3-8B: hidden=4096, q_heads=32, kv_heads=8, head_dim=128, intermediate=12288
        const qPerRank = 32 / tp, kvPerRank = 8 / tp;
        const qkvOut = (qPerRank + 2 * kvPerRank) * 128;
        const gateUpOut = (2 * 12288) / tp;
        const downIn = 12288 / tp;
        badge.textContent = tp === 1 ? '单卡模式：零 AllReduce' : `每层仅 2 次 AllReduce（o_proj + down_proj）`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">单卡 Q / KV 头数</div><div class="w-kpi-val">${qPerRank} / ${kvPerRank}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">QKVParallelLinear 权重</div><div class="w-kpi-val" style="font-size:0.86rem;">[${qkvOut}, 4096]</div></div>
          <div class="w-kpi"><div class="w-kpi-label">MergedColumn gate+up</div><div class="w-kpi-val" style="font-size:0.86rem;">[${gateUpOut}, 4096]</div></div>
          <div class="w-kpi"><div class="w-kpi-label">RowParallel down_proj</div><div class="w-kpi-val" style="font-size:0.86rem;">[4096, ${downIn}]</div></div>
        `;
      }
      tEl.addEventListener('input', draw);
      draw();
    },

    'nv-v1-diff'(el) {
      const ITEMS = [
        { k: 'Engine & IPC', nano: 'LLMEngine 同进程驱动；Rank 0 通过 multiprocessing.shared_memory + pickle + Event 广播方法名与参数至 Worker 进程。', v1: '前后端彻底解耦（AsyncLLM + EngineCore 独立进程），经 ZeroMQ IPC 收发请求与输出；Worker 端支持持久化状态表，仅传增量 diff。', files: 'nano: engine/llm_engine.py, model_runner.py | v1: vllm/v1/engine/core.py, async_llm.py' },
        { k: 'Scheduler', nano: '严格二元分相（Prefill 优先于 Decode），同一步内不能混批；抢占采用 LIFO 释放全部块回 waiting 队首。', v1: '统一 Token 预算调度（Unified Chunked Prefill），单步混合长 Prefill 切片与 Decode token；支持 Async Scheduling 隐藏 CPU 调度延迟。', files: 'nano: engine/scheduler.py | v1: vllm/v1/core/sched/scheduler.py, async_scheduler.py' },
        { k: 'KV Cache', nano: '单一全注意力 BlockManager，固定 block_size=256，xxhash 链式哈希 + LRU free deque 惰性驱逐。', v1: 'Coordinator + SingleTypeKVCacheManager + BlockPool，原生支持混合架构（Full + Sliding Window + Mamba/SSM 状态 + MLA）与外部 KV Offload/NIXL。', files: 'nano: engine/block_manager.py | v1: vllm/v1/core/kv_cache_manager.py, block_pool.py' },
        { k: 'CUDA Graph', nano: '仅对纯 Decode（bs ≤ 512）捕获整模型 Full CUDA Graph；Prefill 走 Eager。', v1: 'torch.compile + Piecewise CUDA Graph：按 Attention 边界切分计算图，同时加速 Prefill/混批非注意力算子与 Decode 阶段。', files: 'nano: engine/model_runner.py | v1: vllm/v1/worker/gpu/cudagraph_utils.py' },
        { k: 'Sampling & Spec', nano: '仅支持 Temperature + Gumbel-Max 采样（12 行 sampler.py），无投机采样/结构化输出。', v1: '支持 Top-k/Top-p/Min-p/惩罚项、XGrammar/Guided Decoding 状态机约束、EAGLE/MTP/N-gram 投机解码。', files: 'nano: layers/sampler.py | v1: vllm/v1/sample/, spec_decode/, structured_output/' }
      ];
      let cur = 0;
      function render() {
        const it = ITEMS[cur];
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互对照 · Nano-vLLM vs 生产级 vLLM V1 源码级差异</div>
            <div class="w-btn-group">${ITEMS.map((x, i) => `<button type="button" class="w-btn ${i === cur ? 'active' : ''}" data-i="${i}">${x.k}</button>`).join('')}</div>
          </div>
          <div class="compare-grid" style="margin:0.4rem 0 0.6rem;">
            <div class="compare-card" style="margin:0;"><p class="box-label">Nano-vLLM（极简教学版）</p><p style="font-size:0.84rem;margin:0;">${it.nano}</p></div>
            <div class="compare-card" style="margin:0;"><p class="box-label">vLLM V1（生产级架构）</p><p style="font-size:0.84rem;margin:0;">${it.v1}</p></div>
          </div>
          <div style="font-family:var(--font-mono);font-size:0.75rem;color:var(--text-muted);">${it.files}</div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { cur = +b.dataset.i; render(); }));
      }
      render();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
