import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md',                   slug: '',                           part: 'Part 0', short: '全景地图与源码总览',      title: 'Nano-vLLM 源码精读与 vLLM V1 进阶指南',               subtitle: '用 1,200 行极简代码吃透现代 LLM 推理引擎，并逐层对接生产级 vLLM V1 源码', group: '总览与控制面' },
  { file: 'sequence-and-engine.md',     slug: 'sequence-and-engine',        part: 'Part 1', short: 'Sequence 与 LLMEngine',  title: '请求抽象与引擎主循环：Sequence、Config 与 LLMEngine',  subtitle: 'sequence.py / llm_engine.py 逐行拆解 + vLLM V1 EngineCore / ZMQ 架构对比', group: '总览与控制面' },
  { file: 'block-manager-prefix-cache.md', slug: 'block-manager-prefix-cache', part: 'Part 2', short: 'BlockManager 与前缀缓存', title: 'PagedAttention 显存池与自动前缀缓存（Prefix Caching）', subtitle: 'block_manager.py 链式 xxhash 与引用计数 + vLLM V1 BlockPool / Hybrid KV', group: '显存与调度核心' },
  { file: 'scheduler-batching.md',      slug: 'scheduler-batching',         part: 'Part 3', short: 'Continuous Batching 调度',title: 'Continuous Batching 调度器与抢占恢复（Preemption）',   subtitle: 'scheduler.py Prefill 优先与 Token 预算 + vLLM V1 Unified Chunked Prefill', group: '显存与调度核心' },
  { file: 'model-runner-ipc.md',        slug: 'model-runner-ipc',           part: 'Part 4', short: 'ModelRunner 与共享内存 IPC', title: '多卡执行器、共享内存 IPC 与 KV Cache 显存探测',      subtitle: 'model_runner.py 进程协同、prepare_prefill/decode 与 vLLM V1 持久化 InputBatch', group: '执行器与算子内核' },
  { file: 'attention-triton-kv.md',     slug: 'attention-triton-kv',        part: 'Part 5', short: 'Attention 与 Triton KV', title: '注意力内核与 Triton KV 写入：Varlen & Paged Attention', subtitle: 'layers/attention.py、utils/context.py 槽位映射与 vLLM V1 FlashInfer/FA3',  group: '执行器与算子内核' },
  { file: 'cuda-graph-capture.md',      slug: 'cuda-graph-capture',         part: 'Part 6', short: 'CUDA Graph 捕获与回放',  title: 'CUDA Graph 静态图捕获、回放与内存池复用',               subtitle: '消除 Decode 阶段 CPU 发射瓶颈 + vLLM V1 Piecewise CUDA Graph & torch.compile', group: '执行器与算子内核' },
  { file: 'tp-layers-loader.md',        slug: 'tp-layers-loader',           part: 'Part 7', short: 'TP 算子层与 Qwen3 模型', title: '张量并行算子层、Qwen3 模型实现与权重加载器',           subtitle: 'linear.py / embed_head.py / qwen3.py / loader.py 全量精读与权重打包映射',    group: '模型层与生产演进' },
  { file: 'vllm-v1-production.md',      slug: 'vllm-v1-production',         part: 'Part 8', short: '跃迁至生产级 vLLM V1',   title: '从 Nano-vLLM 到生产级 vLLM V1：源码级架构演进',         subtitle: 'Chunked Prefill、Async Scheduler、Hybrid KV、Speculative Decoding 与 PD 分离', group: '模型层与生产演进' },
  { file: 'benchmark-extending.md',     slug: 'benchmark-extending',        part: 'Part 9', short: '基准剖析与工程扩展蓝图', title: '性能基准剖析与 Nano-vLLM 工程扩展实战蓝图',            subtitle: 'bench.py 吞吐拆解及扩展 Chunked Prefill / Top-p / FP8 量化的代码级路线',    group: '模型层与生产演进' }
];

const UPSTREAM_URL = 'https://github.com/GeeeekExplorer/nano-vllm';
const VLLM_URL = 'https://github.com/vllm-project/vllm';
const REPO_URL = 'https://github.com/Seanium/nano-vllm-interactive';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  text = text.replace(/!\[([^\]]*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\s+markdown=(?:"1"|'1'|1)([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase(), attrs = m[2], startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, prefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${prefix}index.html` : `${prefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part.replace('Part ', 'P')}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered) {
  const isRoot = ch.slug === '';
  const prefix = isRoot ? './' : '../';
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';
  const pagerHtml = `<nav class="chapter-pager" aria-label="章节导航">
    ${prev ? `<a class="pager-card pager-prev" href="${prev.slug === '' ? `${prefix}index.html` : `${prefix}${prev.slug}/`}"><span class="pager-dir">← 上一章</span><span class="pager-title">${prev.part}：${escapeHtml(prev.short)}</span></a>` : '<div></div>'}
    ${next ? `<a class="pager-card pager-next" href="${prefix}${next.slug}/"><span class="pager-dir">下一章 →</span><span class="pager-title">${next.part}：${escapeHtml(next.short)}</span></a>` : '<div></div>'}
  </nav>`;

  return `<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} | Nano-vLLM 交互精学指南</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${prefix}assets/styles.css" />
  <script>
    (function () {
      try {
        var saved = localStorage.getItem('nanovllm-theme');
        if (saved === 'dark' || saved === 'light') document.documentElement.setAttribute('data-theme', saved);
        else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) document.documentElement.setAttribute('data-theme', 'dark');
      } catch (e) {}
    })();
    window.MathJax = {
      tex: { inlineMath: [['\\\\(', '\\\\)'], ['$', '$']], displayMath: [['\\\\[', '\\\\]']], processEscapes: true, tags: 'none' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] },
      svg: { fontCache: 'global' }
    };
  </script>
  <script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
</head>
<body class="edition-guide">
  <div class="progress-bar" id="progressBar"></div>
  <header class="topbar">
    <div class="topbar-left">
      <button type="button" class="icon-btn mobile-menu-btn" id="menuBtn" aria-label="打开目录">☰</button>
      <a class="brand" href="${prefix}index.html">
        <span class="brand-badge">精学版</span>
        <span class="brand-title">Nano-vLLM → vLLM V1</span>
      </a>
    </div>
    <div class="topbar-right">
      <a class="topbar-link" href="${UPSTREAM_URL}" target="_blank" rel="noopener">nano-vllm ↗</a>
      <a class="topbar-link" href="${VLLM_URL}" target="_blank" rel="noopener">vLLM ↗</a>
      <a class="icon-btn github-link" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="GitHub 仓库">
        <svg viewBox="0 0 16 16" width="18" height="18" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeBtn" aria-label="切换明暗主题" title="切换明暗主题">◐</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop"></div>
  <div class="layout">
    <aside class="sidebar" id="sidebar" aria-label="全书目录">
      <div class="sidebar-inner">${buildSidebar(ch.slug, prefix)}</div>
    </aside>
    <main class="main-content">
      <article class="chapter-article">
        <header class="chapter-header">
          <div class="chapter-meta-row">
            <span class="chapter-part">${escapeHtml(ch.part)}</span>
            <span class="edition-tag tag-guide">源码精学版 · nano-vllm 全量剖析 + vLLM V1 延伸</span>
          </div>
          <h1>${escapeHtml(ch.title)}</h1>
          <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        </header>
        <div class="chapter-body">${rendered.html}</div>
        ${footnotesHtml}
        ${pagerHtml}
        <footer class="site-footer">
          <p>基于 <a href="${UPSTREAM_URL}" target="_blank" rel="noopener">GeeeekExplorer/nano-vllm</a> 与 <a href="${VLLM_URL}" target="_blank" rel="noopener">vllm-project/vllm (V1)</a> 源码分析构建。</p>
        </footer>
      </article>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="lightbox" hidden><img id="lightboxImg" src="" alt="" /><p id="lightboxCap"></p></div>
  <script src="${prefix}assets/app.js"></script>
  <script src="${prefix}assets/widgets.js"></script>
</body>
</html>`;
}

function build() {
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  fs.copyFileSync(path.join(SRC_DIR, 'styles.css'), path.join(OUT_DIR, 'assets', 'styles.css'));
  fs.copyFileSync(path.join(SRC_DIR, 'app.js'), path.join(OUT_DIR, 'assets', 'app.js'));
  fs.copyFileSync(path.join(SRC_DIR, 'widgets.js'), path.join(OUT_DIR, 'assets', 'widgets.js'));
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');

  const mdEngine = makeMd();
  let count = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const srcPath = path.join(CONTENT_DIR, ch.file);
    if (!fs.existsSync(srcPath)) continue;
    const raw = stripFrontmatter(fs.readFileSync(srcPath, 'utf8'));
    const prefix = ch.slug === '' ? './' : '../';
    const rendered = processChapterContent(raw, prefix, mdEngine);
    const outDir = ch.slug === '' ? OUT_DIR : path.join(OUT_DIR, ch.slug);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered));
    count++;
    console.log(`[GUIDE] ${ch.part.padEnd(7)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
  }
  console.log(`\nBuilt ${count}/${CHAPTERS.length} chapters.`);
}

build();
