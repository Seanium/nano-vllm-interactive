// Theme management
(function initTheme() {
  const saved = localStorage.getItem('sb-theme');
  const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
  if (saved === 'dark' || (!saved && prefersDark)) {
    document.documentElement.classList.add('dark');
  }
})();

document.addEventListener('DOMContentLoaded', () => {
  // Theme toggle
  const themeBtn = document.getElementById('themeToggle');
  function syncThemeLabel() {
    if (!themeBtn) return;
    const isDark = document.documentElement.classList.contains('dark');
    themeBtn.textContent = isDark ? '☀ 浅色' : '☾ 深色';
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      document.documentElement.classList.toggle('dark');
      localStorage.setItem('sb-theme', document.documentElement.classList.contains('dark') ? 'dark' : 'light');
      syncThemeLabel();
      window.dispatchEvent(new Event('sb-themechange'));
    });
  }

  // Mobile sidebar drawer
  const menuBtn = document.getElementById('menuToggle');
  const sidebar = document.getElementById('sidebarNav');
  const backdrop = document.getElementById('sidebarBackdrop');
  function setDrawer(open) {
    if (!sidebar || !backdrop) return;
    sidebar.classList.toggle('open', open);
    backdrop.hidden = !open;
  }
  if (menuBtn) menuBtn.addEventListener('click', () => setDrawer(!sidebar.classList.contains('open')));
  if (backdrop) backdrop.addEventListener('click', () => setDrawer(false));

  // Reading progress bar
  const progress = document.getElementById('readProgress');
  if (progress) {
    window.addEventListener('scroll', () => {
      const h = document.documentElement;
      const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
      progress.style.width = `${Math.min(100, pct)}%`;
    }, { passive: true });
  }

  // Inline footnotes toggle
  document.querySelectorAll('.fn-ref').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-fn');
      const box = document.getElementById(`fn-inline-${id}`);
      if (box) box.hidden = !box.hidden;
    });
  });

  // Back-links from bottom footnotes/references: auto-open ancestor <details> if needed
  document.querySelectorAll('.fn-back').forEach(link => {
    link.addEventListener('click', () => {
      const targetId = link.getAttribute('href').slice(1);
      const target = document.getElementById(targetId);
      if (!target) return;
      let parent = target.parentElement;
      while (parent) {
        if (parent.tagName === 'DETAILS') parent.open = true;
        parent = parent.parentElement;
      }
    });
  });

  // Code copy buttons
  document.querySelectorAll('.prose pre').forEach(pre => {
    if (pre.parentElement && pre.parentElement.classList.contains('code-block-wrap')) return;
    const wrap = document.createElement('div');
    wrap.className = 'code-block-wrap';
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-code-btn';
    btn.textContent = '复制';
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(pre.innerText);
        btn.textContent = '已复制 ✓';
        setTimeout(() => (btn.textContent = '复制'), 1500);
      } catch {
        btn.textContent = '复制失败';
      }
    });
    wrap.appendChild(btn);
  });

  // Image lightbox zoom
  const lightbox = document.getElementById('imgLightbox');
  const lbImg = document.getElementById('lightboxImg');
  if (lightbox && lbImg) {
    document.querySelectorAll('.book-figure img').forEach(img => {
      img.addEventListener('click', () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt || '';
        lightbox.hidden = false;
      });
    });
    lightbox.addEventListener('click', () => { lightbox.hidden = true; });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') lightbox.hidden = true; });
  }

  // Scroll-spy for right TOC
  const tocLinks = Array.from(document.querySelectorAll('.toc-list a'));
  if (tocLinks.length) {
    const headings = tocLinks
      .map(a => document.getElementById(a.getAttribute('href').slice(1)))
      .filter(Boolean);
    const spy = () => {
      let current = headings[0];
      for (const h of headings) {
        if (h.getBoundingClientRect().top <= 110) current = h;
      }
      tocLinks.forEach(a => a.classList.toggle('active', current && a.getAttribute('href') === `#${current.id}`));
    };
    window.addEventListener('scroll', spy, { passive: true });
    spy();
  }
});
