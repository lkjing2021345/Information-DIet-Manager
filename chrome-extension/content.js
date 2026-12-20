(() => {
  'use strict';
  let lastAcknowledged = '', acknowledgedUrl = '', acknowledgedTs = 0;
  let visibleSince = 0, accumulatedDwellMs = 0, maxScrollPct = null;
  let lastFlushedDwellMs = 0, lastFlushedScrollPct = null, lastFlushedAt = 0;
  let busy = false, pending = false, timer = null, firstScheduled = 0;
  let lastAttempt = 0, retryDelay = 5000, observedUrl = location.href;
  let capsuleHost = null, capsuleTimer = null, dismissedForUrl = '';
  const supportsShadowDom = typeof HTMLElement !== 'undefined' && typeof document.createElement === 'function';
  const clean = value => String(value || '').replace(/\s+/g, ' ').trim();
  const cleanUrl = value => String(value || '').split('#')[0];
  const CHANNEL_RULES = [
    ['edu', ['github.com', 'gitlab.com', 'stackoverflow.com', 'leetcode.com', 'leetcode.cn', 'arxiv.org', 'scholar.google.com', 'wikipedia.org', 'developer.mozilla.org', 'docs.python.org', 'coursera.org', 'edx.org', 'juejin.cn', 'csdn.net']],
    ['ent', ['bilibili.com', 'youtube.com', 'youtu.be', 'netflix.com', 'twitch.tv', 'iqiyi.com', 'youku.com', 'douyin.com', 'music.163.com', 'spotify.com', 'steampowered.com']],
    ['soc', ['zhihu.com', 'weibo.com', 'x.com', 'twitter.com', 'reddit.com', 'xiaohongshu.com', 'tieba.baidu.com', 'douban.com', 'v2ex.com', 'discord.com']],
    ['news', ['bbc.com', 'reuters.com', 'nytimes.com', 'theguardian.com', 'thepaper.cn', '36kr.com', 'huxiu.com', '163.com', 'sina.com.cn', 'qq.com', 'sohu.com', 'ifeng.com', 'news.ycombinator.com']],
  ];
  function inferChannel(rawUrl) {
    try {
      const host = new URL(rawUrl).hostname.toLowerCase().replace(/\.$/, '');
      for (const [channel, domains] of CHANNEL_RULES) {
        if (domains.some(domain => host === domain || host.endsWith('.' + domain))) return channel;
      }
    } catch { /* fallback to web */ }
    return 'web';
  }
  function currentScrollPct() {
    const sh = Number(document.documentElement?.scrollHeight || 0);
    const vh = Number(window.innerHeight || 0);
    const sy = Number(window.scrollY || 0);
    if (sh <= 0 || vh <= 0) return null;
    return Math.min(100, Math.max(0, Math.round(((sy + vh) / sh) * 100)));
  }
  function updateScrollDepth() {
    if (!acknowledgedUrl || cleanUrl(location.href) !== acknowledgedUrl) return;
    const pct = currentScrollPct();
    if (pct !== null) maxScrollPct = maxScrollPct === null ? pct : Math.max(maxScrollPct, pct);
  }
  function removeAmbientCapsule() {
    if (capsuleTimer) { clearTimeout(capsuleTimer); capsuleTimer = null; }
    if (capsuleHost) {
      try { capsuleHost.remove(); } catch { /* ignore detached */ }
      capsuleHost = null;
    }
  }
  function renderAmbientCapsule(nudge) {
    if (!supportsShadowDom || !document.documentElement || dismissedForUrl === cleanUrl(location.href)) return;
    removeAmbientCapsule();
    const host = document.createElement('div');
    host.id = 'idm-ambient-focus-host';
    host.setAttribute('data-idm-capsule', nudge.kind || 'nudge');
    const shadow = host.attachShadow({ mode: 'open' });
    const modeNames = { deep_work: '深度攻坚模式', detox: '睡前降噪模式', exploration: '漫游探索模式', balanced: '均衡代谢模式' };
    const copyText = nudge.kind === 'diet_drift'
      ? `专注护盾 · 当前处于${modeNames[nudge.mode] || '专注模式'}，留意高频娱乐/社交分心`
      : `温和呼吸提醒 · 近 10 分钟短促切换 ${nudge.count || 4} 次`;
    const orbColor = nudge.kind === 'diet_drift' ? '#38bdf8' : '#fbbf24';
    shadow.innerHTML = `
      <style>
        :host { all: initial; position: fixed; top: 16px; right: 16px; z-index: 2147483646; pointer-events: none; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei UI', system-ui, sans-serif; }
        .island { pointer-events: auto; display: inline-flex; align-items: center; gap: 10px; max-width: min(440px, calc(100vw - 32px)); padding: 9px 14px; border-radius: 999px; background: rgba(10, 15, 28, 0.82); backdrop-filter: blur(24px) saturate(180%); -webkit-backdrop-filter: blur(24px) saturate(180%); border: 1px solid rgba(255, 255, 255, 0.18); box-shadow: inset 0 1px 0.5px rgba(255, 255, 255, 0.22), 0 14px 36px -8px rgba(0, 0, 0, 0.55); color: #f8fafc; font-size: 12.5px; line-height: 1.35; animation: island-in 0.42s cubic-bezier(0.22, 1, 0.36, 1) both; }
        .orb { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; background: ${orbColor}; box-shadow: 0 0 10px ${orbColor}; animation: breathe 3.8s ease-in-out infinite; }
        .msg { font-weight: 540; letter-spacing: -0.01em; }
        .btn { border: 1px solid rgba(255, 255, 255, 0.18); background: rgba(255, 255, 255, 0.08); color: #e2e8f0; border-radius: 999px; padding: 3px 9px; font: inherit; font-size: 11.5px; cursor: pointer; white-space: nowrap; transition: background 0.2s ease; }
        .btn:hover { background: rgba(56, 189, 248, 0.24); border-color: rgba(56, 189, 248, 0.5); color: #fff; }
        @keyframes island-in { from { opacity: 0; transform: translateY(-10px) scale(0.94); } to { opacity: 1; transform: translateY(0) scale(1); } }
        @keyframes breathe { 0%, 100% { transform: scale(0.86); opacity: 0.72; } 50% { transform: scale(1.22); opacity: 1; } }
        @media (prefers-reduced-motion: reduce) { .island, .orb { animation: none !important; } }
      </style>
      <div class="island" role="status" aria-live="polite">
        <span class="orb"></span>
        <span class="msg"></span>
        <button type="button" class="btn" id="idm-nudge-snooze">静默 25m</button>
        <button type="button" class="btn" id="idm-nudge-dismiss" aria-label="关闭提醒">✕</button>
      </div>
    `;
    shadow.querySelector('.msg').textContent = copyText;
    shadow.getElementById('idm-nudge-snooze').addEventListener('click', () => {
      dismissedForUrl = cleanUrl(location.href);
      removeAmbientCapsule();
      message({ type: 'SNOOZE_AMBIENT_NUDGE', payload: { minutes: 25 } });
    });
    shadow.getElementById('idm-nudge-dismiss').addEventListener('click', () => {
      dismissedForUrl = cleanUrl(location.href);
      removeAmbientCapsule();
    });
    document.documentElement.appendChild(host);
    capsuleHost = host;
    capsuleTimer = setTimeout(() => removeAmbientCapsule(), 14000);
  }
  async function checkAmbientCapsule(channel) {
    if (!supportsShadowDom) return;
    const res = await message({ type: 'CHECK_AMBIENT_NUDGE', payload: { channel } });
    if (res?.ok && res.show) renderAmbientCapsule(res);
  }
  function message(value) {
    return new Promise(resolve => {
      try {
        chrome.runtime.sendMessage(value, response => {
          resolve(chrome.runtime.lastError ? null : response);
        });
      } catch { resolve(null); }
    });
  }
  function flushVisitTelemetry(resetSession = false) {
    if (!acknowledgedUrl || !acknowledgedTs) return;
    const now = Date.now();
    if (visibleSince > 0) {
      accumulatedDwellMs += Math.max(0, now - visibleSince);
      visibleSince = (!resetSession && document.visibilityState === 'visible') ? now : 0;
    }
    const dwell = Math.min(86400000, Math.trunc(accumulatedDwellMs));
    if (dwell >= 1000 && (dwell > lastFlushedDwellMs || maxScrollPct !== lastFlushedScrollPct)) {
      lastFlushedDwellMs = dwell;
      lastFlushedScrollPct = maxScrollPct;
      lastFlushedAt = now;
      message({
        type: 'RECORD_VISIT',
        payload: { url: acknowledgedUrl, visitedAt: acknowledgedTs, activeDwellMs: dwell, maxScrollPct },
      });
    }
    if (resetSession) {
      acknowledgedTs = 0; visibleSince = 0; accumulatedDwellMs = 0; maxScrollPct = null;
      lastFlushedDwellMs = 0; lastFlushedScrollPct = null; lastFlushedAt = 0;
    }
  }
  function schedule(delay = 1200) {
    if (document.visibilityState !== 'visible' || cleanUrl(location.href) === acknowledgedUrl) return;
    const now = Date.now();
    if (!firstScheduled) firstScheduled = now;
    clearTimeout(timer);
    // Debounce a changing DOM, but do not starve indefinitely on busy pages.
    const due = Math.max(lastAttempt + 5000, Math.min(now + delay, firstScheduled + 5000));
    timer = setTimeout(capture, Math.max(0, due - now));
  }
  function extract() {
    // Skip password pages and remove form/editable content before extracting text.
    if (document.querySelector('input[type="password"]')) return null;
    const cloned = document.cloneNode(true);
    cloned.querySelectorAll('form,input,textarea,select,[contenteditable],[role="textbox"],script,style,noscript').forEach(node => node.remove());
    const fallback = cloned.querySelector('article,main,[role="main"]') || cloned.body;
    const fallbackText = clean(fallback?.textContent);
    let article;
    try { if (typeof Readability !== 'undefined') article = new Readability(cloned).parse(); } catch { /* bounded fallback below */ }
    return {
      url: location.href, title: clean(article?.title || document.title).slice(0, 300),
      text: (clean(article?.textContent) || fallbackText).slice(0, 1000), ts: Date.now(),
      lang: document.documentElement.lang || navigator.language || 'zh-CN', channel: inferChannel(location.href),
    };
  }
  async function capture() {
    timer = null; firstScheduled = 0;
    if (busy) { pending = true; return; }
    if (document.visibilityState !== 'visible' || cleanUrl(location.href) === acknowledgedUrl) return;
    busy = true; lastAttempt = Date.now();
    let retry = false;
    const url = location.href;
    try {
      const policy = await message({ type: 'CAN_COLLECT' });
      if (!policy?.ok) { retry = true; return; }
      // Ask the worker before reading page content, even on an initial static document.
      if (!policy.enabled || !policy.allowed || url !== location.href || document.visibilityState !== 'visible') return;
      const payload = extract();
      if (!payload?.title || payload.text.length < policy.minTextLength) return;
      const fp = JSON.stringify([cleanUrl(payload.url), payload.title, payload.text]);
      if (fp === lastAcknowledged) return;
      const response = await message({ type: 'INGEST_ITEM', payload });
      if (response?.ok && ['queued', 'duplicate'].includes(response.reason)) {
        if (url === location.href) {
          lastAcknowledged = fp;
          acknowledgedUrl = cleanUrl(url);
          acknowledgedTs = payload.ts;
          visibleSince = document.visibilityState === 'visible' ? Date.now() : 0;
          accumulatedDwellMs = 0;
          maxScrollPct = currentScrollPct();
          lastFlushedDwellMs = 0;
          lastFlushedScrollPct = null;
          lastFlushedAt = Date.now();
          checkAmbientCapsule(payload.channel);
        }
        retryDelay = 5000;
      } else retry = !['disabled', 'filtered', 'invalid_record', 'invalid_url'].includes(response?.reason);
    } finally {
      busy = false;
      if (pending || url !== location.href) {
        pending = false; schedule(300);
      } else if (retry) {
        clearTimeout(timer); firstScheduled = 0;
        timer = setTimeout(capture, retryDelay);
        retryDelay = Math.min(60000, retryDelay * 2);
      }
    }
  }
  chrome.runtime.onMessage.addListener(msg => {
    if (msg?.type === 'COLLECTION_SETTINGS_CHANGED') {
      removeAmbientCapsule();
      schedule(0);
    }
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      if (acknowledgedUrl && cleanUrl(location.href) === acknowledgedUrl) visibleSince = Date.now();
      else schedule(300);
    } else {
      flushVisitTelemetry(false);
    }
  });
  window.addEventListener('scroll', updateScrollDepth, { passive: true });
  window.addEventListener('pagehide', () => flushVisitTelemetry(true));
  window.addEventListener('pageshow', () => schedule(300));
  window.addEventListener('popstate', () => {
    if (acknowledgedUrl && cleanUrl(location.href) !== acknowledgedUrl) flushVisitTelemetry(true);
    schedule(300);
  });
  new MutationObserver(() => schedule()).observe(document.documentElement, { childList: true, subtree: true, characterData: true });
  // Content scripts run in an isolated world: patching history here does not intercept page-world SPA navigation.
  setInterval(() => {
    if (observedUrl !== location.href) {
      if (acknowledgedUrl && cleanUrl(location.href) !== acknowledgedUrl) flushVisitTelemetry(true);
      observedUrl = location.href;
      if (document.visibilityState === 'visible') schedule(300);
    } else if (
      document.visibilityState === 'visible'
      && acknowledgedUrl
      && cleanUrl(location.href) === acknowledgedUrl
      && Date.now() - lastFlushedAt >= 30000
    ) {
      flushVisitTelemetry(false);
    }
  }, 1000);
  schedule(300);
})();
