(() => {
  'use strict';
  let lastAcknowledged = '', acknowledgedUrl = '', acknowledgedTs = 0;
  let visibleSince = 0, accumulatedDwellMs = 0, maxScrollPct = null;
  let lastFlushedDwellMs = 0, lastFlushedScrollPct = null, lastFlushedAt = 0;
  let busy = false, pending = false, timer = null, firstScheduled = 0;
  let lastAttempt = 0, retryDelay = 5000, observedUrl = location.href;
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
  chrome.runtime.onMessage.addListener(message => {
    if (message?.type === 'COLLECTION_SETTINGS_CHANGED') schedule(0);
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
