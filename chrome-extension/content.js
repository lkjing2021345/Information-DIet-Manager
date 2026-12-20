(() => {
  'use strict';
  let lastAcknowledged = '', acknowledgedUrl = '', acknowledgedTs = 0;
  let visibleSince = 0, accumulatedDwellMs = 0, maxScrollPct = null;
  let lastFlushedDwellMs = 0, lastFlushedScrollPct = null, lastFlushedAt = 0;
  let feedUrl = '', feedStartedAt = 0, feedVisibleSince = 0, feedDwellMs = 0;
  let feedScrollBursts = 0, feedLastBurstY = 0, feedLastFlushedDwellMs = 0, feedLastFlushedAt = 0, feedNudged = false;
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
  const GENERIC_TAG_STOPWORDS = new Set([
    '首页', '官网', '官方网站', '官方', '网站', '网页', '新闻', '资讯', '视频', '高清', '弹幕', '在线',
    '在线观看', '免费', '原创', '转载', '合集', '中字', '熟肉', '正文', '全文', '专栏', '文章', '博客',
    '社区', '论坛', '分享', '推荐', '热门', '最新', '搜索', '登录', '注册', '知乎', '哔哩哔哩', 'bilibili',
    'b站', '微博', '小红书', '抖音', '百度', '腾讯', '腾讯网', '网易', '新浪', '搜狐', '凤凰网', '今日头条',
    '豆瓣', '虎嗅', '36氪', '掘金', 'csdn', 'v2ex', 'github', 'youtube', 'google', 'reddit', 'twitter',
    'home', 'index', 'news', 'video', 'blog', 'article', 'post', 'official', '4k', '1080p', 'hd',
  ]);
  const MEDIA_WATCH_PATTERNS = [
    ['bilibili.com', /^\/(video|bangumi\/play|festival)\/[A-Za-z0-9_-]+/i],
    ['youtube.com', /^\/(watch|shorts\/[A-Za-z0-9_-]+|live\/[A-Za-z0-9_-]+)/i],
    ['youtu.be', /^\/[A-Za-z0-9_-]{4,}/i],
    ['xiaoyuzhoufm.com', /^\/episode\/[A-Za-z0-9_-]+/i],
    ['podcasts.apple.com', /\/podcast\//i],
    ['open.spotify.com', /^\/(episode|show)\//i],
    ['ted.com', /^\/talks\//i],
    ['vimeo.com', /^\/\d+/],
    ['twitch.tv', /^\/videos\/\d+/i],
    ['netflix.com', /^\/watch\//i],
    ['iqiyi.com', /^\/v_/i],
    ['v.qq.com', /^\/x\/(cover|page)\//i],
    ['youku.com', /^\/v_show\//i],
  ];
  function isMediaWatchUrl(rawUrl) {
    try {
      const parsed = new URL(rawUrl);
      const host = parsed.hostname.toLowerCase().replace(/\.$/, '');
      const fullPath = (parsed.pathname || '/') + (parsed.search || '');
      for (const [domain, pathRe] of MEDIA_WATCH_PATTERNS) {
        if ((host === domain || host.endsWith('.' + domain)) && pathRe.test(fullPath)) {
          if (domain === 'youtube.com' && parsed.pathname === '/watch' && !parsed.searchParams.has('v')) return false;
          return true;
        }
      }
    } catch { /* ignore invalid URL */ }
    return false;
  }
  const TOPIC_LEXICON = [
    ['SQLite', /\bsqlite\b/i], ['Python', /\bpython\b/i], ['Rust', /\brust\b/i],
    ['TypeScript', /\btypescript\b/i], ['JavaScript', /\bjavascript\b/i],
    ['Vue', /\bvue(?:\.?js|3)?\b/i], ['React', /\breact\b/i], ['Linux', /\blinux\b/i],
    ['Docker', /\bdocker\b/i], ['Kubernetes', /\bkubernetes\b|\bk8s\b/i],
    ['大模型', /大模型|\bllm\b|gpt-?\d|claude|gemini|deepseek/i],
    ['人工智能', /人工智能|\bai\b|机器学习|深度学习/i],
    ['数据库', /数据库|postgres|mysql|redis/i],
    ['系统架构', /架构|分布式|高并发|微服务/i],
    ['前端工程', /前端|\bcss\b|webgl|vite|浏览器/i],
    ['信息安全', /安全漏洞|加密|零信任|隐私保护|\bcve-\d+/i],
    ['开源项目', /开源|open[\s-]?source/i],
    ['算法', /算法|数据结构/i],
    ['天体物理', /天文|宇宙|黑洞|星系|望远镜|\bnasa\b/i],
    ['生命科学', /基因|蛋白质|细胞|神经科学|生物学/i],
    ['物理学', /量子|相对论|超导|粒子物理/i],
    ['医学健康', /临床|医学|睡眠|营养学|免疫|心血管/i],
    ['影评', /影评|电影解析|院线|导演|奥斯卡|戛纳/i],
    ['书评与阅读', /书评|读书笔记|长篇小说|文学|书单/i],
    ['科幻', /科幻|赛博朋克/i],
    ['纪录片', /纪录片/i],
    ['音乐', /音乐|专辑|交响乐|爵士|摇滚|黑胶|乐评/i],
    ['历史人文', /历史|考古|古籍|文明史|人类学/i],
    ['哲学思考', /哲学|存在主义|伦理学/i],
    ['视觉艺术', /绘画|展览|美术馆|建筑设计|摄影/i],
    ['游戏文化', /独立游戏|游戏设计|\bsteam\b|任天堂|塞尔达/i],
    ['动画与ACG', /动画|番剧|漫画|宫崎骏/i],
    ['产品设计', /产品设计|交互设计|\bui\b|\bux\b|设计系统/i],
    ['心理学', /心理学|认知科学|情绪管理/i],
    ['宏观经济', /宏观经济|美联储|通胀|利率|汇率|\bgdp\b/i],
    ['商业观察', /商业模式|财报|创业|供应链|半导体/i],
    ['美食与烹饪', /食谱|烹饪|咖啡|手冲|烘焙|探店|美食/i],
    ['旅行漫游', /旅行|徒步|露营|游记|国家公园/i],
    ['数码评测', /评测|开箱|相机|镜头|机械键盘|耳机/i],
    ['运动健身', /跑步|马拉松|力量训练|骑行|网球/i],
  ];
  function collectRawDomSignals(cloned) {
    const explicit = [], keywords = [];
    let author = '', metaDesc = '', mediaDesc = '';
    try {
      if (typeof cloned?.querySelectorAll !== 'function') {
        return { explicit, keywords, author, metaDesc, mediaDesc };
      }
      const nodes = cloned.querySelectorAll(
        'meta[property="article:tag"],meta[property="book:tag"],meta[property="video:tag"],'
        + 'meta[name="news_keywords"],meta[name="keywords"],meta[name="author"],'
        + 'meta[property="og:description"],meta[name="description"],meta[name="twitter:description"],'
        + '#v_desc,.basic-desc-info,#description-inline-expander,.episode-shownotes,'
        + '.up-name,#owner-name a,[itemprop="author"],'
        + 'a.topic-tag,[data-testid="topic-tag"],.Tag-content'
      );
      for (const node of nodes || []) {
        const tagName = String(node.tagName || '').toLowerCase();
        if (tagName === 'meta') {
          const prop = String(node.getAttribute?.('property') || node.getAttribute?.('name') || '').toLowerCase();
          const val = clean(node.getAttribute?.('content') || node.content);
          if (!val) continue;
          if (prop === 'author') { if (!author) author = val; }
          else if (prop === 'og:description' || prop === 'description' || prop === 'twitter:description') {
            if (val.length > metaDesc.length) metaDesc = val;
          } else if (prop === 'keywords') keywords.push(...val.split(/[,，;；|、]/));
          else explicit.push(...val.split(/[,，;；|、]/));
        } else {
          const idAttr = String(node.id || '').toLowerCase();
          const clsAttr = String(node.className || '');
          const itemProp = String(node.getAttribute?.('itemprop') || '').toLowerCase();
          const textVal = clean(node.textContent);
          if (!textVal) continue;
          if (idAttr === 'v_desc' || idAttr === 'description-inline-expander'
            || clsAttr.includes('basic-desc-info') || clsAttr.includes('episode-shownotes')) {
            if (textVal.length > mediaDesc.length) mediaDesc = textVal;
          } else if (clsAttr.includes('up-name') || itemProp === 'author' || node.closest?.('#owner-name')) {
            if (!author && textVal.length <= 60) author = textVal;
          } else {
            explicit.push(textVal);
          }
        }
      }
    } catch { /* safe fallback on minimal DOM environments */ }
    return { explicit, keywords, author, metaDesc, mediaDesc };
  }
  function distillPageTags(title, rawUrl, signals) {
    const out = [], seen = new Set();
    const titleNorm = clean(title).toLowerCase();
    const pushTag = raw => {
      if (out.length >= 4) return;
      const val = clean(String(raw || '').replace(/^#+/, '').replace(/^[\[【《(（]+|[\]】》)）]+$/g, ''));
      if (!val || val.length < 2) return;
      const isAscii = /^[\x20-\x7e]+$/.test(val);
      if ((isAscii && val.length > 22) || (!isAscii && val.length > 14)) return;
      if (/^\d+$/.test(val) || /https?:\/\/|\.(com|cn|org|net|io)\b/i.test(val)) return;
      const key = val.toLowerCase();
      if (key === titleNorm || GENERIC_TAG_STOPWORDS.has(key) || seen.has(key)) return;
      seen.add(key);
      out.push(val);
    };
    for (const item of signals?.explicit || []) pushTag(item);
    for (const match of String(title || '').matchAll(/《([^《》]{2,14})》|【([^【】]{2,10})】/g)) {
      pushTag(match[1] || match[2]);
    }
    for (const item of signals?.keywords || []) {
      if (out.length >= 3) break;
      pushTag(item);
    }
    try {
      const parsed = new URL(rawUrl);
      const host = parsed.hostname.toLowerCase().replace(/\.$/, '');
      if (host === 'arxiv.org' || host.endsWith('.arxiv.org')) pushTag('arXiv论文');
      if (host === 'reddit.com' || host.endsWith('.reddit.com')) {
        const sub = parsed.pathname.match(/^\/r\/([A-Za-z0-9_]{2,20})(\/|$)/);
        if (sub) pushTag('r/' + sub[1]);
      }
      if (host === 'github.com') {
        const segs = parsed.pathname.split('/').filter(Boolean);
        if (segs.length >= 2 && !['orgs', 'topics', 'trending', 'settings', 'marketplace', 'notifications'].includes(segs[0].toLowerCase())) {
          pushTag('开源项目');
        }
      }
    } catch { /* ignore invalid URL */ }
    for (const [label, pattern] of TOPIC_LEXICON) {
      if (out.length >= 4) break;
      if (pattern.test(title)) pushTag(label);
    }
    return out;
  }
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
    const cleanHref = cleanUrl(location.href);
    if (feedUrl && cleanHref === feedUrl) {
      const sy = Number(window.scrollY || 0);
      if (Math.abs(sy - feedLastBurstY) >= 420) {
        feedScrollBursts++;
        feedLastBurstY = sy;
      }
      return;
    }
    if (!acknowledgedUrl || cleanHref !== acknowledgedUrl) return;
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
    const modeNames = {
      deep_work: '原切深读食谱',
      detox: '低钠清淡食谱',
      exploration: '风味漫游食谱',
      balanced: '均衡膳食食谱',
    };
    const copyText = nudge.kind === 'feed_snacking'
      ? `瀑布流零嘴提醒 · 已在信息流连续刷动 ${nudge.minutes || 3} 分钟，想换道耐嚼长文吗？`
      : nudge.kind === 'diet_drift'
        ? `饮食节律提醒 · 当前为「${modeNames[nudge.mode] || '原切深读食谱'}」，留意短促碎片零食摄入`
        : `细嚼慢咽提醒 · 近 10 分钟连续快刷 ${nudge.count || 4} 页，不妨放慢节奏`;
    const orbColor = nudge.kind === 'diet_drift' ? '#38bdf8' : (nudge.kind === 'feed_snacking' ? '#a78bfa' : '#fbbf24');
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
  async function flushFeedTelemetry(resetSession = false) {
    if (!feedUrl || !feedStartedAt) return;
    const now = Date.now();
    if (feedVisibleSince > 0) {
      feedDwellMs += Math.max(0, now - feedVisibleSince);
      feedVisibleSince = (!resetSession && document.visibilityState === 'visible') ? now : 0;
    }
    const dwell = Math.min(86400000, Math.trunc(feedDwellMs));
    const currentFeedUrl = feedUrl;
    const currentFeedStart = feedStartedAt;
    const currentBursts = feedScrollBursts;
    if (dwell >= 1000 && dwell > feedLastFlushedDwellMs) {
      feedLastFlushedDwellMs = dwell;
      feedLastFlushedAt = now;
      message({
        type: 'RECORD_FEED',
        payload: {
          url: currentFeedUrl,
          channel: inferChannel(currentFeedUrl),
          startedAt: currentFeedStart,
          activeDwellMs: dwell,
          scrollBursts: currentBursts,
        },
      });
    }
    if (!resetSession && !feedNudged && supportsShadowDom && dwell >= 180000 && currentBursts >= 8) {
      const res = await message({
        type: 'CHECK_AMBIENT_NUDGE',
        payload: {
          channel: inferChannel(currentFeedUrl),
          feedMode: true,
          activeDwellMs: dwell,
          scrollBursts: currentBursts,
        },
      });
      if (res?.ok && res.show) {
        feedNudged = true;
        renderAmbientCapsule(res);
      }
    }
    if (resetSession) {
      feedUrl = ''; feedStartedAt = 0; feedVisibleSince = 0; feedDwellMs = 0;
      feedScrollBursts = 0; feedLastBurstY = 0; feedLastFlushedDwellMs = 0; feedLastFlushedAt = 0; feedNudged = false;
    }
  }
  function schedule(delay = 1200) {
    const cleanHref = cleanUrl(location.href);
    if (document.visibilityState !== 'visible' || cleanHref === acknowledgedUrl || cleanHref === feedUrl) return;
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
    const signals = collectRawDomSignals(cloned);
    cloned.querySelectorAll('form,input,textarea,select,[contenteditable],[role="textbox"],script,style,noscript').forEach(node => node.remove());
    const mediaPage = isMediaWatchUrl(location.href);
    const fallback = cloned.querySelector('article,main,[role="main"]') || cloned.body;
    const fallbackText = clean(fallback?.textContent);
    let article;
    if (!mediaPage) {
      try { if (typeof Readability !== 'undefined') article = new Readability(cloned).parse(); } catch { /* bounded fallback below */ }
    }
    const rawTitle = clean(article?.title || document.title).slice(0, 300);
    // Strip trailing platform suffix noise on media titles while keeping real title
    const title = mediaPage
      ? clean(rawTitle.replace(/\s*[-_|]\s*(哔哩哔哩_bilibili|bilibili|YouTube|小宇宙.*)\s*$/i, '')).slice(0, 300) || rawTitle
      : rawTitle;
    if (mediaPage && (!title || GENERIC_TAG_STOPWORDS.has(title.toLowerCase()))) {
      return null;
    }
    const author = clean(article?.byline || signals.author).slice(0, 120) || null;
    let bodyText;
    if (mediaPage) {
      const synopsis = clean(signals.mediaDesc || signals.metaDesc);
      const hostLabel = (() => {
        try { return new URL(location.href).hostname.replace(/^www\./i, ''); } catch { return 'media'; }
      })();
      if (synopsis.length >= 96) {
        bodyText = synopsis;
      } else if (synopsis || title.length >= 6) {
        bodyText = clean([
          `视听节目：${title}`,
          author ? `创作者：${author}` : '',
          `来源：${hostLabel}`,
          synopsis ? `内容简介：${synopsis}` : '内容简介：视听播放页（已过滤侧栏与弹幕杂音）',
          '按前台可见观看停留时长计量消化深度。',
        ].filter(Boolean).join(' · '));
      } else {
        bodyText = fallbackText;
      }
    } else {
      bodyText = clean(article?.textContent) || fallbackText || clean(signals.metaDesc);
    }
    return {
      url: location.href, title,
      text: bodyText.slice(0, 1000), ts: Date.now(),
      lang: document.documentElement.lang || navigator.language || 'zh-CN',
      channel: inferChannel(location.href),
      author,
      tags: distillPageTags(title, location.href, signals),
    };
  }
  async function capture() {
    timer = null; firstScheduled = 0;
    if (busy) { pending = true; return; }
    const cleanHref = cleanUrl(location.href);
    if (document.visibilityState !== 'visible' || cleanHref === acknowledgedUrl || cleanHref === feedUrl) return;
    busy = true; lastAttempt = Date.now();
    let retry = false;
    const url = location.href;
    try {
      const policy = await message({ type: 'CAN_COLLECT' });
      if (!policy?.ok) { retry = true; return; }
      if (policy.enabled && !policy.allowed && policy.feedMode && url === location.href && document.visibilityState === 'visible') {
        // Dual-Ledger Feed Mode: track foreground dwell & scroll rhythm only; NEVER scrape feed DOM text.
        feedUrl = cleanUrl(url);
        feedStartedAt = Date.now();
        feedVisibleSince = document.visibilityState === 'visible' ? Date.now() : 0;
        feedDwellMs = 0;
        feedScrollBursts = 0;
        feedLastBurstY = Number(window.scrollY || 0);
        feedLastFlushedDwellMs = 0;
        feedLastFlushedAt = Date.now();
        feedNudged = false;
        retryDelay = 5000;
        return;
      }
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
      flushFeedTelemetry(true);
      schedule(0);
    }
  });
  document.addEventListener('visibilitychange', () => {
    const cleanHref = cleanUrl(location.href);
    if (document.visibilityState === 'visible') {
      if (acknowledgedUrl && cleanHref === acknowledgedUrl) visibleSince = Date.now();
      else if (feedUrl && cleanHref === feedUrl) feedVisibleSince = Date.now();
      else schedule(300);
    } else {
      flushVisitTelemetry(false);
      flushFeedTelemetry(false);
    }
  });
  window.addEventListener('scroll', updateScrollDepth, { passive: true });
  window.addEventListener('pagehide', () => {
    flushVisitTelemetry(true);
    flushFeedTelemetry(true);
  });
  window.addEventListener('pageshow', () => schedule(300));
  window.addEventListener('popstate', () => {
    const cleanHref = cleanUrl(location.href);
    if (acknowledgedUrl && cleanHref !== acknowledgedUrl) flushVisitTelemetry(true);
    if (feedUrl && cleanHref !== feedUrl) flushFeedTelemetry(true);
    schedule(300);
  });
  new MutationObserver(() => schedule()).observe(document.documentElement, { childList: true, subtree: true, characterData: true });
  // Content scripts run in an isolated world: patching history here does not intercept page-world SPA navigation.
  setInterval(() => {
    const cleanHref = cleanUrl(location.href);
    if (observedUrl !== location.href) {
      if (acknowledgedUrl && cleanHref !== acknowledgedUrl) flushVisitTelemetry(true);
      if (feedUrl && cleanHref !== feedUrl) flushFeedTelemetry(true);
      observedUrl = location.href;
      if (document.visibilityState === 'visible') schedule(300);
    } else if (document.visibilityState === 'visible') {
      if (acknowledgedUrl && cleanHref === acknowledgedUrl && Date.now() - lastFlushedAt >= 30000) {
        flushVisitTelemetry(false);
      }
      if (feedUrl && cleanHref === feedUrl && Date.now() - feedLastFlushedAt >= 15000) {
        flushFeedTelemetry(false);
      }
    }
  }, 1000);
  schedule(300);
})();
