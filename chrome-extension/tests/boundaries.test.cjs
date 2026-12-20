const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const core = require('../collector-core.js');
const source = file => fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
const tick = () => new Promise(setImmediate);

async function worker() {
  let listener, accessLevel, stored = {};
  const chrome = {
    runtime: { id: 'id', getURL: name => `chrome-extension://id/${name}`, getManifest: () => ({ version: 'test' }),
      onMessage: { addListener: value => { listener = value; } }, onInstalled: { addListener() {} }, onStartup: { addListener() {} } },
    alarms: { get: async () => null, create: async () => {}, onAlarm: { addListener() {} } },
    storage: { local: {
      get: async keys => structuredClone(Object.fromEntries(keys.map(key => [key, stored[key]]))),
      set: async value => Object.assign(stored, structuredClone(value)), remove: async keys => keys.forEach(key => delete stored[key]),
      setAccessLevel: async value => { accessLevel = value.accessLevel; },
    } },
    tabs: { get: async () => ({ url: 'https://example.test/article', incognito: false }), query: async () => [], sendMessage: async () => {} },
  };
  vm.runInNewContext(source('background.js'), { chrome, IDMCollector: core, importScripts() {}, fetch, URL });
  const send = (message, sender) => new Promise(resolve => { assert.equal(listener(message, sender, resolve), true); });
  const popup = { id: 'id', url: chrome.runtime.getURL('popup.html') };
  const content = { id: 'id', tab: { id: 1, incognito: false }, frameId: 0, url: 'https://example.test/article' };
  await send({ type: 'GET_STATUS' }, popup);
  return { send, popup, content, accessLevel, setTabUrl: url => { chrome.tabs.get = async () => ({ url, incognito: false }); } };
}
test('worker storage is trusted-only; content gets policy but cannot read/control queue', async () => {
  const w = await worker(); assert.equal(w.accessLevel, 'TRUSTED_CONTEXTS');
  for (const type of ['GET_STATUS', 'GET_SETTINGS', 'UPDATE_SETTINGS', 'CLEAR_QUEUE', 'FLUSH_NOW', 'RETRY_BLOCKED']) {
    assert.equal((await w.send({ type }, w.content)).reason, 'unauthorized');
  }
  const policy = await w.send({ type: 'CAN_COLLECT' }, w.content);
  assert.deepEqual(Object.keys(policy).sort(), ['allowed', 'enabled', 'feedMode', 'minTextLength', 'ok']);
});
test('foreign sender, subframe and incognito cannot ingest', async () => {
  const w = await worker();
  for (const sender of [{ ...w.content, id: 'other' }, { ...w.content, frameId: 2 }, { ...w.content, tab: { incognito: true } }, { ...w.popup, url: 'chrome-extension://id/other.html' }]) {
    assert.equal((await w.send({ type: 'INGEST_ITEM' }, sender)).reason, 'unauthorized');
  }
});
test('worker rejects payload origin spoofing and validates popup settings', async () => {
  const w = await worker();
  assert.equal((await w.send({ type: 'UPDATE_SETTINGS', payload: { endpoint: 'https://remote.test/collect' } }, w.popup)).reason, 'invalid_endpoint');
  assert.equal((await w.send({ type: 'UPDATE_SETTINGS', payload: { enabled: true } }, w.popup)).ok, true);
  assert.equal((await w.send({ type: 'INGEST_ITEM', payload: { url: 'https://other.test/' } }, w.content)).reason, 'invalid_url');
});
test('worker uses current browser tab URL after SPA navigation instead of stale sender URL', async () => {
  const w = await worker();
  await w.send({ type: 'UPDATE_SETTINGS', payload: { enabled: true } }, w.popup);
  const payload = { url: 'https://example.test/spa', title: 'SPA', text: 'Synthetic '.repeat(20), ts: 1790208000000 };
  w.setTabUrl(payload.url);
  assert.equal((await w.send({ type: 'INGEST_ITEM', payload }, w.content)).reason, 'queued');
  assert.equal((await w.send({ type: 'INGEST_ITEM', payload: { ...payload, url: w.content.url } }, w.content)).reason, 'invalid_url');
});

function contentFixture(reply) {
  let now = 100000, nextId = 0, clones = 0, mutation;
  const timers = new Map(), intervals = [], requests = [], listeners = {};
  const location = { href: 'https://example.test/first' };
  const cloned = { querySelectorAll: () => [], querySelector: () => ({ textContent: 'Synthetic article. '.repeat(20) }) };
  const document = { visibilityState: 'visible', title: 'Synthetic title', documentElement: { lang: 'en' },
    querySelector: () => null, cloneNode: () => { clones++; return cloned; }, addEventListener: (name, fn) => { listeners[name] = fn; } };
  const chrome = { runtime: { onMessage: { addListener: fn => { listeners.settings = fn; } },
    sendMessage: (message, callback) => { requests.push(message); reply(message, callback); } } };
  class Clock extends Date { static now() { return now; } }
  vm.runInNewContext(source('content.js'), {
    chrome, location, document, navigator: { language: 'en' }, Date: Clock,
    window: { addEventListener: (name, fn) => { listeners[name] = fn; } },
    MutationObserver: class { constructor(callback) { mutation = callback; } observe() {} },
    setTimeout: (fn, delay) => { const id = ++nextId; timers.set(id, { fn, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id), setInterval: fn => intervals.push(fn),
  });
  return {
    requests, location, clones: () => clones, mutation: () => mutation(), settings: () => listeners.settings({ type: 'COLLECTION_SETTINGS_CHANGED' }),
    poll: () => intervals.forEach(fn => fn()),
    async advance(ms) {
      now += ms;
      for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
      await tick();
    },
  };
}
test('static document is scheduled immediately; disabled policy prevents DOM extraction', async () => {
  const c = contentFixture((_message, callback) => callback({ ok: true, enabled: false, allowed: true, minTextLength: 80 }));
  await c.advance(301);
  assert.equal(c.requests.length, 1); assert.equal(c.requests[0].type, 'CAN_COLLECT'); assert.equal(c.clones(), 0);
});
test('rejected enqueue can retry unchanged text; only acknowledged fingerprint suppresses duplicates', async () => {
  let ingests = 0;
  const c = contentFixture((message, callback) => callback(message.type === 'CAN_COLLECT'
    ? { ok: true, enabled: true, allowed: true, minTextLength: 80 }
    : (++ingests === 1 ? { ok: false, reason: 'queue_full' } : { ok: true, reason: 'queued' })));
  await c.advance(301); assert.equal(ingests, 1);
  await c.advance(5001); assert.equal(ingests, 2);
  c.mutation(); await c.advance(5001); assert.equal(ingests, 2);
});
test('slow policy plus SPA navigation retains pending capture after busy finishes', async () => {
  let initialPolicy, calls = 0, ingests = 0;
  const policy = { ok: true, enabled: true, allowed: true, minTextLength: 80 };
  const c = contentFixture((message, callback) => {
    if (message.type === 'CAN_COLLECT') { if (++calls === 1) initialPolicy = callback; else callback(policy); }
    else { ingests++; callback({ ok: true, reason: 'queued' }); }
  });
  await c.advance(301); c.location.href = 'https://example.test/new-spa'; c.poll(); await c.advance(5001);
  initialPolicy(policy); await tick(); await c.advance(301);
  assert.equal(calls, 2); assert.equal(ingests, 1);
  assert.equal(c.requests.find(message => message.type === 'INGEST_ITEM').payload.url, c.location.href);
});
test('continuous DOM mutations cannot indefinitely postpone initial capture', async () => {
  let calls = 0;
  const c = contentFixture((_message, callback) => { calls++; callback({ ok: true, enabled: false, allowed: true }); });
  for (let i = 0; i < 11; i++) { c.mutation(); await c.advance(500); }
  assert.ok(calls >= 1);
});
test('Readability extraction clones DOM only once, infers domain channels, and suppresses post-ack mutations', async () => {
  let now = 100000, nextId = 0, clones = 0, mutation;
  const timers = new Map(), requests = [];
  const location = { href: 'https://github.com/org/repo#readme' };
  const cloned = {
    querySelectorAll: () => [],
    querySelector: () => ({ textContent: 'Fallback content before Readability mutates DOM. '.repeat(4) }),
  };
  const document = {
    visibilityState: 'visible', title: 'Repo Guide', documentElement: { lang: 'en' },
    querySelector: () => null, cloneNode: () => { clones++; return cloned; }, addEventListener() {},
  };
  class FakeReadability {
    constructor(doc) {
      // Simulate Readability mutating the passed clone before returning empty article text.
      doc.querySelector = () => null;
    }
    parse() { return { title: '', textContent: '' }; }
  }
  const chrome = {
    runtime: {
      onMessage: { addListener() {} },
      sendMessage: (msg, cb) => {
        requests.push(msg);
        cb(msg.type === 'CAN_COLLECT'
          ? { ok: true, enabled: true, allowed: true, minTextLength: 40 }
          : { ok: true, reason: 'queued' });
      },
    },
  };
  class Clock extends Date { static now() { return now; } }
  vm.runInNewContext(source('content.js'), {
    chrome, location, document, navigator: { language: 'en' }, Date: Clock, URL,
    Readability: FakeReadability,
    window: { addEventListener() {} },
    MutationObserver: class { constructor(cb) { mutation = cb; } observe() {} },
    setTimeout: (fn, delay) => { const id = ++nextId; timers.set(id, { fn, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id), setInterval() {},
  });
  now += 301;
  for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
  await tick();
  assert.equal(clones, 1);
  const ingest = requests.find(r => r.type === 'INGEST_ITEM');
  assert.equal(ingest.payload.channel, 'edu');
  assert.ok(ingest.payload.text.includes('Fallback content'));
  const requestsAfterAck = requests.length;
  mutation();
  now += 5001;
  for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
  await tick();
  assert.equal(requests.length, requestsAfterAck);
  assert.equal(clones, 1);
});
test('content script reports active dwell and scroll depth on visibility hide after acknowledgement', async () => {
  let now = 200000, nextId = 0;
  const timers = new Map(), requests = [], docListeners = {}, winListeners = {};
  const location = { href: 'https://arxiv.org/abs/2604.0001' };
  const cloned = { querySelectorAll: () => [], querySelector: () => ({ textContent: 'Deep reading technical article text. '.repeat(5) }) };
  const document = {
    visibilityState: 'visible', title: 'ArXiv Paper',
    documentElement: { lang: 'en', scrollHeight: 2000 },
    querySelector: () => null, cloneNode: () => cloned,
    addEventListener: (name, fn) => { docListeners[name] = fn; },
  };
  const win = {
    innerHeight: 800, scrollY: 700,
    addEventListener: (name, fn) => { winListeners[name] = fn; },
  };
  const chrome = {
    runtime: {
      onMessage: { addListener() {} },
      sendMessage: (msg, cb) => {
        requests.push(msg);
        cb(msg.type === 'CAN_COLLECT'
          ? { ok: true, enabled: true, allowed: true, minTextLength: 40 }
          : { ok: true, reason: 'queued' });
      },
    },
  };
  class Clock extends Date { static now() { return now; } }
  let intervalFn = null;
  vm.runInNewContext(source('content.js'), {
    chrome, location, document, navigator: { language: 'en' }, Date: Clock, URL,
    window: win,
    MutationObserver: class { observe() {} },
    setTimeout: (fn, delay) => { const id = ++nextId; timers.set(id, { fn, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id),
    setInterval: fn => { intervalFn = fn; },
  });
  now += 301;
  for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
  await tick();
  // User scrolls and reads actively in visible window for 31s -> live heartbeat fires
  win.scrollY = 1000;
  winListeners.scroll();
  now += 31000;
  intervalFn();
  await tick();
  const heartbeatVisits = requests.filter(r => r.type === 'RECORD_VISIT');
  assert.equal(heartbeatVisits.length, 1);
  assert.equal(heartbeatVisits[0].payload.activeDwellMs, 31000);
  assert.equal(heartbeatVisits[0].payload.maxScrollPct, 90);
  // Hiding + pagehide with zero further elapsed dwell does not send duplicate telemetry
  document.visibilityState = 'hidden';
  docListeners.visibilitychange();
  winListeners.pagehide();
  await tick();
  assert.equal(requests.filter(r => r.type === 'RECORD_VISIT').length, 1);
});

test('content script distills clean page nutrition tags and author while rejecting SEO boilerplate', async () => {
  let now = 300000, nextId = 0;
  const timers = new Map(), requests = [];
  const location = { href: 'https://douban.com/review/100200/' };
  const metaNodes = [
    { tagName: 'META', getAttribute: k => (k === 'property' ? 'article:tag' : k === 'content' ? 'IMAX声效' : null) },
    { tagName: 'META', getAttribute: k => (k === 'name' ? 'keywords' : k === 'content' ? '豆瓣,首页,官方,丹尼斯·维伦纽瓦,https://bad.com' : null) },
    { tagName: 'META', getAttribute: k => (k === 'name' ? 'author' : k === 'content' ? '林深' : null) },
  ];
  const cloned = {
    querySelectorAll: selector => selector.includes('article:tag') ? metaNodes : [],
    querySelector: () => ({ textContent: '这是一篇关于科幻电影声场与摄影构图的深度影评长文。'.repeat(6) }),
  };
  const document = {
    visibilityState: 'visible',
    title: '《沙丘2》视听语言与沙漠美学影评【原创】',
    documentElement: { lang: 'zh-CN' },
    querySelector: () => null,
    cloneNode: () => cloned,
    addEventListener() {},
  };
  const chrome = {
    runtime: {
      onMessage: { addListener() {} },
      sendMessage: (msg, cb) => {
        requests.push(msg);
        cb(msg.type === 'CAN_COLLECT'
          ? { ok: true, enabled: true, allowed: true, minTextLength: 40 }
          : { ok: true, reason: 'queued' });
      },
    },
  };
  class Clock extends Date { static now() { return now; } }
  vm.runInNewContext(source('content.js'), {
    chrome, location, document, navigator: { language: 'zh-CN' }, Date: Clock, URL,
    window: { addEventListener() {} },
    MutationObserver: class { observe() {} },
    setTimeout: (fn, delay) => { const id = ++nextId; timers.set(id, { fn, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id), setInterval() {},
  });
  now += 301;
  for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
  await tick();
  const ingest = requests.find(r => r.type === 'INGEST_ITEM');
  assert.equal(ingest.payload.author, '林深');
  assert.deepEqual([...ingest.payload.tags], ['IMAX声效', '沙丘2', '丹尼斯·维伦纽瓦', '影评']);
});

test('content script extracts clean synopsis and creator on video watch pages instead of noisy sidebar chrome', async () => {
  let now = 400000, nextId = 0;
  const timers = new Map(), requests = [];
  const location = { href: 'https://www.bilibili.com/video/BV1xx411c7mD/' };
  const domNodes = [
    { tagName: 'DIV', id: 'v_desc', className: 'basic-desc-info', textContent: '本期用实验演示为什么太空望远镜需要中红外波段制冷。' },
    { tagName: 'A', id: '', className: 'up-name', textContent: '深空观测站' },
  ];
  const cloned = {
    querySelectorAll: selector => selector.includes('#v_desc') ? domNodes : [],
    querySelector: () => ({ textContent: '登录 投币 收藏 转发 弹幕列表 接下来播放 03:41 无关推荐流噪音 '.repeat(10) }),
  };
  const document = {
    visibilityState: 'visible',
    title: '【天文科普】韦伯望远镜是如何看穿星际尘埃的？_哔哩哔哩_bilibili',
    documentElement: { lang: 'zh-CN' },
    querySelector: () => null,
    cloneNode: () => cloned,
    addEventListener() {},
  };
  const chrome = {
    runtime: {
      onMessage: { addListener() {} },
      sendMessage: (msg, cb) => {
        requests.push(msg);
        cb(msg.type === 'CAN_COLLECT'
          ? { ok: true, enabled: true, allowed: true, minTextLength: 80 }
          : { ok: true, reason: 'queued' });
      },
    },
  };
  class Clock extends Date { static now() { return now; } }
  vm.runInNewContext(source('content.js'), {
    chrome, location, document, navigator: { language: 'zh-CN' }, Date: Clock, URL,
    window: { addEventListener() {} },
    MutationObserver: class { observe() {} },
    setTimeout: (fn, delay) => { const id = ++nextId; timers.set(id, { fn, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id), setInterval() {},
  });
  now += 301;
  for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
  await tick();
  const ingest = requests.find(r => r.type === 'INGEST_ITEM');
  assert.ok(ingest, 'video watch page with short clean synopsis still meets minTextLength via structured composition');
  assert.equal(ingest.payload.title, '【天文科普】韦伯望远镜是如何看穿星际尘埃的？');
  assert.equal(ingest.payload.author, '深空观测站');
  assert.equal(ingest.payload.text.includes('无关推荐流噪音'), false);
  assert.equal(ingest.payload.text.includes('中红外波段制冷'), true);
  assert.deepEqual([...ingest.payload.tags], ['天文科普', '天体物理']);
});

test('content script in feedMode never clones or scrapes DOM text and reports foreground rhythm via RECORD_FEED', async () => {
  let now = 500000, nextId = 0, clonedCount = 0;
  let onVisChange = null, onScroll = null;
  const timers = new Map(), requests = [];
  const location = { href: 'https://www.weibo.com/' };
  const win = {
    scrollY: 0,
    innerHeight: 900,
    addEventListener: (ev, fn) => { if (ev === 'scroll') onScroll = fn; },
  };
  const document = {
    visibilityState: 'visible',
    title: '微博 – 随时随地发现新鲜事',
    documentElement: { lang: 'zh-CN', scrollHeight: 5000 },
    querySelector: () => { throw new Error('must not inspect DOM in feedMode'); },
    cloneNode: () => { clonedCount++; throw new Error('must not clone DOM in feedMode'); },
    addEventListener: (ev, fn) => { if (ev === 'visibilitychange') onVisChange = fn; },
  };
  const chrome = {
    runtime: {
      onMessage: { addListener() {} },
      sendMessage: (msg, cb) => {
        requests.push(msg);
        cb(msg.type === 'CAN_COLLECT'
          ? { ok: true, enabled: true, allowed: false, feedMode: true, minTextLength: 80 }
          : { ok: true, reason: 'recorded' });
      },
    },
  };
  class Clock extends Date { static now() { return now; } }
  vm.runInNewContext(source('content.js'), {
    chrome, location, document, navigator: { language: 'zh-CN' }, Date: Clock, URL,
    window: win,
    MutationObserver: class { observe() {} },
    setTimeout: (fn, delay) => { const id = ++nextId; timers.set(id, { fn, due: now + delay }); return id; },
    clearTimeout: id => timers.delete(id), setInterval() {},
  });
  now += 301;
  for (const [id, timer] of [...timers]) if (timer.due <= now) { timers.delete(id); timer.fn(); }
  await tick();

  // Simulate 2 vertical scroll bursts + 45s foreground browsing, then hide tab
  win.scrollY = 520; onScroll();
  win.scrollY = 1100; onScroll();
  now += 45000;
  document.visibilityState = 'hidden';
  onVisChange();
  await tick();

  assert.equal(clonedCount, 0);
  assert.equal(requests.some(r => r.type === 'INGEST_ITEM'), false);
  const feedMsg = requests.find(r => r.type === 'RECORD_FEED');
  assert.ok(feedMsg);
  assert.equal(feedMsg.payload.channel, 'soc');
  assert.equal(feedMsg.payload.activeDwellMs, 45000);
  assert.equal(feedMsg.payload.scrollBursts, 2);
});
