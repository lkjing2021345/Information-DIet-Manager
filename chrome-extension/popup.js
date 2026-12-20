'use strict';
const $ = id => document.getElementById(id);
const reasons = {
  invalid_token: '密钥格式不正确，请复制完整的采集密钥', not_paired: '请先配对本机采集密钥，现有队列仍保留',
  http_401: '采集密钥无效，请重新配对；记录仍保留', http_403: '权限或来源被拒绝，请检查采集密钥和本地服务配置',
  disabled: '采集与同步已暂停', filtered: '页面被净菜规则或域名名单跳过', queue_full: '队列已满，新增记录被拒收',
  invalid_record: '记录格式不合格', invalid_url: '页面地址不合格', invalid_ack: '服务响应不符合入库确认契约，记录仍保留',
  invalid_settings: '配置不合格，请检查数值和域名', invalid_endpoint: '仅允许本机 HTTP/HTTPS 地址，路径须为 /collect',
  invalid_storage: '本地队列格式异常，未覆盖已有数据', storage_error: '本地存储或扩展操作失败，请重试',
  unauthorized: '此页面无权执行该操作', network_error: '连接失败或超时，记录保留并等待重试',
  migrated_settings_reset: '旧配置部分无效，已暂停并恢复默认值；请检查配置再开启',
  pairing_rejected: '本机已拒绝本次配对请求', pairing_expired: '配对请求已过期，请重新点击一键配对',
};
const MODE_HINTS = {
  sync: '跟随本地工作台联动',
  balanced: '均衡膳食 · 仅在连续短促快刷时轻提醒',
  deep_work: '原切深读 · 对娱乐与社交短促零食轻提醒',
  exploration: '风味漫游 · 卸下主题设限，自由探索跨界内容',
  detox: '低钠清淡 · 收敛娱乐、社交与高频资讯过载',
};
const SERVER_MODE_LABELS = {
  balanced: '均衡膳食',
  deep_work: '原切深读',
  exploration: '风味漫游',
  detox: '低钠清淡',
};
function explain(reason) {
  return reasons[reason] || (/^http_\d+$/.test(reason || '') ? '服务返回 HTTP ' + reason.slice(5) : reason || '未知错误');
}
function request(type, payload) {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendMessage({ type, payload }, response => {
      if (chrome.runtime.lastError) reject(new Error('无法连接扩展后台，请重新打开弹窗'));
      else if (!response) reject(new Error('扩展没有返回结果'));
      else resolve(response);
    });
  });
}

let enabled = false;
let currentSettings = structuredClone(IDMCollector.DEFAULT_SETTINGS);
let activeTabInfo = { url: '', host: '', isHttp: false, isLoopback: false };
const operations = new Set();

function updateButtons() {
  const busySettings = operations.has('settings');
  for (const id of ['toggleBtn', 'saveBtn', 'pairBtn']) {
    if ($(id)) $(id).disabled = busySettings;
  }
  for (const id of ['flushBtn', 'retryBtn']) $(id).disabled = operations.has('sync');
  $('clearBtn').disabled = operations.has('clear');
}

const formatTime = value => Number.isFinite(value) && value > 0
  ? new Date(value).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
  : '';

function isLoopbackHost(host) {
  return ['localhost', '0.0.0.0', '::1'].includes(host)
    || host.endsWith('.localhost')
    || /^127\./.test(host)
    || /^::ffff:7f[0-9a-f]{2}:/.test(host);
}

function findMatchingBlockedRule(host, blockedDomains) {
  if (!host || !Array.isArray(blockedDomains)) return null;
  return blockedDomains.find(domain => host === domain || host.endsWith('.' + domain)) || null;
}

async function detectActiveTab() {
  if (!chrome.tabs?.query) return;
  try {
    const activeTabs = await chrome.tabs.query({ active: true, currentWindow: true });
    let candidate = activeTabs?.[0] || null;
    if (!candidate?.url || candidate.url.startsWith('chrome-extension://')) {
      const allWindowTabs = await chrome.tabs.query({ currentWindow: true });
      const httpTab = [...(allWindowTabs || [])].reverse().find(t => /^https?:\/\//i.test(t.url || ''));
      if (httpTab) candidate = httpTab;
    }
    if (!candidate?.url) {
      activeTabInfo = { url: '', host: '', isHttp: false, isLoopback: false };
      return;
    }
    const parsed = new URL(candidate.url);
    const isHttp = ['http:', 'https:'].includes(parsed.protocol);
    const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '').replace(/\.$/, '');
    activeTabInfo = {
      url: candidate.url,
      host: host || parsed.protocol.replace(':', ''),
      isHttp,
      isLoopback: isHttp && isLoopbackHost(host),
    };
  } catch {
    activeTabInfo = { url: '', host: '', isHttp: false, isLoopback: false };
  }
}

function renderActiveSiteCard() {
  const hostEl = $('activeSiteHost');
  const badgeEl = $('activeSiteBadge');
  const descEl = $('activeSiteDesc');
  const actionBtn = $('toggleSiteBlockBtn');
  if (!hostEl || !badgeEl || !descEl || !actionBtn) return;

  if (!activeTabInfo.url || !activeTabInfo.isHttp || activeTabInfo.isLoopback) {
    hostEl.textContent = activeTabInfo.isLoopback ? `${activeTabInfo.host}（本机回环）` : '浏览器系统页 / 新标签页';
    badgeEl.className = 'site-badge is-muted';
    badgeEl.textContent = '天然隔离';
    descEl.textContent = '本机服务与浏览器内部页面绝不采集';
    actionBtn.hidden = true;
    return;
  }

  hostEl.textContent = activeTabInfo.host;
  actionBtn.hidden = false;
  const matchedBlock = findMatchingBlockedRule(activeTabInfo.host, currentSettings.blockedDomains);
  if (matchedBlock) {
    badgeEl.className = 'site-badge is-blocked';
    badgeEl.textContent = '不记录此站';
    descEl.textContent = matchedBlock === activeTabInfo.host
      ? '已列入不记录名单，浏览不留痕'
      : `继承父域名 ${matchedBlock} 免记录规则`;
    actionBtn.textContent = '恢复记录';
    actionBtn.className = 'site-action-btn is-restore';
    return;
  }

  actionBtn.textContent = '不记录此站';
  actionBtn.className = 'site-action-btn';

  if (currentSettings.smartFilter !== false && IDMCollector.isNoiseUrl(activeTabInfo.url)) {
    if (typeof IDMCollector.isPortalFeedUrl === 'function' && IDMCollector.isPortalFeedUrl(activeTabInfo.url)) {
      badgeEl.className = 'site-badge is-noise';
      badgeEl.textContent = '瀑布流仅计节律';
      descEl.textContent = '仅记录停留节律，不抓取刷流正文入归档';
      return;
    }
    badgeEl.className = 'site-badge is-noise';
    badgeEl.textContent = '净菜自动跳过';
    descEl.textContent = '搜索结果、登录结算或工具页自动免录';
    return;
  }

  if (!enabled) {
    badgeEl.className = 'site-badge is-muted';
    badgeEl.textContent = '当前已暂停';
    descEl.textContent = '点击右上角「开启」后正常收录本页食材';
    return;
  }

  badgeEl.className = 'site-badge is-recording';
  badgeEl.textContent = '● 正常收录食材';
  descEl.textContent = '自动提纯标题、摘要、标签与阅读深度';
}

function renderDietModeBar(localMode, serverMode) {
  const mode = localMode || 'sync';
  for (const btn of document.querySelectorAll('#dietModeBar .mode-pill')) {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', String(active));
  }
  if (mode === 'sync') {
    const label = SERVER_MODE_LABELS[serverMode] || '均衡膳食';
    $('dietModeHint').textContent = `跟随工作台 · ${label}`;
  } else {
    $('dietModeHint').textContent = MODE_HINTS[mode] || MODE_HINTS.sync;
  }
}

async function refresh() {
  const [status] = await Promise.all([request('GET_STATUS'), detectActiveTab()]);
  if (!status.ok) throw new Error(explain(status.reason));
  enabled = status.enabled;

  const orb = $('statusOrb');
  orb.className = !enabled ? 'orb' : (status.paired ? 'orb is-live' : 'orb is-unpaired');

  const toggle = $('toggleBtn');
  toggle.textContent = enabled ? '暂停' : '开启';
  toggle.classList.toggle('is-active', enabled);

  const pairBadge = $('pairBadge');
  pairBadge.textContent = status.paired ? '● 已连接本机' : '○ 待握手配对';
  pairBadge.classList.toggle('is-paired', Boolean(status.paired));

  updateButtons();
  $('ackCount').textContent = status.stats.acknowledged || 0;
  $('queueSize').textContent = status.queueSize;
  $('blockedCount').textContent = status.blockedCount;
  $('blockedCount').classList.toggle('is-alert', status.blockedCount > 0);

  $('lastError').textContent = status.stats.lastError ? '提示：' + explain(status.stats.lastError) : '';
  $('queueState').textContent = !enabled
    ? (status.queueSize > 0 ? `已暂停采集；队列中保留 ${status.queueSize} 条待同步。` : '')
    : !status.paired ? '尚未配对本机密钥，已采集记录暂存在扩展本地队列中。'
    : status.syncing ? '正在与本机工作台同步入库…'
    : status.queueSize === 0 ? ''
    : status.blockedCount === status.queueSize ? '存在异常记录，请检查本机服务后点击「重试异常」。'
    : status.nextRetryAt > Date.now() ? `下次自动重试：${formatTime(status.nextRetryAt)}`
    : '';

  renderDietModeBar(status.localDietMode || currentSettings.localDietMode, status.serverDietMode);
  renderActiveSiteCard();
}

function populate(settings) {
  currentSettings = structuredClone(settings);
  for (const key of ['endpoint', 'apiToken', 'flushIntervalMinutes', 'minTextLength']) {
    if ($(key)) $(key).value = settings[key];
  }
  if ($('smartFilter')) $('smartFilter').checked = settings.smartFilter !== false;
  if ($('ambientNudge')) $('ambientNudge').checked = settings.ambientNudge !== false;
  $('blockedDomains').value = settings.blockedDomains.join('\n');
  renderDietModeBar(settings.localDietMode, 'balanced');
  renderActiveSiteCard();
}

async function action(task, group = 'settings') {
  if (operations.has(group)) return;
  operations.add(group);
  updateButtons();
  try { await task(); } catch (error) { $('result').textContent = error.message; }
  finally {
    operations.delete(group);
    updateButtons();
    await refresh().catch(error => { $('result').textContent = error.message; });
  }
}

async function update(patch) {
  const response = await request('UPDATE_SETTINGS', patch);
  if (!response.ok) throw new Error(explain(response.reason));
  populate(response.settings);
  return response.settings;
}

$('openStudioBtn').addEventListener('click', async () => {
  let studioOrigin = 'http://127.0.0.1:8000/';
  try {
    studioOrigin = new URL(($('endpoint').value || currentSettings.endpoint || studioOrigin).trim()).origin + '/';
  } catch { /* fallback to default local origin */ }
  if (chrome.tabs?.create) await chrome.tabs.create({ url: studioOrigin });
  else window.open(studioOrigin, '_blank', 'noopener');
});

$('toggleBtn').addEventListener('click', () => action(async () => {
  const nextEnabled = !enabled;
  await update({ enabled: nextEnabled });
  $('result').textContent = nextEnabled ? '已开启。新浏览页面将按净菜规则收录。' : '已暂停采集与同步，队列保留。';
}));

$('toggleSiteBlockBtn').addEventListener('click', () => action(async () => {
  if (!activeTabInfo.isHttp || activeTabInfo.isLoopback || !activeTabInfo.host) return;
  const host = activeTabInfo.host;
  const matched = findMatchingBlockedRule(host, currentSettings.blockedDomains);
  let nextBlocked;
  if (matched) {
    nextBlocked = currentSettings.blockedDomains.filter(d => d !== matched && d !== host);
    await update({ blockedDomains: nextBlocked });
    $('result').textContent = `已恢复记录 ${matched}。`;
  } else {
    nextBlocked = [...new Set([...currentSettings.blockedDomains, host])];
    await update({ blockedDomains: nextBlocked });
    $('result').textContent = `已将 ${host} 加入不记录名单。`;
  }
}));

for (const btn of document.querySelectorAll('#dietModeBar .mode-pill')) {
  btn.addEventListener('click', () => action(async () => {
    const mode = btn.dataset.mode || 'sync';
    await update({ localDietMode: mode });
    $('result').textContent = mode === 'sync'
      ? '已切换为跟随本地工作台食谱。'
      : `随身食谱已切换为「${btn.textContent}」。`;
  }));
}

$('smartFilter').addEventListener('change', () => action(async () => {
  const on = Boolean($('smartFilter').checked);
  await update({ smartFilter: on });
  $('result').textContent = on ? '已开启净菜过滤（自动跳过搜索页与纯首页）。' : '已关闭净菜过滤。';
}));

$('ambientNudge').addEventListener('change', () => action(async () => {
  const on = Boolean($('ambientNudge').checked);
  await update({ ambientNudge: on });
  $('result').textContent = on ? '已开启网页端饮食节律轻提醒。' : '已关闭网页端饮食节律轻提醒。';
}));

$('saveBtn').addEventListener('click', () => action(async () => {
  await update({
    endpoint: $('endpoint').value.trim(),
    apiToken: $('apiToken').value.trim(),
    flushIntervalMinutes: Number($('flushIntervalMinutes').value),
    minTextLength: Number($('minTextLength').value),
    smartFilter: Boolean($('smartFilter').checked),
    ambientNudge: Boolean($('ambientNudge').checked),
    blockedDomains: $('blockedDomains').value.split(/\r?\n/).map(value => value.trim()).filter(Boolean),
  });
  $('result').textContent = '配置已保存。';
}));

$('pairBtn').addEventListener('click', () => action(async () => {
  const res = await request('REQUEST_PAIRING', { endpoint: $('endpoint').value.trim() });
  if (!res.ok) throw new Error(explain(res.reason));
  $('pairHint').textContent = '请在网页工作台点击允许配对 · 校验码：' + res.verificationCode;
  $('result').textContent = '配对请求已发出（校验码 ' + res.verificationCode + '），等待本机确认…';
}));

async function checkPendingPairing() {
  const st = await request('PAIRING_STATUS').catch(() => null);
  if (!st?.ok || !st.pending) return;
  $('pairHint').textContent = '等待本机确认配对 · 校验码：' + st.verificationCode;
  const claim = await request('POLL_PAIRING').catch(() => null);
  if (!claim) return;
  if (claim.ok && claim.status === 'approved') {
    populate(claim.settings);
    $('pairHint').textContent = '已完成本机一键握手配对！';
    $('result').textContent = '配对成功，采集密钥已自动写入受限存储。';
    await refresh();
  } else if (!claim.ok && claim.reason !== 'network_error') {
    $('pairHint').textContent = '';
    $('result').textContent = explain(claim.reason);
  }
}

for (const [id, type] of [['flushBtn', 'FLUSH_NOW'], ['retryBtn', 'RETRY_BLOCKED']]) {
  $(id).addEventListener('click', () => action(async () => {
    $('result').textContent = '正在等待服务确认…';
    const response = await request(type);
    if (response.reason) { $('result').textContent = explain(response.reason); return; }
    if (!Number.isInteger(response.attempted)) throw new Error(explain(response.reason));
    $('result').textContent = response.cancelled
      ? '同步已中断，请查看当前待同步队列。'
      : `本次入库 ${response.inserted} 篇，已存在 ${response.duplicates} 篇，失败 ${response.failed} 篇；待同步 ${response.queueSize} 条。`;
  }, 'sync'));
}

$('clearBtn').addEventListener('click', () => action(async () => {
  if (!window.confirm('永久删除待同步队列？这不会删除工作台已经入库的历史记录。')) return;
  const response = await request('CLEAR_QUEUE');
  if (!response.ok) throw new Error(explain(response.reason));
  $('result').textContent = '已清空 ' + response.removed + ' 条待同步记录。';
}, 'clear'));

(async () => {
  try {
    const response = await request('GET_SETTINGS');
    if (!response.ok) throw new Error(explain(response.reason));
    populate(response.settings);
    await refresh();
  } catch (error) {
    $('result').textContent = error.message;
  }
})();

setInterval(() => {
  checkPendingPairing().catch(() => {});
  refresh().catch(error => { $('result').textContent = error.message; });
}, 2000);
