<template>
  <!-- Cold-Start First-Day Onboarding Strip (shown only when unlocked & before snapshot is ready) -->
  <section
    v-if="!isReady && showOnboarding"
    class="diet-receipt onboarding-strip liquid-glass spotlight-card"
    data-testid="cold-start-onboarding"
    @mousemove="onPointerMove"
  >
    <div class="onboarding-body">
      <div class="onboarding-main">
        <div class="onboarding-head">
          <span class="archetype-badge" :class="hasEnoughForSnapshot ? 'tone-emerald' : 'tone-cyan'">
            <span class="archetype-dot"></span>
            <span>{{ onboardingBadge }}</span>
          </span>
          <div v-if="!hasEnoughForSnapshot" class="seed-capsules" aria-hidden="true">
            <span
              v-for="idx in minimumRequired"
              :key="idx"
              class="seed-cap"
              :class="{ filled: idx <= clampedProgressCount }"
            ></span>
          </div>
        </div>
        <p class="onboarding-copy">{{ onboardingCopy }}</p>
      </div>

      <div class="onboarding-actions">
        <button
          v-if="hasEnoughForSnapshot"
          type="button"
          class="receipt-tool-btn primary-cta-pill"
          :disabled="analysis?.status === 'loading'"
          data-testid="onboarding-generate-btn"
          @click="$emit('request-analysis')"
        >
          <span>{{ lang === 'zh' ? '立即点亮饮食图谱 ↗' : 'Generate Diet Snapshot ↗' }}</span>
        </button>
        <button
          v-if="Number(recordsTotal) > 0"
          type="button"
          class="receipt-tool-btn"
          @click="$emit('open-drawer-lens', { lens: 'all', itemId: null })"
        >
          <span>{{ lang === 'zh' ? `查看已收录 (${recordsTotal})` : `View Archive (${recordsTotal})` }}</span>
        </button>
      </div>
    </div>
  </section>

  <section
    v-else-if="isReady"
    class="diet-receipt liquid-glass spotlight-card"
    data-testid="diet-narrative-receipt"
    @mousemove="onPointerMove"
  >
    <!-- Top Editorial Row: Dynamic Reading Archetype Verdict + Export Actions -->
    <div class="receipt-header">
      <div class="archetype-cluster">
        <span class="archetype-badge" :class="`tone-${archetype.tone}`" data-testid="diet-archetype-badge">
          <span class="archetype-dot"></span>
          <span>{{ archetype.badge }}</span>
        </span>
        <p class="archetype-headline" data-testid="diet-narrative-prose">
          {{ archetype.headline }}
        </p>
        <button
          v-if="activeCategory !== 'global'"
          type="button"
          class="receipt-reset-pill"
          @click="$emit('select-category', 'global')"
        >
          {{ lang === 'zh' ? '返回全窗口 ×' : 'All topics ×' }}
        </button>
      </div>

      <div class="receipt-actions">
        <button
          type="button"
          class="receipt-tool-btn"
          :class="{ done: justCopied }"
          data-testid="copy-diet-brief"
          @click="copyMarkdownBrief"
        >
          <svg v-if="!justCopied" viewBox="0 0 24 24" width="13" height="13" stroke="currentColor" stroke-width="1.9" fill="none">
            <rect x="9" y="9" width="11" height="11" rx="2"></rect>
            <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
          </svg>
          <svg v-else viewBox="0 0 24 24" width="13" height="13" stroke="currentColor" stroke-width="2.2" fill="none">
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          <span>{{ justCopied ? (lang === 'zh' ? '已复制' : 'Copied') : (lang === 'zh' ? '复制周报' : 'Copy MD') }}</span>
        </button>

        <button
          type="button"
          class="receipt-tool-btn"
          :class="{ done: justExportedPng }"
          data-testid="export-diet-card"
          @click="exportShareCardPng"
        >
          <svg viewBox="0 0 24 24" width="13" height="13" stroke="currentColor" stroke-width="1.9" fill="none">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
            <polyline points="7 10 12 15 17 10"></polyline>
            <line x1="12" y1="15" x2="12" y2="3"></line>
          </svg>
          <span>{{ justExportedPng ? (lang === 'zh' ? '已存卡片' : 'Saved') : (lang === 'zh' ? '生成分享签' : 'Share PNG') }}</span>
        </button>
      </div>
    </div>

    <!-- 4-Column Architectural Action Stubs (Ticket-Perforated Bento Micro-Strip) -->
    <div class="receipt-stubs-grid">
      <!-- Stub 1: Deep Reading Investment (click opens drawer to Deep lens) -->
      <button
        type="button"
        class="receipt-stub interactive-stub"
        data-testid="narrative-open-deep"
        @click="$emit('open-drawer-lens', { lens: 'deep', itemId: null })"
      >
        <div class="stub-kicker">
          <span>{{ lang === 'zh' ? '深读沉淀' : 'Deep reads' }}</span>
          <span class="stub-arrow">↗</span>
        </div>
        <div class="stub-primary-row">
          <strong class="stub-metric emerald-ink">
            {{ digestionStats.hasDwell ? digestionStats.deepCount : scopedCount }}
          </strong>
          <span class="stub-unit">{{ lang === 'zh' ? '篇' : 'pages' }}</span>
          <span v-if="digestionStats.totalDwellText" class="stub-sub-pill">
            {{ digestionStats.totalDwellText }}
          </span>
        </div>
        <span class="stub-caption">{{ deepStubCaption }}</span>
      </button>

      <!-- Stub 2: 1-Click Unfinished Resume Launcher (or Topic Pillar when 0 unfinished) -->
      <button
        v-if="digestionStats.continueCount > 0"
        type="button"
        class="receipt-stub interactive-stub"
        data-testid="narrative-open-continue"
        @click="$emit('open-drawer-lens', { lens: 'continue', itemId: null })"
      >
        <div class="stub-kicker">
          <span>{{ lang === 'zh' ? '半途待续读' : 'Continue reading' }}</span>
          <span class="stub-progress-tag" v-if="digestionStats.topContinuePct">
            {{ lang === 'zh' ? `读至 ${digestionStats.topContinuePct}%` : `${digestionStats.topContinuePct}%` }}
          </span>
        </div>
        <div class="stub-primary-row">
          <strong class="stub-metric sky-ink">{{ digestionStats.continueCount }}</strong>
          <span class="stub-unit">{{ lang === 'zh' ? '篇未读完' : 'unfinished' }}</span>
        </div>
        <span class="stub-caption truncate-1" :title="digestionStats.topContinueTitle">
          {{ digestionStats.topContinueTitle || (lang === 'zh' ? '点击在右侧抽屉接着读完' : 'Resume in reading trace') }}
        </span>
      </button>

      <button
        v-else
        type="button"
        class="receipt-stub interactive-stub"
        data-testid="narrative-top-topic"
        @click="topTopic && $emit('select-category', activeCategory === topTopic.id ? 'global' : topTopic.id)"
      >
        <div class="stub-kicker">
          <span>{{ lang === 'zh' ? '头号阅读主题' : 'Primary topic' }}</span>
          <span class="stub-arrow">↗</span>
        </div>
        <div class="stub-primary-row">
          <strong class="stub-metric" :style="{ color: topTopic?.color || 'var(--primary-color)' }">
            {{ topTopic ? topTopic.label : '—' }}
          </strong>
          <span v-if="topTopic" class="stub-sub-pill">{{ topTopic.countPct }}%</span>
        </div>
        <span class="stub-caption">
          {{ topTopic?.dwellPct != null
            ? (lang === 'zh' ? `占据 ${topTopic.dwellPct}% 实测阅读时长` : `${topTopic.dwellPct}% of active reading time`)
            : (lang === 'zh' ? '点击联动下方四张统计视图' : 'Click to filter charts below') }}
        </span>
      </button>

      <!-- Stub 3: Cross-Domain Semantic Bridges Spotlight -->
      <button
        type="button"
        class="receipt-stub"
        :class="{ 'interactive-stub': crossBridgeCount > 0 }"
        :disabled="crossBridgeCount <= 0"
        data-testid="narrative-spotlight-bridges"
        @click="crossBridgeCount > 0 && $emit('spotlight-bridges')"
      >
        <div class="stub-kicker">
          <span>{{ lang === 'zh' ? '跨界共鸣桥' : 'Topic bridges' }}</span>
          <span v-if="crossBridgeCount > 0" class="stub-arrow">⚡</span>
        </div>
        <div class="stub-primary-row">
          <strong class="stub-metric accent-ink">{{ crossBridgeCount }}</strong>
          <span class="stub-unit">{{ lang === 'zh' ? '座跨主题连接' : 'bridges' }}</span>
        </div>
        <span class="stub-caption truncate-1">
          {{ topBridgePairText }}
        </span>
      </button>

      <!-- Stub 4: Domain Nutrition Ratio (Top Deep Source vs. Portal Feed / Quick Skim Source) -->
      <div class="receipt-stub static-stub">
        <div class="stub-kicker">
          <span>{{ lang === 'zh' ? '站点注意力流向' : 'Source nutrition' }}</span>
          <span v-if="peakHourTag" class="stub-hour-tag">{{ peakHourTag }}</span>
        </div>
        <div v-if="domainNutrition.deepDomains.length || topFeedHost" class="domain-bars">
          <div v-if="domainNutrition.deepDomains.length" class="dom-row">
            <span class="dom-dot emerald-bg"></span>
            <span class="dom-name truncate-1">{{ domainNutrition.deepDomains[0].host }}</span>
            <strong class="dom-val">{{ domainNutrition.deepDomains[0].dwellLabel }}</strong>
          </div>
          <div v-if="topFeedHost" class="dom-row" data-testid="receipt-feed-host">
            <span class="dom-dot amber-bg"></span>
            <span class="dom-name truncate-1">{{ topFeedHost.host }}</span>
            <span class="dom-skim">{{ lang === 'zh' ? `刷流 ${topFeedHost.dwellLabel}` : `feed ${topFeedHost.dwellLabel}` }}</span>
          </div>
          <div v-else-if="domainNutrition.skimDomains.length" class="dom-row">
            <span class="dom-dot amber-bg"></span>
            <span class="dom-name truncate-1">{{ domainNutrition.skimDomains[0].host }}</span>
            <span class="dom-skim">{{ lang === 'zh' ? `均停 ${domainNutrition.skimDomains[0].avgSec}s` : `${domainNutrition.skimDomains[0].avgSec}s avg` }}</span>
          </div>
          <div v-else-if="domainNutrition.deepDomains[1]" class="dom-row">
            <span class="dom-dot sky-bg"></span>
            <span class="dom-name truncate-1">{{ domainNutrition.deepDomains[1].host }}</span>
            <strong class="dom-val">{{ domainNutrition.deepDomains[1].dwellLabel }}</strong>
          </div>
        </div>
        <span v-else class="stub-caption">
          {{ echoMeta?.cleanLabel || (lang === 'zh' ? '等待扩展采集站点停留明细' : 'Awaiting extension site dwell data') }}
        </span>
      </div>
    </div>
  </section>
</template>

<script setup>
import { ref, computed, onUnmounted } from 'vue'
import { formatDwellDuration, classifyDigestionTier } from '../dashboard-data.js'
import { resolveStarCategory } from '../cyber-charts.js'

const props = defineProps({
  connected: { type: Boolean, default: false },
  recordsTotal: { type: Number, default: null },
  demoMode: { type: Boolean, default: false },
  analysis: { type: Object, required: true },
  metabolism: { type: Object, default: null },
  recordsItems: { type: Array, default: () => [] },
  topicBreakdown: { type: Array, default: () => [] },
  activeCategory: { type: String, default: 'global' },
  activeTopicLabel: { type: String, default: '' },
  crossBridgeCount: { type: Number, default: 0 },
  echoMeta: { type: Object, default: null },
  isLightMode: { type: Boolean, default: false },
  themeColor: { type: String, default: '#38bdf8' },
  windowDays: { type: Number, default: 7 },
  lang: { type: String, default: 'zh' },
  t: { type: Object, required: true },
})

defineEmits(['select-category', 'open-drawer-lens', 'spotlight-bridges', 'request-analysis'])

const justCopied = ref(false)
const justExportedPng = ref(false)
let copyTimer = null
let pngTimer = null
onUnmounted(() => {
  clearTimeout(copyTimer)
  clearTimeout(pngTimer)
})

function onPointerMove(event) {
  const card = event.currentTarget
  if (!card) return
  const rect = card.getBoundingClientRect()
  card.style.setProperty('--spot-x', `${Math.round(event.clientX - rect.left)}px`)
  card.style.setProperty('--spot-y', `${Math.round(event.clientY - rect.top)}px`)
}

const isReady = computed(() => props.analysis?.status === 'ready')
const minimumRequired = computed(() => Math.max(5, Number(props.analysis?.minimumRecords || 5)))
const showOnboarding = computed(() => (
  Boolean(props.connected)
  && props.recordsTotal !== null
  && props.analysis?.status !== 'loading'
))
const clampedProgressCount = computed(() => (
  Math.max(0, Math.min(minimumRequired.value, Number(props.recordsTotal || 0)))
))
const hasEnoughForSnapshot = computed(() => Number(props.recordsTotal || 0) >= minimumRequired.value)
const onboardingBadge = computed(() => {
  const n = Number(props.recordsTotal || 0)
  if (hasEnoughForSnapshot.value) {
    return props.lang === 'zh' ? `食材已就绪 · 共 ${n} 篇` : `Ready · ${n} pages`
  }
  return props.lang === 'zh'
    ? `首日食谱建档 · ${n} / ${minimumRequired.value} 篇`
    : `Archive Warm-up · ${n} / ${minimumRequired.value}`
})
const onboardingCopy = computed(() => {
  const n = Number(props.recordsTotal || 0)
  const rem = Math.max(1, minimumRequired.value - n)
  if (hasEnoughForSnapshot.value) {
    return props.lang === 'zh'
      ? `本地归档已满足统计门槛，点击右侧按钮即可生成近 ${props.windowDays} 天饮食配比、256 维星图与简报回执。`
      : `Your archive has enough pages to compute ${props.windowDays}-day topic balance, 256-d constellation, and diet receipt.`
  }
  if (n === 0) {
    return props.lang === 'zh'
      ? '挂上 Chrome 随身信息饮食表扩展并开启后，正常阅读文章或观看视频（搜索页与纯流首页会自动免录），满 5 篇即可点亮完整饮食图谱。'
      : 'Enable the Chrome extension and read articles or watch videos naturally (search & feed lobbies are skipped). Collect 5 pages to unlock full charts.'
  }
  return props.lang === 'zh'
    ? `已净菜收录 ${n} 篇内容，再正常浏览 ${rem} 篇图文或视频即可达到 5 篇统计门槛，点亮完整信息饮食回执与星图。`
    : `${n} clean pages archived — browse ${rem} more articles or videos to reach the 5-page threshold for full charts.`
})

const processedCount = computed(() => (
  Number(props.analysis?.window?.processed_count || props.analysis?.coverage?.record_count || 0)
))

const topTopic = computed(() => (props.topicBreakdown.length ? props.topicBreakdown[0] : null))
const activeTopicObj = computed(() => (
  props.topicBreakdown.find(item => item.id === props.activeCategory) || null
))
const scopedCount = computed(() => (
  props.activeCategory === 'global' ? processedCount.value : (activeTopicObj.value?.count || 0)
))

const scopedStars = computed(() => {
  const nodes = props.metabolism?.constellation?.nodes
  if (!Array.isArray(nodes)) return []
  if (props.activeCategory === 'global') return nodes
  return nodes.filter(s => resolveStarCategory(s) === props.activeCategory)
})

// Aligns 1:1 with RecordsDrawer digestionTier when global so opened drawer tab count matches;
// scopes cleanly to constellation category stars when a specific topic is selected.
const digestionStats = computed(() => {
  if (props.activeCategory === 'global' && props.recordsItems.length > 0) {
    let deepCount = 0
    let continueCount = 0
    let totalMs = 0
    let topContinue = null
    let topContinueDwell = -1

    for (const item of props.recordsItems) {
      const ms = Math.max(0, Number(item?.attention?.total_dwell_ms || 0))
      const sc = Number(item?.attention?.max_scroll_pct || 0)
      totalMs += ms
      const tier = classifyDigestionTier({
        url: item?.url || '',
        dwellMs: ms,
        scrollPct: sc,
        digestionOverride: item?.curation?.digestion_override || null,
      })
      if (tier === 'deep') {
        deepCount++
      } else if (tier === 'continue') {
        continueCount++
        if (ms > topContinueDwell) {
          topContinueDwell = ms
          topContinue = item
        }
      }
    }
    const windowMs = scopedStars.value.reduce((s, n) => s + Math.max(0, Number(n?.dwell_ms || 0)), 0)
    const effectiveMs = Math.max(totalMs, windowMs)
    return {
      hasDwell: effectiveMs > 0,
      deepCount,
      continueCount,
      totalMs: effectiveMs,
      totalDwellText: effectiveMs > 0 ? formatDwellDuration(effectiveMs) : '',
      topContinue,
      topContinueTitle: topContinue?.title || '',
      topContinuePct: topContinue ? Math.round(Number(topContinue?.attention?.max_scroll_pct || 0)) : 0,
    }
  }

  let deepCount = 0
  let continueCount = 0
  let totalMs = 0
  let topContinue = null
  let topContinueDwell = -1
  for (const s of scopedStars.value) {
    const ms = Math.max(0, Number(s?.dwell_ms || 0))
    const sc = Number(s?.scroll_pct || 0)
    totalMs += ms
    const tier = classifyDigestionTier({ url: s?.url || '', dwellMs: ms, scrollPct: sc })
    if (tier === 'deep') {
      deepCount++
    } else if (tier === 'continue') {
      continueCount++
      if (ms > topContinueDwell) {
        topContinueDwell = ms
        topContinue = s
      }
    }
  }
  return {
    hasDwell: totalMs > 0,
    deepCount,
    continueCount,
    totalMs,
    totalDwellText: totalMs > 0 ? formatDwellDuration(totalMs) : '',
    topContinue,
    topContinueTitle: topContinue?.title || '',
    topContinuePct: topContinue ? Math.round(Number(topContinue?.scroll_pct || 0)) : 0,
  }
})

const bestCircadianHour = computed(() => {
  const hours = props.metabolism?.circadian_hours
  if (!Array.isArray(hours) || hours.length !== 24) return null
  let best = null
  let bestScore = 0
  for (const h of hours) {
    const score = (Number(h.dwell_ms || 0) / 1000) + Number(h.item_count || 0) * 25
    if (score > bestScore) {
      bestScore = score
      best = h
    }
  }
  return bestScore > 0 ? Number(best.hour) : null
})

const peakHourTag = computed(() => {
  const hr = bestCircadianHour.value
  if (hr === null) return ''
  const hh = `${String(hr).padStart(2, '0')}:00`
  return props.lang === 'zh' ? `高峰 ${hh}` : `Peak ${hh}`
})

const deepStubCaption = computed(() => {
  if (props.activeCategory === 'global' && topTopic.value) {
    return props.lang === 'zh'
      ? `「${topTopic.value.label}」占 ${topTopic.value.countPct}% 篇数${topTopic.value.dwellPct !== null ? ` · ${topTopic.value.dwellPct}% 时长` : ''}`
      : `${topTopic.value.label}: ${topTopic.value.countPct}% pages`
  }
  if (props.echoMeta?.cleanLabel) return props.echoMeta.cleanLabel
  return props.lang === 'zh' ? '点击在右侧抽屉浏览深读归档' : 'Inspect deep reads in trace'
})

const topBridgePairText = computed(() => {
  const c = props.metabolism?.constellation
  const nodes = c?.nodes || []
  const edges = c?.edges || []
  if (!nodes.length || !edges.length || props.crossBridgeCount <= 0) {
    return props.lang === 'zh' ? '当前范围内暂无跨主题共鸣桥' : 'No cross-topic bridges in scope'
  }
  const catById = new Map(nodes.map(s => [s.id, resolveStarCategory(s)]))
  const pairCounts = new Map()
  for (const e of edges) {
    const ca = catById.get(e.source)
    const cb = catById.get(e.target)
    if (!ca || !cb || ca === cb) continue
    if (props.activeCategory !== 'global' && ca !== props.activeCategory && cb !== props.activeCategory) continue
    const [k1, k2] = ca < cb ? [ca, cb] : [cb, ca]
    const key = `${k1}|${k2}`
    pairCounts.set(key, (pairCounts.get(key) || 0) + 1)
  }
  if (!pairCounts.size) {
    return props.lang === 'zh' ? '点击在星图中单独点亮跨界连线' : 'Click to spotlight bridges on map'
  }
  const [bestKey] = [...pairCounts.entries()].sort((a, b) => b[1] - a[1])[0]
  const [a, b] = bestKey.split('|')
  const nameA = props.t?.cats?.[a] || a
  const nameB = props.t?.cats?.[b] || b
  return props.lang === 'zh'
    ? `高频跨界：${nameA} ↔ ${nameB}（点击透视）`
    : `Top link: ${nameA} ↔ ${nameB}`
})

const domainNutrition = computed(() => {
  const stars = scopedStars.value
  if (!stars.length) return { deepDomains: [], skimDomains: [] }
  const byHost = new Map()
  for (const s of stars) {
    const host = String(s?.domain || '').trim().replace(/^www\./i, '')
    if (!host || host.endsWith('.invalid') || host.startsWith('xn--')) continue
    const ms = Math.max(0, Number(s?.dwell_ms || 0))
    const prev = byHost.get(host) || { host, totalMs: 0, count: 0 }
    prev.totalMs += ms
    prev.count += 1
    byHost.set(host, prev)
  }
  const all = [...byHost.values()]
  const deepDomains = all
    .filter(d => d.totalMs >= 45000 && (d.totalMs / d.count) >= 35000)
    .sort((a, b) => b.totalMs - a.totalMs)
    .slice(0, 2)
    .map(d => ({ host: d.host, dwellLabel: formatDwellDuration(d.totalMs) }))

  const deepSet = new Set(deepDomains.map(d => d.host))
  const skimDomains = all
    .filter(d => !deepSet.has(d.host) && d.totalMs > 0 && (d.totalMs / d.count) < 22000)
    .sort((a, b) => (a.totalMs / a.count) - (b.totalMs / b.count))
    .slice(0, 1)
    .map(d => ({ host: d.host, avgSec: Math.max(1, Math.round(d.totalMs / d.count / 1000)) }))

  return { deepDomains, skimDomains }
})

const topFeedHost = computed(() => {
  if (props.activeCategory !== 'global') return null
  const top = props.metabolism?.feed_snacking?.top_hosts?.[0]
  if (!top?.host || !(Number(top.dwell_ms) > 0)) return null
  const dwellLabel = formatDwellDuration(Number(top.dwell_ms))
  return dwellLabel ? { host: String(top.host).replace(/^www\./i, ''), dwellLabel } : null
})

// Dynamic Editorial Archetype Verdict
const archetype = computed(() => {
  const deepScore = props.metabolism?.rings?.deep_signal?.score ?? null
  const calmScore = props.metabolism?.rings?.focus_calm?.score ?? null
  const hr = bestCircadianHour.value
  const periodZh = hr === null
    ? ''
    : (hr >= 19 || hr <= 2 ? '夜间' : (hr >= 5 && hr < 12 ? '晨间' : '日间'))
  const periodEn = hr === null
    ? ''
    : (hr >= 19 || hr <= 2 ? 'Evening' : (hr >= 5 && hr < 12 ? 'Morning' : 'Daytime'))

  if (props.activeCategory !== 'global') {
    const pct = activeTopicObj.value?.countPct ?? 0
    const dwellPct = activeTopicObj.value?.dwellPct
    if (props.lang === 'zh') {
      return {
        tone: 'cyan',
        badge: `${props.activeTopicLabel} · 专题食谱`,
        headline: `本窗口收录 ${scopedCount.value} 篇「${props.activeTopicLabel}」内容（占篇幅 ${pct}%${dwellPct != null ? `、阅读时长 ${dwellPct}%` : ''}），与其他领域形成 ${props.crossBridgeCount} 处跨界呼应。`,
      }
    }
    return {
      tone: 'cyan',
      badge: `${props.activeTopicLabel} Focus`,
      headline: `${scopedCount.value} ${props.activeTopicLabel} pages (${pct}% of archive${dwellPct != null ? `, ${dwellPct}% of reading time` : ''}) with ${props.crossBridgeCount} cross-topic bridges.`,
    }
  }

  if (calmScore !== null && calmScore < 55) {
    return props.lang === 'zh'
      ? {
        tone: 'amber',
        badge: `${periodZh}快刷偏多 · 零食感偏重`,
        headline: `近 ${props.windowDays} 天短促秒关连刷占比较高，可切至「原切深读」或「低钠清淡」食谱，少吃算法投喂的空热量碎片。`,
      }
      : {
        tone: 'amber',
        badge: `${periodEn || 'Active'} Heavy Snacking`,
        headline: `Frequent <15s rapid skims over the past ${props.windowDays} days; switch to Whole-Food or Low-Sodium diet mode to slow down.`,
      }
  }

  if (deepScore !== null && deepScore >= 70) {
    const topStr = topTopic.value ? `「${topTopic.value.label}」风味摄入最丰盛，` : ''
    const echoStr = props.echoMeta?.cleanLabel ? `${props.echoMeta.cleanLabel}。` : '跨领域口味均衡。'
    return props.lang === 'zh'
      ? {
        tone: 'emerald',
        badge: `${periodZh}细嚼慢咽 · 原切高吸收`,
        headline: `近 ${props.windowDays} 天长篇细读占比达 ${Math.round(deepScore)}%，${topStr}${echoStr}`,
      }
      : {
        tone: 'emerald',
        badge: `${periodEn || 'Sustained'} Whole-Food Digestion`,
        headline: `${Math.round(deepScore)}% whole-food deep reading share across ${processedCount.value} pages over ${props.windowDays} days.`,
      }
  }

  return props.lang === 'zh'
    ? {
      tone: 'cyan',
      badge: `近 ${props.windowDays} 天信息食谱`,
      headline: `共纳入 ${processedCount.value} 篇归档页面${topTopic.value ? `，「${topTopic.value.label}」占比最高（${topTopic.value.countPct}%）` : ''}，可点击下方磁贴直达待续读清单或跨界星图。`,
    }
    : {
      tone: 'cyan',
      badge: `${props.windowDays}-Day Reading Brief`,
      headline: `${processedCount.value} archived pages analyzed${topTopic.value ? `, led by ${topTopic.value.label} (${topTopic.value.countPct}%)` : ''}.`,
    }
})

function buildMarkdownSummary() {
  const lines = []
  if (props.lang === 'zh') {
    lines.push(`### ${archetype.value.badge}`)
    lines.push(`> ${archetype.value.headline}`)
    lines.push(`- 有效归档：${scopedCount.value} 篇${digestionStats.value.totalDwellText ? `（累计可见阅读 ${digestionStats.value.totalDwellText}）` : ''}`)
    if (digestionStats.value.hasDwell) {
      lines.push(`- 阅读消化：深读沉淀 ${digestionStats.value.deepCount} 篇 · 待续读 ${digestionStats.value.continueCount} 篇`)
    }
    if (props.crossBridgeCount > 0) {
      lines.push(`- 跨界连接：${props.crossBridgeCount} 座跨主题共鸣桥（${topBridgePairText.value.replace('（点击透视）', '')}）`)
    }
    if (domainNutrition.value.deepDomains.length) {
      lines.push(`- 深读站点：${domainNutrition.value.deepDomains.map(d => `${d.host} (${d.dwellLabel})`).join(' · ')}`)
    }
    const feedMs = Number(props.metabolism?.feed_snacking?.total_dwell_ms || 0)
    if (feedMs > 0) {
      lines.push(`- 瀑布流零嘴：${formatDwellDuration(feedMs)}（仅计停留节律，未抓取入正文库）`)
    }
  } else {
    lines.push(`### ${archetype.value.badge}`)
    lines.push(`> ${archetype.value.headline}`)
    lines.push(`- Pages: ${scopedCount.value}${digestionStats.value.totalDwellText ? ` (${digestionStats.value.totalDwellText})` : ''}`)
    lines.push(`- Cross-topic bridges: ${props.crossBridgeCount}`)
    const feedMs = Number(props.metabolism?.feed_snacking?.total_dwell_ms || 0)
    if (feedMs > 0) {
      lines.push(`- Portal feed snacking: ${formatDwellDuration(feedMs)} (dwell rhythm only)`)
    }
  }
  return lines.join('\n')
}

async function copyMarkdownBrief() {
  const md = buildMarkdownSummary()
  try {
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(md)
    } else {
      const area = document.createElement('textarea')
      area.value = md
      area.setAttribute('readonly', '')
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      document.execCommand('copy')
      document.body.removeChild(area)
    }
    justCopied.value = true
    clearTimeout(copyTimer)
    copyTimer = setTimeout(() => { justCopied.value = false }, 1800)
  } catch { /* Safe no-op */ }
}

// Local-only 2x Retina Studio Share Card PNG generator (zero private article URLs, zero external calls)
function exportShareCardPng() {
  try {
    const scale = 2
    const w = 680
    const h = 340
    const canvas = document.createElement('canvas')
    canvas.width = w * scale
    canvas.height = h * scale
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.scale(scale, scale)

    const light = props.isLightMode
    const bgGrad = ctx.createLinearGradient(0, 0, w, h)
    if (light) {
      bgGrad.addColorStop(0, '#f8fafc')
      bgGrad.addColorStop(1, '#eef2ff')
    } else {
      bgGrad.addColorStop(0, '#090e1a')
      bgGrad.addColorStop(1, '#111a2e')
    }
    ctx.fillStyle = bgGrad
    ctx.beginPath()
    ctx.roundRect(0, 0, w, h, 22)
    ctx.fill()

    // Subtle aurora accent orb
    const orb = ctx.createRadialGradient(w - 90, 60, 8, w - 90, 60, 180)
    orb.addColorStop(0, `${props.themeColor}30`)
    orb.addColorStop(1, 'transparent')
    ctx.fillStyle = orb
    ctx.fillRect(0, 0, w, h)

    // Border frame
    ctx.strokeStyle = light ? 'rgba(15,23,42,0.10)' : 'rgba(148,163,184,0.18)'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.roundRect(1, 1, w - 2, h - 2, 21)
    ctx.stroke()

    const fontStack = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', 'Segoe UI', sans-serif"
    ctx.fillStyle = props.themeColor
    ctx.font = `600 12px ${fontStack}`
    ctx.fillText('INFORMATION DIET MANAGER · LOCAL-FIRST BRIEF', 34, 42)

    ctx.fillStyle = light ? '#0f172a' : '#f8fafc'
    ctx.font = `700 24px ${fontStack}`
    ctx.fillText(archetype.value.badge, 34, 80)

    ctx.fillStyle = light ? '#475569' : '#94a3b8'
    ctx.font = `400 13.5px ${fontStack}`
    const head = archetype.value.headline
    const line1 = head.slice(0, 40)
    const line2 = head.slice(40, 82)
    ctx.fillText(line1, 34, 112)
    if (line2) ctx.fillText(line2, 34, 134)

    // Perforated divider
    ctx.save()
    ctx.setLineDash([4, 5])
    ctx.strokeStyle = light ? 'rgba(15,23,42,0.12)' : 'rgba(148,163,184,0.18)'
    ctx.beginPath()
    ctx.moveTo(34, 162)
    ctx.lineTo(w - 34, 162)
    ctx.stroke()
    ctx.restore()

    // 4 Stat Columns (Aggregate-only, privacy-safe)
    const cols = [
      {
        k: props.lang === 'zh' ? '纳入归档' : 'Archived',
        v: `${scopedCount.value}`,
        s: digestionStats.value.totalDwellText || (props.lang === 'zh' ? `近 ${props.windowDays} 天` : `${props.windowDays}d`),
        c: '#10b981',
      },
      {
        k: props.lang === 'zh' ? '深读沉淀' : 'Deep Reads',
        v: `${digestionStats.value.hasDwell ? digestionStats.value.deepCount : scopedCount.value}`,
        s: digestionStats.value.continueCount > 0
          ? (props.lang === 'zh' ? `${digestionStats.value.continueCount} 篇待续读` : `${digestionStats.value.continueCount} to resume`)
          : (props.lang === 'zh' ? '高完读吸收' : 'High completion'),
        c: '#38bdf8',
      },
      {
        k: props.lang === 'zh' ? '头号主题' : 'Top Topic',
        v: topTopic.value ? topTopic.value.label : '—',
        s: topTopic.value ? `${topTopic.value.countPct}%` : '',
        c: topTopic.value?.color || '#818cf8',
      },
      {
        k: props.lang === 'zh' ? '跨界共鸣桥' : 'Bridges',
        v: `${props.crossBridgeCount}`,
        s: peakHourTag.value || '256D Vector',
        c: '#a78bfa',
      },
    ]

    const colW = (w - 68) / 4
    cols.forEach((col, i) => {
      const x = 34 + i * colW
      ctx.fillStyle = light ? '#64748b' : '#94a3b8'
      ctx.font = `500 12px ${fontStack}`
      ctx.fillText(col.k, x, 198)

      ctx.fillStyle = col.c
      ctx.font = `700 28px ${fontStack}`
      ctx.fillText(col.v, x, 236)

      ctx.fillStyle = light ? '#334155' : '#cbd5e1'
      ctx.font = `500 12px ${fontStack}`
      ctx.fillText(col.s, x, 260)
    })

    ctx.fillStyle = light ? '#94a3b8' : '#64748b'
    ctx.font = `500 11px ${fontStack}`
    ctx.fillText(
      props.lang === 'zh'
        ? '100% 本地统计生成 · 不含私人网址与正文 · 实验性指标仅供个人阅读回顾'
        : 'Generated 100% locally · Zero URLs exposed · Experimental personal metrics',
      34,
      312
    )

    const link = document.createElement('a')
    link.download = `information-diet-brief-${new Date().toISOString().slice(0, 10)}.png`
    link.href = canvas.toDataURL('image/png')
    link.click()

    justExportedPng.value = true
    clearTimeout(pngTimer)
    pngTimer = setTimeout(() => { justExportedPng.value = false }, 1800)
  } catch { /* Safe no-op */ }
}
</script>

<style scoped>
.diet-receipt {
  padding: 16px 24px 18px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.receipt-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.archetype-cluster {
  display: flex;
  align-items: center;
  gap: 11px;
  flex-wrap: wrap;
  min-width: 0;
  flex: 1;
}

.archetype-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 640;
  letter-spacing: -0.01em;
  white-space: nowrap;
  border: 1px solid var(--hairline);
}
.archetype-dot {
  width: 6.5px;
  height: 6.5px;
  border-radius: 50%;
  background: currentColor;
}
.archetype-badge.tone-emerald {
  color: #10b981;
  border-color: rgba(16, 185, 129, 0.34);
  background: rgba(16, 185, 129, 0.09);
}
.archetype-badge.tone-cyan {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 36%, var(--hairline));
  background: color-mix(in srgb, var(--primary-color) 10%, transparent);
}
.archetype-badge.tone-amber {
  color: #f59e0b;
  border-color: rgba(245, 158, 11, 0.36);
  background: rgba(245, 158, 11, 0.09);
}

.archetype-headline {
  margin: 0;
  font-size: 0.88rem;
  font-weight: 530;
  color: var(--text-primary);
  line-height: 1.5;
}

.receipt-reset-pill {
  font: inherit;
  font-size: 0.72rem;
  padding: 2px 9px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  color: var(--text-secondary);
  cursor: pointer;
}
.receipt-reset-pill:hover {
  border-color: var(--primary-color);
  color: var(--text-primary);
}

.receipt-actions {
  display: flex;
  align-items: center;
  gap: 7px;
  flex-shrink: 0;
}

.receipt-tool-btn {
  font: inherit;
  font-size: 0.72rem;
  font-weight: 560;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  color: var(--text-secondary);
  cursor: pointer;
  transition: border-color 0.16s ease, color 0.16s ease, background-color 0.16s ease;
}
.receipt-tool-btn:hover {
  border-color: var(--primary-color);
  color: var(--text-primary);
}
.receipt-tool-btn.done {
  color: #10b981;
  border-color: rgba(16, 185, 129, 0.42);
  background: rgba(16, 185, 129, 0.09);
}

.receipt-stubs-grid {
  padding-top: 13px;
  border-top: 1px dashed var(--hairline-strong, var(--hairline));
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}

.receipt-stub {
  font: inherit;
  text-align: left;
  padding: 10px 13px;
  border-radius: 12px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
  color: var(--text-primary);
}
.interactive-stub {
  cursor: pointer;
  transition: border-color 0.18s ease, background-color 0.18s ease, transform 0.16s ease;
}
.interactive-stub:hover {
  border-color: color-mix(in srgb, var(--primary-color) 48%, var(--hairline));
  background: color-mix(in srgb, var(--primary-color) 6%, var(--glass-bg-subtle));
  transform: translateY(-1px);
}
.receipt-stub:disabled {
  opacity: 0.72;
  cursor: default;
}

.stub-kicker {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 0.72rem;
  font-weight: 560;
  color: var(--text-tertiary);
}
.stub-arrow {
  font-size: 0.74rem;
  color: var(--text-tertiary);
  transition: transform 0.16s ease, color 0.16s ease;
}
.interactive-stub:hover .stub-arrow {
  color: var(--primary-color);
  transform: translate(1px, -1px);
}

.stub-progress-tag,
.stub-hour-tag {
  font-size: 0.68rem;
  font-weight: 600;
  padding: 1px 6px;
  border-radius: 999px;
  color: #38bdf8;
  background: rgba(56, 189, 248, 0.10);
}
.stub-hour-tag {
  color: var(--text-secondary);
  background: rgba(148, 163, 184, 0.12);
}

.stub-primary-row {
  display: flex;
  align-items: baseline;
  gap: 5px;
  font-variant-numeric: tabular-nums;
}
.stub-metric {
  font-size: 1.24rem;
  font-weight: 720;
  letter-spacing: -0.02em;
  line-height: 1.2;
}
.emerald-ink { color: #10b981; }
.sky-ink { color: #38bdf8; }
.accent-ink { color: var(--primary-color); }

.stub-unit {
  font-size: 0.74rem;
  color: var(--text-secondary);
}
.stub-sub-pill {
  margin-left: auto;
  font-size: 0.7rem;
  font-weight: 600;
  padding: 1px 6.5px;
  border-radius: 999px;
  background: rgba(16, 185, 129, 0.10);
  color: #10b981;
}

.stub-caption {
  font-size: 0.73rem;
  color: var(--text-tertiary);
  line-height: 1.35;
}
.truncate-1 {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.domain-bars {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-top: 2px;
  font-size: 0.74rem;
  font-variant-numeric: tabular-nums;
}
.dom-row {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
.dom-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  flex-shrink: 0;
}
.emerald-bg { background: #10b981; }
.amber-bg { background: #f59e0b; }
.sky-bg { background: #38bdf8; }
.dom-name {
  color: var(--text-secondary);
  flex: 1;
}
.dom-val {
  font-weight: 640;
  color: var(--text-primary);
}
.dom-skim {
  font-size: 0.7rem;
  font-weight: 580;
  color: #f59e0b;
}

.onboarding-body {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}
.onboarding-main {
  flex: 1;
  min-width: 240px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.onboarding-head {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.seed-capsules {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.seed-cap {
  width: 16px;
  height: 5px;
  border-radius: 999px;
  background: var(--hairline-strong);
  transition: background 0.25s ease, box-shadow 0.25s ease;
}
.seed-cap.filled {
  background: var(--primary-color);
  box-shadow: 0 0 8px color-mix(in srgb, var(--primary-color) 55%, transparent);
}
.onboarding-copy {
  margin: 0;
  font-size: 0.81rem;
  line-height: 1.5;
  color: var(--text-secondary);
}
.onboarding-actions {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}
.primary-cta-pill {
  background: color-mix(in srgb, var(--primary-color) 18%, transparent);
  border-color: color-mix(in srgb, var(--primary-color) 52%, transparent);
  color: var(--text-primary);
  font-weight: 640;
}
.primary-cta-pill:hover:not(:disabled) {
  background: color-mix(in srgb, var(--primary-color) 28%, transparent);
}

@media (max-width: 1080px) {
  .receipt-stubs-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
@media (max-width: 640px) {
  .receipt-stubs-grid {
    grid-template-columns: 1fr;
  }
}
</style>
