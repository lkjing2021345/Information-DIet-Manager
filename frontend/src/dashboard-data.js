// Boundary between API payloads and chart values. Missing measurements stay null.
export const CATEGORY_KEYS = ['entertainment', 'learning', 'news', 'social', 'shopping', 'tools', 'other']
export const CHANNEL_KEYS = ['ent', 'edu', 'news', 'soc', 'other']
export const SIMILARITY_BINS = ['0.0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0']

export function ratioPercent(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
    ? Math.round(value * 1000000) / 10000
    : null
}

export function parseTimezoneOffsetMinutes(label = 'UTC') {
  if (label === 'UTC' || label === undefined || label === null) return 0
  if (typeof label !== 'string') return 0
  const match = /^UTC([+-])(\d{2}):(\d{2})$/.exec(label)
  if (!match) return 0
  const sign = match[1] === '+' ? 1 : -1
  const total = Number(match[2]) * 60 + Number(match[3])
  return total <= 840 ? sign * total : 0
}

function shiftedIsoDate(epochMs, offsetMinutes = 0) {
  if (!Number.isFinite(epochMs)) return null
  return new Date(epochMs + offsetMinutes * 60000).toISOString().slice(0, 10)
}

function dateNumber(value) {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return null
  const ms = Date.parse(`${value}T00:00:00Z`)
  return Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 10) === value ? ms : null
}

export function dailySeries(rows = [], window = {}, dateTimezone = 'UTC') {
  const offsetMinutes = parseTimezoneOffsetMinutes(dateTimezone)
  const byDate = new Map(rows.filter(row => dateNumber(row.date) !== null).map(row => [row.date, row]))
  const suppliedDates = [...byDate.keys()].sort()
  const start = Number.isFinite(window.from_ts) ? dateNumber(shiftedIsoDate(window.from_ts, offsetMinutes)) : dateNumber(suppliedDates[0])
  const end = Number.isFinite(window.to_ts) ? dateNumber(shiftedIsoDate(window.to_ts, offsetMinutes)) : dateNumber(suppliedDates.at(-1))
  const dates = []
  if (start !== null && end !== null && end >= start && end - start <= 92 * 86400000) {
    for (let day = start; day <= end; day += 86400000) dates.push(new Date(day).toISOString().slice(0, 10))
  }
  const result = { dates, repeat: [], positive: [], neutral: [], negative: [] }
  for (const date of dates) {
    const row = byDate.get(date)
    const hasSamples = Number.isInteger(row?.count) && row.count > 0
    result.repeat.push(hasSamples ? ratioPercent(row.repeat_ratio) : null)
    const proportions = ['positive_ratio', 'neutral_ratio', 'negative_ratio'].map(key => row?.[key])
    const valid = hasSamples && proportions.every(value => ratioPercent(value) !== null)
      && Math.abs(proportions.reduce((sum, value) => sum + value, 0) - 1) <= 0.00001
    ;['positive', 'neutral', 'negative'].forEach((key, index) => {
      result[key].push(valid ? ratioPercent(proportions[index]) : null)
    })
  }
  return result
}

export function emptyAnalysis(status = 'not_requested') {
  return {
    status, window: {}, generatedAt: null, minimumRecords: null, counts: {}, series: {},
    coverage: null, warning: false, dateTimezone: 'UTC', cached: false, reusedFromJobId: null,
    hourlyDistribution: {}, similarityHistogram: {}, sentimentDistribution: {},
  }
}

export function analysisSnapshot(payload) {
  const statuses = ['empty', 'insufficient_data', 'unavailable', 'failed', 'ready']
  if (!payload || !statuses.includes(payload.analysis_status) || !payload.window) {
    throw new Error('Unsupported analysis response')
  }
  const dateTimezone = typeof payload.date_timezone === 'string' && /^UTC([+-]\d{2}:\d{2})?$/.test(payload.date_timezone)
    ? payload.date_timezone : 'UTC'
  const snapshot = {
    ...emptyAnalysis(payload.analysis_status), window: { ...payload.window },
    generatedAt: payload.generated_at, minimumRecords: payload.minimum_records,
    warning: Boolean(payload.pipeline_warning), dateTimezone,
    cached: Boolean(payload.cached),
    reusedFromJobId: Number.isSafeInteger(payload.reused_from_job_id) ? payload.reused_from_job_id : null,
  }
  if (Object.hasOwn(payload, 'coverage')) {
    const coverage = payload.coverage
    const fields = ['record_count', 'timestamp_count', 'category_count', 'comparison_count', 'sentiment_count']
    if (!coverage || typeof coverage !== 'object' || Array.isArray(coverage)
      || fields.some(key => !Number.isSafeInteger(coverage[key]) || coverage[key] < 0)
      || fields.some(key => coverage[key] > coverage.record_count)
      || coverage.comparison_count > Math.max(0, coverage.record_count - 1)) {
      throw new Error('Invalid analysis coverage')
    }
    snapshot.coverage = Object.fromEntries(fields.map(key => [key, coverage[key]]))
  }
  // A warning must never become a successful-looking measurement.
  if (snapshot.warning && snapshot.status === 'ready') snapshot.status = 'failed'
  if (snapshot.status !== 'ready') return snapshot
  if (!payload.category_counts || !Array.isArray(payload.global?.time_series)) {
    throw new Error('Incomplete analysis response')
  }
  for (const [key, count] of Object.entries(payload.category_counts)) {
    if (!Number.isInteger(count) || count < 0) throw new Error('Invalid category count')
    snapshot.counts[key] = count
  }
  snapshot.series.global = dailySeries(payload.global.time_series, payload.window, dateTimezone)
  for (const [key, category] of Object.entries(payload.categories || {})) {
    snapshot.series[key] = dailySeries(category.time_series, payload.window, dateTimezone)
  }
  if (payload.global?.hourly_distribution && typeof payload.global.hourly_distribution === 'object' && !Array.isArray(payload.global.hourly_distribution)) {
    for (const [hourKey, count] of Object.entries(payload.global.hourly_distribution)) {
      const hour = Number(hourKey)
      if (Number.isInteger(hour) && hour >= 0 && hour <= 23 && Number.isSafeInteger(count) && count >= 0) {
        snapshot.hourlyDistribution[String(hour)] = count
      }
    }
  }
  if (payload.global?.similarity_histogram && typeof payload.global.similarity_histogram === 'object' && !Array.isArray(payload.global.similarity_histogram)) {
    for (const bin of SIMILARITY_BINS) {
      const count = payload.global.similarity_histogram[bin]
      if (Number.isSafeInteger(count) && count >= 0) snapshot.similarityHistogram[bin] = count
    }
  }
  if (payload.global?.sentiment_distribution && typeof payload.global.sentiment_distribution === 'object' && !Array.isArray(payload.global.sentiment_distribution)) {
    for (const key of ['positive', 'neutral', 'negative']) {
      const pct = ratioPercent(payload.global.sentiment_distribution[key])
      if (pct !== null) snapshot.sentimentDistribution[key] = pct
    }
  }
  return snapshot
}

export function librarySummary(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !Number.isSafeInteger(payload.total_count) || payload.total_count < 0
    || !Number.isSafeInteger(payload.repeat_sample_count) || payload.repeat_sample_count < 0
    || payload.repeat_sample_count > payload.total_count
    || !payload.channel_counts || typeof payload.channel_counts !== 'object' || Array.isArray(payload.channel_counts)) {
    throw new Error('Invalid library summary response')
  }
  const channels = {}
  for (const key of CHANNEL_KEYS) {
    const count = payload.channel_counts[key] ?? 0
    if (!Number.isSafeInteger(count) || count < 0) throw new Error('Invalid channel count')
    channels[key] = count
  }
  const repeatPercent = payload.repeat_ratio === null ? null : ratioPercent(payload.repeat_ratio)
  if (payload.repeat_ratio !== null && repeatPercent === null) throw new Error('Invalid summary repeat ratio')
  return {
    totalCount: payload.total_count,
    repeatSampleCount: payload.repeat_sample_count,
    repeatPercent,
    channels,
    cached: Boolean(payload.cached),
    generatedAt: Number.isSafeInteger(payload.generated_at) ? payload.generated_at : null,
  }
}

export function analysisHistory(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !Number.isSafeInteger(payload.total) || payload.total < 0
    || !Array.isArray(payload.runs)) {
    throw new Error('Invalid analysis history response')
  }
  const runs = payload.runs.map(run => {
    if (!run || typeof run !== 'object' || !Number.isSafeInteger(run.id)
      || typeof run.day !== 'string' || !Number.isSafeInteger(run.total_count) || run.total_count < 0) {
      throw new Error('Invalid analysis history row')
    }
    const repeatPercent = run.repeat_ratio === null || run.repeat_ratio === undefined ? null : ratioPercent(run.repeat_ratio)
    return {
      id: run.id,
      day: run.day,
      totalCount: run.total_count,
      repeatPercent,
      cached: Boolean(run.cached),
      createdAt: Number.isSafeInteger(run.created_at) ? run.created_at : null,
    }
  })
  return { total: payload.total, runs }
}

export function importAcknowledgement(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !['inserted', 'duplicates', 'failed'].every(key => Number.isSafeInteger(payload[key]) && payload[key] >= 0)) {
    throw new Error('Invalid import acknowledgement')
  }
  return { inserted: payload.inserted, duplicates: payload.duplicates, failed: payload.failed }
}

export function recordsPage(payload) {
  if (!payload || payload.pagination !== 'cursor' || !Array.isArray(payload.items)
    || !Number.isSafeInteger(payload.total) || payload.total < 0
    || !Number.isSafeInteger(payload.page) || payload.page < 1
    || !Number.isSafeInteger(payload.page_size) || payload.page_size < 1 || payload.page_size > 200
    || typeof payload.has_more !== 'boolean'
    || !Number.isSafeInteger(payload.snapshot_at) || payload.snapshot_at < 0
    || !Number.isFinite(new Date(payload.snapshot_at).getTime())
    || (payload.has_more ? typeof payload.next_cursor !== 'string' || !payload.next_cursor.length : payload.next_cursor !== null)) {
    throw new Error('Invalid records response')
  }
  const offset = (payload.page - 1) * payload.page_size
  const expectedCount = Math.min(payload.page_size, Math.max(0, payload.total - offset))
  if (payload.items.length !== expectedCount || payload.has_more !== (offset + payload.items.length < payload.total)
    || payload.items.some((item, index) => !Number.isSafeInteger(item?.id) || item.id < 1
      || (index > 0 && item.id >= payload.items[index - 1].id))) {
    throw new Error('Inconsistent records response')
  }
  return { total: payload.total, page: payload.page, pageSize: payload.page_size, items: payload.items,
    hasMore: payload.has_more, nextCursor: payload.next_cursor, snapshotAt: payload.snapshot_at }
}

export function mergeRecordsPage(current, incoming) {
  if (incoming.page !== current.page + 1 || incoming.pageSize !== current.pageSize
    || incoming.total !== current.total || incoming.snapshotAt !== current.snapshotAt
    || !current.hasMore || current.items.length !== current.page * current.pageSize
    || (incoming.items.length && incoming.items[0].id >= current.items.at(-1)?.id)) {
    throw new Error('Mismatched records snapshot')
  }
  return { ...incoming, items: [...current.items, ...incoming.items] }
}

export function safeHttpUrl(value) {
  try {
    const url = new URL(value)
    return ['http:', 'https:'].includes(url.protocol) ? url.href : null
  } catch {
    return null
  }
}

export function formatDwellDuration(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return null
  const totalSec = Math.round(ms / 1000)
  if (totalSec < 60) return `${Math.max(1, totalSec)}s`
  const mins = Math.floor(totalSec / 60)
  const secs = totalSec % 60
  if (mins < 60) return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`
  const hours = Math.floor(mins / 60)
  const remMins = mins % 60
  return remMins > 0 ? `${hours}h ${remMins}m` : `${hours}h`
}

export function attentionSummary(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !payload.totals || typeof payload.totals !== 'object' || Array.isArray(payload.totals)) {
    throw new Error('Invalid attention summary response')
  }
  const t = payload.totals
  const intFields = ['unique_pages', 'total_visits', 'revisit_pages', 'total_dwell_ms', 'measured_visits', 'deep_visits', 'skim_visits', 'rapid_switch_pairs']
  if (intFields.some(k => !Number.isSafeInteger(t[k]) || t[k] < 0)) {
    throw new Error('Invalid attention totals')
  }
  const deepPercent = t.deep_visit_ratio === null ? null : ratioPercent(t.deep_visit_ratio)
  const switchPercent = t.rapid_switch_ratio === null ? null : ratioPercent(t.rapid_switch_ratio)
  const channelDwell = {}
  for (const key of CHANNEL_KEYS) {
    const val = payload.channel_dwell_ms?.[key] ?? 0
    if (!Number.isSafeInteger(val) || val < 0) throw new Error('Invalid channel dwell')
    channelDwell[key] = val
  }
  return {
    uniquePages: t.unique_pages,
    totalVisits: t.total_visits,
    revisitPages: t.revisit_pages,
    totalDwellMs: t.total_dwell_ms,
    measuredVisits: t.measured_visits,
    avgDwellMs: Number.isSafeInteger(t.avg_dwell_ms) ? t.avg_dwell_ms : null,
    deepPercent,
    switchPercent,
    channelDwell,
    topPages: Array.isArray(payload.top_pages) ? payload.top_pages.slice(0, 5) : [],
  }
}

export function rankedSearchResults(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !Array.isArray(payload.items) || !Number.isSafeInteger(payload.total) || payload.total < 0) {
    throw new Error('Invalid ranked search response')
  }
  return {
    query: String(payload.query || ''),
    mode: String(payload.mode || 'hybrid'),
    total: payload.total,
    items: payload.items,
  }
}

export function similarItemsList(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !Number.isSafeInteger(payload.item_id) || !Array.isArray(payload.items)) {
    throw new Error('Invalid similar items response')
  }
  return {
    itemId: payload.item_id,
    items: payload.items.filter(item => item && Number.isSafeInteger(item.id)),
  }
}

export function inferenceEngineStatus(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || typeof payload.onnxruntime_installed !== 'boolean'
    || !payload.embedding || typeof payload.embedding !== 'object'
    || !payload.analysis || typeof payload.analysis !== 'object') {
    throw new Error('Invalid inference status response')
  }
  const emb = payload.embedding
  if (typeof emb.model !== 'string' || !emb.model
    || !Number.isSafeInteger(emb.dim) || emb.dim <= 0
    || !Number.isSafeInteger(emb.total_items) || emb.total_items < 0
    || !Number.isSafeInteger(emb.indexed_active_model) || emb.indexed_active_model < 0
    || !Number.isSafeInteger(emb.needs_reindex) || emb.needs_reindex < 0) {
    throw new Error('Invalid embedding status fields')
  }
  return {
    onnxInstalled: payload.onnxruntime_installed,
    embeddingBackend: String(emb.backend || 'hybrid-concept'),
    embeddingModel: emb.model,
    embeddingDim: emb.dim,
    totalItems: emb.total_items,
    indexedActive: emb.indexed_active_model,
    needsReindex: emb.needs_reindex,
    classifierBackend: String(payload.analysis.classifier_backend || 'rule-hybrid'),
    sentimentBackend: String(payload.analysis.sentiment_backend || 'lexicon-hybrid'),
  }
}

export function reindexAcknowledgement(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !Number.isSafeInteger(payload.reindexed) || payload.reindexed < 0
    || !Number.isSafeInteger(payload.remaining) || payload.remaining < 0
    || typeof payload.model !== 'string' || !Number.isSafeInteger(payload.dim)) {
    throw new Error('Invalid reindex acknowledgement')
  }
  return {
    reindexed: payload.reindexed,
    remaining: payload.remaining,
    model: payload.model,
    dim: payload.dim,
  }
}

export function pendingPairingsList(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload) || !Array.isArray(payload.pending)) {
    throw new Error('Invalid pending pairings response')
  }
  return payload.pending
    .filter(item => item && typeof item.request_id === 'string' && typeof item.verification_code === 'string')
    .map(item => ({
      requestId: item.request_id,
      clientName: String(item.client_name || 'Chrome Extension'),
      verificationCode: item.verification_code,
      expiresIn: Number.isSafeInteger(item.expires_in) ? item.expires_in : 0,
    }))
}

export function cognitiveMetabolismSnapshot(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)
    || !payload.rings || typeof payload.rings !== 'object'
    || !Array.isArray(payload.circadian_hours)
    || !payload.constellation || typeof payload.constellation !== 'object') {
    throw new Error('Invalid cognitive metabolism response')
  }
  const cleanRing = ring => {
    if (!ring || typeof ring !== 'object') return { score: null, target: 50 }
    const score = typeof ring.score === 'number' && Number.isFinite(ring.score) && ring.score >= 0 && ring.score <= 100
      ? Math.round(ring.score * 10) / 10
      : null
    const target = typeof ring.target === 'number' && Number.isFinite(ring.target) ? ring.target : 50
    return { ...ring, score, target }
  }
  return {
    generatedAt: payload.generated_at,
    windowDays: payload.window_days,
    dietMode: payload.diet_mode?.mode || 'balanced',
    rings: {
      deep_signal: cleanRing(payload.rings.deep_signal),
      focus_calm: cleanRing(payload.rings.focus_calm),
      perspective_entropy: cleanRing(payload.rings.perspective_entropy),
    },
    circadian_hours: payload.circadian_hours.slice(0, 24),
    constellation: {
      dim: payload.constellation.dim || null,
      nodeCount: Number(payload.constellation.node_count || 0),
      edgeCount: Number(payload.constellation.edge_count || 0),
      crossDomainBridges: Number(payload.constellation.cross_domain_bridges || 0),
      nodes: Array.isArray(payload.constellation.nodes) ? payload.constellation.nodes : [],
      edges: Array.isArray(payload.constellation.edges) ? payload.constellation.edges : [],
    },
    serendipity: Array.isArray(payload.serendipity) ? payload.serendipity : [],
    feed_snacking: payload.feed_snacking && typeof payload.feed_snacking === 'object'
      ? {
          total_dwell_ms: Math.max(0, Number(payload.feed_snacking.total_dwell_ms || 0)),
          session_count: Math.max(0, Number(payload.feed_snacking.session_count || 0)),
          scroll_bursts: Math.max(0, Number(payload.feed_snacking.scroll_bursts || 0)),
          top_hosts: Array.isArray(payload.feed_snacking.top_hosts) ? payload.feed_snacking.top_hosts : [],
        }
      : { total_dwell_ms: 0, session_count: 0, scroll_bursts: 0, top_hosts: [] },
    window_delta: payload.window_delta && typeof payload.window_delta === 'object'
      ? {
          has_baseline: Boolean(payload.window_delta.has_baseline),
          deep_pct_delta: typeof payload.window_delta.deep_pct_delta === 'number' && Number.isFinite(payload.window_delta.deep_pct_delta)
            ? payload.window_delta.deep_pct_delta
            : null,
          focus_calm_delta: typeof payload.window_delta.focus_calm_delta === 'number' && Number.isFinite(payload.window_delta.focus_calm_delta)
            ? payload.window_delta.focus_calm_delta
            : null,
          feed_dwell_delta_ms: typeof payload.window_delta.feed_dwell_delta_ms === 'number' && Number.isFinite(payload.window_delta.feed_dwell_delta_ms)
            ? payload.window_delta.feed_dwell_delta_ms
            : null,
          prev_measured_visits: Math.max(0, Number(payload.window_delta.prev_measured_visits || 0)),
        }
      : { has_baseline: false, deep_pct_delta: null, focus_calm_delta: null, feed_dwell_delta_ms: null, prev_measured_visits: 0 },
  }
}

const MEDIA_WATCH_RULES = [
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
]

export function isMediaConsumptionUrl(rawUrl) {
  if (typeof rawUrl !== 'string' || !rawUrl) return false
  try {
    const parsed = new URL(rawUrl)
    const host = parsed.hostname.toLowerCase().replace(/\.$/, '')
    const pathAndQuery = (parsed.pathname || '/') + (parsed.search || '')
    for (const [domain, re] of MEDIA_WATCH_RULES) {
      if ((host === domain || host.endsWith('.' + domain)) && re.test(pathAndQuery)) {
        if (domain === 'youtube.com' && parsed.pathname === '/watch' && !parsed.searchParams.has('v')) return false
        return true
      }
    }
  } catch {
    return false
  }
  return false
}

export function classifyDigestionTier({ url = '', dwellMs = 0, scrollPct = 0, digestionOverride = null } = {}) {
  if (digestionOverride === 'deep') return 'deep'
  if (digestionOverride === 'dismissed') return 'steady'
  const ms = Math.max(0, Number(dwellMs || 0))
  const sc = typeof scrollPct === 'number' && Number.isFinite(scrollPct) ? scrollPct : 0
  if (isMediaConsumptionUrl(url)) {
    if (ms >= 120_000) return 'deep'
    if (ms > 0 && ms < 20_000) return 'skim'
    return 'steady'
  }
  if ((ms >= 120_000 && sc >= 70) || (ms >= 300_000 && sc >= 45)) return 'deep'
  if (ms > 0 && ms < 20_000 && sc < 40) return 'skim'
  if (ms >= 30_000 && sc >= 15 && sc < 70) return 'continue'
  return 'steady'
}
