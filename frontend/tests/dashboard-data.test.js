import test from 'node:test'
import assert from 'node:assert/strict'
import {
  dailySeries, ratioPercent, analysisSnapshot, emptyAnalysis, recordsPage, mergeRecordsPage, safeHttpUrl,
  librarySummary, analysisHistory, importAcknowledgement, parseTimezoneOffsetMinutes,
  formatDwellDuration, attentionSummary, rankedSearchResults, similarItemsList,
  inferenceEngineStatus, reindexAcknowledgement, pendingPairingsList,
  cognitiveMetabolismSnapshot, isMediaConsumptionUrl, classifyDigestionTier,
} from '../src/dashboard-data.js'

const day = (date, values = {}) => ({ date, count: 5, repeat_ratio: 0, positive_ratio: 1, negative_ratio: 0, neutral_ratio: 0, ...values })
const ready = () => ({ analysis_status: 'ready', window: { input_count: 5, processed_count: 5, available_count: 5 }, minimum_records: 5, generated_at: 1000, category_counts: { tools: 3, shopping: 2 }, global: { time_series: [day('2026-09-24')] }, categories: { tools: { time_series: [day('2026-09-24')] } } })

test('100% positive stays 100/0/0; actual zeroes are preserved', () => {
  const data = dailySeries([day('2026-09-24')])
  assert.deepEqual([data.positive, data.neutral, data.negative, data.repeat], [[100], [0], [0], [0]])
})
test('missing and invalid sentiment are unknown, not neutral or a default percentage', () => {
  for (const invalid of [undefined, null, -1, 2, '0', NaN]) {
    const result = dailySeries([day('2026-09-24', { negative_ratio: invalid })])
    assert.deepEqual([result.positive, result.neutral, result.negative], [[null], [null], [null]])
  }
  assert.deepEqual(dailySeries([day('2026-09-24', { neutral_ratio: 0.5 })]).positive, [null])
  assert.deepEqual(dailySeries([day('2026-09-24', { count: 0 })]).positive, [null])
})
test('aligns actual UTC dates and leaves missing dates blank', () => {
  const data = dailySeries([day('2026-09-24')], { from_ts: Date.parse('2026-09-22T23:30Z'), to_ts: Date.parse('2026-09-24T01:00Z') })
  assert.deepEqual(data.dates, ['2026-09-22', '2026-09-23', '2026-09-24'])
  assert.deepEqual(data.positive, [null, null, 100])
  assert.deepEqual(data.repeat, [null, null, 0])
})
test('sorts dates and rejects impossible dates without fabricating points', () => {
  assert.deepEqual(dailySeries([day('2026-02-30')]).dates, [])
  const data = dailySeries([day('2026-09-24'), day('2026-09-22')])
  assert.deepEqual(data.positive, [100, null, 100])
  assert.equal(ratioPercent(null), null)
})
test('tools and shopping remain separate categories from the same analysis', () => {
  assert.deepEqual(analysisSnapshot(ready()).counts, { tools: 3, shopping: 2 })
})

test('metric coverage preserves independent valid counts while legacy responses stay unknown', () => {
  const coverage = { record_count: 5, timestamp_count: 4, category_count: 3, comparison_count: 2, sentiment_count: 1 }
  assert.deepEqual(analysisSnapshot({ ...ready(), coverage }).coverage, coverage)
  assert.equal(analysisSnapshot(ready()).coverage, null)
  assert.equal(emptyAnalysis().coverage, null)
  const zeros = Object.fromEntries(Object.keys(coverage).map(key => [key, 0]))
  assert.deepEqual(analysisSnapshot({ ...ready(), coverage: zeros }).coverage, zeros)
})

test('invalid metric coverage cannot produce a successful-looking snapshot', () => {
  const coverage = { record_count: 5, timestamp_count: 5, category_count: 5, comparison_count: 4, sentiment_count: 5 }
  for (const invalid of [null, [], {}, { ...coverage, record_count: '5' }, { ...coverage, timestamp_count: 6 },
    { ...coverage, category_count: -1 }, { ...coverage, comparison_count: 5 }, { ...coverage, sentiment_count: 0.5 },
    { ...coverage, record_count: Number.MAX_SAFE_INTEGER + 1 }, { ...coverage, sentiment_count: undefined }]) {
    assert.throws(() => analysisSnapshot({ ...ready(), coverage: invalid }), /Invalid analysis coverage/)
  }
})
test('new snapshots replace absent categories rather than retaining stale series', () => {
  let state = analysisSnapshot(ready())
  assert.ok(state.series.tools)
  const next = ready(); next.categories = {}; next.category_counts = { other: 5 }
  state = analysisSnapshot(next)
  assert.equal(state.series.tools, undefined)
  state = analysisSnapshot({ ...next, analysis_status: 'empty' })
  assert.deepEqual(state.series, {})
  assert.deepEqual(state.counts, {})
})
test('failure, insufficient data and warnings never provide chart values', () => {
  for (const status of ['failed', 'unavailable', 'insufficient_data', 'empty']) {
    const state = analysisSnapshot({ ...ready(), analysis_status: status })
    assert.deepEqual(state.counts, {})
    assert.deepEqual(state.series, {})
  }
  assert.equal(analysisSnapshot({ ...ready(), pipeline_warning: 'dependency missing' }).status, 'failed')
  assert.equal(emptyAnalysis().status, 'not_requested')
})
test('incompatible responses fail visibly instead of being interpreted as empty', () => {
  assert.throws(() => analysisSnapshot({ global: { time_series: [] } }))
  assert.throws(() => analysisSnapshot({ ...ready(), category_counts: { tools: -1 } }))
  assert.throws(() => recordsPage({ items: [], total: null }))
})
test('cursor pagination preserves the supplied total, page size and empty snapshot', () => {
  const page = recordsPage({ pagination: 'cursor', items: [{ id: 2 }, { id: 1 }], page: 2, page_size: 50, total: 52, has_more: false, next_cursor: null, snapshot_at: 1000 })
  assert.equal(page.total, 52)
  assert.equal(page.page, 2)
  assert.equal(page.pageSize, 50)
  assert.equal(recordsPage({ pagination: 'cursor', items: [], total: 0, page: 1, page_size: 50, has_more: false, next_cursor: null, snapshot_at: 1000 }).total, 0)
})

const firstRecords = () => recordsPage({ pagination: 'cursor', items: [{ id: 4 }, { id: 3 }], page: 1,
  page_size: 2, total: 4, has_more: true, next_cursor: 'synthetic-next', snapshot_at: 1000 })
const lastRecords = () => recordsPage({ pagination: 'cursor', items: [{ id: 2 }, { id: 1 }], page: 2,
  page_size: 2, total: 4, has_more: false, next_cursor: null, snapshot_at: 1000 })

test('cursor pages retain snapshot identity and terminate only on the server final page', () => {
  const first = firstRecords()
  assert.equal(first.nextCursor, 'synthetic-next')
  assert.equal(first.hasMore, true)
  const complete = mergeRecordsPage(first, lastRecords())
  assert.deepEqual(complete.items.map(item => item.id), [4, 3, 2, 1])
  assert.equal(complete.total, 4)
  assert.equal(complete.snapshotAt, first.snapshotAt)
  assert.equal(complete.hasMore, false)
  assert.equal(complete.nextCursor, null)
})

test('incompatible, malformed and incomplete pagination cannot look like a complete snapshot', () => {
  const valid = { pagination: 'cursor', items: [{ id: 2 }], total: 2, page: 1, page_size: 1,
    has_more: true, next_cursor: 'synthetic-next', snapshot_at: 1000 }
  for (const change of [{ pagination: undefined }, { next_cursor: null }, { next_cursor: '' },
    { has_more: false }, { snapshot_at: Infinity }, { items: [] }, { items: [{ id: null }] },
    { page_size: 201 }, { items: [{ id: 1 }, { id: 2 }], page_size: 2, has_more: false, next_cursor: null },
    { items: [{ id: 2 }, { id: 2 }], page_size: 2, has_more: false, next_cursor: null }]) {
    assert.throws(() => recordsPage({ ...valid, ...change }))
  }
})

test('append rejects different snapshots, skipped pages and duplicate boundaries instead of hiding missing rows', () => {
  for (const change of [{ total: 5 }, { snapshotAt: 2000 }, { pageSize: 3 }, { page: 3 }, { items: [{ id: 3 }, { id: 1 }] }]) {
    assert.throws(() => mergeRecordsPage(firstRecords(), { ...lastRecords(), ...change }))
  }
  assert.throws(() => mergeRecordsPage({ ...firstRecords(), hasMore: false }, lastRecords()))
})
test('raw record links are restricted to HTTP(S)', () => {
  for (const value of ['javascript:alert(1)', 'data:text/html,x', 'file:///c:/test', '/relative', null]) assert.equal(safeHttpUrl(value), null)
  assert.equal(safeHttpUrl('https://example.invalid/page'), 'https://example.invalid/page')
})

test('timezone-aware dailySeries and library/history/import adapters validate contracts strictly', () => {
  assert.equal(parseTimezoneOffsetMinutes('UTC+08:00'), 480)
  assert.equal(parseTimezoneOffsetMinutes('UTC-05:30'), -330)
  const localSeries = dailySeries(
    [day('2026-09-25')],
    { from_ts: Date.parse('2026-09-24T20:00:00Z'), to_ts: Date.parse('2026-09-24T21:00:00Z') },
    'UTC+08:00',
  )
  assert.deepEqual(localSeries.dates, ['2026-09-25'])
  assert.deepEqual(localSeries.positive, [100])

  const summary = librarySummary({
    total_count: 10, repeat_sample_count: 10, repeat_ratio: 0.25,
    channel_counts: { ent: 2, edu: 5, news: 1, soc: 0, other: 2 }, cached: true, generated_at: 2000,
  })
  assert.equal(summary.repeatPercent, 25)
  assert.equal(summary.channels.edu, 5)
  assert.throws(() => librarySummary({ total_count: -1 }))

  const history = analysisHistory({
    total: 1, runs: [{ id: 7, day: '2026-09-25', total_count: 10, repeat_ratio: 0.5, cached: false, created_at: 3000 }],
  })
  assert.equal(history.runs[0].repeatPercent, 50)
  assert.deepEqual(importAcknowledgement({ inserted: 3, duplicates: 1, failed: 0 }), { inserted: 3, duplicates: 1, failed: 0 })
  assert.throws(() => importAcknowledgement({ inserted: -1, duplicates: 0, failed: 0 }))
})

test('attentionSummary, formatDwellDuration, rankedSearchResults and similarItemsList preserve missing semantics', () => {
  assert.equal(formatDwellDuration(0), null)
  assert.equal(formatDwellDuration(null), null)
  assert.equal(formatDwellDuration(42000), '42s')
  assert.equal(formatDwellDuration(135000), '2m 15s')
  assert.equal(formatDwellDuration(3900000), '1h 5m')

  const att = attentionSummary({
    totals: {
      unique_pages: 4, total_visits: 7, revisit_pages: 2, total_dwell_ms: 240000,
      measured_visits: 4, avg_dwell_ms: 60000, deep_visits: 1, skim_visits: 1,
      deep_visit_ratio: 0.25, rapid_switch_pairs: 2, rapid_switch_ratio: 0.333333,
    },
    channel_dwell_ms: { ent: 0, edu: 200000, news: 40000, soc: 0, other: 0 },
    top_pages: [{ id: 1, title: 'Paper' }],
  })
  assert.equal(att.deepPercent, 25)
  assert.equal(att.channelDwell.edu, 200000)
  assert.throws(() => attentionSummary({ totals: { unique_pages: -1 } }))

  const ranked = rankedSearchResults({ query: 'rust', mode: 'hybrid', total: 1, items: [{ id: 1, title: 'Rust' }] })
  assert.equal(ranked.total, 1)
  const sim = similarItemsList({ item_id: 1, items: [{ id: 2, title: 'Tokio', similarity_score: 0.81 }] })
  assert.equal(sim.items.length, 1)

  const inf = inferenceEngineStatus({
    onnxruntime_installed: true,
    embedding: { backend: 'onnxruntime', model: 'onnx:bge-micro-zh-int8:64', dim: 64, total_items: 10, indexed_active_model: 8, needs_reindex: 2 },
    analysis: { classifier_backend: 'onnxruntime', sentiment_backend: 'onnxruntime', experimental: true },
  })
  assert.equal(inf.onnxInstalled, true)
  assert.equal(inf.needsReindex, 2)
  assert.throws(() => inferenceEngineStatus({ onnxruntime_installed: 'yes' }))

  const reidx = reindexAcknowledgement({ reindexed: 2, remaining: 0, model: 'hybrid-concept-v2', dim: 256 })
  assert.equal(reidx.reindexed, 2)

  const pending = pendingPairingsList({
    pending: [{ request_id: 'req_abc1234567890123', client_name: 'IDM Chrome Extension', verification_code: '482-917', expires_in: 115 }],
  })
  assert.equal(pending.length, 1)
  assert.equal(pending[0].verificationCode, '482-917')
  assert.throws(() => pendingPairingsList({ pending: 'bad' }))
})

test('dual-modal digestion classifier distinguishes video/podcast watch pages from text articles honestly', () => {
  assert.equal(isMediaConsumptionUrl('https://www.bilibili.com/video/BV1xx411c7mD/'), true)
  assert.equal(isMediaConsumptionUrl('https://www.youtube.com/watch?v=dQw4w9WgXcQ'), true)
  assert.equal(isMediaConsumptionUrl('https://www.xiaoyuzhoufm.com/episode/66a1b2c3'), true)
  assert.equal(isMediaConsumptionUrl('https://zhuanlan.zhihu.com/p/123456'), false)
  assert.equal(isMediaConsumptionUrl('https://www.youtube.com/watch'), false)

  // 15-minute video watched at 25% viewport scroll (above comment fold) is 'deep', never false 'continue'
  assert.equal(
    classifyDigestionTier({ url: 'https://www.bilibili.com/video/BV1xx411c7mD', dwellMs: 900_000, scrollPct: 25 }),
    'deep'
  )
  // 60s short video clip at 20% scroll is 'steady', not false 'continue'
  assert.equal(
    classifyDigestionTier({ url: 'https://www.youtube.com/watch?v=abc12345', dwellMs: 60_000, scrollPct: 20 }),
    'steady'
  )
  // 8s rapid video swipe is 'skim'
  assert.equal(
    classifyDigestionTier({ url: 'https://www.bilibili.com/video/BV1short', dwellMs: 8_000, scrollPct: 10 }),
    'skim'
  )
  // Text article paused at 45% after 90s is genuinely 'continue'
  assert.equal(
    classifyDigestionTier({ url: 'https://zhuanlan.zhihu.com/p/123456', dwellMs: 90_000, scrollPct: 45 }),
    'continue'
  )
  // Long text article read for 6 minutes with 52% scroll (tall comment footer) is 'deep'
  assert.equal(
    classifyDigestionTier({ url: 'https://arxiv.org/html/2604.0001', dwellMs: 360_000, scrollPct: 52 }),
    'deep'
  )
  // Human digestion_override promotes unfinished article to 'deep' or dismisses it to 'steady'
  assert.equal(
    classifyDigestionTier({ url: 'https://zhuanlan.zhihu.com/p/123456', dwellMs: 90_000, scrollPct: 45, digestionOverride: 'deep' }),
    'deep'
  )
  assert.equal(
    classifyDigestionTier({ url: 'https://zhuanlan.zhihu.com/p/123456', dwellMs: 90_000, scrollPct: 45, digestionOverride: 'dismissed' }),
    'steady'
  )
})

test('cognitiveMetabolismSnapshot preserves dual-ledger feed_snacking and window_delta honestly', () => {
  const snap = cognitiveMetabolismSnapshot({
    generated_at: 1700000000000,
    window_days: 7,
    diet_mode: { mode: 'deep_work' },
    rings: {
      deep_signal: { score: 74.24, target: 50 },
      focus_calm: { score: 81.5, target: 80 },
      perspective_entropy: { score: null, target: 40 },
    },
    circadian_hours: Array.from({ length: 24 }, (_, hour) => ({
      hour, item_count: 0, visit_count: 0, dwell_ms: 0, deep_dwell_ms: 0, feed_dwell_ms: hour === 22 ? 240000 : 0,
    })),
    constellation: { dim: 256, node_count: 5, edge_count: 3, cross_domain_bridges: 1, nodes: [], edges: [] },
    serendipity: [],
    feed_snacking: {
      total_dwell_ms: 240000,
      session_count: 2,
      scroll_bursts: 14,
      top_hosts: [{ host: 'weibo.com', dwell_ms: 240000, session_count: 2 }],
    },
    window_delta: {
      has_baseline: true,
      deep_pct_delta: 12.4,
      focus_calm_delta: -3.2,
      feed_dwell_delta_ms: -60000,
      prev_measured_visits: 9,
    },
  })
  assert.equal(snap.rings.deep_signal.score, 74.2)
  assert.equal(snap.rings.perspective_entropy.score, null)
  assert.equal(snap.feed_snacking.total_dwell_ms, 240000)
  assert.equal(snap.feed_snacking.top_hosts[0].host, 'weibo.com')
  assert.equal(snap.window_delta.has_baseline, true)
  assert.equal(snap.window_delta.deep_pct_delta, 12.4)
  assert.equal(snap.window_delta.focus_calm_delta, -3.2)
})
