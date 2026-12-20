import { init as initChart, use as registerECharts, graphic } from 'echarts/core'
import { PieChart, GraphChart, LineChart, BarChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent, GraphicComponent, MarkLineComponent, MarkAreaComponent } from 'echarts/components'
import { LabelLayout } from 'echarts/features'
import { CanvasRenderer } from 'echarts/renderers'
import { CATEGORY_KEYS } from './dashboard-data.js'

registerECharts([
  PieChart,
  GraphChart,
  LineChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  GraphicComponent,
  MarkLineComponent,
  MarkAreaComponent,
  LabelLayout,
  CanvasRenderer,
])

// Disciplined Mineral & Botanical Spectrum (cohesive tonal harmony, zero carnival clash)
export const TOPIC_COLORS = {
  learning: '#10b981',
  tools: '#38bdf8',
  news: '#60a5fa',
  shopping: '#818cf8',
  social: '#a78bfa',
  entertainment: '#f59e0b',
  other: '#64748b',
}
const COLORS = TOPIC_COLORS

const CHANNEL_TO_CATEGORY = {
  edu: 'learning',
  learning: 'learning',
  ent: 'entertainment',
  entertainment: 'entertainment',
  news: 'news',
  soc: 'social',
  social: 'social',
  tools: 'tools',
  shopping: 'shopping',
  other: 'other',
}

export function resolveStarCategory(star) {
  const rawCat = typeof star?.category === 'string' ? star.category.trim().toLowerCase() : ''
  if (rawCat && Object.hasOwn(COLORS, rawCat)) return rawCat
  const rawCh = typeof star?.channel === 'string' ? star.channel.trim().toLowerCase() : ''
  return CHANNEL_TO_CATEGORY[rawCh] || 'other'
}

const percentage = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 100 ? value : null
const colorFor = (key, settings) => Object.hasOwn(COLORS, key) ? COLORS[key] : settings.themeColor
const emptySeries = () => ({ dates: [], repeat: [], positive: [], neutral: [], negative: [] })

const isolatedPointSize = values => (_value, { dataIndex }) => (
  values[dataIndex] !== null
  && (dataIndex === 0 || values[dataIndex - 1] === null)
  && (dataIndex === values.length - 1 || values[dataIndex + 1] === null)
    ? 6 : 0
)

function categoryCounts(analysis) {
  if (analysis?.status !== 'ready') return []
  return Object.entries(analysis.counts || {})
    .filter(([, value]) => Number.isSafeInteger(value) && value > 0)
    .sort(([a], [b]) => {
      const rank = key => CATEGORY_KEYS.includes(key) ? CATEGORY_KEYS.indexOf(key) : CATEGORY_KEYS.length
      return rank(a) - rank(b) || a.localeCompare(b)
    })
}

function selectedSeries(analysis, category) {
  if (analysis?.status !== 'ready') return emptySeries()
  const supplied = analysis.series?.[category]
  if (!Array.isArray(supplied?.dates)) return emptySeries()
  const result = { dates: [...supplied.dates] }
  for (const metric of ['repeat', 'positive', 'neutral', 'negative']) {
    result[metric] = result.dates.map((_, index) => percentage(supplied[metric]?.[index]))
  }
  return result
}

export function statisticalStructure({ analysis, category = 'global', settings, labels }) {
  const nodes = [], links = []
  if (analysis?.status !== 'ready') return { nodes, links }
  if (category === 'global') {
    const counts = categoryCounts(analysis)
    if (!counts.length) return { nodes, links }
    nodes.push({
      id: 'sample-root',
      name: labels.graphRoot,
      value: counts.reduce((sum, [, count]) => sum + count, 0),
      symbolSize: 40,
      itemStyle: { color: settings.themeColor, shadowBlur: 15, shadowColor: settings.themeColor },
    })
    for (const [key, count] of counts) {
      const color = colorFor(key, settings), size = Math.min(Math.max(count * 2, 15), 50)
      const id = `category:${key}`
      nodes.push({ id, name: labels.categoryName(key), value: count, symbolSize: size, itemStyle: { color, shadowBlur: 10, shadowColor: color } })
      links.push({ source: 'sample-root', target: id, lineStyle: { width: size / 10 } })
    }
  } else {
    const data = selectedSeries(analysis, category)
    if (!data.repeat.some(value => value !== null)) return { nodes, links }
    const color = colorFor(category, settings)
    nodes.push({ id: 'category-root', name: labels.categoryName(category), symbolSize: 50, itemStyle: { color, shadowBlur: 20, shadowColor: color } })
    data.repeat.forEach((value, index) => {
      if (value === null) return
      const id = `date:${data.dates[index]}`
      nodes.push({
        id,
        name: `${data.dates[index]}\n${value}%`,
        value,
        symbolSize: Math.max(10, value / 3),
        itemStyle: { color: settings.isLightMode ? '#94a3b8' : 'rgba(255,255,255,0.6)' },
      })
      links.push({ source: 'category-root', target: id, lineStyle: { width: 1.5 } })
    })
  }
  return { nodes, links }
}

function formatDwellBrief(ms) {
  const sec = Math.round(Math.max(0, Number(ms || 0)) / 1000)
  if (sec <= 0) return ''
  if (sec < 60) return `${sec}s`
  return `${Math.floor(sec / 60)}m ${sec % 60}s`
}

function selectClusterLandmarks(stars, edges) {
  if (!Array.isArray(stars) || stars.length <= 16) {
    return new Set((stars || []).map(s => s.id))
  }
  const degree = new Map()
  for (const e of (edges || [])) {
    degree.set(e.source, (degree.get(e.source) || 0) + 1)
    degree.set(e.target, (degree.get(e.target) || 0) + 1)
  }
  const scored = stars
    .map(s => ({
      star: s,
      cat: resolveStarCategory(s),
      score: Math.log1p(Math.max(0, Number(s.dwell_ms || 0)) / 10000) * 1.6 + (degree.get(s.id) || 0) * 2.0,
    }))
    .sort((a, b) => b.score - a.score)

  const picked = []
  const seenCats = new Set()
  for (const item of scored) {
    if (picked.length >= 5) break
    const sx = Number(item.star.x || 0)
    const sy = Number(item.star.y || 0)
    const minDist = seenCats.has(item.cat) ? 0.42 : 0.28
    const farEnough = picked.every(p => Math.hypot(sx - Number(p.x || 0), sy - Number(p.y || 0)) >= minDist)
    if (farEnough) {
      picked.push(item.star)
      seenCats.add(item.cat)
    }
  }
  return new Set(picked.map(s => s.id))
}

function buildConstellationSeries(constellation, category, settings, ui, labels, bridgeOnly = false) {
  const isFiltered = category !== 'global'
  const starCatMap = new Map()
  const matchedIds = new Set()
  for (const star of constellation.nodes) {
    const c = resolveStarCategory(star)
    starCatMap.set(star.id, c)
    if (!isFiltered || c === category) {
      matchedIds.add(star.id)
    }
  }

  const hasCrossTopicEdge = (constellation.edges || []).some(
    edge => starCatMap.get(edge.source) !== starCatMap.get(edge.target)
  )
  const isCrossBridge = edge => (
    hasCrossTopicEdge
      ? starCatMap.get(edge.source) !== starCatMap.get(edge.target)
      : Boolean(edge.bridge)
  )

  const bridgeNeighborIds = new Set()
  const activeBridgeEndpointIds = new Set()
  for (const edge of (constellation.edges || [])) {
    const srcIn = matchedIds.has(edge.source)
    const dstIn = matchedIds.has(edge.target)
    if (isFiltered) {
      if (srcIn && !dstIn) bridgeNeighborIds.add(edge.target)
      else if (dstIn && !srcIn) bridgeNeighborIds.add(edge.source)
    }
    if (isCrossBridge(edge) && (!isFiltered || srcIn || dstIn)) {
      activeBridgeEndpointIds.add(edge.source)
      activeBridgeEndpointIds.add(edge.target)
    }
  }

  const landmarkIds = selectClusterLandmarks(constellation.nodes, constellation.edges)
  const showFocusedLabels = isFiltered
    ? matchedIds.size <= 22
    : constellation.nodes.length <= 16

  const nodes = constellation.nodes.map(star => {
    const starCat = starCatMap.get(star.id) || 'other'
    const color = colorFor(starCat, settings)
    const dwellBoost = Math.min(13, Math.log1p(Math.max(0, Number(star.dwell_ms || 0)) / 15000) * 4.8)
    const baseSize = Math.round(10 + dwellBoost)
    const isMatch = matchedIds.has(star.id)
    const isNeighbor = isFiltered && bridgeNeighborIds.has(star.id)
    const isLandmark = landmarkIds.has(star.id)
    const inBridgeSpotlight = activeBridgeEndpointIds.has(star.id)

    let symbolSize = baseSize
    let opacity = 1
    let shadowBlur = settings.isLightMode ? 6 : 13
    let borderWidth = settings.isLightMode ? 1.5 : 1.2
    let z = 2
    let showLabel = false

    if (bridgeOnly && activeBridgeEndpointIds.size > 0) {
      if (inBridgeSpotlight) {
        symbolSize = baseSize + 2
        opacity = 1
        shadowBlur = settings.isLightMode ? 10 : 16
        borderWidth = 1.8
        z = 4
        showLabel = activeBridgeEndpointIds.size <= 20 || isLandmark
      } else {
        symbolSize = Math.max(7, Math.round(baseSize * 0.7))
        opacity = 0.13
        shadowBlur = 0
        borderWidth = 0
        z = 1
        showLabel = false
      }
    } else if (isFiltered) {
      if (isMatch) {
        symbolSize = baseSize + 3
        opacity = 1
        shadowBlur = settings.isLightMode ? 10 : 18
        borderWidth = 1.7
        z = 4
        showLabel = showFocusedLabels || isLandmark
      } else if (isNeighbor) {
        symbolSize = Math.max(9, baseSize - 1)
        opacity = 0.62
        shadowBlur = settings.isLightMode ? 4 : 6
        borderWidth = 1.1
        z = 3
        showLabel = false
      } else {
        symbolSize = Math.max(7, Math.round(baseSize * 0.72))
        opacity = 0.13
        shadowBlur = 0
        borderWidth = 0
        z = 1
        showLabel = false
      }
    } else {
      if (isLandmark) {
        symbolSize = baseSize + 2
        shadowBlur = settings.isLightMode ? 9 : 16
        borderWidth = 2.0
        z = 3
      }
      showLabel = showFocusedLabels || isLandmark
    }

    return {
      id: `star:${star.id}`,
      itemId: star.id,
      starCategory: starCat,
      isLandmark,
      domain: star.domain || '',
      dwellMs: Number(star.dwell_ms || 0),
      name: star.title || star.domain || `#${star.id}`,
      value: [Number(star.x || 0) * 100, Number(star.y || 0) * 100, Number(star.dwell_ms || 0)],
      x: Number(star.x || 0) * 160,
      y: Number(star.y || 0) * 105,
      symbolSize,
      z,
      itemStyle: {
        color,
        opacity,
        shadowBlur,
        shadowColor: settings.isLightMode ? `${color}48` : `${color}99`,
        borderColor: settings.isLightMode ? 'rgba(255,255,255,0.94)' : 'rgba(255,255,255,0.68)',
        borderWidth,
      },
      label: {
        show: showLabel,
        position: 'right',
        distance: 7,
        formatter: params => {
          const raw = String(params.data?.name || '')
          return raw.length > 12 ? raw.slice(0, 12) + '…' : raw
        },
        color: settings.isLightMode ? '#0f172a' : '#f1f5f9',
        fontSize: 10.5,
        fontWeight: (isFiltered || isLandmark || bridgeOnly) ? '600' : '500',
        fontFamily: ui.fontFamily,
        backgroundColor: settings.isLightMode ? 'rgba(255,255,255,0.88)' : 'rgba(11,16,29,0.84)',
        borderColor: settings.isLightMode ? 'rgba(15,23,42,0.09)' : 'rgba(148,163,184,0.20)',
        borderWidth: 1,
        borderRadius: 5,
        padding: [2.5, 6],
      },
    }
  })

  const activeColor = colorFor(category, settings)
  const links = (constellation.edges || []).map(edge => {
    const cross = isCrossBridge(edge)
    const srcIn = matchedIds.has(edge.source)
    const dstIn = matchedIds.has(edge.target)

    if (bridgeOnly && activeBridgeEndpointIds.size > 0) {
      if (cross && (!isFiltered || srcIn || dstIn)) {
        return {
          source: `star:${edge.source}`,
          target: `star:${edge.target}`,
          value: edge.similarity,
          lineStyle: {
            width: 2.2,
            type: 'dashed',
            color: settings.themeColor,
            opacity: 0.9,
            curveness: 0.24,
          },
        }
      }
      return {
        source: `star:${edge.source}`,
        target: `star:${edge.target}`,
        value: edge.similarity,
        lineStyle: {
          width: 0.8,
          type: 'solid',
          color: settings.isLightMode ? 'rgba(15,23,42,0.035)' : 'rgba(148,163,184,0.05)',
          opacity: 0.4,
          curveness: 0.22,
        },
      }
    }

    if (!isFiltered) {
      const dashed = Boolean(edge.bridge) || cross
      return {
        source: `star:${edge.source}`,
        target: `star:${edge.target}`,
        value: edge.similarity,
        lineStyle: {
          width: dashed ? 1.85 : 1.1,
          type: dashed ? 'dashed' : 'solid',
          color: dashed ? settings.themeColor : (settings.isLightMode ? 'rgba(15,23,42,0.13)' : 'rgba(148,163,184,0.22)'),
          opacity: dashed ? 0.78 : 0.65,
          curveness: 0.22,
        },
      }
    }
    if (srcIn && dstIn) {
      return {
        source: `star:${edge.source}`,
        target: `star:${edge.target}`,
        value: edge.similarity,
        lineStyle: {
          width: 1.9,
          type: 'solid',
          color: activeColor,
          opacity: 0.72,
          curveness: 0.22,
        },
      }
    }
    if (srcIn || dstIn) {
      return {
        source: `star:${edge.source}`,
        target: `star:${edge.target}`,
        value: edge.similarity,
        lineStyle: {
          width: 2.1,
          type: 'dashed',
          color: settings.themeColor,
          opacity: 0.85,
          curveness: 0.22,
        },
      }
    }
    return {
      source: `star:${edge.source}`,
      target: `star:${edge.target}`,
      value: edge.similarity,
      lineStyle: {
        width: 0.8,
        type: 'solid',
        color: settings.isLightMode ? 'rgba(15,23,42,0.04)' : 'rgba(148,163,184,0.06)',
        opacity: 0.5,
        curveness: 0.22,
      },
    }
  })

  return {
    type: 'graph',
    layout: 'none',
    roam: true,
    draggable: false,
    data: nodes,
    links,
    labelLayout: {
      hideOverlap: true,
      moveOverlap: 'shiftY',
    },
    tooltip: {
      formatter: params => {
        if (params.dataType === 'edge') {
          const pct = Math.round(Number(params.data?.value || 0) * 100)
          return `256D Cos ${pct}%`
        }
        const d = params.data || {}
        const catLabel = typeof labels?.categoryName === 'function' ? labels.categoryName(d.starCategory || 'other') : (d.starCategory || '')
        const dwellText = formatDwellBrief(d.dwellMs)
        const meta = [catLabel, d.domain, dwellText].filter(Boolean).join(' · ')
        return meta ? `${d.name}\n${meta}` : String(d.name || '')
      },
    },
    emphasis: {
      focus: 'adjacency',
      scale: true,
      lineStyle: { width: 2.6, opacity: 0.95 },
    },
  }
}

// Standby instrument watermarks: keeps graphic[0] as the exact text label required by contract tests,
// while adding delicate optical instrument geometry so idle viewports never look like blank boxes.
function polarStandbyGraphics(text, ui, isLightMode) {
  const stroke = isLightMode ? 'rgba(15, 23, 42, 0.06)' : 'rgba(148, 163, 184, 0.08)'
  return [
    {
      type: 'text',
      left: 'center',
      top: 'center',
      z: 3,
      style: { text, fill: ui.text, fontFamily: ui.fontFamily, fontSize: 12.5, fontWeight: '500', opacity: 0.42 },
    },
    {
      type: 'circle',
      left: 'center',
      top: 'middle',
      z: 1,
      silent: true,
      shape: { r: 88 },
      style: { fill: 'none', stroke, lineWidth: 1, lineDash: [3, 5] },
    },
    {
      type: 'circle',
      left: 'center',
      top: 'middle',
      z: 1,
      silent: true,
      shape: { r: 54 },
      style: { fill: 'none', stroke, lineWidth: 1 },
    },
  ]
}

function horizonStandbyGraphics(text, ui, isLightMode) {
  const stroke = isLightMode ? 'rgba(15, 23, 42, 0.055)' : 'rgba(148, 163, 184, 0.075)'
  return [
    {
      type: 'text',
      left: 'center',
      top: 'center',
      z: 3,
      style: { text, fill: ui.text, fontFamily: ui.fontFamily, fontSize: 12.5, fontWeight: '500', opacity: 0.42 },
    },
    {
      type: 'line',
      left: '10%',
      top: '34%',
      z: 1,
      silent: true,
      shape: { x1: 0, y1: 0, x2: 360, y2: 0 },
      style: { stroke, lineWidth: 1, lineDash: [3, 5] },
    },
    {
      type: 'line',
      left: '10%',
      top: '68%',
      z: 1,
      silent: true,
      shape: { x1: 0, y1: 0, x2: 360, y2: 0 },
      style: { stroke, lineWidth: 1, lineDash: [3, 5] },
    },
  ]
}

export function buildCyberChartOptions(
  { analysis, category = 'global', settings, labels, constellation = null, bridgeOnly = false, sentimentMode = 'line' },
  onSelect = () => {}
) {
  const ui = {
    text: settings.isLightMode ? '#334155' : '#cbd5e1',
    line: settings.isLightMode ? 'rgba(15, 23, 42, 0.10)' : 'rgba(148, 163, 184, 0.14)',
    tooltip: settings.isLightMode ? 'rgba(255,255,255,0.96)' : 'rgba(10,14,24,0.96)',
    fontFamily: settings.fontFamily,
  }
  const textStyle = { fontFamily: ui.fontFamily }
  const tooltip = trigger => ({
    trigger,
    renderMode: 'richText',
    backgroundColor: ui.tooltip,
    textStyle: { color: ui.text, fontFamily: ui.fontFamily },
    borderWidth: 0,
  })

  const noMetric = analysis?.status === 'ready' ? labels.missingMetric : labels.noData
  const countsList = categoryCounts(analysis)
  const totalPie = countsList.reduce((sum, [, v]) => sum + v, 0)

  // Aggregate measured foreground dwell per category from constellation nodes when available
  const dwellByCategory = {}
  let totalDwellMs = 0
  if (analysis?.status === 'ready' && Array.isArray(constellation?.nodes)) {
    for (const star of constellation.nodes) {
      const ms = Math.max(0, Number(star?.dwell_ms || 0))
      if (ms <= 0) continue
      const catKey = resolveStarCategory(star)
      dwellByCategory[catKey] = (dwellByCategory[catKey] || 0) + ms
      totalDwellMs += ms
    }
  }

  const pieData = countsList.map(([id, value]) => {
    const baseColor = colorFor(id, settings)
    const isSelected = category !== 'global' && category === id
    const isDimmed = category !== 'global' && category !== id
    return {
      id,
      name: labels.categoryName(id),
      value,
      dwellMs: dwellByCategory[id] || 0,
      selected: isSelected,
      itemStyle: {
        color: baseColor,
        opacity: isDimmed ? 0.26 : 1,
      },
    }
  })

  const hasDwellRing = pieData.length > 0 && totalDwellMs > 0
  const dwellPieData = hasDwellRing
    ? countsList
      .filter(([id]) => (dwellByCategory[id] || 0) > 0)
      .map(([id]) => {
        const baseColor = colorFor(id, settings)
        const isDimmed = category !== 'global' && category !== id
        return {
          id,
          ringType: 'dwell',
          name: labels.categoryName(id),
          value: Math.round((dwellByCategory[id] || 0) / 1000),
          dwellMs: dwellByCategory[id] || 0,
          itemStyle: {
            color: baseColor,
            opacity: isDimmed ? 0.18 : 0.82,
          },
        }
      })
    : []

  const pieGraphics = pieData.length ? [] : polarStandbyGraphics(labels.noData, ui, settings.isLightMode)
  if (pieData.length) {
    if (category === 'global') {
      pieGraphics.push({
        type: 'group',
        left: 'center',
        top: '36%',
        silent: true,
        children: [
          {
            type: 'text',
            left: 'center',
            top: 0,
            style: {
              text: String(totalPie),
              fill: settings.isLightMode ? '#0f172a' : '#f8fafc',
              fontFamily: ui.fontFamily,
              fontSize: 27,
              fontWeight: '700',
            },
          },
          {
            type: 'text',
            left: 'center',
            top: 29,
            style: {
              text: labels.pieCenterSamples || '',
              fill: settings.isLightMode ? '#64748b' : '#94a3b8',
              fontFamily: ui.fontFamily,
              fontSize: 11,
              fontWeight: '500',
            },
          },
        ],
      })
    } else {
      const catCount = Number(analysis?.counts?.[category] || 0)
      const pctText = totalPie > 0 ? `${Number(((catCount / totalPie) * 100).toFixed(1))}%` : '0%'
      const activeHue = colorFor(category, settings)
      pieGraphics.push({
        type: 'group',
        left: 'center',
        top: '35.5%',
        cursor: 'pointer',
        onclick: () => onSelect('global'),
        children: [
          {
            type: 'text',
            left: 'center',
            top: 0,
            style: {
              text: pctText,
              fill: activeHue,
              fontFamily: ui.fontFamily,
              fontSize: 23,
              fontWeight: '700',
            },
          },
          {
            type: 'text',
            left: 'center',
            top: 28,
            style: {
              text: `${labels.categoryName(category)} · ${labels.returnGlobal}`,
              fill: settings.isLightMode ? '#334155' : '#cbd5e1',
              fontFamily: ui.fontFamily,
              fontSize: 11,
              fontWeight: '600',
            },
          },
        ],
      })
    }
  }
  const pieSeries = []
  if (pieData.length) {
    pieSeries.push({
      type: 'pie',
      selectedMode: false,
      selectedOffset: 5,
      radius: ['45%', '75%'],
      center: ['50%', '45%'],
      itemStyle: { borderRadius: 6, borderColor: settings.isLightMode ? '#fff' : '#0b101d', borderWidth: 2.5 },
      label: { show: false },
      emphasis: { scaleSize: 6, itemStyle: { shadowBlur: 16, shadowColor: 'rgba(15,23,42,0.22)' } },
      data: pieData,
    })
    if (dwellPieData.length) {
      pieSeries.push({
        type: 'pie',
        radius: ['80%', '86%'],
        center: ['50%', '45%'],
        itemStyle: { borderRadius: 4, borderColor: settings.isLightMode ? '#fff' : '#0b101d', borderWidth: 1.8 },
        label: { show: false },
        emphasis: { scaleSize: 3 },
        data: dwellPieData,
      })
    }
  }
  const pie = {
    textStyle,
    tooltip: {
      ...tooltip('item'),
      formatter: params => {
        const d = params.data || {}
        if (d.ringType === 'dwell') {
          const dwellPct = totalDwellMs > 0 ? Number(((d.dwellMs / totalDwellMs) * 100).toFixed(1)) : 0
          return `${d.name}\n${labels.dwellTooltip || '实测停留'} ${formatDwellBrief(d.dwellMs)} (${dwellPct}%)`
        }
        const countPct = totalPie > 0 ? Number(((Number(d.value || 0) / totalPie) * 100).toFixed(1)) : 0
        const extra = d.dwellMs > 0 && totalDwellMs > 0
          ? `\n${labels.dwellTooltip || '实测停留'} ${formatDwellBrief(d.dwellMs)} (${Number(((d.dwellMs / totalDwellMs) * 100).toFixed(1))}%)`
          : ''
        return `${d.name} · ${d.value} (${countPct}%)${extra}`
      },
    },
    legend: {
      show: false,
    },
    graphic: pieGraphics,
    series: pieSeries,
  }

  let graph
  const hasCategorySample = category === 'global' || Number(analysis?.counts?.[category]) > 0
  const useLiveConstellation = analysis?.status === 'ready'
    && hasCategorySample
    && Array.isArray(constellation?.nodes)
    && constellation.nodes.length >= 3
    && (category === 'global' || constellation.nodes.some(star => resolveStarCategory(star) === category))
  if (useLiveConstellation) {
    graph = {
      textStyle,
      tooltip: tooltip('item'),
      graphic: [],
      series: [buildConstellationSeries(constellation, category, settings, ui, labels, bridgeOnly)],
    }
  } else {
    const structure = statisticalStructure({ analysis, category, settings, labels })
    graph = {
      textStyle,
      tooltip: tooltip('item'),
      graphic: structure.nodes.length ? [] : polarStandbyGraphics(noMetric, ui, settings.isLightMode),
      series: structure.nodes.length ? [{
        type: 'graph',
        layout: 'force',
        data: structure.nodes,
        links: structure.links,
        roam: true,
        draggable: true,
        label: { fontFamily: ui.fontFamily, color: ui.text, fontSize: 11.5 },
        force: { repulsion: 200, edgeLength: 60 },
        lineStyle: { color: settings.isLightMode ? 'rgba(0,0,0,0.1)' : 'rgba(255,255,255,0.2)', curveness: 0.3 },
      }] : [],
    }
  }

  const data = selectedSeries(analysis, category)
  const formatShortDate = val => (
    typeof val === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(val) ? val.slice(5) : val
  )
  const axes = (valid, yMax = 100, xBoundaryGap = ['8%', '8%']) => ({
    xAxis: {
      show: valid,
      type: 'category',
      boundaryGap: xBoundaryGap,
      data: data.dates,
      axisLine: { lineStyle: { color: ui.line } },
      axisTick: { show: false },
      axisLabel: {
        color: ui.text,
        fontFamily: ui.fontFamily,
        fontSize: 11,
        formatter: formatShortDate,
      },
    },
    yAxis: {
      show: valid,
      type: 'value',
      min: 0,
      max: yMax,
      interval: yMax === 50 ? 10 : (yMax === 80 ? 20 : 25),
      splitLine: { lineStyle: { color: ui.line, type: 'dashed' } },
      axisLabel: { color: ui.text, fontFamily: ui.fontFamily, fontSize: 11, formatter: '{value}%' },
    },
  })
  const validRepeats = data.repeat.filter(value => value !== null)
  const hasRepeat = validRepeats.length > 0
  const maxObservedRepeat = hasRepeat ? Math.max(...validRepeats) : 0
  const repeatCeiling = maxObservedRepeat <= 38 ? 50 : (maxObservedRepeat <= 72 ? 80 : 100)
  const repetition = {
    textStyle,
    tooltip: tooltip('axis'),
    grid: { left: '10%', right: '8%', bottom: '15%', top: '15%' },
    ...axes(hasRepeat, repeatCeiling),
    graphic: hasRepeat ? [] : horizonStandbyGraphics(noMetric, ui, settings.isLightMode),
    series: hasRepeat ? [{
      name: labels.echoSeriesName || '相邻同质度',
      data: data.repeat,
      type: 'line',
      smooth: true,
      smoothMonotone: 'x',
      connectNulls: false,
      showSymbol: true,
      showAllSymbol: true,
      symbolSize: 6.5,
      lineStyle: { color: settings.themeColor, width: 3.2, shadowColor: settings.themeColor, shadowBlur: 15 },
      itemStyle: { color: settings.themeColor, borderWidth: 2, borderColor: settings.isLightMode ? '#ffffff' : '#0b101d' },
      areaStyle: { color: new graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: `${settings.themeColor}90` }, { offset: 1, color: 'transparent' }]) },
      markArea: {
        silent: true,
        data: [
          [
            {
              yAxis: 0,
              itemStyle: {
                color: settings.isLightMode ? 'rgba(16, 185, 129, 0.042)' : 'rgba(16, 185, 129, 0.055)',
              },
            },
            { yAxis: 25 },
          ],
        ],
      },
      markLine: {
        silent: true,
        symbol: ['none', 'none'],
        data: [
          {
            yAxis: 35,
            lineStyle: {
              color: '#f59e0b',
              type: 'dashed',
              width: 1.2,
              opacity: 0.65,
            },
            label: {
              show: true,
              position: 'insideEndTop',
              formatter: labels.echoAlertLine || '35% 连刷警戒',
              color: settings.isLightMode ? '#b45309' : '#fbbf24',
              backgroundColor: settings.isLightMode ? 'rgba(255,251,235,0.92)' : 'rgba(11,16,29,0.86)',
              borderColor: settings.isLightMode ? 'rgba(245,158,11,0.28)' : 'rgba(245,158,11,0.32)',
              borderWidth: 1,
              borderRadius: 4,
              padding: [2, 6],
              fontSize: 10,
              fontFamily: ui.fontFamily,
              fontWeight: '600',
            },
          },
        ],
      },
    }] : [],
  }
  const hasSentiment = ['positive', 'neutral', 'negative'].some(metric => data[metric].some(value => value !== null))
  const isBarSentiment = sentimentMode === 'bar'
  const barBorder = settings.isLightMode ? '#ffffff' : '#0b101d'
  const neutralHue = settings.isLightMode ? '#cbd5e1' : 'rgba(148, 163, 184, 0.44)'
  const neutralLineHue = settings.isLightMode ? '#94a3b8' : 'rgba(148, 163, 184, 0.68)'

  const sentimentSeries = !hasSentiment
    ? []
    : isBarSentiment
      ? [
        {
          name: labels.sent[0],
          type: 'bar',
          stack: 'affect-spectrum',
          barMaxWidth: 22,
          barMinWidth: 10,
          data: data.positive,
          itemStyle: { color: '#10b981', borderRadius: [4, 4, 4, 4], borderColor: barBorder, borderWidth: 1.5 },
        },
        {
          name: labels.sent[1],
          type: 'bar',
          stack: 'affect-spectrum',
          barMaxWidth: 22,
          barMinWidth: 10,
          data: data.neutral,
          itemStyle: { color: neutralHue, borderRadius: [4, 4, 4, 4], borderColor: barBorder, borderWidth: 1.5 },
        },
        {
          name: labels.sent[2],
          type: 'bar',
          stack: 'affect-spectrum',
          barMaxWidth: 22,
          barMinWidth: 10,
          data: data.negative,
          itemStyle: { color: '#f59e0b', borderRadius: [4, 4, 4, 4], borderColor: barBorder, borderWidth: 1.5 },
        },
      ]
      : [
        {
          name: labels.sent[0],
          type: 'line',
          smooth: true,
          smoothMonotone: 'x',
          connectNulls: false,
          data: data.positive,
          itemStyle: { color: '#10b981' },
          lineStyle: { width: 2.8, color: '#10b981' },
          areaStyle: {
            color: new graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: 'rgba(16, 185, 129, 0.16)' },
              { offset: 1, color: 'rgba(16, 185, 129, 0)' },
            ]),
          },
          showSymbol: true,
          showAllSymbol: true,
          symbolSize: isolatedPointSize(data.positive),
        },
        {
          name: labels.sent[1],
          type: 'line',
          smooth: true,
          smoothMonotone: 'x',
          connectNulls: false,
          data: data.neutral,
          itemStyle: { color: neutralLineHue },
          lineStyle: { width: 1.6, type: 'dashed', color: neutralLineHue },
          showSymbol: true,
          showAllSymbol: true,
          symbolSize: isolatedPointSize(data.neutral),
        },
        {
          name: labels.sent[2],
          type: 'line',
          smooth: true,
          smoothMonotone: 'x',
          connectNulls: false,
          data: data.negative,
          itemStyle: { color: '#f59e0b' },
          lineStyle: { width: 2.6, color: '#f59e0b' },
          areaStyle: {
            color: new graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: 'rgba(245, 158, 11, 0.14)' },
              { offset: 1, color: 'rgba(245, 158, 11, 0)' },
            ]),
          },
          showSymbol: true,
          showAllSymbol: true,
          symbolSize: isolatedPointSize(data.negative),
        },
      ]

  const sentiment = {
    textStyle,
    tooltip: tooltip('axis'),
    legend: {
      show: hasSentiment,
      top: '0%',
      itemWidth: 9,
      itemHeight: 9,
      textStyle: { color: ui.text, fontFamily: ui.fontFamily, fontSize: 11.5 },
      icon: 'circle',
    },
    grid: { left: '10%', right: '5%', bottom: '16%', top: '20%' },
    ...axes(hasSentiment, 100, isBarSentiment ? true : ['8%', '8%']),
    graphic: hasSentiment ? [] : horizonStandbyGraphics(noMetric, ui, settings.isLightMode),
    series: sentimentSeries,
  }
  return { pie, graph, repetition, sentiment }
}

export function createCyberCharts(elements, onSelect = () => {}, onStarClick = null) {
  const names = ['pie', 'graph', 'repetition', 'sentiment']
  for (const name of names) {
    if (!elements[name]) throw new Error(`Missing ${name} chart container`)
  }
  const charts = {}
  try {
    for (const name of names) charts[name] = initChart(elements[name])
  } catch (error) {
    for (const chart of Object.values(charts)) chart.dispose()
    throw error
  }
  let disposed = false, selectableCategories = new Set()
  const select = category => {
    if (!disposed && (category === 'global' || selectableCategories.has(category))) onSelect(category)
  }
  charts.pie.on('click', event => {
    if (event.componentType === 'series' && event.data?.id) select(event.data.id)
  })
  charts.graph.on('click', event => {
    if (!disposed && event.dataType === 'node' && event.data?.itemId && typeof onStarClick === 'function') {
      onStarClick(event.data.itemId)
    }
  })
  return {
    render(state) {
      if (disposed) return
      selectableCategories = new Set(categoryCounts(state.analysis).map(([key]) => key))
      const options = buildCyberChartOptions(state, select)
      for (const name of names) charts[name].setOption(options[name], { notMerge: true })
    },
    resize() { if (!disposed) for (const chart of Object.values(charts)) chart.resize() },
    dispose() {
      if (disposed) return
      disposed = true
      for (const chart of Object.values(charts)) chart.dispose()
      selectableCategories.clear()
    },
  }
}
