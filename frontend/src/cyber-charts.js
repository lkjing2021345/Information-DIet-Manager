import { init as initChart, use as registerECharts, graphic } from 'echarts/core'
import { PieChart, GraphChart, LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent, LegendComponent, GraphicComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { CATEGORY_KEYS } from './dashboard-data.js'

registerECharts([
  PieChart,
  GraphChart,
  LineChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  GraphicComponent,
  CanvasRenderer,
])

// Disciplined Mineral & Botanical Spectrum (cohesive tonal harmony, zero carnival clash)
const COLORS = {
  learning: '#10b981',
  tools: '#38bdf8',
  news: '#60a5fa',
  shopping: '#818cf8',
  social: '#a78bfa',
  entertainment: '#f59e0b',
  other: '#64748b',
}

const CHANNEL_TO_COLOR = {
  edu: COLORS.learning,
  ent: COLORS.entertainment,
  news: COLORS.news,
  soc: COLORS.social,
  other: COLORS.other,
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

function buildConstellationSeries(constellation, settings, ui) {
  const nodes = constellation.nodes.map(star => {
    const color = CHANNEL_TO_COLOR[star.channel] || settings.themeColor
    const dwellBoost = Math.min(14, Math.log1p(Math.max(0, Number(star.dwell_ms || 0)) / 15000) * 5)
    return {
      id: `star:${star.id}`,
      itemId: star.id,
      name: star.title || star.domain || `#${star.id}`,
      value: [Number(star.x || 0) * 100, Number(star.y || 0) * 100, Number(star.dwell_ms || 0)],
      x: Number(star.x || 0) * 160,
      y: Number(star.y || 0) * 105,
      symbolSize: Math.round(11 + dwellBoost),
      itemStyle: {
        color,
        shadowBlur: 14,
        shadowColor: color,
        borderColor: settings.isLightMode ? '#ffffff' : 'rgba(255,255,255,0.55)',
        borderWidth: 1.2,
      },
      label: {
        show: constellation.nodes.length <= 16,
        position: 'right',
        formatter: params => {
          const raw = String(params.data?.name || '')
          return raw.length > 14 ? raw.slice(0, 14) + '…' : raw
        },
        color: ui.text,
        fontSize: 11,
        fontFamily: ui.fontFamily,
      },
    }
  })

  const links = (constellation.edges || []).map(edge => ({
    source: `star:${edge.source}`,
    target: `star:${edge.target}`,
    value: edge.similarity,
    lineStyle: {
      width: edge.bridge ? 2.0 : 1.1,
      type: edge.bridge ? 'dashed' : 'solid',
      color: edge.bridge ? settings.themeColor : (settings.isLightMode ? 'rgba(15,23,42,0.14)' : 'rgba(148,163,184,0.24)'),
      curveness: 0.22,
    },
  }))

  return {
    type: 'graph',
    layout: 'none',
    roam: true,
    draggable: false,
    data: nodes,
    links,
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

export function buildCyberChartOptions({ analysis, category = 'global', settings, labels, constellation = null }, onSelect = () => {}) {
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
  const pieData = categoryCounts(analysis).map(([id, value]) => ({
    id,
    name: labels.categoryName(id),
    value,
    itemStyle: { color: colorFor(id, settings) },
  }))
  const pieGraphics = pieData.length ? [] : polarStandbyGraphics(labels.noData, ui, settings.isLightMode)
  if (pieData.length) {
    const totalPie = pieData.reduce((sum, item) => sum + item.value, 0)
    if (category === 'global') {
      pieGraphics.push({
        type: 'group',
        left: 'center',
        top: '37%',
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
              fontSize: 26,
              fontWeight: '700',
            },
          },
          {
            type: 'text',
            left: 'center',
            top: 30,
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
        top: '36%',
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
  const pie = {
    textStyle,
    tooltip: tooltip('item'),
    legend: {
      show: Boolean(pieData.length),
      bottom: '0%',
      itemWidth: 10,
      itemHeight: 10,
      icon: 'circle',
      textStyle: { color: ui.text, fontFamily: ui.fontFamily, fontSize: 11.5 },
    },
    graphic: pieGraphics,
    series: pieData.length ? [{
      type: 'pie',
      radius: ['45%', '75%'],
      center: ['50%', '45%'],
      itemStyle: { borderRadius: 6, borderColor: settings.isLightMode ? '#fff' : '#0b101d', borderWidth: 2.5 },
      label: { show: false },
      emphasis: { scaleSize: 8, itemStyle: { shadowBlur: 18, shadowColor: 'rgba(0,0,0,0.45)' } },
      data: pieData,
    }] : [],
  }

  let graph
  const useLiveConstellation = analysis?.status === 'ready'
    && category === 'global'
    && Array.isArray(constellation?.nodes)
    && constellation.nodes.length >= 3
  if (useLiveConstellation) {
    graph = {
      textStyle,
      tooltip: tooltip('item'),
      graphic: [],
      series: [buildConstellationSeries(constellation, settings, ui)],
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
  const axes = valid => ({
    xAxis: {
      show: valid,
      type: 'category',
      boundaryGap: ['8%', '8%'],
      data: data.dates,
      axisLine: { lineStyle: { color: ui.line } },
      axisTick: { show: false },
      axisLabel: { color: ui.text, fontFamily: ui.fontFamily, fontSize: 11 },
    },
    yAxis: {
      show: valid,
      type: 'value',
      min: 0,
      max: 100,
      splitLine: { lineStyle: { color: ui.line, type: 'dashed' } },
      axisLabel: { color: ui.text, fontFamily: ui.fontFamily, fontSize: 11, formatter: '{value}%' },
    },
  })
  const hasRepeat = data.repeat.some(value => value !== null)
  const repetition = {
    textStyle,
    tooltip: tooltip('axis'),
    grid: { left: '10%', right: '5%', bottom: '15%', top: '14%' },
    ...axes(hasRepeat),
    graphic: hasRepeat ? [] : horizonStandbyGraphics(noMetric, ui, settings.isLightMode),
    series: hasRepeat ? [{
      data: data.repeat,
      type: 'line',
      smooth: true,
      smoothMonotone: 'x',
      connectNulls: false,
      showSymbol: true,
      showAllSymbol: true,
      symbolSize: 6,
      lineStyle: { color: settings.themeColor, width: 3.5, shadowColor: settings.themeColor, shadowBlur: 15 },
      itemStyle: { color: settings.themeColor, borderWidth: 2, borderColor: '#fff' },
      areaStyle: { color: new graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: `${settings.themeColor}90` }, { offset: 1, color: 'transparent' }]) },
    }] : [],
  }
  const hasSentiment = ['positive', 'neutral', 'negative'].some(metric => data[metric].some(value => value !== null))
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
    grid: { left: '10%', right: '5%', bottom: '18%', top: '20%' },
    ...axes(hasSentiment),
    graphic: hasSentiment ? [] : horizonStandbyGraphics(noMetric, ui, settings.isLightMode),
    series: hasSentiment ? [
      { name: labels.sent[0], type: 'line', smooth: true, smoothMonotone: 'x', connectNulls: false, data: data.positive, itemStyle: { color: '#10b981' }, lineStyle: { width: 2.8 }, showSymbol: true, showAllSymbol: true, symbolSize: isolatedPointSize(data.positive) },
      { name: labels.sent[1], type: 'line', smooth: true, smoothMonotone: 'x', connectNulls: false, data: data.neutral, itemStyle: { color: ui.text }, lineStyle: { width: 1.8, type: 'dotted' }, showSymbol: true, showAllSymbol: true, symbolSize: isolatedPointSize(data.neutral) },
      { name: labels.sent[2], type: 'line', smooth: true, smoothMonotone: 'x', connectNulls: false, data: data.negative, itemStyle: { color: '#f59e0b' }, lineStyle: { width: 2.8 }, showSymbol: true, showAllSymbol: true, symbolSize: isolatedPointSize(data.negative) },
    ] : [],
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
