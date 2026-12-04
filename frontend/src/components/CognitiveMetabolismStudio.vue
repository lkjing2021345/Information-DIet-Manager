<template>
  <section
    class="metabolism-studio liquid-glass spotlight-card"
    @mousemove="$emit('card-pointer', $event)"
    data-testid="metabolism-studio"
  >
    <!-- Top Prescription Mode Dock & Mindful Reset Trigger -->
    <div class="studio-dock-row">
      <div class="prescription-dock" role="radiogroup" :aria-label="t.dietModeLabel" data-testid="diet-mode-dock">
        <button
          v-for="mode in dietModes"
          :key="mode.id"
          type="button"
          role="radio"
          class="dock-mode-pill"
          :class="{ active: activeDietMode === mode.id }"
          :aria-checked="activeDietMode === mode.id"
          :data-testid="`diet-mode-${mode.id}`"
          @click="$emit('select-diet-mode', mode.id)"
        >
          <span class="mode-dot" :style="{ backgroundColor: mode.hue }"></span>
          <span>{{ lang === 'zh' ? mode.zh : mode.en }}</span>
        </button>
      </div>

      <div class="studio-right-tools">
        <span class="mode-desc-hint">{{ currentModeDesc }}</span>
        <button
          type="button"
          class="glass-pill-btn breathe-trigger-btn"
          @click="$emit('open-breathe')"
          data-testid="mindful-breathe-btn"
        >
          <span class="breathe-orb"></span>
          <span>{{ lang === 'zh' ? '60s 呼吸降噪' : '60s Mindful Reset' }}</span>
        </button>
      </div>
    </div>

    <!-- Main Studio Split: 3 Concentric Rings + 24h Circadian Crystal Spectrum -->
    <div class="studio-main-grid">
      <!-- Left: Apple Watch Inspired Concentric Cognitive Nutrition Rings -->
      <div class="rings-cluster">
        <div class="rings-svg-wrap">
          <svg viewBox="0 0 180 180" class="concentric-svg" role="img" :aria-label="t.ringsTitle">
            <defs>
              <filter id="ring-glow" x="-20%" y="-20%" width="140%" height="140%">
                <feGaussianBlur stdDeviation="2.5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>
            <g transform="rotate(-90 90 90)">
              <template v-for="ring in ringSpecs" :key="ring.id">
                <circle
                  cx="90"
                  cy="90"
                  :r="ring.r"
                  fill="none"
                  class="ring-track"
                  :stroke-width="ring.width"
                />
                <circle
                  v-if="ring.score !== null"
                  cx="90"
                  cy="90"
                  :r="ring.r"
                  fill="none"
                  class="ring-progress"
                  :stroke="ring.color"
                  :stroke-width="ring.width"
                  stroke-linecap="round"
                  :stroke-dasharray="ring.circumference"
                  :stroke-dashoffset="ring.dashOffset"
                  filter="url(#ring-glow)"
                />
              </template>
            </g>
          </svg>
          <div class="rings-center-readout">
            <span class="center-value">{{ compositeReadinessLabel }}</span>
            <span class="center-caption">{{ lang === 'zh' ? '代谢指数' : 'Metabolism' }}</span>
          </div>
        </div>

        <div class="rings-legend">
          <div
            v-for="ring in ringSpecs"
            :key="ring.id"
            class="ring-metric-item"
            :data-testid="`ring-${ring.id}`"
          >
            <div class="ring-metric-head">
              <span class="ring-swatch" :style="{ backgroundColor: ring.color }"></span>
              <span class="ring-name">{{ ring.label }}</span>
              <strong class="ring-pct">{{ ring.score !== null ? `${ring.score}%` : '—' }}</strong>
            </div>
            <span class="ring-sub">
              {{ ring.score !== null ? `${ring.sub} · ${lang === 'zh' ? '目标' : 'Target'} ${ring.target}%` : ring.emptyHint }}
            </span>
          </div>
        </div>
      </div>

      <!-- Right: 24-Hour Circadian Attention Crystal Spectrum -->
      <div class="circadian-panel" data-testid="circadian-spectrum">
        <div class="circadian-head">
          <div>
            <span class="section-kicker">{{ lang === 'zh' ? '24H 昼夜阅读节律光谱' : '24H Circadian Attention Spectrum' }}</span>
            <p class="circadian-sub">
              {{ lang === 'zh' ? '柱高映射各时段阅读活跃度，翡翠亮芯代表深层精读占比' : 'Bar height reflects hourly reading volume; emerald core indicates deep-read ratio' }}
            </p>
          </div>
          <span v-if="activePeakSlot" class="peak-slot-badge">{{ activePeakSlot }}</span>
        </div>

        <div class="crystal-bars" role="list">
          <div
            v-for="slot in normalizedHours"
            :key="slot.hour"
            role="listitem"
            class="crystal-col"
            :title="slot.tooltip"
          >
            <div class="crystal-track">
              <div
                class="crystal-fill"
                :style="{ height: `${slot.heightPct}%`, opacity: slot.active ? 0.92 : 0.18 }"
              >
                <div
                  v-if="slot.deepRatio > 0"
                  class="crystal-deep-core"
                  :style="{ height: `${Math.round(slot.deepRatio * 100)}%` }"
                ></div>
              </div>
            </div>
            <span v-if="slot.hour % 6 === 0 || slot.hour === 23" class="hour-tick">
              {{ String(slot.hour).padStart(2, '0') }}
            </span>
            <span v-else class="hour-tick-spacer"></span>
          </div>
        </div>
      </div>
    </div>

    <!-- Bottom: Serendipity Time-Capsules (Forgotten Gems Resurfacing) -->
    <div class="serendipity-ribbon" data-testid="serendipity-ribbon">
      <div class="serendipity-header">
        <span class="section-kicker">✦ {{ t.serendipityTitle }}</span>
        <span class="serendipity-caption">{{ t.serendipitySub }}</span>
      </div>

      <div v-if="serendipity && serendipity.length" class="gems-grid">
        <article
          v-for="gem in serendipity"
          :key="gem.id"
          class="gem-capsule"
          data-testid="serendipity-gem"
        >
          <div class="gem-top">
            <span class="resonance-pill">{{ t.starResonance }} {{ gem.similarity_pct }}%</span>
            <span v-if="gem.domain" class="gem-domain">{{ gem.domain }}</span>
          </div>
          <a
            v-if="safeUrl(gem.url)"
            :href="safeUrl(gem.url)"
            target="_blank"
            rel="noopener noreferrer"
            class="gem-title"
          >{{ gem.title || t.untitled }}</a>
          <span v-else class="gem-title" @click="$emit('inspect-item', gem.id)">{{ gem.title || t.untitled }}</span>
          <div class="gem-foot">
            <span v-if="formatDwell(gem.dwell_ms)">{{ t.dwellBadge }} {{ formatDwell(gem.dwell_ms) }}</span>
            <span v-if="gem.scroll_pct != null">{{ t.scrollBadge }} {{ gem.scroll_pct }}%</span>
            <button type="button" class="gem-locate-btn" @click="$emit('inspect-item', gem.id)">
              {{ lang === 'zh' ? '定位足迹 →' : 'Locate →' }}
            </button>
          </div>
        </article>
      </div>
      <p v-else class="serendipity-empty">{{ t.serendipityEmpty }}</p>
    </div>
  </section>
</template>

<script setup>
import { computed } from 'vue'
import { DIET_MODES } from '../i18n/messages.js'
import { safeHttpUrl, formatDwellDuration } from '../dashboard-data.js'

const props = defineProps({
  metabolism: { type: Object, default: null },
  activeDietMode: { type: String, default: 'balanced' },
  lang: { type: String, default: 'zh' },
  t: { type: Object, required: true },
})

defineEmits(['select-diet-mode', 'open-breathe', 'inspect-item', 'card-pointer'])

const dietModes = DIET_MODES
const safeUrl = url => safeHttpUrl(url)
const formatDwell = ms => formatDwellDuration(ms)

const currentModeDesc = computed(() => {
  const mode = dietModes.find(m => m.id === props.activeDietMode) || dietModes[0]
  return props.lang === 'zh' ? mode.descZh : mode.descEn
})

const ringSpecs = computed(() => {
  const rings = props.metabolism?.rings || {}
  const defs = [
    {
      id: 'deep',
      r: 72,
      width: 11,
      color: '#38bdf8',
      label: props.t.ringDeep,
      sub: props.t.ringDeepSub,
      emptyHint: props.t.ringNoVisits,
      raw: rings.deep_signal,
      defaultTarget: 35,
    },
    {
      id: 'calm',
      r: 54,
      width: 11,
      color: '#34d399',
      label: props.t.ringCalm,
      sub: props.t.ringCalmSub,
      emptyHint: props.t.ringNoVisits,
      raw: rings.focus_calm,
      defaultTarget: 65,
    },
    {
      id: 'entropy',
      r: 36,
      width: 11,
      color: '#a78bfa',
      label: props.t.ringEntropy,
      sub: props.t.ringEntropySub,
      emptyHint: props.t.ringNoVectors,
      raw: rings.perspective_entropy,
      defaultTarget: 50,
    },
  ]
  return defs.map(d => {
    const score = typeof d.raw?.score === 'number' && Number.isFinite(d.raw.score)
      ? Math.max(0, Math.min(100, Math.round(d.raw.score)))
      : null
    const circumference = +(2 * Math.PI * d.r).toFixed(2)
    const pct = score !== null ? Math.max(0.03, score / 100) : 0
    return {
      ...d,
      score,
      target: d.raw?.target ?? d.defaultTarget,
      circumference,
      dashOffset: +(circumference * (1 - pct)).toFixed(2),
    }
  })
})

const compositeReadinessLabel = computed(() => {
  const valid = ringSpecs.value.filter(r => r.score !== null)
  if (!valid.length) return '—'
  const mean = Math.round(valid.reduce((acc, r) => acc + r.score, 0) / valid.length)
  return `${mean}`
})

const normalizedHours = computed(() => {
  const raw = Array.isArray(props.metabolism?.circadian_hours) && props.metabolism.circadian_hours.length === 24
    ? props.metabolism.circadian_hours
    : Array.from({ length: 24 }, (_, hour) => ({ hour, item_count: 0, visit_count: 0, dwell_ms: 0, deep_dwell_ms: 0 }))

  const weights = raw.map(h => (Number(h.dwell_ms || 0) / 1000) + Number(h.item_count || 0) * 25)
  const maxWeight = Math.max(...weights, 1)

  return raw.map((h, idx) => {
    const w = weights[idx]
    const active = w > 0
    const heightPct = active ? Math.max(14, Math.round((w / maxWeight) * 100)) : 8
    const deepRatio = h.dwell_ms > 0 ? Math.min(1, Math.max(0, h.deep_dwell_ms / h.dwell_ms)) : 0
    const dwellLabel = formatDwellDuration(h.dwell_ms)
    const hrStr = `${String(h.hour).padStart(2, '0')}:00`
    const tooltip = props.lang === 'zh'
      ? `${hrStr} · 归档 ${h.item_count} 篇${dwellLabel ? ` · 阅读 ${dwellLabel}` : ''}`
      : `${hrStr} · ${h.item_count} pages${dwellLabel ? ` · ${dwellLabel} dwell` : ''}`
    return {
      hour: h.hour,
      active,
      weight: w,
      heightPct,
      deepRatio,
      tooltip,
    }
  })
})

const activePeakSlot = computed(() => {
  const active = normalizedHours.value.filter(s => s.active)
  if (!active.length) return ''
  const best = [...active].sort((a, b) => b.weight - a.weight)[0]
  return `${String(best.hour).padStart(2, '0')}:00 PEAK`
})

const serendipity = computed(() => props.metabolism?.serendipity || [])
</script>

<style scoped>
.metabolism-studio {
  padding: 20px 26px 22px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.studio-dock-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--hairline);
}

.prescription-dock {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px;
  border-radius: 999px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
  flex-wrap: wrap;
}

.dock-mode-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 13px;
  border-radius: 999px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.8rem;
  font-weight: 560;
  cursor: pointer;
  transition: all 0.28s var(--spring-out);
}
.dock-mode-pill:hover {
  color: var(--text-primary);
}
.dock-mode-pill.active {
  background: var(--glass-bg-elevated);
  border-color: var(--hairline);
  color: var(--text-primary);
  box-shadow: 0 4px 14px -4px rgba(0, 0, 0, 0.35);
}
.mode-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
}

.studio-right-tools {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
}
.mode-desc-hint {
  font-size: 0.78rem;
  color: var(--text-tertiary);
}
.breathe-trigger-btn {
  border-color: rgba(52, 211, 153, 0.36);
}
.breathe-orb {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 10px #34d399;
  animation: gentle-pulse 4s ease-in-out infinite;
}
@keyframes gentle-pulse {
  0%, 100% { transform: scale(0.88); opacity: 0.75; }
  50% { transform: scale(1.22); opacity: 1; }
}

.studio-main-grid {
  display: grid;
  grid-template-columns: minmax(300px, 5fr) minmax(320px, 7fr);
  gap: 24px;
  align-items: center;
}

.rings-cluster {
  display: flex;
  align-items: center;
  gap: 20px;
}

.rings-svg-wrap {
  position: relative;
  width: 164px;
  height: 164px;
  flex-shrink: 0;
}
.concentric-svg {
  width: 100%;
  height: 100%;
}
.ring-track {
  stroke: var(--hairline);
}
.ring-progress {
  transition: stroke-dashoffset 0.85s var(--spring-out);
}

.rings-center-readout {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  pointer-events: none;
}
.center-value {
  font-size: 1.38rem;
  font-weight: 720;
  letter-spacing: -0.03em;
  color: var(--text-primary);
}
.center-caption {
  font-size: 0.66rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-tertiary);
}

.rings-legend {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
}
.ring-metric-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.ring-metric-head {
  display: flex;
  align-items: center;
  gap: 7px;
}
.ring-swatch {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}
.ring-name {
  font-size: 0.83rem;
  font-weight: 600;
  color: var(--text-primary);
}
.ring-pct {
  margin-left: auto;
  font-size: 0.9rem;
  font-weight: 700;
  color: var(--text-primary);
}
.ring-sub {
  font-size: 0.73rem;
  color: var(--text-tertiary);
  padding-left: 15px;
}

/* Circadian 24h Crystal Spectrum */
.circadian-panel {
  padding: 14px 18px;
  border-radius: 18px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.circadian-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 10px;
}
.section-kicker {
  font-size: 0.74rem;
  font-weight: 680;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--text-secondary);
}
.circadian-sub {
  margin: 3px 0 0;
  font-size: 0.74rem;
  color: var(--text-tertiary);
}
.peak-slot-badge {
  font-size: 0.7rem;
  font-family: ui-monospace, 'SFMono-Regular', Menlo, monospace;
  padding: 2px 8px;
  border-radius: 999px;
  color: #38bdf8;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.3);
  white-space: nowrap;
}

.crystal-bars {
  display: grid;
  grid-template-columns: repeat(24, minmax(0, 1fr));
  gap: 5px;
  height: 92px;
  align-items: end;
}
.crystal-col {
  height: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 4px;
}
.crystal-track {
  flex: 1;
  width: 100%;
  max-width: 11px;
  border-radius: 999px;
  background: var(--input-bg);
  display: flex;
  align-items: flex-end;
  overflow: hidden;
}
.crystal-fill {
  width: 100%;
  border-radius: 999px;
  background: linear-gradient(180deg, var(--primary-color), rgba(129, 140, 248, 0.55));
  display: flex;
  align-items: flex-end;
  transition: height 0.55s var(--spring-out);
}
.crystal-deep-core {
  width: 100%;
  border-radius: 999px;
  background: #34d399;
  box-shadow: 0 0 8px rgba(52, 211, 153, 0.75);
}
.hour-tick,
.hour-tick-spacer {
  height: 12px;
  font-size: 0.64rem;
  color: var(--text-tertiary);
  font-family: ui-monospace, 'SFMono-Regular', Menlo, monospace;
}

/* Serendipity Time-Capsules */
.serendipity-ribbon {
  padding-top: 14px;
  border-top: 1px solid var(--hairline);
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.serendipity-header {
  display: flex;
  align-items: baseline;
  gap: 10px;
  flex-wrap: wrap;
}
.serendipity-caption {
  font-size: 0.76rem;
  color: var(--text-tertiary);
}
.gems-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}
.gem-capsule {
  padding: 12px 14px;
  border-radius: 14px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  display: flex;
  flex-direction: column;
  gap: 6px;
  transition: transform 0.25s var(--spring-out), border-color 0.25s ease;
}
.gem-capsule:hover {
  transform: translateY(-2px);
  border-color: color-mix(in srgb, var(--primary-color) 45%, var(--hairline));
}
.gem-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.resonance-pill {
  font-size: 0.7rem;
  font-weight: 640;
  padding: 1px 8px;
  border-radius: 999px;
  color: #a78bfa;
  background: rgba(167, 139, 250, 0.14);
  border: 1px solid rgba(167, 139, 250, 0.34);
}
.gem-domain {
  font-size: 0.7rem;
  color: var(--text-tertiary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.gem-title {
  font-size: 0.86rem;
  font-weight: 600;
  color: var(--text-primary);
  line-height: 1.4;
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  cursor: pointer;
}
.gem-title:hover {
  color: var(--primary-color);
}
.gem-foot {
  margin-top: auto;
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.72rem;
  color: var(--text-tertiary);
}
.gem-locate-btn {
  margin-left: auto;
  border: none;
  background: transparent;
  color: var(--primary-color);
  font: inherit;
  font-size: 0.73rem;
  font-weight: 600;
  cursor: pointer;
  padding: 0;
}
.serendipity-empty {
  margin: 0;
  font-size: 0.79rem;
  color: var(--text-tertiary);
}

@media (max-width: 980px) {
  .studio-main-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  .gems-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
@media (max-width: 560px) {
  .rings-cluster {
    flex-direction: column;
    align-items: flex-start;
  }
}
</style>
