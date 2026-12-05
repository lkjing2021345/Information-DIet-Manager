<template>
  <transition name="fade">
    <div class="drawer-overlay" v-if="open" @click="$emit('close')"></div>
  </transition>
  <transition name="slide">
    <aside
      ref="dialogRef"
      class="drawer-panel liquid-glass"
      v-if="open"
      :style="{ borderLeftColor: themeColor }"
      role="dialog"
      aria-modal="true"
      aria-labelledby="drawer-title"
      tabindex="-1"
      @keydown="onKeydown"
    >
      <div class="drawer-header">
        <div>
          <h3 id="drawer-title">{{ hasActiveFilters ? `${t.records}（${t.filteredShort}）` : t.records }}</h3>
          <p v-if="records.total !== null" class="drawer-sub">
            {{ t.loaded.replace('{n}', records.items.length).replace('{total}', records.total) }}
          </p>
        </div>
        <button
          type="button"
          class="glass-pill-btn close-btn"
          @click="$emit('close')"
          :title="t.close"
          :aria-label="t.close"
          data-testid="drawer-close"
        >
          <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2" fill="none">
            <path d="M18 6L6 18M6 6l12 12"></path>
          </svg>
        </button>
      </div>

      <p v-if="recordsError" class="drawer-alert" role="alert">{{ t.recordsError }}</p>

      <div class="drawer-loading" v-if="recordsLoading && !records.items.length">
        <div class="orbital-spinner"></div>
        <p>{{ t.loading }}</p>
      </div>

      <div class="drawer-content" v-else-if="records.items.length">
        <div class="drawer-section" v-if="tags.length">
          <h4 class="section-title">{{ t.kwTitle }}</h4>
          <div class="tags-container">
            <span
              class="cyber-tag"
              v-for="tag in tags"
              :key="tag"
              :style="{ color: themeColor, borderColor: `${themeColor}44`, backgroundColor: `${themeColor}12` }"
            >#{{ tag }}</span>
          </div>
        </div>

        <div class="drawer-section">
          <h4 class="section-title">{{ t.recordExplanation }}</h4>
          <div class="integrity-note" :style="{ borderLeftColor: themeColor }">{{ t.rawHint }}</div>
        </div>

        <div class="drawer-section timeline-section">
          <h4 class="section-title">{{ t.tlTitle }}</h4>
          <ul class="spatial-timeline">
            <li
              v-for="item in records.items"
              :key="item.id"
              :class="{ 'is-highlighted': highlightedId && Number(item.id) === Number(highlightedId) }"
              data-testid="record-row"
            >
              <div class="timeline-dot" :style="{ borderColor: themeColor }"></div>
              <div class="timeline-card">
                <div class="timeline-meta">
                  <time class="time">{{ formatTime(item.ts) }}</time>
                  <span v-if="hostnameOf(item.url)" class="domain-chip">{{ hostnameOf(item.url) }}</span>
                </div>
                <a
                  v-if="safeUrl(item.url)"
                  :href="safeUrl(item.url)"
                  target="_blank"
                  rel="noopener noreferrer"
                  class="title"
                >{{ item.title || t.untitled }}</a>
                <span v-else class="title">{{ item.title || t.untitled }}</span>
                <p v-if="excerptOf(item)" class="record-excerpt">{{ excerptOf(item) }}</p>
                <div class="timeline-tags-row">
                  <span class="meta-badge">{{ t.source }}: {{ sourceLabel(item.source) }}</span>
                  <span v-if="item.channel" class="meta-badge">{{ t.channel }}: {{ item.channel }}</span>
                  <span v-if="item.attention?.visit_count >= 2" class="meta-badge accent-meta">
                    {{ t.visitsBadge.replace('{n}', item.attention.visit_count) }}
                  </span>
                  <span v-if="formatDwell(item.attention?.total_dwell_ms)" class="meta-badge accent-meta">
                    {{ t.dwellBadge }} {{ formatDwell(item.attention.total_dwell_ms) }}
                  </span>
                  <span v-if="item.attention?.max_scroll_pct != null" class="meta-badge">
                    {{ t.scrollBadge }} {{ item.attention.max_scroll_pct }}%
                  </span>
                </div>
              </div>
            </li>
          </ul>
        </div>
      </div>

      <div class="drawer-empty" v-else-if="!recordsError">
        <p>{{ t.noRecords }}</p>
        <span class="empty-hint">{{ t.rawHint }}</span>
      </div>

      <div class="pagination" v-if="records.total !== null">
        <button
          v-if="records.hasMore"
          type="button"
          class="glass-pill-btn primary-btn full-width-btn"
          @click="$emit('load-more')"
          :disabled="recordsLoading"
          data-testid="load-more"
        >
          {{ recordsLoading ? t.loading : t.loadMore }}
        </button>
      </div>
    </aside>
  </transition>
</template>

<script setup>
import { ref } from 'vue'
import { safeHttpUrl, formatDwellDuration } from '../dashboard-data.js'

const props = defineProps({
  open: { type: Boolean, default: false },
  records: { type: Object, required: true },
  recordsLoading: { type: Boolean, default: false },
  recordsError: { type: Boolean, default: false },
  hasActiveFilters: { type: Boolean, default: false },
  tags: { type: Array, default: () => [] },
  themeColor: { type: String, default: '#38bdf8' },
  highlightedId: { type: [Number, String], default: null },
  lang: { type: String, default: 'zh' },
  t: { type: Object, required: true },
})

const emit = defineEmits(['close', 'load-more'])
const dialogRef = ref(null)

defineExpose({
  focus() {
    dialogRef.value?.focus()
  },
})

const safeUrl = url => safeHttpUrl(url)
const formatDwell = ms => formatDwellDuration(ms)
const sourceLabel = source => source === 'plugin' ? props.t.plugin : source === 'import' ? props.t.imported : (source || props.t.unknown)
const formatTime = value => typeof value === 'number' && Number.isFinite(new Date(value).getTime())
  ? new Date(value).toLocaleString(props.lang === 'zh' ? 'zh-CN' : 'en-GB')
  : props.t.unknown

function hostnameOf(value) {
  try { return new URL(value).hostname } catch { return '' }
}

function excerptOf(item) {
  const body = typeof item?.text === 'string' ? item.text.trim() : ''
  const title = typeof item?.title === 'string' ? item.title.trim() : ''
  if (!body || body === title) return ''
  return body.length > 130 ? body.slice(0, 130) + '…' : body
}

function onKeydown(event) {
  if (event.key === 'Escape') {
    event.preventDefault()
    emit('close')
    return
  }
  if (event.key !== 'Tab' || !dialogRef.value) return
  const focusable = [...dialogRef.value.querySelectorAll('button:not(:disabled), a[href], [tabindex="0"]')]
  const first = focusable[0]
  const last = focusable.at(-1)
  if (!first) {
    event.preventDefault()
    dialogRef.value.focus()
    return
  }
  if (event.shiftKey && (document.activeElement === first || document.activeElement === dialogRef.value)) {
    event.preventDefault()
    last.focus()
  } else if (!event.shiftKey && (document.activeElement === last || document.activeElement === dialogRef.value)) {
    event.preventDefault()
    first.focus()
  }
}
</script>

<style scoped>
.drawer-overlay {
  position: fixed;
  inset: 0;
  background: var(--backdrop-scrim);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  z-index: 1000;
}

.drawer-panel {
  position: fixed;
  top: 0;
  right: 0;
  bottom: 0;
  width: 460px;
  max-width: 92vw;
  height: 100dvh;
  box-sizing: border-box;
  z-index: 1001;
  border-radius: 22px 0 0 22px;
  border-left-width: 2px;
  border-left-style: solid;
  padding: 24px;
  overflow-y: auto;
  overscroll-behavior: contain;
  display: flex;
  flex-direction: column;
  gap: 20px;
  background: var(--glass-bg-elevated);
  box-shadow: -24px 0 60px -16px rgba(0, 0, 0, 0.75);
  outline: none;
}

.drawer-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  border-bottom: 1px solid var(--hairline);
  padding-bottom: 14px;
}
.drawer-header h3 {
  margin: 0;
  font-size: 1.14rem;
  font-weight: 650;
  letter-spacing: -0.02em;
}
.drawer-sub {
  margin: 4px 0 0;
  font-size: 0.78rem;
  color: var(--text-tertiary);
}
.close-btn {
  width: 32px;
  height: 32px;
  padding: 0;
  flex-shrink: 0;
}

.drawer-alert {
  margin: 0;
  padding: 10px 12px;
  border-radius: 10px;
  background: rgba(244, 63, 94, 0.12);
  border: 1px solid rgba(244, 63, 94, 0.34);
  color: #f43f5e;
  font-size: 0.82rem;
}

.drawer-section {
  margin-bottom: 18px;
}
.section-title {
  font-size: 0.8rem;
  font-weight: 610;
  color: var(--text-secondary);
  margin: 0 0 10px 0;
}

.tags-container {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.cyber-tag {
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid;
  font-size: 0.79rem;
  font-weight: 550;
  line-height: 1.45;
  max-width: 100%;
  box-sizing: border-box;
  overflow-wrap: anywhere;
}

.integrity-note {
  padding: 10px 14px;
  border-left: 2px solid;
  border-radius: 0 9px 9px 0;
  background: var(--input-bg);
  font-size: 0.81rem;
  line-height: 1.55;
  color: var(--text-secondary);
}

.spatial-timeline {
  list-style: none;
  padding: 0;
  margin: 0;
  position: relative;
}
.spatial-timeline::before {
  content: '';
  position: absolute;
  left: 5px;
  top: 10px;
  bottom: 0;
  width: 1px;
  background: var(--hairline-strong);
}
.spatial-timeline li {
  position: relative;
  padding-left: 24px;
  margin-bottom: 14px;
}
.timeline-dot {
  position: absolute;
  left: 0;
  top: 9px;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: var(--bg-canvas);
  border: 2px solid;
}
.timeline-card {
  padding: 12px 14px;
  border-radius: 12px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  overflow-wrap: anywhere;
}
.spatial-timeline li.is-highlighted .timeline-card {
  border-color: var(--primary-color);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--primary-color) 24%, transparent);
}

.timeline-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}
.timeline-meta .time {
  font-size: 0.75rem;
  color: var(--text-tertiary);
}
.domain-chip {
  font-size: 0.71rem;
  padding: 1px 8px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  color: var(--primary-color);
  max-width: 100%;
  overflow-wrap: anywhere;
}

.timeline-card .title {
  font-size: 0.93rem;
  color: var(--text-primary);
  text-decoration: none;
  line-height: 1.44;
  font-weight: 590;
}
.timeline-card .title:hover {
  color: var(--primary-color);
}
.record-excerpt {
  margin: 0;
  font-size: 0.8rem;
  line-height: 1.55;
  color: var(--text-secondary);
  overflow-wrap: anywhere;
}

.timeline-tags-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-top: 2px;
}
.meta-badge {
  font-size: 0.72rem;
  padding: 2px 8px;
  border-radius: 6px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  color: var(--text-tertiary);
}
.accent-meta {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 32%, var(--hairline));
}

.drawer-loading,
.drawer-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 48px 16px;
  text-align: center;
  color: var(--text-secondary);
}
.orbital-spinner {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  border: 2px solid var(--hairline);
  border-top-color: var(--primary-color);
  animation: spin 0.9s linear infinite;
  margin-bottom: 12px;
}
@keyframes spin {
  to { transform: rotate(360deg); }
}

.pagination {
  margin-top: auto;
  padding-top: 8px;
}
.full-width-btn {
  width: 100%;
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.28s ease;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
.slide-enter-active,
.slide-leave-active {
  transition: transform 0.36s cubic-bezier(0.22, 1, 0.36, 1);
}
.slide-enter-from,
.slide-leave-to {
  transform: translateX(100%);
}
</style>
