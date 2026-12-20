<template>
  <transition name="curtain-reveal">
    <div
      v-if="open"
      class="curtain-backdrop"
      :class="{ 'is-light': isLightMode }"
      @click.self="$emit('close')"
      @wheel.self.prevent
      data-testid="spotlight-backdrop"
    >
      <section
        ref="dialogRef"
        class="apple-search-curtain"
        :class="{ 'is-light': isLightMode }"
        role="dialog"
        aria-modal="true"
        :aria-label="t.spotlightTitle"
        tabindex="-1"
        @keydown.esc.stop.prevent="$emit('close')"
        @keydown.down.prevent="moveSelection(1)"
        @keydown.up.prevent="moveSelection(-1)"
        data-testid="spotlight-modal"
      >
        <!-- Whisper-Clean Dismiss Row (Chanel restraint: zero redundant header text) -->
        <div class="curtain-nav-strip">
          <div class="curtain-nav-inner">
            <span></span>
            <button
              type="button"
              class="curtain-dismiss-btn"
              @click="$emit('close')"
              :aria-label="t.close"
              data-testid="spotlight-close"
            >
              <svg viewBox="0 0 24 24" width="17" height="17" stroke="currentColor" stroke-width="1.8" fill="none">
                <path d="M18 6L6 18M6 6l12 12" />
              </svg>
            </button>
          </div>
        </div>

        <!-- Centered Generous Apple Editorial Container -->
        <div class="curtain-stage">
          <!-- Layer 1: Monumental 30px Frameless Display Input -->
          <div class="curtain-input-row">
            <svg
              class="curtain-magnifier"
              viewBox="0 0 24 24"
              width="23"
              height="23"
              stroke="currentColor"
              stroke-width="1.85"
              fill="none"
              aria-hidden="true"
            >
              <circle cx="11" cy="11" r="7.5"></circle>
              <line x1="20.5" y1="20.5" x2="16.2" y2="16.2"></line>
            </svg>

            <input
              ref="queryInputRef"
              id="records-query"
              class="curtain-display-input"
              type="search"
              :value="filterDraft.q"
              @input="$emit('update-query', $event.target.value)"
              :placeholder="t.searchPlaceholder"
              maxlength="200"
              :disabled="!connected || maintenance"
              @keydown.enter.prevent="onEnterKey"
              data-testid="records-query"
            />

            <div class="curtain-inline-actions">
              <button
                type="button"
                class="curtain-clear-circle"
                :class="{ 'is-subtle': !filterDraft.q && !filterDraft.source && !hasActiveFilters && !rankedData }"
                @click="$emit('clear-filter')"
                :disabled="!connected || maintenance || recordsLoading || rankedLoading || (!hasActiveFilters && !filterDraft.q && !filterDraft.source && !rankedData)"
                :title="t.resetFilterBtn"
                :aria-label="t.resetFilterBtn"
                data-testid="clear-filter"
              >
                <svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor">
                  <path d="M12 2a10 10 0 1 0 10 10A10 10 0 0 0 12 2zm3.54 12.12a1 1 0 0 1-1.42 1.42L12 13.41l-2.12 2.13a1 1 0 0 1-1.42-1.42L10.59 12 8.46 9.88a1 1 0 0 1 1.42-1.42L12 10.59l2.12-2.13a1 1 0 0 1 1.42 1.42L13.41 12z" />
                </svg>
              </button>

              <button
                type="button"
                class="curtain-submit-link"
                @click="$emit('apply-filter')"
                :disabled="!connected || maintenance || recordsLoading || rankedLoading"
                data-testid="apply-filter"
              >
                <span>{{ rankedLoading || recordsLoading ? t.loading : t.filterBtn }}</span>
                <span class="return-glyph" aria-hidden="true">↵</span>
              </button>
            </div>
          </div>

          <!-- Layer 2: Whisper-Quiet Typographic Mode & Source Underline Bar (Zero Select Chrome) -->
          <div class="curtain-scope-strip">
            <div class="scope-group">
              <select
                class="sr-select-proxy"
                :value="filterDraft.mode"
                @change="$emit('update-mode', $event.target.value)"
                :aria-label="t.searchModeLabel"
                :disabled="!connected || maintenance || recordsLoading || rankedLoading"
                data-testid="search-mode"
              >
                <option value="snapshot">{{ t.searchModes.snapshot }}</option>
                <option value="hybrid">{{ t.searchModes.hybrid }}</option>
                <option value="semantic">{{ t.searchModes.semantic }}</option>
                <option value="fts">{{ t.searchModes.fts }}</option>
              </select>

              <button
                v-for="modeId in ['snapshot', 'hybrid', 'semantic', 'fts']"
                :key="modeId"
                type="button"
                class="scope-tab"
                :class="{ active: filterDraft.mode === modeId }"
                :disabled="!connected || maintenance || recordsLoading || rankedLoading"
                @click="$emit('update-mode', modeId)"
              >
                {{ t.searchModes[modeId] }}
              </button>
            </div>

            <span class="scope-divider" aria-hidden="true"></span>

            <div class="scope-group">
              <select
                class="sr-select-proxy"
                :value="filterDraft.source"
                @change="$emit('update-source', $event.target.value)"
                :aria-label="t.sourceFilterLabel"
                :disabled="!connected || maintenance || recordsLoading || rankedLoading"
                data-testid="records-source"
              >
                <option value="">{{ t.allSources }}</option>
                <option value="plugin">{{ t.plugin }}</option>
                <option value="import">{{ t.imported }}</option>
              </select>

              <button
                v-for="src in sourceOptions"
                :key="src.val || 'all'"
                type="button"
                class="scope-tab"
                :class="{ active: filterDraft.source === src.val }"
                :disabled="!connected || maintenance || recordsLoading || rankedLoading"
                @click="$emit('update-source', src.val)"
              >
                {{ src.label }}
              </button>
            </div>
          </div>

          <!-- Layer 3: Pure Archive Search Results, Recent Saved Pages & Semantic Discovery -->
          <div class="curtain-columns-area">
            <p v-if="!connected" class="curtain-quiet-status">{{ t.spotlightDisconnectedNote }}</p>
            <p v-else-if="!items.length && !rankedData" class="curtain-quiet-status">{{ t.spotlightEmptyArchiveNote }}</p>

            <!-- Ranked Hybrid / Semantic Search Hits -->
            <div v-if="rankedData" class="curtain-list-block results-block">
              <h4 class="curtain-eyebrow">{{ t.searchResultsTitle }}</h4>
              <ul class="apple-arrow-list" data-testid="ranked-search-results">
                <li v-if="!rankedData.items.length" class="curtain-empty-note">{{ t.noRecords }}</li>
                <li
                  v-for="(hit, idx) in rankedData.items"
                  :key="hit.id"
                  class="arrow-list-item"
                  :style="{ '--stagger': `${idx * 22}ms` }"
                >
                  <a
                    v-if="safeUrl(hit.url)"
                    :href="safeUrl(hit.url)"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="arrow-row-link"
                    :class="{ 'is-key-selected': activeRowIndex === idx }"
                    :data-key-selected="activeRowIndex === idx ? 'true' : null"
                    @mouseenter="activeRowIndex = idx"
                  >
                    <span class="arrow-glyph" aria-hidden="true">→</span>
                    <span class="arrow-row-title">{{ hit.title || t.untitled }}</span>
                    <span class="arrow-row-meta">
                      {{ hostnameOf(hit.url) }} · {{ hit.search_meta?.score?.toFixed?.(3) ?? rankedData.mode }}
                    </span>
                  </a>
                  <div
                    v-else
                    class="arrow-row-link is-static"
                    :class="{ 'is-key-selected': activeRowIndex === idx }"
                    :data-key-selected="activeRowIndex === idx ? 'true' : null"
                  >
                    <span class="arrow-glyph" aria-hidden="true">→</span>
                    <span class="arrow-row-title">{{ hit.title || t.untitled }}</span>
                    <span class="arrow-row-meta">{{ hit.search_meta?.score?.toFixed?.(3) ?? rankedData.mode }}</span>
                  </div>
                </li>
              </ul>
            </div>

            <!-- Dual Pure-Archive Columns (Recent Saved Pages + Related Topic Discovery) -->
            <div v-if="connected && items.length" class="curtain-dual-columns has-secondary">
              <!-- Column A: Recent Saved Archive Pages (click arrow row to fill or open) -->
              <div class="curtain-list-block">
                <h4 class="curtain-eyebrow">{{ t.recentPagesTitle }}</h4>
                <ul class="apple-arrow-list">
                  <li
                    v-for="(item, idx) in recentPreviewItems"
                    :key="item.id"
                    class="arrow-list-item"
                    :style="{ '--stagger': `${(idx + 1) * 24}ms` }"
                  >
                    <a
                      v-if="safeUrl(item.url)"
                      :href="safeUrl(item.url)"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="arrow-row-link"
                      :class="{ 'is-key-selected': !rankedData && activeRowIndex === idx }"
                      :data-key-selected="!rankedData && activeRowIndex === idx ? 'true' : null"
                      @mouseenter="!rankedData && (activeRowIndex = idx)"
                    >
                      <span class="arrow-glyph" aria-hidden="true">→</span>
                      <span class="arrow-row-title">{{ item.title || t.untitled }}</span>
                      <span class="arrow-row-meta">{{ hostnameOf(item.url) }}</span>
                    </a>
                    <button
                      v-else
                      type="button"
                      class="arrow-row-btn"
                      :class="{ 'is-key-selected': !rankedData && activeRowIndex === idx }"
                      :data-key-selected="!rankedData && activeRowIndex === idx ? 'true' : null"
                      @click="$emit('update-query', item.title || ''); $emit('apply-filter')"
                    >
                      <span class="arrow-glyph" aria-hidden="true">→</span>
                      <span class="arrow-row-title">{{ item.title || t.untitled }}</span>
                    </button>
                  </li>
                </ul>
              </div>

              <!-- Column B: Minimalist 256-D Related Archive Discovery -->
              <div class="curtain-list-block">
                <h4 class="curtain-eyebrow">{{ t.similarSectionTitle }}</h4>
                <div class="curtain-similar-bar">
                  <select
                    class="curtain-minimal-select"
                    :value="selectedRecordId"
                    @change="$emit('select-record', $event.target.value)"
                    :aria-label="t.chooseRecord"
                    :disabled="maintenance"
                    data-testid="spotlight-record-select"
                  >
                    <option value="">{{ t.chooseRecord }}</option>
                    <option v-for="item in items" :key="item.id" :value="String(item.id)">
                      #{{ item.id }} {{ item.title || t.untitled }}
                    </option>
                  </select>
                  <button
                    type="button"
                    class="curtain-inline-action"
                    @click="$emit('find-similar', selectedRecordId)"
                    :disabled="maintenance || !selectedRecordId || similarLoading"
                    data-testid="find-similar"
                  >
                    <span>{{ similarLoading ? t.loading : t.findSimilarBtn }}</span>
                  </button>
                </div>

                <ul v-if="similarData" class="apple-arrow-list" data-testid="similar-records">
                  <li v-if="!similarData.items.length" class="curtain-empty-note">{{ t.noSimilar }}</li>
                  <li
                    v-for="(sim, idx) in similarData.items"
                    :key="sim.id"
                    class="arrow-list-item"
                    :style="{ '--stagger': `${idx * 22}ms` }"
                  >
                    <a
                      v-if="safeUrl(sim.url)"
                      :href="safeUrl(sim.url)"
                      target="_blank"
                      rel="noopener noreferrer"
                      class="arrow-row-link"
                    >
                      <span class="arrow-glyph" aria-hidden="true">→</span>
                      <span class="arrow-row-title">{{ sim.title || t.untitled }}</span>
                      <span class="arrow-row-meta">
                        {{ sim.similarity_score != null ? `${Math.round(sim.similarity_score * 100)}%` : '—' }}
                      </span>
                    </a>
                    <div v-else class="arrow-row-link is-static">
                      <span class="arrow-glyph" aria-hidden="true">→</span>
                      <span class="arrow-row-title">{{ sim.title || t.untitled }}</span>
                      <span class="arrow-row-meta">
                        {{ sim.similarity_score != null ? `${Math.round(sim.similarity_score * 100)}%` : '—' }}
                      </span>
                    </div>
                  </li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  </transition>
</template>

<script setup>
import { ref, computed, watch, nextTick } from 'vue'
import { safeHttpUrl } from '../dashboard-data.js'

const props = defineProps({
  open: { type: Boolean, default: false },
  isLightMode: { type: Boolean, default: false },
  connected: { type: Boolean, default: false },
  maintenance: { type: Boolean, default: false },
  recordsLoading: { type: Boolean, default: false },
  rankedLoading: { type: Boolean, default: false },
  similarLoading: { type: Boolean, default: false },
  hasActiveFilters: { type: Boolean, default: false },
  filterDraft: { type: Object, required: true },
  rankedData: { type: Object, default: null },
  similarData: { type: Object, default: null },
  items: { type: Array, default: () => [] },
  selectedRecordId: { type: String, default: '' },
  t: { type: Object, required: true },
})

const emit = defineEmits([
  'close',
  'update-query',
  'update-mode',
  'update-source',
  'apply-filter',
  'clear-filter',
  'select-record',
  'find-similar',
])

const queryInputRef = ref(null)
const dialogRef = ref(null)
const activeRowIndex = ref(-1)

const recentPreviewItems = computed(() => (props.items || []).slice(0, 5))
const navigableItems = computed(() => {
  if (props.rankedData) return props.rankedData.items || []
  if (props.connected) return recentPreviewItems.value
  return []
})

function moveSelection(delta) {
  const list = navigableItems.value
  if (!list.length) return
  const next = activeRowIndex.value + delta
  if (next < -1) {
    activeRowIndex.value = -1
    queryInputRef.value?.focus()
  } else if (next >= list.length) {
    activeRowIndex.value = 0
  } else {
    activeRowIndex.value = next
    if (next === -1) queryInputRef.value?.focus()
  }
}

function onEnterKey() {
  const list = navigableItems.value
  if (activeRowIndex.value >= 0 && list[activeRowIndex.value]) {
    const target = list[activeRowIndex.value]
    const href = safeUrl(target.url)
    if (href) {
      window.open(href, '_blank', 'noopener,noreferrer')
      return
    }
    if (target.title) {
      emit('update-query', target.title)
    }
  }
  emit('apply-filter')
}

watch(
  [() => props.open, () => props.filterDraft.q, () => props.rankedData],
  () => { activeRowIndex.value = -1 }
)

const sourceOptions = computed(() => [
  { val: '', label: props.t.allSources },
  { val: 'plugin', label: props.t.plugin },
  { val: 'import', label: props.t.imported },
])

const safeUrl = url => safeHttpUrl(url)
function hostnameOf(value) {
  try { return new URL(value).hostname } catch { return '' }
}

watch(
  () => props.open,
  async isOpen => {
    if (isOpen) {
      await nextTick()
      if (props.connected && queryInputRef.value) queryInputRef.value.focus()
      else dialogRef.value?.focus()
    }
  }
)
</script>

<style scoped>
/* ==========================================================================
   Apple.com Global Nav Curtain Flyout + Heavy Frosted Lower Viewport
   Zero floating modal boxes, zero input borders, pure editorial space.
   ========================================================================== */
.curtain-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1100;
  /* Crystal-clear high-transparency click-away zone (single 9px lens blur lives on .spatial-stage) */
  background: rgba(2, 6, 16, 0.16);
  display: flex;
  flex-direction: column;
  align-items: stretch;
  justify-content: flex-start;
}

.curtain-backdrop.is-light {
  background: rgba(15, 23, 42, 0.05);
}

/* Full-Bleed Edge-to-Edge Top Curtain (100vw, pure opaque surface prevents any ghost bleed) */
.apple-search-curtain {
  --curtain-bg: #0c0f18;
  --curtain-ink: #f5f5f7;
  --curtain-secondary: #94a3b8;
  --curtain-muted: #64748b;
  --curtain-hover-bg: rgba(255, 255, 255, 0.055);
  --curtain-hairline: rgba(255, 255, 255, 0.08);
  --curtain-shadow: 0 28px 60px -16px rgba(0, 0, 0, 0.65);

  width: 100%;
  max-height: 78dvh;
  overflow-y: auto;
  overscroll-behavior: contain;
  scrollbar-gutter: stable;
  scrollbar-width: thin;
  background: var(--curtain-bg);
  border-bottom: 1px solid var(--curtain-hairline);
  box-shadow: var(--curtain-shadow);
  color: var(--curtain-ink);
  outline: none;
}

/* Light Mode: Exact Apple.com Pure Porcelain Curtain (#fbfbfd) */
.apple-search-curtain.is-light {
  --curtain-bg: #fbfbfd;
  --curtain-ink: #1d1d1f;
  --curtain-secondary: #6e6e73;
  --curtain-muted: #86868b;
  --curtain-hover-bg: rgba(0, 0, 0, 0.04);
  --curtain-hairline: rgba(0, 0, 0, 0.065);
  --curtain-shadow: 0 24px 48px -18px rgba(15, 23, 42, 0.09);
}

/* Seamless Top Bar inside Curtain */
.curtain-nav-strip {
  width: 100%;
}

.curtain-nav-inner {
  max-width: 980px;
  margin: 0 auto;
  padding: 16px 32px 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.curtain-wordmark {
  font-size: 0.78rem;
  font-weight: 560;
  letter-spacing: -0.01em;
  color: var(--curtain-muted);
}

.curtain-dismiss-btn {
  width: 30px;
  height: 30px;
  border-radius: 50%;
  border: none;
  background: transparent;
  color: var(--curtain-secondary);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: background-color 0.18s ease, color 0.18s ease;
}
.curtain-dismiss-btn:hover {
  background: var(--curtain-hover-bg);
  color: var(--curtain-ink);
}

/* Generous Centered Apple Editorial Stage */
.curtain-stage {
  max-width: 980px;
  margin: 0 auto;
  padding: 14px 32px 48px;
  display: flex;
  flex-direction: column;
}

/* Layer 1: Monumental Frameless Display Input */
.curtain-input-row {
  display: flex;
  align-items: center;
  gap: 14px;
}

.curtain-magnifier {
  color: var(--curtain-muted);
  flex-shrink: 0;
  transition: color 0.2s ease;
}

.curtain-input-row:focus-within .curtain-magnifier {
  color: var(--curtain-ink);
}

.curtain-display-input {
  flex: 1;
  min-width: 0;
  border: none;
  background: transparent;
  color: var(--curtain-ink);
  font: inherit;
  font-size: clamp(1.38rem, 2.05vw, 1.68rem);
  font-weight: 610;
  letter-spacing: -0.022em;
  line-height: 1.28;
  padding: 4px 0;
  outline: none;
  caret-color: var(--primary-color);
}

.curtain-display-input::placeholder {
  color: var(--curtain-muted);
  font-weight: 560;
}

/* Keep crisp editorial legibility even before session unlock */
.curtain-display-input:disabled {
  opacity: 1;
  color: var(--curtain-muted);
  -webkit-text-fill-color: var(--curtain-muted);
  cursor: default;
}

.curtain-display-input::-webkit-search-cancel-button {
  -webkit-appearance: none;
  appearance: none;
}

.curtain-inline-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-shrink: 0;
}

.curtain-clear-circle {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: none;
  background: transparent;
  color: var(--curtain-muted);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  padding: 0;
  transition: color 0.16s ease, opacity 0.16s ease;
}
.curtain-clear-circle:hover:not(:disabled) {
  color: var(--curtain-ink);
}
.curtain-clear-circle.is-subtle,
.curtain-clear-circle:disabled {
  opacity: 0.28;
  cursor: default;
}

.curtain-submit-link {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 12px;
  border-radius: 999px;
  border: none;
  background: var(--curtain-hover-bg);
  color: var(--curtain-ink);
  font: inherit;
  font-size: 0.78rem;
  font-weight: 540;
  cursor: pointer;
  transition: background-color 0.18s ease, color 0.18s ease, opacity 0.18s ease;
}
.curtain-submit-link:hover:not(:disabled) {
  background: color-mix(in srgb, var(--primary-color) 16%, transparent);
  color: var(--primary-color);
}
.curtain-submit-link:disabled {
  opacity: 0.36;
  cursor: default;
}
.return-glyph {
  font-size: 0.76rem;
  opacity: 0.72;
}

/* Layer 2: Whisper-Quiet Typographic Scope Strip (Aligned to input text start: 23px + 14px = 37px) */
.curtain-scope-strip {
  position: relative;
  margin-top: 10px;
  padding-left: 37px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px;
}

.scope-group {
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: 14px;
  flex-wrap: wrap;
}

.sr-select-proxy {
  position: absolute;
  width: 1px;
  height: 1px;
  opacity: 0.01;
  overflow: hidden;
  pointer-events: none;
  border: 0;
  padding: 0;
}

.scope-tab {
  position: relative;
  padding: 3px 0;
  border: none;
  background: none;
  color: var(--curtain-muted);
  font: inherit;
  font-size: 0.77rem;
  font-weight: 480;
  cursor: pointer;
  transition: color 0.18s ease;
}

.scope-tab:hover:not(:disabled) {
  color: var(--curtain-ink);
}

.scope-tab.active {
  color: var(--curtain-ink);
  font-weight: 600;
}

.scope-tab.active::after {
  content: '';
  position: absolute;
  left: 0;
  right: 0;
  bottom: -2px;
  height: 1.5px;
  border-radius: 2px;
  background: currentColor;
}

.scope-tab:disabled {
  cursor: default;
}

.scope-divider {
  width: 1px;
  height: 11px;
  background: var(--curtain-hairline);
}

/* Layer 3: Frameless Staggered Apple Quick-Link Columns */
.curtain-columns-area {
  margin-top: 26px;
  padding-left: 37px;
  display: flex;
  flex-direction: column;
  gap: 26px;
}

.curtain-quiet-status {
  margin: 0;
  font-size: 0.82rem;
  color: var(--curtain-muted);
  line-height: 1.5;
}

.curtain-dual-columns {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 36px;
}

.curtain-dual-columns.has-secondary {
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
}

.curtain-list-block {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.curtain-eyebrow {
  margin: 0 0 4px;
  font-size: 0.75rem;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: var(--curtain-secondary);
}

.apple-arrow-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.arrow-list-item {
  animation: curtain-item-in 0.32s var(--spring-out) both;
  animation-delay: var(--stagger, 0ms);
}

@keyframes curtain-item-in {
  from {
    opacity: 0;
    transform: translateY(-6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.arrow-row-btn,
.arrow-row-link {
  width: 100%;
  display: flex;
  align-items: baseline;
  gap: 11px;
  padding: 7px 10px;
  margin-left: -10px;
  border-radius: 8px;
  border: none;
  background: transparent;
  color: var(--curtain-ink);
  font: inherit;
  font-size: 0.88rem;
  font-weight: 540;
  text-align: left;
  text-decoration: none;
  cursor: pointer;
  transition: background-color 0.16s ease, color 0.16s ease;
}

.arrow-row-btn:hover:not(:disabled),
.arrow-row-link:hover:not(.is-static),
.arrow-row-btn.is-key-selected,
.arrow-row-link.is-key-selected {
  background: var(--curtain-hover-bg);
}

.arrow-row-btn:hover:not(:disabled) .arrow-glyph,
.arrow-row-link:hover:not(.is-static) .arrow-glyph,
.arrow-row-btn.is-key-selected .arrow-glyph,
.arrow-row-link.is-key-selected .arrow-glyph {
  transform: translateX(3px);
  color: var(--primary-color);
}

.arrow-row-btn:hover:not(:disabled) .arrow-row-title,
.arrow-row-link:hover:not(.is-static) .arrow-row-title,
.arrow-row-btn.is-key-selected .arrow-row-title,
.arrow-row-link.is-key-selected .arrow-row-title {
  color: var(--primary-color);
}

.arrow-row-btn.is-accent .arrow-row-title,
.arrow-row-btn.is-accent .arrow-glyph {
  color: var(--primary-color);
  font-weight: 600;
}

.arrow-row-btn:disabled {
  opacity: 0.48;
  cursor: default;
}

.arrow-glyph {
  font-size: 0.84rem;
  color: var(--curtain-muted);
  flex-shrink: 0;
  transition: transform 0.2s var(--spring-out), color 0.18s ease;
}

.arrow-row-title {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  transition: color 0.16s ease;
}

.arrow-row-meta {
  font-size: 0.74rem;
  font-weight: 450;
  color: var(--curtain-muted);
  white-space: nowrap;
  flex-shrink: 0;
}

.curtain-empty-note {
  font-size: 0.82rem;
  color: var(--curtain-muted);
  padding: 4px 0;
}

/* Minimalist Related Pages Selector */
.curtain-similar-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  margin-bottom: 4px;
}

.curtain-minimal-select {
  flex: 1;
  min-width: 180px;
  padding: 6px 10px;
  border-radius: 8px;
  border: 1px solid var(--curtain-hairline);
  background: var(--curtain-hover-bg);
  color: var(--curtain-ink);
  font: inherit;
  font-size: 0.81rem;
  outline: none;
}
.curtain-minimal-select option {
  background: var(--curtain-bg);
  color: var(--curtain-ink);
}

.curtain-dismiss-btn:focus-visible,
.curtain-submit-link:focus-visible,
.scope-tab:focus-visible,
.arrow-row-btn:focus-visible,
.arrow-row-link:focus-visible,
.curtain-inline-action:focus-visible,
.curtain-minimal-select:focus-visible {
  outline: 2px solid var(--primary-color);
  outline-offset: 2px;
}

.curtain-inline-action {
  padding: 6px 10px;
  border-radius: 8px;
  border: none;
  background: transparent;
  color: var(--curtain-ink);
  font: inherit;
  font-size: 0.82rem;
  font-weight: 560;
  cursor: pointer;
  white-space: nowrap;
  transition: color 0.16s ease, background-color 0.16s ease;
}

.curtain-inline-action:hover:not(:disabled) {
  color: var(--primary-color);
  background: var(--curtain-hover-bg);
}

.curtain-inline-action:disabled {
  opacity: 0.38;
  cursor: default;
}

/* Top-Down Apple Curtain Reveal Choreography */
.curtain-reveal-enter-active,
.curtain-reveal-leave-active {
  transition: opacity 0.24s var(--spring-out);
}

.curtain-reveal-enter-active .apple-search-curtain,
.curtain-reveal-leave-active .apple-search-curtain {
  transition: transform 0.28s var(--spring-out), opacity 0.24s var(--spring-out);
}

.curtain-reveal-enter-from,
.curtain-reveal-leave-to {
  opacity: 0;
}

.curtain-reveal-enter-from .apple-search-curtain,
.curtain-reveal-leave-to .apple-search-curtain {
  transform: translateY(-16px);
  opacity: 0;
}

@media (prefers-reduced-motion: reduce) {
  .arrow-list-item {
    animation: none !important;
  }
  .curtain-reveal-enter-active .apple-search-curtain,
  .curtain-reveal-leave-active .apple-search-curtain {
    transition: none !important;
  }
}

@media (max-width: 720px) {
  .curtain-nav-inner {
    padding: 14px 20px 0;
  }
  .curtain-stage {
    padding: 22px 20px 36px;
  }
  .curtain-scope-strip,
  .curtain-columns-area {
    padding-left: 0;
  }
  .curtain-dual-columns.has-secondary {
    grid-template-columns: minmax(0, 1fr);
    gap: 24px;
  }
}
</style>
