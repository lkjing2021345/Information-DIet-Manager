<template>
  <transition name="spotlight-fade">
    <div v-if="open" class="spotlight-backdrop" @click.self="$emit('close')" data-testid="spotlight-backdrop">
      <div
        ref="dialogRef"
        class="spotlight-sheet liquid-glass"
        role="dialog"
        aria-modal="true"
        :aria-label="t.spotlightTitle"
        tabindex="-1"
        @keydown.esc.stop.prevent="$emit('close')"
        data-testid="spotlight-modal"
      >
        <div class="spotlight-search-bar">
          <svg class="search-icon" viewBox="0 0 24 24" width="18" height="18" stroke="currentColor" stroke-width="2" fill="none">
            <circle cx="11" cy="11" r="8"></circle>
            <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
          </svg>
          <input
            ref="queryInputRef"
            id="records-query"
            class="spotlight-input"
            type="search"
            :value="filterDraft.q"
            @input="$emit('update-query', $event.target.value)"
            :placeholder="t.searchPlaceholder"
            maxlength="200"
            :disabled="!connected || maintenance || recordsLoading || rankedLoading"
            @keydown.enter.prevent="$emit('apply-filter')"
            data-testid="records-query"
          />
          <button type="button" class="glass-pill-btn close-pill" @click="$emit('close')" data-testid="spotlight-close">
            <span class="kbd-hint">Esc</span>
          </button>
        </div>

        <div class="spotlight-controls-bar">
          <div class="control-pair">
            <select
              class="glass-select compact-select"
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
            <select
              class="glass-select compact-select"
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
          </div>
          <div class="control-pair">
            <button
              type="button"
              class="glass-pill-btn primary-btn"
              @click="$emit('apply-filter')"
              :disabled="!connected || maintenance || recordsLoading || rankedLoading"
              data-testid="apply-filter"
            >
              {{ rankedLoading || recordsLoading ? t.loading : t.filterBtn }}
            </button>
            <button
              type="button"
              class="glass-pill-btn"
              @click="$emit('clear-filter')"
              :disabled="!connected || maintenance || recordsLoading || rankedLoading || (!hasActiveFilters && !filterDraft.q && !filterDraft.source && !rankedData)"
              data-testid="clear-filter"
            >
              {{ t.resetFilterBtn }}
            </button>
          </div>
        </div>

        <div class="spotlight-body">
          <p v-if="!connected" class="spotlight-hint">{{ t.connectHint }}</p>
          <p v-else class="spotlight-hint">{{ t.spotlightHint }}</p>

          <div v-if="rankedData" class="spotlight-section">
            <ul class="spotlight-results" data-testid="ranked-search-results">
              <li v-if="!rankedData.items.length" class="spotlight-empty">{{ t.noRecords }}</li>
              <li v-for="hit in rankedData.items" :key="hit.id" class="spotlight-hit-row">
                <div class="hit-main">
                  <a
                    v-if="safeUrl(hit.url)"
                    :href="safeUrl(hit.url)"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="hit-title"
                  >{{ hit.title || t.untitled }}</a>
                  <span v-else class="hit-title">{{ hit.title || t.untitled }}</span>
                  <span class="hit-url">{{ hostnameOf(hit.url) }}</span>
                </div>
                <span class="hit-badge">
                  {{ hit.search_meta?.match_type || rankedData.mode }} {{ hit.search_meta?.score?.toFixed?.(3) ?? '—' }}
                </span>
              </li>
            </ul>
          </div>

          <div v-if="connected && items.length" class="spotlight-section">
            <span class="section-heading">{{ t.similarSectionTitle }}</span>
            <div class="similar-picker-row">
              <select
                class="glass-select"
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
                class="glass-pill-btn"
                @click="$emit('find-similar', selectedRecordId)"
                :disabled="maintenance || !selectedRecordId || similarLoading"
                data-testid="find-similar"
              >
                {{ similarLoading ? t.loading : t.findSimilarBtn }}
              </button>
            </div>
            <ul v-if="similarData" class="spotlight-results" data-testid="similar-records">
              <li v-if="!similarData.items.length" class="spotlight-empty">{{ t.noSimilar }}</li>
              <li v-for="sim in similarData.items" :key="sim.id" class="spotlight-hit-row">
                <div class="hit-main">
                  <a
                    v-if="safeUrl(sim.url)"
                    :href="safeUrl(sim.url)"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="hit-title"
                  >{{ sim.title || t.untitled }}</a>
                  <span v-else class="hit-title">{{ sim.title || t.untitled }}</span>
                </div>
                <span class="hit-badge">{{ sim.similarity_score != null ? `${Math.round(sim.similarity_score * 100)}%` : '—' }}</span>
              </li>
            </ul>
          </div>

          <div class="spotlight-section">
            <span class="section-heading">{{ t.quickActionsTitle }}</span>
            <div class="quick-actions-grid">
              <button
                type="button"
                class="quick-action-card"
                :disabled="!connected || maintenance"
                @click="$emit('quick-run-analysis'); $emit('close')"
              >
                <svg viewBox="0 0 24 24" width="15" height="15" stroke="currentColor" stroke-width="1.8" fill="none"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>
                <span>{{ t.cmdRunAnalysis }}</span>
              </button>
              <button
                type="button"
                class="quick-action-card"
                :disabled="!connected || maintenance"
                @click="$emit('quick-open-drawer'); $emit('close')"
              >
                <svg viewBox="0 0 24 24" width="15" height="15" stroke="currentColor" stroke-width="1.8" fill="none"><path d="M4 6h16M4 12h16M4 18h11"></path></svg>
                <span>{{ t.cmdOpenDrawer }}</span>
              </button>
              <button
                type="button"
                class="quick-action-card"
                @click="$emit('quick-open-prefs'); $emit('close')"
              >
                <svg viewBox="0 0 24 24" width="15" height="15" stroke="currentColor" stroke-width="1.8" fill="none"><circle cx="12" cy="12" r="3"></circle><path d="M12 2v3M12 19v3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M2 12h3M19 12h3"></path></svg>
                <span>{{ t.cmdOpenPrefs }}</span>
              </button>
              <button
                type="button"
                class="quick-action-card"
                :disabled="!connected || maintenance"
                @click="$emit('quick-reindex'); $emit('close')"
              >
                <svg viewBox="0 0 24 24" width="15" height="15" stroke="currentColor" stroke-width="1.8" fill="none"><circle cx="6" cy="6" r="3"></circle><circle cx="18" cy="18" r="3"></circle><path d="M8.6 8.6l6.8 6.8"></path></svg>
                <span>{{ t.cmdReindex }}</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </transition>
</template>

<script setup>
import { ref, watch, nextTick } from 'vue'
import { safeHttpUrl } from '../dashboard-data.js'

const props = defineProps({
  open: { type: Boolean, default: false },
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

defineEmits([
  'close',
  'update-query',
  'update-mode',
  'update-source',
  'apply-filter',
  'clear-filter',
  'select-record',
  'find-similar',
  'quick-run-analysis',
  'quick-open-drawer',
  'quick-open-prefs',
  'quick-reindex',
])

const queryInputRef = ref(null)
const dialogRef = ref(null)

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
.spotlight-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1100;
  background: var(--backdrop-scrim);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding: min(11vh, 84px) 16px 24px;
}

.spotlight-sheet {
  width: min(670px, 94vw);
  max-height: 78dvh;
  background: var(--glass-bg-elevated);
  box-shadow: var(--glass-inner-bevel), var(--glass-shadow);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.spotlight-search-bar {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 15px 20px;
  border-bottom: 1px solid var(--hairline);
}

.search-icon {
  color: var(--primary-color);
  flex-shrink: 0;
}

.spotlight-input {
  flex: 1;
  min-width: 0;
  border: none;
  background: transparent;
  color: var(--text-primary);
  font: inherit;
  font-size: 1rem;
  outline: none;
}
.spotlight-input::placeholder {
  color: var(--text-tertiary);
}

.close-pill {
  padding: 4px 8px;
}

.spotlight-controls-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 20px;
  border-bottom: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
}

.control-pair {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.compact-select {
  width: auto;
  min-width: 128px;
  padding: 6px 10px;
  font-size: 0.81rem;
}

.spotlight-body {
  padding: 16px 20px 20px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.spotlight-hint {
  margin: 0;
  font-size: 0.81rem;
  color: var(--text-tertiary);
}

.spotlight-section {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.section-heading {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--text-secondary);
}

.similar-picker-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 8px;
  align-items: center;
}

.spotlight-results {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.spotlight-hit-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 12px;
  border-radius: 10px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
}

.hit-main {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.hit-title {
  font-size: 0.88rem;
  font-weight: 560;
  color: var(--text-primary);
  text-decoration: none;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.hit-title:hover {
  color: var(--primary-color);
}

.hit-url {
  font-size: 0.74rem;
  color: var(--text-tertiary);
}

.hit-badge {
  font-size: 0.74rem;
  font-weight: 580;
  padding: 2px 9px;
  border-radius: 999px;
  color: var(--primary-color);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--primary-color) 30%, transparent);
  white-space: nowrap;
}

.spotlight-empty {
  font-size: 0.82rem;
  color: var(--text-tertiary);
  padding: 6px 2px;
}

.quick-actions-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.quick-action-card {
  display: flex;
  align-items: center;
  gap: 9px;
  text-align: left;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1px solid var(--hairline);
  background: var(--input-bg);
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.83rem;
  cursor: pointer;
  transition: border-color 0.18s ease, color 0.18s ease;
}
.quick-action-card svg {
  color: var(--primary-color);
  flex-shrink: 0;
}
.quick-action-card:hover:not(:disabled) {
  color: var(--text-primary);
  border-color: color-mix(in srgb, var(--primary-color) 42%, var(--hairline));
}

.spotlight-fade-enter-active,
.spotlight-fade-leave-active {
  transition: opacity 0.22s var(--spring-out);
}
.spotlight-fade-enter-from,
.spotlight-fade-leave-to {
  opacity: 0;
}

@media (max-width: 640px) {
  .quick-actions-grid,
  .similar-picker-row {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
