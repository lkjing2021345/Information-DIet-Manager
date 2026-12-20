<template>
  <div
    class="spatial-shell dashboard-container"
    :style="customStyles"
    :class="{ 'light-mode': settings.isLightMode }"
  >
    <AmbientParticleField
      :accent-color="activeDietPreset.hue"
      :secondary-color="settings.themeColor"
      :is-light-mode="settings.isLightMode"
      :enabled="settings.ambientMotion"
      :cadence-hz="activeDietPreset.cadenceHz"
      :agitation="cognitiveAgitation"
    />

    <div class="spatial-stage" :class="{ 'is-curtain-blurred': showSpotlight || showSettings || drawerOpen }">
      <!-- Architectural Navigation Bar (open hairline, zero extra card chrome) -->
      <header class="spatial-topbar tech-header" :inert="drawerOpen || showSpotlight || showSettings">
        <div class="brand-cluster">
          <div class="prism-emblem" :style="{ '--emblem-accent': settings.themeColor }">
            <span class="prism-core"></span>
          </div>
          <div class="brand-titles">
            <h1 class="spatial-title">Information Diet Manager</h1>
            <span class="brand-sub">{{ t.brandSubtitle }}</span>
          </div>
        </div>

        <div class="topbar-actions">
          <button
            type="button"
            class="apple-nav-search-btn"
            @click="showSpotlight = true"
            :title="`${t.spotlightTitle} (Ctrl+K)`"
            :aria-label="t.spotlightTitle"
            data-testid="spotlight-toggle"
          >
            <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="1.9" fill="none">
              <circle cx="11" cy="11" r="7.5"></circle>
              <line x1="20.5" y1="20.5" x2="16.3" y2="16.3"></line>
            </svg>
            <span class="nav-search-text">{{ t.spotlightTrigger }}</span>
            <span v-if="hasActiveFilters" class="filter-dot"></span>
            <span class="nav-search-shortcut">Ctrl K</span>
          </button>

          <div
            v-if="runtimeDemoSandbox"
            class="demo-sandbox-capsule"
            data-testid="demo-sandbox-badge"
            :title="lang === 'zh' ? '当前运行在系统临时目录隔离沙盒，绝不触碰或修改你的个人数据库' : 'Running in an isolated temporary sandbox; your personal database is untouched'"
          >
            <span class="demo-sandbox-dot"></span>
            <span>{{ lang === 'zh' ? '演示沙盒 · 与个人库隔离' : 'Demo Sandbox · Isolated' }}</span>
          </div>

          <div class="connection-capsule" :class="{ 'is-live': connected }">
            <span class="live-dot"></span>
            <span>{{ connected ? t.connected : t.disconnected }}</span>
          </div>

          <button
            ref="settingsButton"
            type="button"
            class="glass-pill-btn icon-pill-btn"
            @click="showSettings = !showSettings"
            :title="t.prefTitle"
            :aria-label="t.prefTitle"
            :aria-expanded="showSettings"
            aria-controls="ui-settings"
            data-testid="settings-toggle"
          >
            <svg viewBox="0 0 24 24" width="17" height="17" stroke="currentColor" stroke-width="1.8" fill="none">
              <circle cx="12" cy="12" r="3"></circle>
              <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"></path>
            </svg>
          </button>
        </div>
      </header>

      <!-- Unified Observatory Hero Stage -->
      <section
        class="hero-bento summary-card liquid-glass spotlight-card"
        :inert="drawerOpen"
        @mousemove="onCardPointerMove"
      >
        <div class="hero-top-row">
          <div class="hero-headline-group">
            <div class="eyebrow-row">
              <span class="exp-pill">{{ t.experimental }}</span>
              <span class="eyebrow-label">{{ t.report }}</span>
              <span class="archive-count-inline">
                <strong data-testid="saved-total">{{ records.total ?? '—' }}</strong>
                <span>{{ hasActiveFilters ? t.filteredPages : t.savedPages }}</span>
              </span>
              <button
                v-if="category !== 'global'"
                type="button"
                class="reset-cat-chip"
                @click="category = 'global'"
              >{{ categoryLabel(category) }} ×</button>
            </div>
            <p class="status-primary" role="status" aria-live="polite" data-testid="analysis-status">
              <span v-if="!connected">{{ t.connectHint }} </span>
              <span>{{ analysisHeadline }}</span>
              <span v-show="showProvenance" class="provenance-inline">{{ analysisCoverageDetail ? ' ' + analysisCoverageDetail : '' }}</span>
            </p>
          </div>

          <div class="hero-actions">
            <button
              type="button"
              class="glass-pill-btn primary-btn"
              @click="runAnalysis"
              :disabled="!connected || maintenance || analysis.status === 'loading'"
              :title="t.analysisLimit"
              data-testid="run-analysis"
            >
              <svg viewBox="0 0 24 24" width="15" height="15" stroke="currentColor" stroke-width="2" fill="none" :class="{ 'spin-anim': analysis.status === 'loading' }">
                <polyline points="23 4 23 10 17 10"></polyline>
                <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
              </svg>
              <span>{{ analysis.status === 'loading' ? t.running : t.run }}</span>
            </button>

            <button
              ref="recordsButton"
              type="button"
              class="glass-pill-btn"
              @click="openRecords()"
              :disabled="!connected || maintenance"
              data-testid="records-toggle"
            >
              <svg viewBox="0 0 24 24" width="15" height="15" stroke="currentColor" stroke-width="1.9" fill="none">
                <path d="M4 6h16M4 12h16M4 18h11"></path>
              </svg>
              <span>{{ t.traceBtn }}</span>
            </button>

            <button
              type="button"
              class="glass-pill-btn provenance-btn"
              :class="{ active: showProvenance }"
              @click="showProvenance = !showProvenance"
              :aria-expanded="showProvenance"
              data-testid="provenance-toggle"
            >
              <span>{{ t.provenanceBtn }}</span>
            </button>
          </div>
        </div>

        <p v-if="recordsError" class="inline-error" role="alert">{{ t.recordsError }}</p>

        <div v-if="recordsUpdatedAt || hasActiveFilters || analysis.status === 'ready'" class="telemetry-strip" data-testid="analysis-telemetry">
          <span v-if="hasActiveFilters" class="telemetry-chip accent-chip" data-testid="active-filter-strip">
            {{ t.activeFilterBadge }}: {{ activeFilterSummary }}
          </span>
          <template v-if="analysis.status === 'ready'">
            <span class="telemetry-chip">{{ analysis.dateTimezone }}（{{ analysis.cached ? t.cachedHitBadge : t.freshComputeBadge }}）</span>
            <span v-if="peakHourLabel" class="telemetry-chip">{{ t.peakHour }} {{ peakHourLabel }}</span>
            <span v-if="highSimilarityCount !== null" class="telemetry-chip">{{ t.highSimPairs }} {{ highSimilarityCount }}</span>
            <span v-if="sentimentMixLabel" class="telemetry-chip">{{ sentimentMixLabel }}</span>
          </template>
          <span v-if="recordsUpdatedAt" class="snapshot-micro" data-testid="records-status">
            {{ t.updated }} {{ formatTime(records.snapshotAt) }}<template v-if="recordsRefreshed"> · {{ t.recordsRefreshed }}</template><span v-if="recordsError"> · {{ t.stale }}</span>
          </span>
        </div>

        <!-- Progressive Disclosure Provenance Drawer -->
        <div v-show="showProvenance" class="provenance-drawer" data-testid="provenance-panel">
          <p>{{ t.recordLimit }} {{ t.snapshotHint }} {{ t.analysisLimit }}</p>
          <p v-if="analysis.generatedAt">{{ t.snapshot }} {{ formatTime(analysis.generatedAt) }}</p>
          <p v-if="analysis.window.from_ts != null">
            {{ t.window }} {{ formatZoneTime(analysis.window.from_ts, analysis.dateTimezone) }} — {{ formatZoneTime(analysis.window.to_ts, analysis.dateTimezone) }} ({{ analysis.dateTimezone }})
          </p>
          <p v-if="analysis.window.truncated" role="alert">
            {{ t.truncated.replace('{n}', analysis.window.input_count).replace('{total}', analysis.window.available_count) }}
          </p>
          <p v-if="analysis.status === 'ready'">
            {{ t.coverage.replace('{n}', analysis.window.processed_count).replace('{total}', analysis.window.available_count) }}
          </p>
        </div>

        <!-- Integrated Chronograph Dial, 24h Equalizer, Prescription Modes & Serendipity -->
        <CognitiveMetabolismStudio
          :metabolism="metabolismData"
          :active-diet-mode="settings.dietMode"
          :lang="lang"
          :t="t"
          @select-diet-mode="selectDietMode"
          @inspect-item="openRecords"
        />
      </section>

      <!-- Narrative Information Diet Receipt & Cold-Start Onboarding Strip -->
      <DietNarrativeReceipt
        :inert="drawerOpen"
        :connected="connected"
        :records-total="records.total"
        :analysis="analysis"
        :metabolism="metabolismData"
        :records-items="records.items"
        :topic-breakdown="topicBreakdown"
        :active-category="category"
        :active-topic-label="categoryLabel(category)"
        :cross-bridge-count="activeCrossBridgeCount"
        :echo-meta="echoFooterMeta"
        :is-light-mode="settings.isLightMode"
        :theme-color="settings.themeColor"
        :window-days="analysisOptions.days"
        :lang="lang"
        :t="t"
        @select-category="key => { category = key }"
        @open-drawer-lens="({ lens, itemId }) => openRecords(itemId, lens)"
        @spotlight-bridges="spotlightConstellationBridges"
        @request-analysis="runAnalysis"
      />

      <!-- Asymmetric 12-Column Analytics Grid -->
      <main class="bento-grid dashboard-grid" :inert="drawerOpen" :aria-label="t.charts">
        <article class="bento-card tech-card liquid-glass spotlight-card interactive-card bento-span-5" @mousemove="onCardPointerMove">
          <div class="bento-card-head card-header">
            <div>
              <h2 :title="t.categoriesHint">{{ t.categories }}</h2>
              <p class="card-subtitle">{{ t.categoriesSub }}</p>
            </div>
            <button
              v-if="category !== 'global'"
              type="button"
              class="card-pill accent-pill clickable-card-pill"
              @click="category = 'global'"
            >
              {{ categoryLabel(category) }} · {{ t.returnGlobal }} ×
            </button>
            <span v-else-if="hasTopicDwellRing" class="card-pill">
              {{ t.categoriesDualBadge }}
            </span>
          </div>
          <div ref="pieRef" class="chart-container" :class="{ 'pie-with-matrix': topicBreakdown.length > 0 }" role="img" :aria-label="t.categories"></div>
          <div v-if="topicBreakdown.length" class="topic-pill-matrix" data-testid="topic-pill-matrix">
            <button
              v-for="item in topicBreakdown"
              :key="item.id"
              type="button"
              class="topic-chip-btn"
              :class="{ active: category === item.id, dimmed: category !== 'global' && category !== item.id }"
              :style="{ '--topic-hue': item.color }"
              @click="category = category === item.id ? 'global' : item.id"
            >
              <span class="topic-dot"></span>
              <span class="topic-name">{{ item.label }}</span>
              <strong class="topic-pct">{{ item.countPct }}%</strong>
              <span v-if="item.dwellPct !== null" class="topic-dwell" :class="{ 'is-heavy': item.isDeepHeavy }">
                {{ t.topicTimeTag.replace('{pct}', item.dwellPct) }}
              </span>
            </button>
          </div>
        </article>

        <article class="bento-card tech-card liquid-glass spotlight-card bento-span-7" @mousemove="onCardPointerMove">
          <div class="bento-card-head card-header">
            <div>
              <h2 :title="t.graphHint">{{ category === 'global' ? t.graph : `${categoryLabel(category)} · ${t.graph}` }}</h2>
              <p class="card-subtitle">{{ t.graphHint }}</p>
            </div>
            <div class="card-head-tools">
              <button
                v-if="activeCrossBridgeCount > 0"
                type="button"
                class="card-pill clickable-card-pill bridge-lens-btn"
                :class="{ 'is-active': constellationBridgeOnly }"
                data-testid="bridge-spotlight-toggle"
                @click="constellationBridgeOnly = !constellationBridgeOnly"
              >
                <span class="bridge-spark"></span>
                {{ t.bridgeSpotlightBtn }} {{ activeCrossBridgeCount }}
              </button>
              <span class="card-pill" data-testid="constellation-badge">
                {{ constellationBadgeText }}
              </span>
            </div>
          </div>
          <div ref="graphRef" class="chart-container" :class="{ 'chart-with-footer': isLiveConstellation }" role="img" :aria-label="t.graphHint"></div>
          <div v-if="isLiveConstellation" class="card-micro-footer">
            <span class="micro-key-item"><i class="key-circle"></i>{{ t.constellationKeySize }}</span>
            <span class="micro-key-item"><i class="key-dash"></i>{{ t.constellationKeyBridge }}</span>
            <span class="micro-key-hint">{{ t.constellationKeyClick }}</span>
          </div>
        </article>

        <article class="bento-card tech-card liquid-glass spotlight-card bento-span-6" @mousemove="onCardPointerMove">
          <div class="bento-card-head card-header">
            <div>
              <h2 :title="t.repetitionHint">{{ category === 'global' ? t.repetition : `${categoryLabel(category)} · ${t.repetition}` }}</h2>
              <p class="card-subtitle">{{ t.repetitionSub }}</p>
            </div>
            <span
              v-if="echoDiagnosticBadge"
              class="card-pill"
              :class="`tone-${echoDiagnosticBadge.tone}`"
              data-testid="echo-diagnostic-badge"
            >
              {{ echoDiagnosticBadge.label }}
            </span>
          </div>
          <div ref="repeatRef" class="chart-container" :class="{ 'chart-with-footer': Boolean(echoFooterMeta) }" role="img" :aria-label="t.repetitionHint"></div>
          <div v-if="echoFooterMeta" class="card-micro-footer">
            <span class="micro-stat emerald-stat">{{ echoFooterMeta.cleanLabel }}</span>
            <span class="micro-key-hint">{{ echoFooterMeta.peakLabel }}</span>
          </div>
        </article>

        <article class="bento-card tech-card liquid-glass spotlight-card bento-span-6" @mousemove="onCardPointerMove">
          <div class="bento-card-head card-header">
            <div>
              <h2 :title="t.sentimentHint">{{ category === 'global' ? t.sentiment : `${categoryLabel(category)} · ${t.sentiment}` }}</h2>
              <p class="card-subtitle">{{ t.sentimentSub }}</p>
            </div>
            <div class="card-head-tools">
              <div v-if="sentimentSpectrumBar" class="mini-seg-switch" role="group" data-testid="sentiment-mode-switch">
                <button
                  type="button"
                  class="mini-seg-btn"
                  :class="{ active: sentimentViewMode === 'bar' }"
                  @click="sentimentViewMode = 'bar'"
                >
                  {{ t.sentModeBar }}
                </button>
                <button
                  type="button"
                  class="mini-seg-btn"
                  :class="{ active: sentimentViewMode === 'line' }"
                  @click="sentimentViewMode = 'line'"
                >
                  {{ t.sentModeLine }}
                </button>
              </div>
              <div v-if="sentimentSpectrumBar" class="sentiment-mini-spectrum" :title="sentimentFooterText || ''" data-testid="sentiment-spectrum-bar">
                <span class="sent-seg pos" :style="{ width: `${sentimentSpectrumBar.pos}%` }"></span>
                <span class="sent-seg neu" :style="{ width: `${sentimentSpectrumBar.neu}%` }"></span>
                <span class="sent-seg neg" :style="{ width: `${sentimentSpectrumBar.neg}%` }"></span>
              </div>
            </div>
          </div>
          <div ref="sentimentRef" class="chart-container" :class="{ 'chart-with-footer': Boolean(sentimentFooterText) }" role="img" :aria-label="t.sentimentHint"></div>
          <div v-if="sentimentFooterText" class="card-micro-footer">
            <span class="micro-stat">{{ sentimentFooterText }}</span>
          </div>
        </article>
      </main>
    </div>

    <!-- Apple-Style Top-Down Full-Bleed Search Curtain (Ctrl+K / Cmd+K) -->
    <SpotlightModal
      :open="showSpotlight"
      :is-light-mode="settings.isLightMode"
      :connected="connected"
      :maintenance="maintenance"
      :records-loading="recordsLoading"
      :ranked-loading="rankedLoading"
      :similar-loading="similarLoading"
      :has-active-filters="hasActiveFilters"
      :filter-draft="filterDraft"
      :ranked-data="rankedData"
      :similar-data="similarData"
      :items="records.items"
      :selected-record-id="deleteRecordId"
      :t="t"
      @close="showSpotlight = false"
      @update-query="val => { filterDraft.q = val }"
      @update-mode="val => { filterDraft.mode = val }"
      @update-source="val => { filterDraft.source = val }"
      @apply-filter="applyRecordFilters"
      @clear-filter="clearRecordFilters"
      @select-record="val => { deleteRecordId = val }"
      @find-similar="loadSimilarRecords"
    />

    <!-- Segmented System Preferences & Data Vault Sheet -->
    <PreferencesModal
      :open="showSettings"
      v-model:activeTab="activePrefTab"
      v-model:keyDraft="keyDraft"
      v-model:deleteRecordId="deleteRecordId"
      :settings="settings"
      :t="t"
      :service-online="serviceOnline"
      :health-checking="healthChecking"
      :connected="connected"
      :pairing="pairing"
      :connection-message="connectionMessage"
      :pending-pairings="pendingPairings"
      :pairings-loading="pairingsLoading"
      :maintenance="maintenance"
      :maintenance-message="maintenanceMessage"
      :analysis-loading="analysis.status === 'loading'"
      :analysis-options="analysisOptions"
      :export-options="exportOptions"
      :backup-options="backupOptions"
      :summary-data="summaryData"
      :summary-loading="summaryLoading"
      :attention-data="attentionData"
      :attention-loading="attentionLoading"
      :history-data="historyData"
      :history-loading="historyLoading"
      :inference-data="inferenceData"
      :inference-loading="inferenceLoading"
      :summary-error="summaryError"
      :records-loading="recordsLoading"
      :has-import-file="Boolean(importFile)"
      :has-restore-file="Boolean(restoreFile)"
      :items="records.items"
      :nutrition-config="nutritionConfig"
      :nutrition-draft="nutritionDraft"
      :nutrition-saving="nutritionSaving"
      :nutrition-batch-loading="nutritionBatchLoading"
      :nutrition-message="nutritionMessage"
      @close="closeSettings"
      @connect="connect"
      @disconnect="disconnect"
      @probe-health="probeHealth"
      @check-pairings="loadPendingPairings"
      @resolve-pairing="resolvePairing"
      @toggle-theme="toggleTheme"
      @run-summary="runLibrarySummary"
      @run-attention="runAttentionSummary"
      @load-history="loadAnalysisHistory"
      @check-inference="loadInferenceStatus"
      @reindex-embeddings="reindexEmbeddings"
      @save-nutrition-config="saveNutritionConfig"
      @probe-ollama="probeOllamaModels"
      @run-batch-nutrition="runBatchNutrition"
      @select-import="selectImportFile"
      @submit-import="submitImport"
      @export-download="downloadExport"
      @refresh-records="fetchRecords()"
      @backup="downloadBackup"
      @select-backup="selectBackup"
      @restore="restoreBackup"
      @delete-record="deleteRecord"
      @delete-all="deleteAll"
    />

    <!-- Right-Side Cognitive Digestion Capsule & Expandable Dual-Column Gallery -->
    <RecordsDrawer
      ref="recordsDialog"
      :open="drawerOpen"
      :records="records"
      :records-loading="recordsLoading"
      :records-error="recordsError"
      :has-active-filters="hasActiveFilters"
      :tags="recordTags"
      :theme-color="settings.themeColor"
      :highlighted-id="highlightedRecordId"
      :initial-lens="requestedDrawerLens"
      :resonance-map="drawerResonanceMap"
      :resonance-loading-id="drawerResonanceLoadingId"
      :nutrition-enabled="Boolean(nutritionConfig?.enabled)"
      :nutrition-loading-id="drawerNutritionLoadingId"
      :lang="lang"
      :t="t"
      @close="closeRecords"
      @load-more="fetchRecords(true)"
      @find-resonance="loadDrawerItemResonance"
      @analyze-nutrition="analyzeItemNutrition"
      @curate-item="updateItemCuration"
    />
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted, onUnmounted, watch, nextTick } from 'vue'
import './styles/liquid-glass.css'
import AmbientParticleField from './components/AmbientParticleField.vue'
import CognitiveMetabolismStudio from './components/CognitiveMetabolismStudio.vue'
import DietNarrativeReceipt from './components/DietNarrativeReceipt.vue'
import SpotlightModal from './components/SpotlightModal.vue'
import PreferencesModal from './components/PreferencesModal.vue'
import RecordsDrawer from './components/RecordsDrawer.vue'
import { MESSAGES, ALLOWED_FONTS, DEFAULT_FONT, DIET_MODES } from './i18n/messages.js'
import { createCyberCharts, resolveStarCategory, TOPIC_COLORS } from './cyber-charts.js'
import { createLocalApi } from './local-api.js'
import {
  analysisSnapshot, emptyAnalysis, recordsPage, mergeRecordsPage,
  librarySummary, analysisHistory, importAcknowledgement, parseTimezoneOffsetMinutes,
  attentionSummary, rankedSearchResults, similarItemsList,
  inferenceEngineStatus, reindexAcknowledgement, pendingPairingsList,
  cognitiveMetabolismSnapshot,
} from './dashboard-data.js'

const UI_PREFS_KEY = 'idm_ui_prefs_v2'

function loadUiPrefs() {
  const defaults = {
    lang: 'zh',
    isLightMode: false,
    themeColor: '#38bdf8',
    fontFamily: DEFAULT_FONT,
    ambientMotion: true,
    dietMode: 'balanced',
  }
  try {
    const raw = JSON.parse(localStorage.getItem(UI_PREFS_KEY) || localStorage.getItem('idm_ui_prefs_v1') || 'null')
    if (!raw || typeof raw !== 'object') return defaults
    return {
      lang: raw.lang === 'en' ? 'en' : 'zh',
      isLightMode: Boolean(raw.isLightMode),
      themeColor: typeof raw.themeColor === 'string' && /^#[0-9a-fA-F]{6}$/.test(raw.themeColor) ? raw.themeColor : defaults.themeColor,
      fontFamily: ALLOWED_FONTS.has(raw.fontFamily) ? raw.fontFamily : defaults.fontFamily,
      ambientMotion: raw.ambientMotion !== false,
      dietMode: DIET_MODES.some(m => m.id === raw.dietMode) ? raw.dietMode : defaults.dietMode,
    }
  } catch {
    return defaults
  }
}

const settings = reactive(loadUiPrefs())
watch(settings, value => {
  try {
    localStorage.setItem(UI_PREFS_KEY, JSON.stringify({
      lang: value.lang,
      isLightMode: value.isLightMode,
      themeColor: value.themeColor,
      fontFamily: value.fontFamily,
      ambientMotion: value.ambientMotion,
      dietMode: value.dietMode,
    }))
  } catch { /* Non-critical UI preference persistence */ }
}, { deep: true })

const lang = computed(() => settings.lang)
const t = computed(() => MESSAGES[lang.value] || MESSAGES.zh)
watch(lang, value => { document.documentElement.lang = value === 'zh' ? 'zh-CN' : 'en' }, { immediate: true })

const showSettings = ref(false)
const activePrefTab = ref('connection')
const showSpotlight = ref(false)
const showProvenance = ref(false)
const highlightedRecordId = ref(null)
const requestedDrawerLens = ref('all')
const metabolismData = ref(null)
const constellationBridgeOnly = ref(false)
const sentimentViewMode = ref('bar')

const activeDietPreset = computed(() => DIET_MODES.find(m => m.id === settings.dietMode) || DIET_MODES[0])
const isLiveConstellation = computed(() => {
  if (analysis.value.status !== 'ready') return false
  const c = metabolismData.value?.constellation
  if (!c || Number(c.nodeCount || 0) < 3 || !Array.isArray(c.nodes)) return false
  if (category.value === 'global') return true
  if (!(Number(analysis.value.counts?.[category.value]) > 0)) return false
  return c.nodes.some(star => resolveStarCategory(star) === category.value)
})
const resolvedFontStack = computed(() => {
  const raw = settings.fontFamily || DEFAULT_FONT
  if (/Microsoft YaHei|PingFang SC|Songti SC/i.test(raw)) return raw
  return raw.replace(/,\s*(sans-serif|monospace|serif)\s*$/i, ", 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', $1")
})
const customStyles = computed(() => ({
  '--primary-color': settings.themeColor,
  '--font-family': resolvedFontStack.value,
}))

const toggleTheme = () => { settings.isLightMode = !settings.isLightMode }
function closeSettings() {
  showSettings.value = false
  settingsButton.value?.focus()
}

function onCardPointerMove(event) {
  const card = event.currentTarget
  if (!card) return
  const rect = card.getBoundingClientRect()
  card.style.setProperty('--spot-x', `${Math.round(event.clientX - rect.left)}px`)
  card.style.setProperty('--spot-y', `${Math.round(event.clientY - rect.top)}px`)
}

let api
const runtimeSameOrigin = typeof document !== 'undefined' && Boolean(document.querySelector('meta[name="idm-same-origin-api"]'))
const runtimeDemoSandbox = typeof document !== 'undefined' && Boolean(document.querySelector('meta[name="idm-demo-sandbox"]'))
try {
  api = createLocalApi(import.meta.env.VITE_API_BASE_URL || (runtimeSameOrigin ? window.location.origin : 'http://127.0.0.1:8000'))
} catch { /* Invalid non-loopback endpoint rejected safely */ }

const serviceOnline = ref(null), healthChecking = ref(false)
async function probeHealth() {
  if (!api || healthChecking.value) { if (!api) serviceOnline.value = false; return }
  healthChecking.value = true
  try { serviceOnline.value = await api.health() } finally { healthChecking.value = false }
}

const connected = ref(false), pairing = ref(false), keyDraft = ref(''), connectionMessage = ref('')
const maintenance = ref(false), maintenanceMessage = ref(''), restoreFile = ref(null), importFile = ref(null)
const analysisOptions = reactive({ days: 7, timezone: 'utc', cacheMode: 'force' })
const exportOptions = reactive({ view: 'analysis', fmt: 'csv' })
const backupOptions = reactive({ scope: 'all', restoreMode: 'replace' })
const filterDraft = reactive({ q: '', source: '', mode: 'snapshot' })
const activeFilters = reactive({ q: '', source: '' })
const hasActiveFilters = computed(() => Boolean(activeFilters.q || activeFilters.source))
const activeFilterSummary = computed(() => {
  const parts = []
  if (activeFilters.q) parts.push(`"${activeFilters.q}"`)
  if (activeFilters.source) parts.push(sourceLabel(activeFilters.source))
  return parts.join(' · ')
})

const summaryData = ref(null), summaryLoading = ref(false), historyData = ref(null), historyLoading = ref(false), summaryError = ref('')
const attentionData = ref(null), attentionLoading = ref(false)
const inferenceData = ref(null), inferenceLoading = ref(false)
const pendingPairings = ref(null), pairingsLoading = ref(false)
const rankedData = ref(null), rankedLoading = ref(false)
const similarData = ref(null), similarLoading = ref(false)
const drawerResonanceMap = reactive({})
const drawerResonanceLoadingId = ref(null)
const nutritionConfig = ref(null)
const nutritionDraft = reactive({
  provider: 'disabled',
  baseUrl: 'http://127.0.0.1:11434',
  model: 'qwen2.5:3b',
  apiKey: '',
  allowRemoteApi: false,
})
const nutritionSaving = ref(false)
const nutritionBatchLoading = ref(false)
const nutritionMessage = ref('')
const drawerNutritionLoadingId = ref(null)

let dataGeneration = 0
const emptyRecords = () => ({ items: [], total: null, page: 0, pageSize: 50, hasMore: false, nextCursor: null, snapshotAt: null })
const records = reactive(emptyRecords())
const recordsLoading = ref(false), recordsError = ref(false), recordsUpdatedAt = ref(null), recordsRefreshed = ref(false)
const analysis = ref(emptyAnalysis()), category = ref('global'), drawerOpen = ref(false)
const recordsDialog = ref(null), recordsButton = ref(null), settingsButton = ref(null)
const deleteRecordId = ref('')
const pieRef = ref(null), graphRef = ref(null), repeatRef = ref(null), sentimentRef = ref(null)
let recordController, analysisController, metabolismController, liveSearchController, liveSearchTimer, timer, charts
let recordBackground = false
let disposed = false

const analysisHeadline = computed(() => {
  const state = analysis.value
  return (t.value.states[state.status] || t.value.states.request_error).replace('{n}', state.minimumRecords ?? '—')
})

const analysisCoverageDetail = computed(() => {
  const state = analysis.value
  if (state.status !== 'ready' || !state.coverage) return ''
  const coverage = state.coverage
  const values = {
    n: coverage.record_count,
    categories: coverage.category_count,
    sentiments: coverage.sentiment_count,
    timestamps: coverage.timestamp_count,
    comparisons: coverage.comparison_count,
    pairs: Math.max(0, coverage.record_count - 1),
    tz: state.dateTimezone || 'UTC',
  }
  return t.value.metricCoverage.replace(/\{(\w+)\}/g, (_, key) => values[key])
})

const cognitiveAgitation = computed(() => {
  const switchPct = attentionData.value?.switchPercent ?? metabolismData.value?.rings?.focus_calm?.rapid_switch_pct
  const highSim = highSimilarityCount.value
  if (typeof switchPct === 'number' && switchPct > 40) return Math.min(1, switchPct / 100)
  if (typeof highSim === 'number' && highSim > 4) return Math.min(0.85, 0.25 + highSim * 0.06)
  return 0.14
})

const peakHourLabel = computed(() => {
  const entries = Object.entries(analysis.value.hourlyDistribution || {}).filter(([, count]) => count > 0)
  if (!entries.length) return null
  entries.sort((a, b) => b[1] - a[1] || Number(a[0]) - Number(b[0]))
  const [hour, count] = entries[0]
  return `${String(Number(hour)).padStart(2, '0')}:00 (${count})`
})

const highSimilarityCount = computed(() => {
  const hist = analysis.value.similarityHistogram || {}
  return Object.hasOwn(hist, '0.8-1.0') ? hist['0.8-1.0'] : null
})

const sentimentMixLabel = computed(() => {
  const dist = analysis.value.sentimentDistribution || {}
  if (!Object.keys(dist).length) return null
  const fmt = val => Number((Number(val) || 0).toFixed(1))
  return `${t.value.positive} ${fmt(dist.positive)}% · ${t.value.neutral} ${fmt(dist.neutral)}% · ${t.value.negative} ${fmt(dist.negative)}%`
})

const constellationBadgeText = computed(() => {
  if (!isLiveConstellation.value) return t.value.constellationFallbackBadge
  const c = metabolismData.value?.constellation
  if (category.value === 'global') {
    const nodes = Number(c?.nodeCount || 0)
    const edges = Number(c?.edgeCount || 0)
    return edges > 0
      ? `${t.value.constellationLiveBadge} (${nodes} · ${edges} ${t.value.constellationBridges})`
      : `${t.value.constellationLiveBadge} (${nodes})`
  }
  const matchedIds = new Set(
    (c?.nodes || []).filter(s => resolveStarCategory(s) === category.value).map(s => s.id)
  )
  const nodes = matchedIds.size
  const edges = (c?.edges || []).filter(e => matchedIds.has(e.source) || matchedIds.has(e.target)).length
  return edges > 0
    ? `${t.value.constellationLiveBadge} (${nodes} · ${edges} ${t.value.constellationBridges})`
    : `${t.value.constellationLiveBadge} (${nodes})`
})

const echoDiagnosticBadge = computed(() => {
  if (analysis.value.status !== 'ready') return null
  const pts = (analysis.value.series?.[category.value]?.repeat || []).filter(v => typeof v === 'number' && Number.isFinite(v))
  if (!pts.length) return null
  const mean = Number((pts.reduce((s, v) => s + v, 0) / pts.length).toFixed(1))
  const peak = Number(Math.max(...pts).toFixed(1))
  if (peak >= 35) return { tone: 'amber', label: t.value.echoPeak.replace('{peak}', peak) }
  if (mean <= 15) return { tone: 'emerald', label: t.value.echoDiverse.replace('{mean}', mean) }
  return { tone: 'cyan', label: t.value.echoModerate.replace('{mean}', mean) }
})

const sentimentSpectrumBar = computed(() => {
  if (analysis.value.status !== 'ready') return null
  if (category.value === 'global') {
    const dist = analysis.value.sentimentDistribution || {}
    if (!Object.keys(dist).length) return null
    const pos = Math.max(0, Number(dist.positive) || 0)
    const neu = Math.max(0, Number(dist.neutral) || 0)
    const neg = Math.max(0, Number(dist.negative) || 0)
    return (pos + neu + neg) > 0 ? { pos, neu, neg } : null
  }
  const s = analysis.value.series?.[category.value]
  if (!s) return null
  const avg = arr => {
    const valid = (arr || []).filter(v => typeof v === 'number' && Number.isFinite(v))
    return valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : null
  }
  const pos = avg(s.positive), neu = avg(s.neutral), neg = avg(s.negative)
  if (pos === null || neu === null || neg === null || (pos + neu + neg) <= 0) return null
  return { pos, neu, neg }
})

const topicBreakdown = computed(() => {
  if (analysis.value.status !== 'ready') return []
  const entries = Object.entries(analysis.value.counts || {})
    .filter(([, v]) => Number.isSafeInteger(v) && v > 0)
  const totalCount = entries.reduce((sum, [, v]) => sum + v, 0)
  if (!totalCount) return []

  const dwellByCat = {}
  let totalDwell = 0
  const stars = metabolismData.value?.constellation?.nodes
  if (Array.isArray(stars)) {
    for (const s of stars) {
      const ms = Math.max(0, Number(s?.dwell_ms || 0))
      if (ms <= 0) continue
      const k = resolveStarCategory(s)
      dwellByCat[k] = (dwellByCat[k] || 0) + ms
      totalDwell += ms
    }
  }

  return entries
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([id, count]) => {
      const countShare = count / totalCount
      const dwellShare = totalDwell > 0 ? (dwellByCat[id] || 0) / totalDwell : null
      return {
        id,
        label: categoryLabel(id),
        count,
        countPct: Number((countShare * 100).toFixed(1)),
        dwellPct: dwellShare !== null ? Math.round(dwellShare * 100) : null,
        isDeepHeavy: dwellShare !== null && (dwellShare - countShare) >= 0.08,
        color: TOPIC_COLORS[id] || settings.themeColor,
      }
    })
})

const hasTopicDwellRing = computed(() => topicBreakdown.value.some(item => (item.dwellPct || 0) > 0))

const activeCrossBridgeCount = computed(() => {
  if (!isLiveConstellation.value) return 0
  const c = metabolismData.value?.constellation
  const nodes = c?.nodes || []
  const edges = c?.edges || []
  const catById = new Map(nodes.map(s => [s.id, resolveStarCategory(s)]))
  const uniqueCats = new Set(catById.values())
  const isCross = e => (
    uniqueCats.size > 1
      ? catById.get(e.source) !== catById.get(e.target)
      : Boolean(e.bridge)
  )
  if (category.value === 'global') {
    return edges.filter(isCross).length
  }
  return edges.filter(e => (
    isCross(e) && (catById.get(e.source) === category.value || catById.get(e.target) === category.value)
  )).length
})

const echoFooterMeta = computed(() => {
  if (analysis.value.status !== 'ready') return null
  const s = analysis.value.series?.[category.value]
  if (!s || !Array.isArray(s.dates) || !Array.isArray(s.repeat)) return null
  const pairs = []
  s.repeat.forEach((val, idx) => {
    if (typeof val === 'number' && Number.isFinite(val)) {
      const rawDate = String(s.dates[idx] || '')
      pairs.push({ val, day: /^\d{4}-\d{2}-\d{2}$/.test(rawDate) ? rawDate.slice(5) : rawDate })
    }
  })
  if (!pairs.length) return null
  const cleanCount = pairs.filter(p => p.val < 35).length
  const peakItem = pairs.reduce((best, cur) => (cur.val > best.val ? cur : best), pairs[0])
  return {
    cleanLabel: t.value.echoCleanDays.replace('{clean}', cleanCount).replace('{total}', pairs.length),
    peakLabel: t.value.echoPeakDay.replace('{peak}', Number(peakItem.val.toFixed(1))).replace('{day}', peakItem.day),
  }
})

const sentimentFooterText = computed(() => {
  const bar = sentimentSpectrumBar.value
  if (!bar) return null
  const fmt = val => Number((Number(val) || 0).toFixed(1))
  return `${t.value.positive} ${fmt(bar.pos)}% · ${t.value.neutral} ${fmt(bar.neu)}% · ${t.value.negative} ${fmt(bar.neg)}%`
})

const categoryLabel = key => key === 'global' ? t.value.allCategories : (t.value.cats[key] || key)
const sourceLabel = source => source === 'plugin' ? t.value.plugin : source === 'import' ? t.value.imported : (source || t.value.unknown)
const formatTime = value => typeof value === 'number' && Number.isFinite(new Date(value).getTime())
  ? new Date(value).toLocaleString(lang.value === 'zh' ? 'zh-CN' : 'en-GB')
  : t.value.unknown
const formatZoneTime = (value, tzLabel = 'UTC') => {
  if (typeof value !== 'number' || !Number.isFinite(new Date(value).getTime())) return t.value.unknown
  const offset = parseTimezoneOffsetMinutes(tzLabel)
  return new Date(value + offset * 60000).toISOString().replace('T', ' ').slice(0, 16)
}

function resetData({ preserveFilters = false } = {}) {
  dataGeneration++; clearTimeout(liveSearchTimer); liveSearchController?.abort()
  recordController?.abort(); analysisController?.abort(); metabolismController?.abort()
  recordController = undefined; liveSearchController = undefined; recordBackground = false
  Object.assign(records, emptyRecords())
  recordsLoading.value = false; recordsError.value = false; recordsUpdatedAt.value = null; recordsRefreshed.value = false
  analysis.value = emptyAnalysis(); category.value = 'global'; deleteRecordId.value = ''
  summaryData.value = null; historyData.value = null; summaryError.value = ''
  attentionData.value = null; inferenceData.value = null; pendingPairings.value = null; rankedData.value = null; similarData.value = null
  for (const k of Object.keys(drawerResonanceMap)) delete drawerResonanceMap[k]
  drawerResonanceLoadingId.value = null
  drawerNutritionLoadingId.value = null
  nutritionConfig.value = null
  nutritionMessage.value = ''
  nutritionDraft.apiKey = ''
  metabolismData.value = null
  constellationBridgeOnly.value = false
  highlightedRecordId.value = null
  if (!preserveFilters) {
    filterDraft.q = ''; filterDraft.source = ''; filterDraft.mode = 'snapshot'
    activeFilters.q = ''; activeFilters.source = ''
  }
}

async function refreshMetabolism() {
  if (disposed || !connected.value || !api) return
  metabolismController?.abort()
  const controller = new AbortController()
  metabolismController = controller
  const epoch = dataGeneration
  const params = {
    days: analysisOptions.days,
    tz_offset_minutes: -new Date().getTimezoneOffset(),
    diet_mode: settings.dietMode,
  }
  try {
    const { data } = await api.get('/dashboard/metabolism', { params, signal: controller.signal })
    if (!disposed && epoch === dataGeneration && metabolismController === controller) {
      metabolismData.value = cognitiveMetabolismSnapshot(data)
    }
  } catch {
    /* Non-blocking ambient metabolism refresh */
  } finally {
    if (metabolismController === controller) metabolismController = undefined
  }
}

async function selectDietMode(modeId) {
  if (!DIET_MODES.some(m => m.id === modeId)) return
  settings.dietMode = modeId
  if (!connected.value || !api) return
  try {
    await api.post('/diet/mode', { mode: modeId })
  } catch { /* Keep local UI preset even if offline */ }
  await refreshMetabolism()
}

function disconnect() {
  api?.disconnect(); connected.value = false; keyDraft.value = ''; resetData()
  restoreFile.value = null; importFile.value = null; maintenanceMessage.value = ''
  drawerOpen.value = false; showSpotlight.value = false
  activePrefTab.value = 'connection'; showSettings.value = true
}

async function connect() {
  if (pairing.value || connected.value) return
  pairing.value = true; connectionMessage.value = ''; resetData()
  try {
    if (!api) throw new Error('INVALID_LOCAL_API')
    await api.pair(keyDraft.value.trim())
    connected.value = true; serviceOnline.value = true; keyDraft.value = ''
    await fetchRecords()
    refreshMetabolism()
    loadNutritionConfig()
  } catch {
    connected.value = false
    connectionMessage.value = t.value.keyError
  } finally {
    pairing.value = false
  }
}

function selectBackup(event) {
  const file = event.target.files?.[0]
  restoreFile.value = file && file.size <= 20 * 1024 * 1024 ? file : null
  maintenanceMessage.value = file && !restoreFile.value ? t.value.largeBackup : ''
}

function selectImportFile(event) {
  const file = event.target.files?.[0]
  importFile.value = file && file.size <= 10 * 1024 * 1024 ? file : null
  maintenanceMessage.value = file && !importFile.value ? t.value.largeImport : ''
}

function triggerBrowserDownload(blob, filename) {
  const url = URL.createObjectURL(blob), link = document.createElement('a')
  link.href = url; link.download = filename; link.click()
  setTimeout(() => URL.revokeObjectURL(url), 10000)
}

async function dataAction(task, successMessage, { clearView = true } = {}) {
  if (!connected.value || maintenance.value) return
  maintenance.value = true; maintenanceMessage.value = ''
  if (clearView) resetData({ preserveFilters: true })
  const epoch = dataGeneration
  try {
    const dynamicMsg = await task()
    if (epoch === dataGeneration) maintenanceMessage.value = typeof dynamicMsg === 'string' ? dynamicMsg : successMessage
  } catch (error) {
    if (epoch === dataGeneration) {
      if (error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
      else maintenanceMessage.value = t.value.failedOperation
    }
  } finally {
    maintenance.value = false
    if (connected.value && clearView) {
      await fetchRecords()
      refreshMetabolism()
    }
  }
}

async function downloadBackup() {
  await dataAction(async () => {
    const now = Date.now()
    const params = backupOptions.scope === 'window'
      ? { from_ts: Math.max(0, now - analysisOptions.days * 86400000), to_ts: now }
      : undefined
    const { data } = await api.get('/data/backup', { params, responseType: 'blob' })
    triggerBrowserDownload(data, 'idm-pages-backup.json')
  }, t.value.backupDone)
}

async function submitImport() {
  if (!importFile.value) return
  const file = importFile.value
  await dataAction(async () => {
    const form = new FormData()
    form.append('file', file, file.name)
    const { data } = await api.post('/import', form)
    const ack = importAcknowledgement(data)
    importFile.value = null
    return t.value.importDone
      .replace('{inserted}', ack.inserted)
      .replace('{duplicates}', ack.duplicates)
      .replace('{failed}', ack.failed)
  }, '')
}

async function downloadExport() {
  const view = exportOptions.view, fmt = exportOptions.fmt
  await dataAction(async () => {
    const isTraining = view === 'training' || view === 'curated'
    const path = isTraining ? '/export/lsj/training' : '/export/lsj'
    const params = view === 'curated'
      ? { fmt, label_field: 'curated' }
      : view === 'training'
        ? { fmt }
        : { view, fmt }
    const { data } = await api.get(path, { params, responseType: 'blob' })
    triggerBrowserDownload(data, `idm-export-${view}.${fmt}`)
  }, t.value.exportDone, { clearView: false })
}

async function restoreBackup() {
  const isMerge = backupOptions.restoreMode === 'merge'
  if (!restoreFile.value || !window.confirm(isMerge ? t.value.confirmMergeRestore : t.value.confirmRestore)) return
  const file = restoreFile.value
  if (!isMerge) {
    await dataAction(() => api.post('/data/restore', file, { headers: { 'X-IDM-Confirm': 'replace-records' } }), t.value.restoreDone)
    return
  }
  await dataAction(async () => {
    const { data } = await api.post('/data/restore', file, {
      params: { mode: 'merge' },
      headers: { 'X-IDM-Confirm': 'merge-records' },
    })
    return t.value.restoreMergeDone
      .replace('{restored}', Number(data?.restored ?? 0))
      .replace('{duplicates}', Number(data?.duplicates ?? 0))
  }, '')
}

async function deleteAll() {
  if (window.confirm(t.value.confirmDelete)) {
    await dataAction(() => api.delete('/data', { headers: { 'X-IDM-Confirm': 'delete-all' } }), t.value.deleteDone)
  }
}

async function deleteRecord(id) {
  if (!records.items.some(item => String(item.id) === String(id))) return
  if (window.confirm(t.value.confirmRecord)) {
    await dataAction(() => api.delete('/items/' + id, { headers: { 'X-IDM-Confirm': 'delete-record' } }), t.value.deleteDone)
  }
}

async function runLibrarySummary() {
  if (!connected.value || maintenance.value || summaryLoading.value) return
  summaryLoading.value = true; summaryError.value = ''
  const epoch = dataGeneration
  try {
    const { data } = await api.get('/dashboard/summary')
    if (epoch === dataGeneration) summaryData.value = librarySummary(data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.name !== 'AbortError') summaryError.value = t.value.failedOperation
  } finally {
    summaryLoading.value = false
  }
}

async function loadAnalysisHistory() {
  if (!connected.value || maintenance.value || historyLoading.value) return
  historyLoading.value = true; summaryError.value = ''
  const epoch = dataGeneration
  try {
    const { data } = await api.get('/analyze/history', { params: { limit: 5 } })
    if (epoch === dataGeneration) historyData.value = analysisHistory(data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.name !== 'AbortError') summaryError.value = t.value.failedOperation
  } finally {
    historyLoading.value = false
  }
}

async function runAttentionSummary() {
  if (!connected.value || maintenance.value || attentionLoading.value) return
  attentionLoading.value = true; summaryError.value = ''
  const epoch = dataGeneration
  const params = { days: analysisOptions.days }
  if (analysisOptions.timezone === 'local') params.tz_offset_minutes = -new Date().getTimezoneOffset()
  try {
    const { data } = await api.get('/dashboard/attention', { params })
    if (epoch === dataGeneration) attentionData.value = attentionSummary(data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.name !== 'AbortError') summaryError.value = t.value.failedOperation
  } finally {
    attentionLoading.value = false
  }
}

async function loadInferenceStatus() {
  if (!connected.value || maintenance.value || inferenceLoading.value) return
  inferenceLoading.value = true; summaryError.value = ''
  const epoch = dataGeneration
  try {
    const { data } = await api.get('/inference/status')
    if (epoch === dataGeneration) inferenceData.value = inferenceEngineStatus(data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.name !== 'AbortError') summaryError.value = t.value.failedOperation
  } finally {
    inferenceLoading.value = false
  }
}

async function reindexEmbeddings() {
  await dataAction(async () => {
    const { data } = await api.post('/embeddings/reindex', null, { params: { force: true } })
    const ack = reindexAcknowledgement(data)
    const statusRes = await api.get('/inference/status')
    inferenceData.value = inferenceEngineStatus(statusRes.data)
    return t.value.reindexDone
      .replace('{reindexed}', ack.reindexed)
      .replace('{model}', ack.model)
      .replace('{dim}', ack.dim)
  }, '', { clearView: false })
}

function syncNutritionDraftFromConfig(cfg) {
  if (!cfg || typeof cfg !== 'object') return
  nutritionConfig.value = cfg
  nutritionDraft.provider = cfg.provider || 'disabled'
  nutritionDraft.baseUrl = cfg.base_url || 'http://127.0.0.1:11434'
  nutritionDraft.model = cfg.model || 'qwen2.5:3b'
  nutritionDraft.allowRemoteApi = Boolean(cfg.allow_remote_api)
  nutritionDraft.apiKey = ''
}

async function loadNutritionConfig(probe = false) {
  if (!connected.value || !api) return
  const epoch = dataGeneration
  try {
    const { data } = await api.get('/nutrition/config', { params: probe ? { probe_ollama: true } : undefined })
    if (epoch === dataGeneration) syncNutritionDraftFromConfig(data)
  } catch { /* Optional sidecar endpoint: ignore silently when unavailable */ }
}

async function probeOllamaModels() {
  if (!connected.value || !api || nutritionSaving.value) return
  nutritionSaving.value = true
  nutritionMessage.value = ''
  try {
    await loadNutritionConfig(true)
    if (nutritionConfig.value?.ollama_models?.length && !nutritionDraft.model) {
      nutritionDraft.model = nutritionConfig.value.ollama_models[0]
    }
  } finally {
    nutritionSaving.value = false
  }
}

async function saveNutritionConfig() {
  if (!connected.value || !api || maintenance.value || nutritionSaving.value) return
  nutritionSaving.value = true
  nutritionMessage.value = ''
  const epoch = dataGeneration
  try {
    const payload = {
      provider: nutritionDraft.provider,
      base_url: nutritionDraft.baseUrl.trim() || undefined,
      model: nutritionDraft.model.trim() || undefined,
      allow_remote_api: Boolean(nutritionDraft.allowRemoteApi),
    }
    if (nutritionDraft.apiKey.trim()) payload.api_key = nutritionDraft.apiKey.trim()
    const { data } = await api.post('/nutrition/config', payload, {
      headers: { 'X-IDM-Confirm': 'update-llm-config' },
    })
    if (epoch === dataGeneration) {
      syncNutritionDraftFromConfig(data)
      nutritionMessage.value = t.value.llmSavedMsg
    }
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') {
      disconnect()
      connectionMessage.value = t.value.keyError
    } else if (epoch === dataGeneration) {
      nutritionMessage.value = t.value.failedOperation
    }
  } finally {
    nutritionSaving.value = false
  }
}

async function runBatchNutrition() {
  if (!connected.value || !api || maintenance.value || nutritionBatchLoading.value) return
  nutritionBatchLoading.value = true
  nutritionMessage.value = ''
  const epoch = dataGeneration
  try {
    const { data } = await api.post('/nutrition/analyze_batch', { limit: 8, scope: 'priority', force: false })
    if (epoch === dataGeneration) {
      if (Array.isArray(data?.items)) {
        const byId = new Map(data.items.map(card => [Number(card.item_id), card]))
        for (const item of records.items) {
          const hit = byId.get(Number(item.id))
          if (hit) item.nutrition = hit
        }
      }
      if (nutritionConfig.value && typeof data?.analyzed_total === 'number') {
        nutritionConfig.value.analyzed_count = data.analyzed_total
      }
      nutritionMessage.value = t.value.llmBatchDone
        .replace('{analyzed}', Number(data?.analyzed ?? 0))
        .replace('{cached}', Number(data?.cached ?? 0))
        .replace('{total}', Number(data?.analyzed_total ?? 0))
    }
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') {
      disconnect()
      connectionMessage.value = t.value.keyError
    } else if (epoch === dataGeneration) {
      nutritionMessage.value = t.value.failedOperation
    }
  } finally {
    nutritionBatchLoading.value = false
  }
}

async function analyzeItemNutrition(itemId, force = false) {
  if (!connected.value || !api || !itemId || drawerNutritionLoadingId.value) return
  drawerNutritionLoadingId.value = itemId
  const epoch = dataGeneration
  try {
    const { data } = await api.post(`/nutrition/analyze/${itemId}`, null, {
      params: force ? { force: true } : undefined,
    })
    if (epoch === dataGeneration && data?.nutrition) {
      const target = records.items.find(it => Number(it.id) === Number(itemId))
      if (target) target.nutrition = data.nutrition
      if (nutritionConfig.value && !data.cached) {
        nutritionConfig.value.analyzed_count = Number(nutritionConfig.value.analyzed_count || 0) + 1
      }
    }
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') {
      disconnect()
      connectionMessage.value = t.value.keyError
    }
  } finally {
    if (drawerNutritionLoadingId.value === itemId) drawerNutritionLoadingId.value = null
  }
}

async function updateItemCuration(patch) {
  if (!connected.value || !api || maintenance.value || !patch?.item_id) return
  const epoch = dataGeneration
  try {
    const { data } = await api.post('/curation/item', patch, {
      headers: { 'X-IDM-Confirm': 'update-curation' },
    })
    if (epoch === dataGeneration && data?.curation) {
      const target = records.items.find(it => Number(it.id) === Number(patch.item_id))
      if (target) target.curation = data.curation
      if (Array.isArray(rankedData.value?.items)) {
        const rankedTarget = rankedData.value.items.find(it => Number(it.id) === Number(patch.item_id))
        if (rankedTarget) rankedTarget.curation = data.curation
      }
      if (patch.custom_category !== undefined || patch.clear_custom_category || patch.starred !== undefined) {
        refreshMetabolism()
      }
    }
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') {
      disconnect()
      connectionMessage.value = t.value.keyError
    }
  }
}

async function loadPendingPairings() {
  if (!connected.value || maintenance.value || pairingsLoading.value) return
  pairingsLoading.value = true; connectionMessage.value = ''
  const epoch = dataGeneration
  try {
    const { data } = await api.get('/pair/pending')
    if (epoch === dataGeneration) pendingPairings.value = pendingPairingsList(data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.name !== 'AbortError') connectionMessage.value = t.value.failedOperation
  } finally {
    pairingsLoading.value = false
  }
}

async function resolvePairing(requestId, approve) {
  if (!connected.value || maintenance.value) return
  try {
    const route = approve ? `/pair/approve/${requestId}` : `/pair/reject/${requestId}`
    const confirmHeader = approve ? 'approve-pairing' : 'reject-pairing'
    await api.post(route, undefined, { headers: { 'X-IDM-Confirm': confirmHeader } })
    connectionMessage.value = approve ? t.value.pairApprovedMsg : t.value.pairRejectedMsg
    await loadPendingPairings()
  } catch {
    connectionMessage.value = t.value.failedOperation
  }
}

async function loadDrawerItemResonance(id) {
  if (!connected.value || maintenance.value || !id || drawerResonanceLoadingId.value) return
  if (drawerResonanceMap[id]) return
  drawerResonanceLoadingId.value = id
  const epoch = dataGeneration
  try {
    const { data } = await api.get(`/items/${id}/similar`, { params: { limit: 3 } })
    if (epoch === dataGeneration) drawerResonanceMap[id] = similarItemsList(data).items || []
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') {
      disconnect()
      connectionMessage.value = t.value.keyError
    }
  } finally {
    if (drawerResonanceLoadingId.value === id) drawerResonanceLoadingId.value = null
  }
}

async function loadSimilarRecords(id) {
  if (!connected.value || maintenance.value || !id || similarLoading.value) return
  similarLoading.value = true
  const epoch = dataGeneration
  try {
    const { data } = await api.get(`/items/${id}/similar`, { params: { limit: 5 } })
    if (epoch === dataGeneration) similarData.value = similarItemsList(data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.name !== 'AbortError') maintenanceMessage.value = t.value.failedOperation
  } finally {
    similarLoading.value = false
  }
}

async function runLiveSearchPreview() {
  if (disposed || !showSpotlight.value || !connected.value || maintenance.value || !api) return
  const query = filterDraft.q.trim()
  if (query.length < 2) return
  liveSearchController?.abort()
  const controller = new AbortController()
  liveSearchController = controller
  const epoch = dataGeneration
  try {
    const params = {
      q: query,
      mode: filterDraft.mode === 'snapshot' ? 'hybrid' : filterDraft.mode,
      limit: 20,
      include_curation: true,
    }
    if (filterDraft.source) params.source = filterDraft.source
    const { data } = await api.get('/items/search', { params, signal: controller.signal })
    if (!disposed && epoch === dataGeneration && liveSearchController === controller && !controller.signal.aborted) {
      rankedData.value = rankedSearchResults(data)
    }
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') {
      disconnect()
      connectionMessage.value = t.value.keyError
    }
  } finally {
    if (liveSearchController === controller) liveSearchController = undefined
  }
}

watch(
  [() => filterDraft.q, () => filterDraft.mode, () => filterDraft.source],
  ([rawQuery]) => {
    clearTimeout(liveSearchTimer)
    liveSearchController?.abort()
    liveSearchController = undefined
    if (!showSpotlight.value || !connected.value || maintenance.value) return
    const query = (rawQuery || '').trim()
    if (!query) {
      if (!hasActiveFilters.value) rankedData.value = null
      return
    }
    if (query.length >= 2) {
      liveSearchTimer = setTimeout(runLiveSearchPreview, 200)
    }
  }
)

async function applyRecordFilters() {
  if (!connected.value || maintenance.value) return
  clearTimeout(liveSearchTimer); liveSearchController?.abort(); liveSearchController = undefined
  const query = filterDraft.q.trim()
  deleteRecordId.value = ''; similarData.value = null
  if (filterDraft.mode !== 'snapshot' && query) {
    rankedLoading.value = true
    const epoch = dataGeneration
    try {
      const params = { q: query, mode: filterDraft.mode, limit: 20, include_curation: true }
      if (filterDraft.source) params.source = filterDraft.source
      const { data } = await api.get('/items/search', { params })
      if (epoch === dataGeneration) rankedData.value = rankedSearchResults(data)
    } catch (error) {
      if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
      else if (epoch === dataGeneration && error.name !== 'AbortError') recordsError.value = true
    } finally {
      rankedLoading.value = false
    }
    return
  }
  rankedData.value = null
  activeFilters.q = query
  activeFilters.source = filterDraft.source
  await fetchRecords(false, false)
}

async function clearRecordFilters() {
  if (!connected.value || maintenance.value) return
  clearTimeout(liveSearchTimer); liveSearchController?.abort(); liveSearchController = undefined
  filterDraft.q = ''; filterDraft.source = ''; filterDraft.mode = 'snapshot'
  activeFilters.q = ''; activeFilters.source = ''
  rankedData.value = null; similarData.value = null; deleteRecordId.value = ''
  await fetchRecords(false, false)
}

function buildItemsParams(append) {
  const params = { pagination: 'cursor', page_size: 50, include_attention: true, include_nutrition: true, include_curation: true }
  if (append) params.cursor = records.nextCursor
  if (activeFilters.q) params.q = activeFilters.q
  if (activeFilters.source) params.source = activeFilters.source
  return params
}

async function fetchRecords(append = false, background = false) {
  if (disposed || !connected.value || maintenance.value || (append && !records.hasMore)) return
  if (recordController) {
    if (background || !recordBackground) return
    recordController.abort()
  }
  recordsLoading.value = !background
  const controller = new AbortController()
  let epoch = dataGeneration
  recordController = controller; recordBackground = background
  const current = () => !disposed && epoch === dataGeneration && recordController === controller && !controller.signal.aborted
  try {
    let response, refreshed = false
    try {
      response = await api.get('/items', { params: buildItemsParams(append), signal: controller.signal })
    } catch (error) {
      if (!append || error.code !== 'items_snapshot_expired' || !current()) throw error
      dataGeneration++; epoch = dataGeneration; analysisController?.abort()
      Object.assign(records, emptyRecords()); recordsUpdatedAt.value = null
      deleteRecordId.value = ''; analysis.value = emptyAnalysis(); category.value = 'global'
      recordsRefreshed.value = false; refreshed = true; append = false
      response = await api.get('/items', { params: buildItemsParams(false), signal: controller.signal })
    }
    if (!current() || (background && (showSettings.value || showSpotlight.value || drawerOpen.value))) return
    const page = recordsPage(response.data)
    if (!append && page.page !== 1) throw new Error('Invalid first records page')
    Object.assign(records, append ? mergeRecordsPage(records, page) : page)
    if (!append) recordsRefreshed.value = refreshed
    if (!records.items.some(item => String(item.id) === deleteRecordId.value)) deleteRecordId.value = ''
    recordsUpdatedAt.value = Date.now()
    recordsError.value = false
  } catch (error) {
    if (current() && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (current() && error.name !== 'AbortError') recordsError.value = true
  } finally {
    if (recordController === controller) {
      recordController = undefined; recordBackground = false; recordsLoading.value = false
    }
  }
}

async function runAnalysis() {
  if (!connected.value || maintenance.value || analysis.value.status === 'loading') return
  analysis.value = emptyAnalysis('loading')
  category.value = 'global'
  const epoch = dataGeneration
  analysisController = new AbortController()
  const params = {
    days: analysisOptions.days,
    force: analysisOptions.cacheMode !== 'reuse',
  }
  if (analysisOptions.timezone === 'local') {
    params.tz_offset_minutes = -new Date().getTimezoneOffset()
  }
  try {
    const response = await api.get('/dashboard/visualization', { params, signal: analysisController.signal })
    if (epoch === dataGeneration) {
      analysis.value = analysisSnapshot(response.data)
      refreshMetabolism()
    }
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.code === 'analysis_snapshot_expired') analysis.value = emptyAnalysis('snapshot_expired')
    else if (epoch === dataGeneration && error.name !== 'AbortError') analysis.value = emptyAnalysis('request_error')
  }
}

const recordTags = computed(() => [
  ...new Set(records.items.flatMap(item => {
    const base = Array.isArray(item.tags) ? item.tags : []
    const refined = Array.isArray(item.nutrition?.refined_tags) ? item.nutrition.refined_tags : []
    return [...base, ...refined].filter(tag => typeof tag === 'string' && tag.trim())
  })),
].slice(0, 20))

let restoreBodyScroll
const anyOverlayOpen = computed(() => drawerOpen.value || showSettings.value || showSpotlight.value)
watch(anyOverlayOpen, open => {
  if (open) {
    if (restoreBodyScroll) return
    const body = document.body, overflow = body.style.overflow, padding = body.style.paddingRight
    const gutter = window.innerWidth - document.documentElement.clientWidth
    if (gutter > 0) body.style.paddingRight = `${parseFloat(getComputedStyle(body).paddingRight) + gutter}px`
    body.style.overflow = 'hidden'
    restoreBodyScroll = () => { body.style.overflow = overflow; body.style.paddingRight = padding }
  } else {
    restoreBodyScroll?.(); restoreBodyScroll = undefined
  }
})

async function openRecords(focusItemId = null, lens = 'all') {
  if (!connected.value || maintenance.value) return
  highlightedRecordId.value = focusItemId
  requestedDrawerLens.value = typeof lens === 'string' && lens ? lens : 'all'
  showSettings.value = false; showSpotlight.value = false; drawerOpen.value = true
  await nextTick()
  recordsDialog.value?.focus()
  fetchRecords()
}

function spotlightConstellationBridges() {
  constellationBridgeOnly.value = true
  graphRef.value?.scrollIntoView?.({ block: 'center', behavior: 'smooth' })
}

async function closeRecords() {
  drawerOpen.value = false
  highlightedRecordId.value = null
  requestedDrawerLens.value = 'all'
  await nextTick()
  recordsButton.value?.focus()
}

function onWindowKeydown(event) {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
    event.preventDefault()
    if (drawerOpen.value) drawerOpen.value = false
    showSettings.value = false
    showSpotlight.value = !showSpotlight.value
    return
  }
  if (event.key === 'Escape') {
    if (showSpotlight.value) {
      event.preventDefault()
      showSpotlight.value = false
    } else if (showSettings.value) {
      event.preventDefault()
      closeSettings()
    }
  }
}

function updateCharts() {
  if (disposed || !charts) return
  charts.resize()
  charts.render({
    analysis: analysis.value,
    category: category.value,
    settings,
    constellation: metabolismData.value?.constellation || null,
    bridgeOnly: constellationBridgeOnly.value,
    sentimentMode: sentimentViewMode.value,
    labels: {
      categoryName: categoryLabel,
      noData: t.value.noData,
      missingMetric: t.value.missingMetric,
      returnGlobal: t.value.returnGlobal,
      pieCenterSamples: t.value.pieCenterSamples,
      dwellTooltip: t.value.categoriesDwellTooltip,
      echoAlertLine: t.value.echoAlertLine,
      echoSeriesName: t.value.repetition,
      sent: [t.value.positive, t.value.neutral, t.value.negative],
      graphRoot: t.value.graphRoot,
    },
  })
}

watch([analysis, category, settings, metabolismData, constellationBridgeOnly, sentimentViewMode], () => nextTick(updateCharts), { deep: true })
const resize = () => charts?.resize()

onMounted(() => {
  charts = createCyberCharts(
    { pie: pieRef.value, graph: graphRef.value, repetition: repeatRef.value, sentiment: sentimentRef.value },
    key => { category.value = key },
    starId => { openRecords(starId) }
  )
  updateCharts()
  window.addEventListener('resize', resize)
  window.addEventListener('keydown', onWindowKeydown)

  const rawHash = window.location.hash || ''
  if (rawHash.startsWith('#idm-bootstrap=')) {
    const bootstrapCode = decodeURIComponent(rawHash.slice('#idm-bootstrap='.length)).trim()
    window.history.replaceState(null, '', window.location.pathname + window.location.search)
    if (api && bootstrapCode) {
      pairing.value = true
      api.exchangeDesktopBootstrap(bootstrapCode)
        .then(async () => {
          connected.value = true; serviceOnline.value = true
          await fetchRecords()
          refreshMetabolism()
          loadNutritionConfig()
          if (runtimeDemoSandbox) {
            runAnalysis()
          }
        })
        .catch(() => { probeHealth() })
        .finally(() => { pairing.value = false })
    } else {
      probeHealth()
    }
  } else {
    probeHealth()
  }
  timer = setInterval(() => {
    if (!drawerOpen.value && !showSettings.value && !showSpotlight.value) fetchRecords(false, true)
  }, 30000)
})

onUnmounted(() => {
  disposed = true
  restoreBodyScroll?.(); restoreBodyScroll = undefined
  api?.disconnect()
  clearInterval(timer)
  clearTimeout(liveSearchTimer)
  liveSearchController?.abort()
  recordController?.abort()
  analysisController?.abort()
  metabolismController?.abort()
  restoreBodyScroll?.()
  window.removeEventListener('resize', resize)
  window.removeEventListener('keydown', onWindowKeydown)
  charts?.dispose()
})
</script>

<style scoped>
.spatial-stage {
  position: relative;
  z-index: 2;
  max-width: 1360px;
  margin: 0 auto;
  padding: 8px 28px 48px;
  display: flex;
  flex-direction: column;
  gap: 22px;
  transition: filter 0.3s var(--spring-out), opacity 0.3s var(--spring-out);
}
.spatial-stage.is-curtain-blurred {
  filter: blur(9px) saturate(110%);
  pointer-events: none;
  user-select: none;
}

/* Open Architectural Navigation Bar (no box-in-box pill container) */
.spatial-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 16px 2px 14px;
  border-bottom: 1px solid var(--hairline);
}

.brand-cluster {
  display: flex;
  align-items: center;
  gap: 13px;
}

.prism-emblem {
  width: 32px;
  height: 32px;
  border-radius: 10px;
  background: linear-gradient(135deg, color-mix(in srgb, var(--emblem-accent) 34%, transparent), rgba(129, 140, 248, 0.2));
  border: 1px solid color-mix(in srgb, var(--emblem-accent) 45%, var(--hairline-strong));
  display: flex;
  align-items: center;
  justify-content: center;
}
.prism-core {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--emblem-accent);
  box-shadow: 0 0 10px var(--emblem-accent);
}

.brand-titles {
  display: flex;
  align-items: baseline;
  gap: 12px;
  flex-wrap: wrap;
}
.spatial-title {
  margin: 0;
  font-size: 1.06rem;
  font-weight: 660;
  letter-spacing: -0.022em;
  color: var(--text-primary);
}
.brand-sub {
  font-size: 0.78rem;
  color: var(--text-tertiary);
}

.topbar-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.apple-nav-search-btn {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border-radius: 999px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.82rem;
  font-weight: 500;
  cursor: pointer;
  transition: color 0.18s ease, background-color 0.18s ease, border-color 0.18s ease;
}
.apple-nav-search-btn:hover {
  color: var(--text-primary);
  background: var(--glass-bg-subtle);
  border-color: var(--hairline);
}
.nav-search-shortcut {
  font-size: 0.72rem;
  color: var(--text-tertiary);
  opacity: 0.75;
}
.filter-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--primary-color);
}

.connection-capsule {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 540;
  color: var(--text-tertiary);
}
.connection-capsule.is-live {
  color: var(--text-secondary);
}
.live-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #64748b;
}
.connection-capsule.is-live .live-dot {
  background: #10b981;
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.75);
}

.demo-sandbox-capsule {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  color: #f59e0b;
  background: rgba(245, 158, 11, 0.11);
  border: 1px solid rgba(245, 158, 11, 0.3);
}
.light-mode .demo-sandbox-capsule {
  color: #b45309;
  background: rgba(245, 158, 11, 0.12);
  border-color: rgba(217, 119, 6, 0.28);
}
.demo-sandbox-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 6px rgba(245, 158, 11, 0.65);
}

.icon-pill-btn {
  width: 34px;
  height: 34px;
  padding: 0;
}

/* Unified Monumental Observatory Hero Stage */
.hero-bento {
  padding: 26px 30px 28px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.hero-top-row {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 20px;
  flex-wrap: wrap;
}

.hero-headline-group {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-width: 72ch;
}

.eyebrow-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.exp-pill {
  font-size: 0.73rem;
  font-weight: 580;
  padding: 2px 9px;
  border-radius: 999px;
  color: var(--primary-color);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
  border: 1px solid color-mix(in srgb, var(--primary-color) 30%, transparent);
}
.eyebrow-label {
  font-size: 0.96rem;
  font-weight: 650;
  letter-spacing: -0.015em;
  color: var(--text-primary);
}
.archive-count-inline {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  padding-left: 10px;
  border-left: 1px solid var(--hairline-strong);
  font-size: 0.84rem;
  color: var(--text-tertiary);
}
.archive-count-inline strong {
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--text-primary);
}
.reset-cat-chip {
  font: inherit;
  font-size: 0.76rem;
  padding: 2px 10px;
  border-radius: 999px;
  border: 1px solid color-mix(in srgb, var(--primary-color) 42%, transparent);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
  color: var(--primary-color);
  cursor: pointer;
}

.hero-actions {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
}

.provenance-btn.active {
  border-color: var(--primary-color);
  color: var(--text-primary);
}

.spin-anim {
  animation: spin 0.9s linear infinite;
}
@keyframes spin {
  to { transform: rotate(360deg); }
}

.status-primary {
  margin: 0;
  font-size: 0.86rem;
  color: var(--text-secondary);
  line-height: 1.55;
}
.snapshot-micro {
  margin-left: auto;
  font-size: 0.75rem;
  color: var(--text-tertiary);
}
.inline-error {
  margin: 0;
  font-size: 0.82rem;
  color: #f43f5e;
}

.telemetry-strip {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}
.telemetry-chip {
  font-size: 0.76rem;
  font-weight: 530;
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  color: var(--text-secondary);
}
.accent-chip {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 35%, var(--hairline));
}

.provenance-drawer {
  padding: 12px 15px;
  border-left: 2px solid var(--primary-color);
  background: var(--glass-bg-subtle);
  border-radius: 0 10px 10px 0;
  font-size: 0.79rem;
  color: var(--text-tertiary);
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.provenance-drawer p {
  margin: 0;
  line-height: 1.55;
}

/* Asymmetric 12-Column Analytics Grid */
.bento-grid {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: 18px;
}
.bento-span-5 {
  grid-column: span 5;
}
.bento-span-7 {
  grid-column: span 7;
}
.bento-span-6 {
  grid-column: span 6;
}

.bento-card {
  padding: 20px 24px;
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.interactive-card {
  cursor: pointer;
}

.bento-card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 10px;
}
.bento-card-head h2 {
  margin: 0;
  font-size: 0.96rem;
  font-weight: 630;
  letter-spacing: -0.015em;
  color: var(--text-primary);
}
.card-subtitle {
  margin: 3px 0 0;
  font-size: 0.76rem;
  color: var(--text-tertiary);
}
.card-pill {
  font-size: 0.72rem;
  padding: 2px 9px;
  border-radius: 999px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  color: var(--text-tertiary);
  white-space: nowrap;
}
.accent-pill {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 36%, transparent);
}
.clickable-card-pill {
  font-family: inherit;
  cursor: pointer;
  transition: background-color 0.18s ease, border-color 0.18s ease;
}
.clickable-card-pill:hover {
  background: color-mix(in srgb, var(--primary-color) 14%, transparent);
  border-color: var(--primary-color);
}
.card-pill.tone-emerald {
  color: #10b981;
  border-color: rgba(16, 185, 129, 0.34);
  background: rgba(16, 185, 129, 0.08);
}
.card-pill.tone-cyan {
  color: #38bdf8;
  border-color: rgba(56, 189, 248, 0.34);
  background: rgba(56, 189, 248, 0.08);
}
.card-pill.tone-amber {
  color: #f59e0b;
  border-color: rgba(245, 158, 11, 0.36);
  background: rgba(245, 158, 11, 0.08);
}
.sentiment-mini-spectrum {
  width: 96px;
  height: 6px;
  margin-top: 4px;
  border-radius: 999px;
  overflow: hidden;
  display: flex;
  gap: 1.5px;
  background: var(--glass-bg-subtle);
  flex-shrink: 0;
}
.sent-seg {
  height: 100%;
  transition: width 0.35s var(--spring-out);
}
.sent-seg.pos { background: #10b981; }
.sent-seg.neu { background: #94a3b8; }
.sent-seg.neg { background: #f59e0b; }

.chart-container {
  width: 100%;
  height: 300px;
}
.chart-container.pie-with-matrix {
  height: 224px;
}
.chart-container.chart-with-footer {
  height: 268px;
}

.card-head-tools {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

.bridge-lens-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: var(--text-secondary);
}
.bridge-spark {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--primary-color);
  opacity: 0.72;
}
.bridge-lens-btn.is-active {
  color: var(--primary-color);
  border-color: var(--primary-color);
  background: color-mix(in srgb, var(--primary-color) 14%, transparent);
}
.bridge-lens-btn.is-active .bridge-spark {
  opacity: 1;
  box-shadow: 0 0 8px var(--primary-color);
}

.mini-seg-switch {
  display: inline-flex;
  padding: 2px;
  border-radius: 999px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
}
.mini-seg-btn {
  font: inherit;
  font-size: 0.7rem;
  font-weight: 560;
  padding: 2px 8px;
  border: none;
  border-radius: 999px;
  background: transparent;
  color: var(--text-tertiary);
  cursor: pointer;
  transition: color 0.16s ease, background-color 0.16s ease;
}
.mini-seg-btn.active {
  background: color-mix(in srgb, var(--primary-color) 15%, var(--glass-bg-elevated, rgba(255,255,255,0.08)));
  color: var(--text-primary);
}

.topic-pill-matrix {
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px solid var(--hairline);
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.topic-chip-btn {
  font: inherit;
  font-size: 0.72rem;
  font-variant-numeric: tabular-nums;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8.5px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  color: var(--text-secondary);
  cursor: pointer;
  transition: border-color 0.16s ease, background-color 0.16s ease, opacity 0.16s ease;
}
.topic-chip-btn:hover {
  border-color: color-mix(in srgb, var(--topic-hue) 55%, var(--hairline));
  color: var(--text-primary);
}
.topic-chip-btn.active {
  border-color: var(--topic-hue);
  background: color-mix(in srgb, var(--topic-hue) 13%, transparent);
  color: var(--text-primary);
}
.topic-chip-btn.dimmed {
  opacity: 0.52;
}
.topic-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--topic-hue);
  flex-shrink: 0;
}
.topic-pct {
  font-weight: 640;
  color: var(--text-primary);
}
.topic-dwell {
  font-size: 0.68rem;
  padding-left: 4px;
  border-left: 1px solid var(--hairline);
  color: var(--text-tertiary);
}
.topic-dwell.is-heavy {
  color: #10b981;
  font-weight: 600;
}

.card-micro-footer {
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px solid var(--hairline);
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 0.72rem;
  font-variant-numeric: tabular-nums;
  color: var(--text-tertiary);
}
.micro-key-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.key-circle {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--text-tertiary);
  opacity: 0.65;
}
.key-dash {
  display: inline-block;
  width: 14px;
  height: 0;
  border-top: 1.8px dashed var(--primary-color);
}
.micro-stat {
  font-weight: 560;
  color: var(--text-secondary);
}
.emerald-stat {
  color: #10b981;
}
.micro-key-hint {
  margin-left: auto;
  color: var(--text-tertiary);
}

@media (max-width: 960px) {
  .spatial-stage {
    padding: 8px 16px 32px;
  }
  .spatial-topbar {
    flex-wrap: wrap;
  }
  .bento-span-5,
  .bento-span-7,
  .bento-span-6 {
    grid-column: span 12;
  }
}
</style>
