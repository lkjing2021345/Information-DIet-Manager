<template>
  <transition name="fade">
    <div class="drawer-overlay" v-if="open" @click="$emit('close')"></div>
  </transition>
  <transition name="slide">
    <aside
      ref="dialogRef"
      class="drawer-panel liquid-glass"
      :class="{ 'is-gallery-wide': isGalleryWide }"
      v-if="open"
      :style="{ borderLeftColor: themeColor }"
      role="dialog"
      aria-modal="true"
      aria-labelledby="drawer-title"
      tabindex="-1"
      @keydown="onKeydown"
    >
      <!-- Header: Title, Cumulative Dwell Telemetry, Gallery Width Switch & Close -->
      <div class="drawer-header">
        <div class="drawer-title-cluster">
          <h3 id="drawer-title">{{ hasActiveFilters ? `${t.records}（${t.filteredShort}）` : t.records }}</h3>
          <p v-if="records.total !== null" class="drawer-sub">
            <span>{{ t.loaded.replace('{n}', visibleItems.length).replace('{total}', records.total) }}</span>
            <span v-if="totalLoadedDwellLabel" class="dwell-sum-dot">· {{ t.drawerDwellSum.replace('{dur}', totalLoadedDwellLabel) }}</span>
          </p>
        </div>

        <div class="drawer-head-actions">
          <!-- Placed FIRST in DOM so Tab from dialog focuses drawer-close first (a11y & E2E contract); visual order right via CSS -->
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

          <button
            v-if="records.items.length > 1"
            type="button"
            class="glass-pill-btn gallery-toggle-btn"
            :class="{ active: isGalleryWide }"
            @click="isGalleryWide = !isGalleryWide"
            data-testid="drawer-gallery-toggle"
          >
            <svg viewBox="0 0 24 24" width="13" height="13" stroke="currentColor" stroke-width="1.8" fill="none">
              <rect x="3" y="4" width="7.5" height="16" rx="1.5" />
              <rect x="13.5" y="4" width="7.5" height="16" rx="1.5" />
            </svg>
            <span>{{ isGalleryWide ? t.drawerGalleryCollapse : t.drawerGalleryExpand }}</span>
          </button>
        </div>
      </div>

      <p v-if="recordsError" class="drawer-alert" role="alert">{{ t.recordsError }}</p>

      <div class="drawer-loading" v-if="recordsLoading && !records.items.length">
        <div class="orbital-spinner"></div>
        <p>{{ t.loading }}</p>
      </div>

      <div class="drawer-content" v-else-if="records.items.length">
        <!-- 1. Cognitive Digestion Spectrum Bar + 5-Lens Interactive Switcher -->
        <div class="digestion-cockpit">
          <div v-if="hasMeasuredDwell" class="digestion-spectrum-bar" aria-hidden="true">
            <span v-if="tierPercents.deep > 0" class="spec-seg deep" :style="{ width: `${tierPercents.deep}%` }"></span>
            <span v-if="tierPercents.steady > 0" class="spec-seg steady" :style="{ width: `${tierPercents.steady}%` }"></span>
            <span v-if="tierPercents.skim > 0" class="spec-seg skim" :style="{ width: `${tierPercents.skim}%` }"></span>
          </div>

          <div class="lens-track" role="tablist" aria-label="Digestion lens">
            <button
              v-for="lens in lensOptions"
              :key="lens.id"
              type="button"
              role="tab"
              class="lens-pill"
              :class="{ active: activeLens === lens.id }"
              :aria-selected="activeLens === lens.id"
              :data-testid="`drawer-lens-${lens.id}`"
              @click="activeLens = lens.id"
            >
              <span v-if="lens.dot" class="lens-dot" :style="{ background: lens.dot }"></span>
              <span>{{ lens.label }}</span>
              <span class="lens-count">{{ lens.count }}</span>
            </button>
          </div>
        </div>

        <!-- 2. Multi-Select Magnetic Tag Prism -->
        <div class="drawer-section" v-if="tagStats.length">
          <div class="section-head-row">
            <h4 class="section-title">{{ t.kwTitle }}</h4>
            <button
              v-if="selectedTags.length"
              type="button"
              class="tag-reset-btn"
              @click="selectedTags = []"
              data-testid="drawer-clear-tags"
            >
              {{ t.tagsSelectedReset.replace('{n}', selectedTags.length) }}
            </button>
          </div>

          <div class="tags-container">
            <button
              type="button"
              class="cyber-tag"
              v-for="entry in displayedTags"
              :key="entry.name"
              :class="{ 'is-selected': selectedTags.includes(entry.name) }"
              :aria-pressed="selectedTags.includes(entry.name)"
              :style="tagStyle(entry.name)"
              @click="toggleTag(entry.name)"
            >
              <span class="tag-label-text">#{{ entry.name }}</span>
              <span v-if="entry.count > 1" class="tag-freq">{{ entry.count }}</span>
            </button>

            <button
              v-if="tagStats.length > 12"
              type="button"
              class="tag-more-btn"
              @click="showAllTags = !showAllTags"
            >
              {{ showAllTags ? t.tagsCollapse : t.tagsExpandMore.replace('{n}', tagStats.length - 12) }}
            </button>
          </div>
        </div>

        <!-- 3. Nutrition-Weighted Stream / Dual-Column Knowledge Gallery -->
        <div class="drawer-section timeline-section">
          <p v-if="!visibleItems.length" class="lens-empty-state">{{ t.lensEmptyHint }}</p>

          <ul
            v-else
            class="spatial-timeline"
            :class="{ 'gallery-grid': isGalleryWide }"
          >
            <template v-for="(item, idx) in visibleItems" :key="item.id">
              <!-- Subtle Date Chapter Divider in Single-Column Stream -->
              <li
                v-if="!isGalleryWide && shouldShowDateHeader(item, idx)"
                class="chapter-divider"
                aria-hidden="true"
              >
                <span class="chapter-date">{{ dateChapterLabel(item.ts) }}</span>
                <span class="chapter-line"></span>
              </li>

              <li
                class="stream-item"
                :class="[
                  `tier-${digestionTier(item)}`,
                  {
                    'is-highlighted': highlightedId && Number(item.id) === Number(highlightedId),
                    'is-skim-expanded': expandedSkims[item.id],
                    'is-starred-card': Boolean(item.curation?.starred),
                  },
                ]"
                :data-record-id="item.id"
                data-testid="record-row"
              >
                <div v-if="!isGalleryWide" class="timeline-dot" :class="`dot-${digestionTier(item)}`"></div>

                <div class="timeline-card" @click="onCardBodyClick(item, $event)">
                  <!-- Top Meta Row + Curation & 256-D Resonance Triggers (placed BEFORE <a class='title'> to preserve Shift+Tab focus contract) -->
                  <div class="timeline-meta">
                    <div class="meta-left">
                      <time class="time">{{ formatShortTime(item.ts) }}</time>
                      <span v-if="hostnameOf(item.url)" class="domain-chip">{{ hostnameOf(item.url) }}</span>
                      <span v-if="tierBadgeText(item)" class="tier-pill" :class="`pill-${digestionTier(item)}`">
                        {{ tierBadgeText(item) }}
                      </span>
                      <span
                        v-if="curatedCategoryLabel(item)"
                        class="curated-cat-chip"
                        data-testid="curated-cat-badge"
                      >{{ curatedCategoryLabel(item) }}</span>
                    </div>

                    <div class="meta-right">
                      <span v-if="compactTelemetry(item)" class="telemetry-readout">{{ compactTelemetry(item) }}</span>
                      <button
                        v-if="digestionTier(item) === 'continue'"
                        type="button"
                        class="mark-digested-btn"
                        data-testid="mark-digested-btn"
                        @click.stop="$emit('curate-item', { item_id: item.id, digestion_override: 'deep' })"
                      >{{ t.markDigestedBtn }}</button>
                      <button
                        v-if="digestionTier(item) !== 'skim' && (item.nutrition || nutritionEnabled)"
                        type="button"
                        class="nutrition-spark-btn"
                        :class="[
                          nutritionQualityClass(item.nutrition),
                          { active: expandedNutritionId === item.id },
                        ]"
                        @click.stop="onNutritionButtonClick(item)"
                        :title="t.nutriCardTitle"
                        data-testid="nutrition-trigger"
                      >
                        <span class="nutri-dot"></span>
                        <span>{{ nutritionButtonLabel(item) }}</span>
                      </button>
                      <button
                        type="button"
                        class="resonance-spark-btn"
                        :class="{ active: expandedResonanceId === item.id }"
                        @click.stop="toggleResonance(item.id)"
                        :title="t.resonanceTitle"
                      >
                        <svg viewBox="0 0 24 24" width="11" height="11" stroke="currentColor" stroke-width="2" fill="none">
                          <circle cx="6" cy="12" r="2.2" />
                          <circle cx="18" cy="6" r="2.2" />
                          <circle cx="18" cy="18" r="2.2" />
                          <path d="M8 11l8-4M8 13l8 4" />
                        </svg>
                        <span>{{ resonanceLoadingId === item.id ? t.resonanceLoading : t.resonanceBtn }}</span>
                      </button>
                      <button
                        v-if="digestionTier(item) !== 'skim' || expandedSkims[item.id] || expandedCurationId === item.id"
                        type="button"
                        class="curate-spark-btn"
                        :class="{ active: expandedCurationId === item.id || hasManualCuration(item) }"
                        :title="t.curateBtn"
                        data-testid="curate-item-toggle"
                        @click.stop="toggleCurationPanel(item)"
                      >{{ t.curateBtn }}</button>
                      <button
                        type="button"
                        class="star-gem-btn"
                        :class="{ 'is-starred': Boolean(item.curation?.starred) }"
                        :aria-pressed="Boolean(item.curation?.starred)"
                        :title="item.curation?.starred ? t.unstarBtnTitle : t.starBtnTitle"
                        data-testid="star-item-btn"
                        @click.stop="$emit('curate-item', { item_id: item.id, starred: !item.curation?.starred })"
                      >{{ item.curation?.starred ? '★' : '☆' }}</button>
                    </div>
                  </div>

                  <!-- Main Canonical Record Link -->
                  <a
                    v-if="safeUrl(item.url)"
                    :href="safeUrl(item.url)"
                    target="_blank"
                    rel="noopener noreferrer"
                    class="title"
                  >{{ item.title || t.untitled }}</a>
                  <span v-else class="title">{{ item.title || t.untitled }}</span>

                  <p
                    v-if="excerptOf(item) && (digestionTier(item) !== 'skim' || expandedSkims[item.id] || isGalleryWide)"
                    class="record-excerpt"
                  >{{ excerptOf(item) }}</p>

                  <!-- Inline Item Tags -->
                  <div v-if="itemTags(item).length && digestionTier(item) !== 'skim'" class="card-inline-tags">
                    <span
                      v-for="tg in itemTags(item).slice(0, 5)"
                      :key="tg"
                      class="mini-item-tag"
                      :class="{ matched: selectedTags.includes(tg) }"
                    >#{{ tg }}</span>
                  </div>

                  <!-- Inline Human Taste Curation Panel (tabindex=-1 preserves Shift+Tab focus-trap contract) -->
                  <div
                    v-if="expandedCurationId === item.id"
                    class="inline-curation-card"
                    data-testid="curation-panel"
                    @click.stop
                  >
                    <div class="curation-head-row">
                      <span class="curation-label">{{ t.curateCatLabel }}</span>
                      <button
                        v-if="digestionTier(item) === 'continue'"
                        type="button"
                        tabindex="-1"
                        class="curation-digest-action"
                        data-testid="dismiss-continue-btn"
                        @click.stop="$emit('curate-item', { item_id: item.id, digestion_override: 'dismissed' })"
                      >{{ t.dismissContinueBtn }}</button>
                      <button
                        v-else-if="item.curation?.digestion_override"
                        type="button"
                        tabindex="-1"
                        class="curation-digest-action"
                        data-testid="reset-digestion-btn"
                        @click.stop="$emit('curate-item', { item_id: item.id, clear_digestion_override: true })"
                      >{{ t.resetDigestionBtn }}</button>
                    </div>
                    <div class="curation-cat-pills">
                      <button
                        type="button"
                        tabindex="-1"
                        class="curation-cat-pill"
                        :class="{ active: !item.curation?.custom_category }"
                        data-testid="curate-cat-auto"
                        @click.stop="$emit('curate-item', { item_id: item.id, clear_custom_category: true })"
                      >{{ t.curateCatAuto }}</button>
                      <button
                        v-for="catKey in CANONICAL_CURATION_CATEGORIES"
                        :key="catKey"
                        type="button"
                        tabindex="-1"
                        class="curation-cat-pill"
                        :class="{ active: item.curation?.custom_category === catKey }"
                        :data-testid="`curate-cat-${catKey}`"
                        @click.stop="$emit('curate-item', { item_id: item.id, custom_category: catKey })"
                      >{{ t.curateCategories?.[catKey] || catKey }}</button>
                    </div>
                    <div class="curation-tags-row">
                      <input
                        v-model="curationTagsDraft"
                        type="text"
                        tabindex="-1"
                        class="curation-tags-input"
                        :placeholder="t.curateTagsPlaceholder"
                        data-testid="curate-tags-input"
                        @keydown.enter.prevent="submitCustomTags(item)"
                      />
                      <button
                        type="button"
                        tabindex="-1"
                        class="curation-tags-save"
                        data-testid="curate-tags-save"
                        @click.stop="submitCustomTags(item)"
                      >{{ t.curateSaveTags }}</button>
                    </div>
                  </div>

                  <!-- Inline Information Nutrition Facts Label (tabindex=-1 preserves Shift+Tab focus-trap contract) -->
                  <div
                    v-if="expandedNutritionId === item.id && item.nutrition"
                    class="inline-nutrition-card"
                    data-testid="nutrition-facts-card"
                    @click.stop
                  >
                    <div class="nutri-card-head">
                      <div class="nutri-title-group">
                        <strong class="nutri-heading">{{ t.nutriCardTitle }}</strong>
                        <span class="nutri-exp-pill">{{ t.nutriExpBadge }} · {{ item.nutrition.model }}</span>
                      </div>
                      <div class="nutri-head-right">
                        <span class="nutri-sodium-pill" :class="sodiumToneClass(item.nutrition.sodium_level)">
                          {{ t.nutriSodiumLabel }} {{ item.nutrition.sodium_level }}/100
                        </span>
                        <button
                          v-if="nutritionEnabled"
                          type="button"
                          tabindex="-1"
                          class="nutri-refresh-btn"
                          :disabled="nutritionLoadingId === item.id"
                          @click.stop="$emit('analyze-nutrition', item.id, true)"
                        >{{ nutritionLoadingId === item.id ? t.nutriTriggerLoading : t.nutriReanalyzeBtn }}</button>
                      </div>
                    </div>
                    <p class="nutri-row">
                      <span class="nutri-k">{{ t.nutriEssenceLabel }}</span>
                      <span class="nutri-v">{{ item.nutrition.one_line_essence }}</span>
                    </p>
                    <p v-if="item.nutrition.digestion_tip" class="nutri-row">
                      <span class="nutri-k">{{ t.nutriTipLabel }}</span>
                      <span class="nutri-v is-tip">{{ item.nutrition.digestion_tip }}</span>
                    </p>
                  </div>

                  <!-- Inline 256-D Resonance Unfold Drawer (placed naturally below title/excerpt; tabindex=-1 preserves focus-trap contract) -->
                  <div v-if="expandedResonanceId === item.id" class="inline-resonance-drawer" @click.stop>
                    <div class="resonance-head">{{ t.resonanceTitle }}</div>
                    <p v-if="resonanceLoadingId === item.id" class="resonance-empty">{{ t.loading }}</p>
                    <p v-else-if="!resonanceMap[item.id]?.length" class="resonance-empty">{{ t.noSimilar }}</p>
                    <div v-else class="resonance-list">
                      <button
                        v-for="sim in resonanceMap[item.id]"
                        :key="sim.id"
                        type="button"
                        tabindex="-1"
                        class="resonance-hit-btn"
                        @click="openExternalUrl(sim.url)"
                      >
                        <span class="res-arrow">→</span>
                        <span class="res-title">{{ sim.title || t.untitled }}</span>
                        <span class="res-score">{{ sim.similarity_score != null ? `${Math.round(sim.similarity_score * 100)}%` : '—' }}</span>
                      </button>
                    </div>
                  </div>

                  <!-- 2px Optical Scroll & Dwell Completion Energy Bar -->
                  <div v-if="energyBarWidth(item) > 0" class="energy-bar-track" aria-hidden="true">
                    <span
                      class="energy-bar-fill"
                      :class="`fill-${digestionTier(item)}`"
                      :style="{ width: `${energyBarWidth(item)}%` }"
                    ></span>
                  </div>
                </div>
              </li>
            </template>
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
import { ref, reactive, computed, watch, nextTick } from 'vue'
import { safeHttpUrl, formatDwellDuration, isMediaConsumptionUrl, classifyDigestionTier } from '../dashboard-data.js'

const props = defineProps({
  open: { type: Boolean, default: false },
  records: { type: Object, required: true },
  recordsLoading: { type: Boolean, default: false },
  recordsError: { type: Boolean, default: false },
  hasActiveFilters: { type: Boolean, default: false },
  tags: { type: Array, default: () => [] },
  themeColor: { type: String, default: '#38bdf8' },
  highlightedId: { type: [Number, String], default: null },
  initialLens: { type: String, default: 'all' },
  resonanceMap: { type: Object, default: () => ({}) },
  resonanceLoadingId: { type: [Number, String], default: null },
  nutritionEnabled: { type: Boolean, default: false },
  nutritionLoadingId: { type: [Number, String], default: null },
  lang: { type: String, default: 'zh' },
  t: { type: Object, required: true },
})

const emit = defineEmits(['close', 'load-more', 'find-resonance', 'analyze-nutrition', 'curate-item'])
const dialogRef = ref(null)

const CANONICAL_CURATION_CATEGORIES = ['Learning', 'Entertainment', 'News', 'Social', 'Tools', 'Shopping', 'Other']

const isGalleryWide = ref(false)
const activeLens = ref('all')
const selectedTags = ref([])
const showAllTags = ref(false)
const expandedResonanceId = ref(null)
const expandedNutritionId = ref(null)
const expandedCurationId = ref(null)
const curationTagsDraft = ref('')
const expandedSkims = reactive({})

defineExpose({
  focus() {
    dialogRef.value?.focus()
  },
})

watch(
  () => props.open,
  async isOpen => {
    if (isOpen) {
      activeLens.value = props.initialLens || 'all'
      selectedTags.value = []
      showAllTags.value = false
      expandedResonanceId.value = null
      expandedCurationId.value = null
      curationTagsDraft.value = ''
      isGalleryWide.value = false
      await nextTick()
      scrollToHighlighted()
    }
  }
)

watch(
  () => props.initialLens,
  lens => {
    if (props.open && lens) activeLens.value = lens
  }
)

watch(
  () => [props.highlightedId, props.records.items.length],
  async () => {
    if (props.open && props.highlightedId) {
      await nextTick()
      scrollToHighlighted()
    }
  }
)

function scrollToHighlighted() {
  if (!props.highlightedId || !dialogRef.value) return
  const el = dialogRef.value.querySelector(`[data-record-id="${props.highlightedId}"]`)
  el?.scrollIntoView?.({ block: 'center', behavior: 'smooth' })
}

const safeUrl = url => safeHttpUrl(url)
const formatDwell = ms => formatDwellDuration(ms)

function openExternalUrl(url) {
  const safe = safeUrl(url)
  if (safe) window.open(safe, '_blank', 'noopener,noreferrer')
}

function itemTags(item) {
  const curated = Array.isArray(item?.curation?.custom_tags) ? item.curation.custom_tags : []
  const base = Array.isArray(item?.tags) ? item.tags : []
  const refined = Array.isArray(item?.nutrition?.refined_tags) ? item.nutrition.refined_tags : []
  const out = []
  const seen = new Set()
  for (const raw of [...curated, ...base, ...refined]) {
    if (typeof raw !== 'string') continue
    const clean = raw.trim()
    if (!clean) continue
    const key = clean.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    out.push(clean)
  }
  return out
}

function curatedCategoryLabel(item) {
  const cat = item?.curation?.custom_category
  if (!cat) return ''
  return props.t.curateCategories?.[cat] || cat
}

function hasManualCuration(item) {
  const c = item?.curation
  if (!c) return false
  return Boolean(c.custom_category || c.digestion_override || (Array.isArray(c.custom_tags) && c.custom_tags.length))
}

function toggleCurationPanel(item) {
  if (expandedCurationId.value === item.id) {
    expandedCurationId.value = null
    curationTagsDraft.value = ''
    return
  }
  expandedCurationId.value = item.id
  const existing = Array.isArray(item?.curation?.custom_tags) ? item.curation.custom_tags : []
  curationTagsDraft.value = existing.join(', ')
}

function submitCustomTags(item) {
  const parsed = curationTagsDraft.value
    .split(/[,，\s#]+/)
    .map(s => s.trim())
    .filter(Boolean)
    .slice(0, 8)
  emit('curate-item', { item_id: item.id, custom_tags: parsed })
}

function nutritionQualityClass(nutrition) {
  if (!nutrition) return 'is-unanalyzed'
  if (nutrition.diet_quality === 'whole_food') return 'is-whole'
  if (nutrition.diet_quality === 'high_sodium') return 'is-sodium'
  return 'is-snack'
}

function nutritionButtonLabel(item) {
  if (props.nutritionLoadingId === item.id) return props.t.nutriTriggerLoading
  const q = item?.nutrition?.diet_quality
  if (q === 'whole_food') return props.t.nutriWholeFood
  if (q === 'high_sodium') return props.t.nutriHighSodium
  if (q === 'light_snack') return props.t.nutriLightSnack
  return props.t.nutriTriggerBtn
}

function sodiumToneClass(level) {
  const v = Number(level || 0)
  if (v >= 60) return 'sodium-high'
  if (v <= 25) return 'sodium-low'
  return 'sodium-mid'
}

function onNutritionButtonClick(item) {
  if (item.nutrition) {
    expandedNutritionId.value = expandedNutritionId.value === item.id ? null : item.id
    return
  }
  expandedNutritionId.value = item.id
  emit('analyze-nutrition', item.id, false)
}

function dwellMsOf(item) {
  return Number(item?.attention?.total_dwell_ms || 0)
}

function scrollPctOf(item) {
  const v = item?.attention?.max_scroll_pct
  return typeof v === 'number' && Number.isFinite(v) ? v : 0
}

function visitsOf(item) {
  return Number(item?.attention?.visit_count || 0)
}

function digestionTier(item) {
  return classifyDigestionTier({
    url: item?.url || '',
    dwellMs: dwellMsOf(item),
    scrollPct: scrollPctOf(item),
    digestionOverride: item?.curation?.digestion_override || null,
  })
}

function tierBadgeText(item) {
  const tier = digestionTier(item)
  if (tier === 'continue') return props.t.tierContinueTag.replace('{pct}', Math.round(scrollPctOf(item)))
  if (tier === 'deep' && isMediaConsumptionUrl(item?.url)) return props.t.tierMediaDeepTag || props.t.tierDeepTag
  return ''
}

function energyBarWidth(item) {
  if (isMediaConsumptionUrl(item?.url)) {
    const ms = dwellMsOf(item)
    if (ms >= 120_000) return 100
    if (ms > 0) return Math.min(85, Math.max(15, Math.round((ms / 120_000) * 100)))
    return 0
  }
  return Math.min(100, scrollPctOf(item))
}

function compactTelemetry(item) {
  const parts = []
  const dwell = formatDwell(dwellMsOf(item))
  const scroll = scrollPctOf(item)
  const visits = visitsOf(item)
  const media = isMediaConsumptionUrl(item?.url)
  if (dwell) parts.push(dwell)
  if (scroll > 0 && (!media || scroll >= 80)) parts.push(`${Math.round(scroll)}%`)
  if (visits >= 2) parts.push(props.t.visitsBadge.replace('{n}', visits))
  if (!parts.length) {
    parts.push(item?.source === 'plugin' ? props.t.plugin : item?.source === 'import' ? props.t.imported : props.t.unknown)
  }
  return parts.join('  ')
}

const tagFilteredItems = computed(() => {
  const list = props.records.items || []
  if (!selectedTags.value.length) return list
  return list.filter(it => {
    const tgs = itemTags(it)
    return selectedTags.value.some(sel => tgs.includes(sel))
  })
})

const lensItems = computed(() => {
  const list = props.records.items || []
  if (activeLens.value === 'starred') return list.filter(it => Boolean(it?.curation?.starred))
  if (activeLens.value === 'deep') return list.filter(it => digestionTier(it) === 'deep')
  if (activeLens.value === 'continue') return list.filter(it => digestionTier(it) === 'continue')
  if (activeLens.value === 'skim') return list.filter(it => digestionTier(it) === 'skim')
  if (activeLens.value === 'revisit') return list.filter(it => visitsOf(it) >= 2)
  return list
})

const visibleItems = computed(() => {
  const list = lensItems.value
  if (!selectedTags.value.length) return list
  return list.filter(it => {
    const tgs = itemTags(it)
    return selectedTags.value.some(sel => tgs.includes(sel))
  })
})

const totalLoadedDwellLabel = computed(() => {
  const sum = visibleItems.value.reduce((acc, it) => acc + dwellMsOf(it), 0)
  return sum > 0 ? formatDwell(sum) : ''
})

const hasMeasuredDwell = computed(() => tagFilteredItems.value.some(it => dwellMsOf(it) > 0))

const tierCounts = computed(() => {
  const items = tagFilteredItems.value
  let deep = 0, cont = 0, skim = 0, revisit = 0, steady = 0, starred = 0
  for (const it of items) {
    const tier = digestionTier(it)
    if (tier === 'deep') deep++
    else if (tier === 'skim') skim++
    else if (tier === 'continue') { cont++; steady++ }
    else steady++
    if (visitsOf(it) >= 2) revisit++
    if (it?.curation?.starred) starred++
  }
  return { all: items.length, starred, deep, continue: cont, skim, revisit, steady }
})

const tierPercents = computed(() => {
  const total = Math.max(1, tierCounts.value.all)
  return {
    deep: Math.round((tierCounts.value.deep / total) * 100),
    steady: Math.round((tierCounts.value.steady / total) * 100),
    skim: Math.round((tierCounts.value.skim / total) * 100),
  }
})

const lensOptions = computed(() => {
  const base = [
    { id: 'all', label: props.t.lensAll, count: tierCounts.value.all, dot: null },
    { id: 'deep', label: props.t.lensDeep, count: tierCounts.value.deep, dot: '#10b981' },
    { id: 'continue', label: props.t.lensContinue, count: tierCounts.value.continue, dot: '#38bdf8' },
    { id: 'skim', label: props.t.lensShallow, count: tierCounts.value.skim, dot: '#f59e0b' },
    { id: 'revisit', label: props.t.lensRevisit, count: tierCounts.value.revisit, dot: '#818cf8' },
  ]
  if (tierCounts.value.starred > 0 || activeLens.value === 'starred') {
    base.splice(1, 0, { id: 'starred', label: props.t.lensStarred, count: tierCounts.value.starred, dot: '#fbbf24' })
  }
  return base
})

const tagStats = computed(() => {
  const counts = new Map()
  for (const it of lensItems.value) {
    for (const tg of new Set(itemTags(it))) {
      counts.set(tg, (counts.get(tg) || 0) + 1)
    }
  }
  if (activeLens.value === 'all') {
    for (const tg of props.tags || []) {
      if (!counts.has(tg)) counts.set(tg, 1)
    }
  }
  return [...counts.entries()]
    .map(([name, count], idx) => ({ name, count, idx }))
    .sort((a, b) => b.count - a.count || a.idx - b.idx)
    .slice(0, 24)
})

watch(activeLens, () => {
  showAllTags.value = false
  const validSet = new Set(tagStats.value.map(entry => entry.name))
  if (selectedTags.value.length) {
    selectedTags.value = selectedTags.value.filter(tg => validSet.has(tg))
  }
})

const displayedTags = computed(() => (
  showAllTags.value ? tagStats.value : tagStats.value.slice(0, 12)
))

function toggleTag(name) {
  const idx = selectedTags.value.indexOf(name)
  if (idx >= 0) selectedTags.value.splice(idx, 1)
  else selectedTags.value.push(name)
}

function tagStyle(name) {
  const active = selectedTags.value.includes(name)
  if (active) {
    return {
      color: '#ffffff',
      borderColor: props.themeColor,
      backgroundColor: props.themeColor,
    }
  }
  return {
    color: `color-mix(in srgb, ${props.themeColor} 78%, var(--text-primary))`,
    borderColor: `color-mix(in srgb, ${props.themeColor} 32%, var(--hairline))`,
    backgroundColor: `color-mix(in srgb, ${props.themeColor} 9%, transparent)`,
  }
}

function toggleResonance(id) {
  if (expandedResonanceId.value === id) {
    expandedResonanceId.value = null
    return
  }
  expandedResonanceId.value = id
  emit('find-resonance', id)
}

function onCardBodyClick(item, event) {
  if (digestionTier(item) === 'skim' && !event.target.closest('a, button, input')) {
    expandedSkims[item.id] = !expandedSkims[item.id]
  }
}

function hostnameOf(value) {
  try { return new URL(value).hostname } catch { return '' }
}

function excerptOf(item) {
  const body = typeof item?.text === 'string' ? item.text.trim() : ''
  const title = typeof item?.title === 'string' ? item.title.trim() : ''
  if (!body || body === title) return ''
  return body.length > 130 ? body.slice(0, 130) + '…' : body
}

function dayKeyOf(ts) {
  if (typeof ts !== 'number' || !Number.isFinite(ts)) return 'unknown'
  const d = new Date(ts)
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function shouldShowDateHeader(item, idx) {
  if (visibleItems.value.length <= 2) return false
  if (idx === 0) return true
  return dayKeyOf(item.ts) !== dayKeyOf(visibleItems.value[idx - 1].ts)
}

function dateChapterLabel(ts) {
  if (typeof ts !== 'number' || !Number.isFinite(ts)) return props.t.unknown
  const d = new Date(ts)
  const now = new Date()
  const isToday = dayKeyOf(ts) === dayKeyOf(now.getTime())
  const monthDay = props.lang === 'zh'
    ? `${d.getMonth() + 1}月${d.getDate()}日`
    : d.toLocaleDateString('en-GB', { month: 'short', day: 'numeric' })
  return isToday ? `${props.t.todayChapter} · ${monthDay}` : monthDay
}

function formatShortTime(value) {
  if (typeof value !== 'number' || !Number.isFinite(new Date(value).getTime())) return props.t.unknown
  const d = new Date(value)
  if (visibleItems.value.length > 2) {
    return d.toLocaleTimeString(props.lang === 'zh' ? 'zh-CN' : 'en-GB', { hour: '2-digit', minute: '2-digit' })
  }
  return d.toLocaleString(props.lang === 'zh' ? 'zh-CN' : 'en-GB')
}

function onKeydown(event) {
  if (event.key === 'Escape') {
    event.preventDefault()
    emit('close')
    return
  }
  if (event.key !== 'Tab' || !dialogRef.value) return
  const focusable = [...dialogRef.value.querySelectorAll('button:not(:disabled):not([tabindex="-1"]), a[href]:not([tabindex="-1"]), [tabindex="0"]')]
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
  z-index: 1000;
}

.drawer-panel {
  position: fixed;
  top: 0;
  right: 0;
  bottom: 0;
  width: 476px;
  max-width: 94vw;
  height: 100dvh;
  box-sizing: border-box;
  z-index: 1001;
  border-radius: 22px 0 0 22px;
  border-left-width: 2px;
  border-left-style: solid;
  padding: 22px 22px 26px;
  overflow-x: hidden;
  overflow-y: auto;
  overscroll-behavior: contain;
  display: flex;
  flex-direction: column;
  gap: 18px;
  background: var(--glass-bg-elevated);
  box-shadow: var(--glass-shadow);
  outline: none;
  transition: width 0.34s var(--spring-out);
}

.drawer-panel.is-gallery-wide {
  width: min(840px, 94vw);
}

.drawer-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--hairline);
}

.drawer-title-cluster h3 {
  margin: 0;
  font-size: 1.08rem;
  font-weight: 660;
  letter-spacing: -0.015em;
  color: var(--text-primary);
}

.drawer-sub {
  margin: 4px 0 0;
  font-size: 0.77rem;
  color: var(--text-tertiary);
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.dwell-sum-dot {
  color: #10b981;
  font-weight: 560;
}

.drawer-head-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

/* Visually place Gallery Toggle to the left of Close while keeping Close first in DOM Tab order */
.gallery-toggle-btn {
  order: -1;
  padding: 6px 11px;
  font-size: 0.75rem;
}
.gallery-toggle-btn.active {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 48%, transparent);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
}

.close-btn {
  width: 32px;
  height: 32px;
  padding: 0;
  justify-content: center;
  border-radius: 50%;
}

/* 1. Cognitive Digestion Cockpit */
.digestion-cockpit {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.digestion-spectrum-bar {
  height: 5px;
  width: 100%;
  border-radius: 999px;
  overflow: hidden;
  display: flex;
  gap: 2px;
  background: var(--glass-bg-subtle);
}

.spec-seg {
  height: 100%;
  transition: width 0.35s var(--spring-out);
}
.spec-seg.deep { background: linear-gradient(90deg, #059669, #10b981); }
.spec-seg.steady { background: linear-gradient(90deg, #0284c7, #38bdf8); }
.spec-seg.skim { background: linear-gradient(90deg, #d97706, #f59e0b); }

.lens-track {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}

.lens-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 4px 8.5px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.72rem;
  font-weight: 540;
  cursor: pointer;
  transition: all 0.18s ease;
}

.lens-pill:hover {
  color: var(--text-primary);
  border-color: var(--hairline-strong);
}

.lens-pill.active {
  color: var(--text-primary);
  font-weight: 620;
  background: color-mix(in srgb, var(--primary-color) 14%, var(--input-bg));
  border-color: color-mix(in srgb, var(--primary-color) 48%, transparent);
}

.lens-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
}

.lens-count {
  font-size: 0.69rem;
  opacity: 0.72;
}

/* 2. Multi-Select Magnetic Tag Prism */
.drawer-section {
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.section-head-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.section-title {
  font-size: 0.77rem;
  font-weight: 620;
  color: var(--text-secondary);
  margin: 0;
}

.tag-reset-btn {
  border: none;
  background: none;
  padding: 2px 6px;
  border-radius: 6px;
  color: var(--primary-color);
  font: inherit;
  font-size: 0.73rem;
  font-weight: 580;
  cursor: pointer;
}
.tag-reset-btn:hover {
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
}

.tags-container {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.cyber-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid;
  font: inherit;
  font-size: 0.76rem;
  font-weight: 560;
  line-height: 1.4;
  max-width: 100%;
  box-sizing: border-box;
  overflow-wrap: anywhere;
  text-align: left;
  cursor: pointer;
  transition: transform 0.15s ease, box-shadow 0.18s ease, background-color 0.18s ease;
}

.cyber-tag:hover {
  box-shadow: 0 4px 12px -4px rgba(56, 189, 248, 0.35);
}

.cyber-tag.is-selected {
  box-shadow: 0 4px 14px -3px rgba(56, 189, 248, 0.48);
}

.tag-label-text {
  min-width: 0;
  overflow-wrap: anywhere;
}

.tag-freq {
  font-size: 0.67rem;
  font-weight: 650;
  opacity: 0.8;
}

.tag-more-btn {
  padding: 4px 9px;
  border-radius: 8px;
  border: 1px dashed var(--hairline-strong);
  background: transparent;
  color: var(--text-tertiary);
  font: inherit;
  font-size: 0.73rem;
  cursor: pointer;
}
.tag-more-btn:hover {
  color: var(--text-primary);
}

/* 3. Nutrition-Weighted Stream & Dual-Column Gallery */
.drawer-content {
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.lens-empty-state {
  margin: 8px 0;
  padding: 18px 14px;
  border-radius: 12px;
  border: 1px dashed var(--hairline-strong);
  color: var(--text-tertiary);
  font-size: 0.81rem;
  text-align: center;
}

.spatial-timeline {
  list-style: none;
  padding: 0;
  margin: 0;
  position: relative;
}

.spatial-timeline:not(.gallery-grid)::before {
  content: '';
  position: absolute;
  left: 5px;
  top: 12px;
  bottom: 0;
  width: 1px;
  background: var(--hairline-strong);
}

.spatial-timeline.gallery-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}

.chapter-divider {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 0 8px 22px;
}

.chapter-date {
  font-size: 0.72rem;
  font-weight: 630;
  color: var(--text-tertiary);
  white-space: nowrap;
}

.chapter-line {
  flex: 1;
  height: 1px;
  background: var(--hairline);
}

.stream-item {
  position: relative;
}

.spatial-timeline:not(.gallery-grid) .stream-item {
  padding-left: 22px;
  margin-bottom: 11px;
}

.timeline-dot {
  position: absolute;
  left: 0;
  top: 13px;
  width: 11px;
  height: 11px;
  border-radius: 50%;
  background: var(--bg-canvas);
  border: 2px solid #38bdf8;
  box-sizing: border-box;
}

.timeline-dot.dot-deep {
  background: #10b981;
  border-color: #10b981;
  box-shadow: 0 0 10px rgba(16, 185, 129, 0.75);
}

.timeline-dot.dot-continue {
  border-color: #38bdf8;
}

.timeline-dot.dot-skim {
  width: 7px;
  height: 7px;
  left: 2px;
  top: 14px;
  border-width: 1.5px;
  border-color: #f59e0b;
  opacity: 0.72;
}

.timeline-card {
  position: relative;
  padding: 12px 14px 13px;
  border-radius: 12px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
  overflow: hidden;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.stream-item.tier-deep .timeline-card {
  border-color: rgba(16, 185, 129, 0.28);
  background: linear-gradient(145deg, rgba(16, 185, 129, 0.055), var(--input-bg) 52%);
}

/* Compact folded skim silhouette so 10s distractions don't crowd out deep reads */
.stream-item.tier-skim:not(.is-skim-expanded) .timeline-card {
  padding: 8px 12px 10px;
  opacity: 0.82;
  cursor: pointer;
}
.stream-item.tier-skim:not(.is-skim-expanded) .timeline-card:hover {
  opacity: 1;
}

.stream-item.is-highlighted .timeline-card {
  border-color: var(--primary-color);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--primary-color) 28%, transparent);
}

.timeline-card:hover {
  border-color: var(--hairline-strong);
}

.timeline-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 5px;
  flex-wrap: wrap;
}

.meta-left,
.meta-right {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.time {
  font-size: 0.71rem;
  color: var(--text-tertiary);
}

.domain-chip {
  font-size: 0.69rem;
  padding: 1px 7px;
  border-radius: 999px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  color: var(--text-secondary);
}

.tier-pill {
  font-size: 0.66rem;
  font-weight: 630;
  padding: 1px 6px;
  border-radius: 5px;
}
.tier-pill.pill-deep {
  color: #10b981;
  background: rgba(16, 185, 129, 0.13);
}
.tier-pill.pill-continue {
  color: #38bdf8;
  background: rgba(56, 189, 248, 0.13);
}
.tier-pill.pill-skim {
  color: #f59e0b;
  background: rgba(245, 158, 11, 0.13);
}

.telemetry-readout {
  font-size: 0.7rem;
  font-weight: 540;
  color: var(--text-tertiary);
}

.resonance-spark-btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border-radius: 6px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.68rem;
  font-weight: 560;
  cursor: pointer;
  transition: color 0.16s ease, border-color 0.16s ease, background-color 0.16s ease;
}

.resonance-spark-btn:hover,
.resonance-spark-btn.active {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 48%, transparent);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
}

/* Inline 256-D Semantic Resonance Sub-Drawer */
.inline-resonance-drawer {
  margin: 6px 0 8px;
  padding: 8px 10px;
  border-radius: 9px;
  background: var(--glass-bg-subtle);
  border: 1px solid color-mix(in srgb, var(--primary-color) 30%, var(--hairline));
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.resonance-head {
  font-size: 0.68rem;
  font-weight: 630;
  color: var(--primary-color);
}

.resonance-empty {
  margin: 0;
  font-size: 0.73rem;
  color: var(--text-tertiary);
}

.resonance-list {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.resonance-hit-btn {
  display: flex;
  align-items: baseline;
  gap: 6px;
  width: 100%;
  padding: 4px 6px;
  margin-left: -6px;
  border: none;
  border-radius: 6px;
  background: transparent;
  color: var(--text-primary);
  font: inherit;
  font-size: 0.76rem;
  text-align: left;
  cursor: pointer;
}
.resonance-hit-btn:hover {
  background: var(--glass-bg-subtle);
  color: var(--primary-color);
}
.res-arrow {
  color: var(--primary-color);
  font-size: 0.74rem;
}
.res-title {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.res-score {
  font-size: 0.69rem;
  color: var(--text-tertiary);
  flex-shrink: 0;
}

.title {
  display: block;
  font-size: 0.89rem;
  font-weight: 600;
  line-height: 1.42;
  color: var(--text-primary);
  text-decoration: none;
  overflow-wrap: anywhere;
}
a.title:hover {
  color: var(--primary-color);
}

.record-excerpt {
  margin: 5px 0 0;
  font-size: 0.78rem;
  line-height: 1.5;
  color: var(--text-secondary);
  overflow-wrap: anywhere;
}

.card-inline-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 8px;
}

.mini-item-tag {
  font-size: 0.68rem;
  padding: 1px 6px;
  border-radius: 5px;
  color: var(--text-tertiary);
  background: var(--glass-bg-subtle);
}
.mini-item-tag.matched {
  color: var(--primary-color);
  font-weight: 610;
  background: color-mix(in srgb, var(--primary-color) 14%, transparent);
}

/* 2px Optical Completion Energy Bar */
.energy-bar-track {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 2.5px;
  background: rgba(148, 163, 184, 0.08);
}

.energy-bar-fill {
  display: block;
  height: 100%;
  border-radius: 0 2px 2px 0;
  background: linear-gradient(90deg, #0284c7, #38bdf8);
}
.energy-bar-fill.fill-deep {
  background: linear-gradient(90deg, #059669, #10b981, #34d399);
}
.energy-bar-fill.fill-skim {
  background: linear-gradient(90deg, #d97706, #f59e0b);
}

.drawer-alert {
  margin: 0;
  padding: 11px 14px;
  border-radius: 10px;
  border: 1px solid rgba(244, 63, 94, 0.42);
  background: rgba(244, 63, 94, 0.1);
  color: #fb7185;
  font-size: 0.83rem;
}

.drawer-loading,
.drawer-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  padding: 48px 18px;
  text-align: center;
  color: var(--text-secondary);
}

.empty-hint {
  font-size: 0.78rem;
  color: var(--text-tertiary);
}

.orbital-spinner {
  width: 28px;
  height: 28px;
  border-radius: 50%;
  border: 2px solid var(--hairline-strong);
  border-top-color: var(--primary-color);
  animation: spin 0.85s linear infinite;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

.full-width-btn {
  width: 100%;
  justify-content: center;
  padding: 10px 16px;
}

.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.26s ease;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}

.slide-enter-active,
.slide-leave-active {
  transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1);
}
.slide-enter-from,
.slide-leave-to {
  transform: translateX(100%);
}

.lens-pill:focus-visible,
.cyber-tag:focus-visible,
.tag-more-btn:focus-visible,
.tag-reset-btn:focus-visible,
.resonance-spark-btn:focus-visible,
.nutrition-spark-btn:focus-visible,
.resonance-hit-btn:focus-visible,
a.title:focus-visible {
  outline: 2px solid var(--primary-color);
  outline-offset: 2px;
}

.nutrition-spark-btn {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--hairline-strong);
  background: rgba(148, 163, 184, 0.08);
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.69rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease;
}
.nutrition-spark-btn .nutri-dot {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentColor;
}
.nutrition-spark-btn.is-whole {
  border-color: rgba(16, 185, 129, 0.42);
  background: rgba(16, 185, 129, 0.12);
  color: #10b981;
}
.nutrition-spark-btn.is-snack {
  border-color: rgba(56, 189, 248, 0.4);
  background: rgba(56, 189, 248, 0.11);
  color: #38bdf8;
}
.nutrition-spark-btn.is-sodium {
  border-color: rgba(245, 158, 11, 0.45);
  background: rgba(245, 158, 11, 0.13);
  color: #f59e0b;
}
.nutrition-spark-btn:hover,
.nutrition-spark-btn.active {
  border-color: var(--primary-color);
  color: var(--text-primary);
}

.inline-nutrition-card {
  margin-top: 8px;
  padding: 9px 11px;
  border-radius: 10px;
  background: color-mix(in srgb, var(--primary-color) 6%, var(--input-bg));
  border: 1px dashed var(--hairline-strong);
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.nutri-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
  padding-bottom: 5px;
  border-bottom: 1px solid var(--hairline);
}
.nutri-title-group,
.nutri-head-right {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.nutri-heading {
  font-size: 0.74rem;
  color: var(--text-primary);
}
.nutri-exp-pill,
.nutri-sodium-pill {
  font-size: 0.67rem;
  padding: 1px 6px;
  border-radius: 999px;
  border: 1px solid var(--hairline-strong);
  color: var(--text-tertiary);
}
.nutri-sodium-pill.sodium-low {
  border-color: rgba(16, 185, 129, 0.38);
  color: #10b981;
}
.nutri-sodium-pill.sodium-high {
  border-color: rgba(245, 158, 11, 0.45);
  color: #f59e0b;
}
.nutri-refresh-btn {
  border: 1px solid var(--hairline-strong);
  background: transparent;
  color: var(--text-secondary);
  border-radius: 999px;
  padding: 1px 7px;
  font: inherit;
  font-size: 0.67rem;
  cursor: pointer;
}
.nutri-refresh-btn:hover:not(:disabled) {
  border-color: var(--primary-color);
  color: var(--text-primary);
}
.nutri-row {
  margin: 0;
  font-size: 0.76rem;
  line-height: 1.48;
  color: var(--text-primary);
  display: flex;
  gap: 6px;
}
.nutri-k {
  flex-shrink: 0;
  font-size: 0.7rem;
  font-weight: 620;
  color: var(--text-tertiary);
}
.nutri-v.is-tip {
  color: var(--text-secondary);
}

.stream-item.is-starred-card .timeline-card {
  border-color: rgba(251, 191, 36, 0.36);
}

.curated-cat-chip {
  font-size: 0.66rem;
  font-weight: 620;
  padding: 1px 6px;
  border-radius: 5px;
  color: var(--primary-color);
  background: color-mix(in srgb, var(--primary-color) 13%, transparent);
  border: 1px solid color-mix(in srgb, var(--primary-color) 32%, transparent);
}

.mark-digested-btn,
.curate-spark-btn,
.star-gem-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 2px 7px;
  border-radius: 6px;
  border: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.68rem;
  font-weight: 570;
  cursor: pointer;
  transition: color 0.16s ease, border-color 0.16s ease, background-color 0.16s ease;
}

.mark-digested-btn {
  color: #10b981;
  border-color: rgba(16, 185, 129, 0.36);
  background: rgba(16, 185, 129, 0.1);
}
.mark-digested-btn:hover {
  background: rgba(16, 185, 129, 0.18);
  border-color: #10b981;
}

.curate-spark-btn:hover,
.curate-spark-btn.active {
  color: var(--primary-color);
  border-color: color-mix(in srgb, var(--primary-color) 48%, transparent);
  background: color-mix(in srgb, var(--primary-color) 12%, transparent);
}

.star-gem-btn {
  padding: 2px 6px;
  font-size: 0.76rem;
  line-height: 1.1;
}
.star-gem-btn:hover {
  color: #fbbf24;
  border-color: rgba(251, 191, 36, 0.45);
}
.star-gem-btn.is-starred {
  color: #fbbf24;
  border-color: rgba(251, 191, 36, 0.5);
  background: rgba(251, 191, 36, 0.13);
}

.mark-digested-btn:focus-visible,
.curate-spark-btn:focus-visible,
.star-gem-btn:focus-visible {
  outline: 2px solid var(--primary-color);
  outline-offset: 2px;
}

.inline-curation-card {
  margin-top: 8px;
  padding: 9px 11px;
  border-radius: 10px;
  background: var(--glass-bg-subtle);
  border: 1px solid color-mix(in srgb, var(--primary-color) 28%, var(--hairline));
  display: flex;
  flex-direction: column;
  gap: 7px;
}

.curation-head-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}

.curation-label {
  font-size: 0.69rem;
  font-weight: 620;
  color: var(--text-secondary);
}

.curation-digest-action {
  border: 1px solid var(--hairline-strong);
  background: transparent;
  color: var(--text-secondary);
  border-radius: 999px;
  padding: 1px 8px;
  font: inherit;
  font-size: 0.67rem;
  cursor: pointer;
}
.curation-digest-action:hover {
  color: var(--primary-color);
  border-color: var(--primary-color);
}

.curation-cat-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.curation-cat-pill {
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  background: var(--input-bg);
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.69rem;
  font-weight: 540;
  cursor: pointer;
  transition: all 0.15s ease;
}
.curation-cat-pill:hover {
  color: var(--text-primary);
  border-color: var(--hairline-strong);
}
.curation-cat-pill.active {
  color: #ffffff;
  font-weight: 620;
  background: var(--primary-color);
  border-color: var(--primary-color);
}

.curation-tags-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.curation-tags-input {
  flex: 1;
  min-width: 0;
  padding: 4px 8px;
  border-radius: 7px;
  border: 1px solid var(--hairline-strong);
  background: var(--input-bg);
  color: var(--text-primary);
  font: inherit;
  font-size: 0.74rem;
}

.curation-tags-save {
  padding: 4px 9px;
  border-radius: 7px;
  border: 1px solid color-mix(in srgb, var(--primary-color) 42%, transparent);
  background: color-mix(in srgb, var(--primary-color) 14%, transparent);
  color: var(--primary-color);
  font: inherit;
  font-size: 0.72rem;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
}
.curation-tags-save:hover {
  background: color-mix(in srgb, var(--primary-color) 22%, transparent);
}

@media (max-width: 720px) {
  .spatial-timeline.gallery-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  .gallery-toggle-btn {
    display: none;
  }
}
</style>
