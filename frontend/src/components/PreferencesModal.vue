<template>
  <transition name="pref-fade">
    <div
      v-if="open"
      class="pref-backdrop"
      @click.self="$emit('close')"
      @wheel.self.prevent
      data-testid="pref-backdrop"
    >
      <div
        ref="modalRef"
        id="ui-settings"
        class="settings-panel preferences-modal liquid-glass"
        role="dialog"
        aria-modal="true"
        :aria-label="t.prefTitle"
        tabindex="-1"
        @keydown.esc.stop.prevent="$emit('close')"
      >
        <aside class="pref-sidebar">
          <div class="pref-brand">
            <span class="pref-orb" :style="{ background: settings.themeColor }"></span>
            <span class="pref-brand-title">{{ t.prefTitle }}</span>
          </div>

          <nav class="pref-nav" role="tablist" aria-orientation="vertical">
            <button
              type="button"
              role="tab"
              class="pref-tab-btn"
              :class="{ active: activeTab === 'connection' }"
              :aria-selected="activeTab === 'connection'"
              data-testid="pref-tab-connection"
              @click="$emit('update:activeTab', 'connection')"
            >
              <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="1.7" fill="none">
                <rect x="4" y="11" width="16" height="10" rx="2"></rect>
                <path d="M8 11V7a4 4 0 0 1 8 0v4"></path>
              </svg>
              <span>{{ t.prefTabs.connection }}</span>
            </button>

            <button
              type="button"
              role="tab"
              class="pref-tab-btn"
              :class="{ active: activeTab === 'appearance' }"
              :aria-selected="activeTab === 'appearance'"
              data-testid="pref-tab-appearance"
              @click="$emit('update:activeTab', 'appearance')"
            >
              <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="1.7" fill="none">
                <circle cx="12" cy="12" r="4"></circle>
                <path d="M12 3v2M12 19v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M3 12h2M19 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"></path>
              </svg>
              <span>{{ t.prefTabs.appearance }}</span>
            </button>

            <button
              type="button"
              role="tab"
              class="pref-tab-btn"
              :class="{ active: activeTab === 'engine' }"
              :aria-selected="activeTab === 'engine'"
              data-testid="pref-tab-engine"
              @click="$emit('update:activeTab', 'engine')"
            >
              <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="1.7" fill="none">
                <rect x="6" y="6" width="12" height="12" rx="2"></rect>
                <path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"></path>
              </svg>
              <span>{{ t.prefTabs.engine }}</span>
            </button>

            <button
              type="button"
              role="tab"
              class="pref-tab-btn"
              :class="{ active: activeTab === 'vault' }"
              :aria-selected="activeTab === 'vault'"
              data-testid="pref-tab-vault"
              @click="$emit('update:activeTab', 'vault')"
            >
              <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="1.7" fill="none">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>
              </svg>
              <span>{{ t.prefTabs.vault }}</span>
            </button>
          </nav>

          <div class="pref-sidebar-foot">
            <span
              class="service-pill"
              :class="serviceOnline === true ? 'is-online' : serviceOnline === false ? 'is-offline' : ''"
              data-testid="service-health"
            >
              <span class="service-dot"></span>
              {{ serviceOnline === true ? t.serviceOnline : serviceOnline === false ? t.serviceOffline : t.serviceChecking }}
            </span>
          </div>
        </aside>

        <div class="pref-main">
          <header class="pref-header">
            <h3>{{ currentHeading }}</h3>
            <button type="button" class="glass-pill-btn icon-close-btn" @click="$emit('close')" :aria-label="t.close" data-testid="pref-close">
              <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2" fill="none">
                <path d="M18 6L6 18M6 6l12 12"></path>
              </svg>
            </button>
          </header>

          <div ref="scrollAreaRef" class="pref-scroll-area" data-testid="pref-scroll-area">
            <!-- TAB 1: CONNECTION & PKCE PAIRING -->
            <section v-show="activeTab === 'connection'" class="pref-pane" :aria-label="t.connection">
              <div class="pane-section">
                <p class="hint-copy">{{ t.keyHint }}</p>
                <form class="stack-form" @submit.prevent="$emit('connect')">
                  <input
                    v-if="!connected"
                    class="glass-input"
                    :value="keyDraft"
                    @input="$emit('update:keyDraft', $event.target.value)"
                    type="password"
                    autocomplete="off"
                    :aria-label="t.adminKey"
                    :placeholder="t.adminKey"
                    data-testid="admin-key"
                  />
                  <div class="btn-row">
                    <button
                      v-if="!connected"
                      type="submit"
                      class="glass-pill-btn primary-btn"
                      :disabled="pairing || !keyDraft.trim()"
                      data-testid="connect"
                    >
                      {{ pairing ? t.loading : t.connect }}
                    </button>
                    <button
                      v-else
                      type="button"
                      class="glass-pill-btn danger-btn"
                      @click="$emit('disconnect')"
                      data-testid="disconnect"
                    >
                      {{ t.disconnect }}
                    </button>
                    <button
                      type="button"
                      class="glass-pill-btn"
                      @click="$emit('probe-health')"
                      :disabled="healthChecking"
                      data-testid="check-health"
                    >
                      {{ t.pingBtn }}
                    </button>
                  </div>
                  <span class="status-micro">{{ connected ? t.connected : t.disconnected }}</span>
                </form>
                <p v-if="connectionMessage" class="callout-banner" role="status">{{ connectionMessage }}</p>
              </div>

              <div v-if="connected" class="pane-section separated">
                <div class="group-header">
                  <h4>{{ t.pairingTitle }}</h4>
                  <button
                    type="button"
                    class="glass-pill-btn"
                    @click="$emit('check-pairings')"
                    :disabled="maintenance || pairingsLoading"
                    data-testid="check-pairings"
                  >
                    {{ pairingsLoading ? t.loading : t.checkPairingsBtn }}
                  </button>
                </div>
                <ul v-if="pendingPairings !== null" class="compact-list" data-testid="pending-pairings">
                  <li v-if="!pendingPairings.length" class="hint-copy">{{ t.noPendingPairings }}</li>
                  <li v-for="req in pendingPairings" :key="req.requestId" class="compact-row">
                    <span>{{ req.clientName }}（<strong class="code-chip">{{ req.verificationCode }}</strong>）</span>
                    <span class="inline-actions">
                      <button
                        type="button"
                        class="glass-pill-btn primary-btn mini-btn"
                        @click="$emit('resolve-pairing', req.requestId, true)"
                        :data-testid="'approve-pairing-' + req.requestId"
                      >{{ t.approvePairBtn }}</button>
                      <button
                        type="button"
                        class="glass-pill-btn danger-btn mini-btn"
                        @click="$emit('resolve-pairing', req.requestId, false)"
                        :data-testid="'reject-pairing-' + req.requestId"
                      >{{ t.rejectPairBtn }}</button>
                    </span>
                  </li>
                </ul>
              </div>
            </section>

            <!-- TAB 2: APPEARANCE & OPTICS -->
            <section v-show="activeTab === 'appearance'" class="pref-pane" :aria-label="t.sysUi">
              <div class="pane-section">
                <div class="grid-2">
                  <div class="field-block">
                    <label for="ui-language">{{ t.langLabel }}</label>
                    <select id="ui-language" class="glass-select" v-model="settings.lang">
                      <option value="zh">简体中文</option>
                      <option value="en">English</option>
                    </select>
                  </div>
                  <div class="field-block">
                    <label id="ui-mode-label">{{ t.visMode }}</label>
                    <div
                      class="segmented-switch"
                      role="switch"
                      tabindex="0"
                      aria-labelledby="ui-mode-label"
                      :aria-checked="settings.isLightMode"
                      data-testid="theme-toggle"
                      @click="$emit('toggle-theme')"
                      @keydown.space.prevent="$emit('toggle-theme')"
                      @keydown.enter.prevent="$emit('toggle-theme')"
                    >
                      <span class="seg-option" :class="{ active: !settings.isLightMode }">{{ t.dark }}</span>
                      <span class="seg-option" :class="{ active: settings.isLightMode }">{{ t.light }}</span>
                    </div>
                  </div>
                </div>

                <div class="field-block">
                  <label for="ui-color">{{ t.color }}</label>
                  <div class="swatch-bar">
                    <button
                      v-for="preset in accentPresets"
                      :key="preset.id"
                      type="button"
                      class="swatch-dot"
                      :class="{ selected: settings.themeColor.toLowerCase() === preset.hex.toLowerCase() }"
                      :style="{ backgroundColor: preset.hex }"
                      :title="settings.lang === 'zh' ? preset.zh : preset.en"
                      @click="settings.themeColor = preset.hex"
                    ></button>
                    <label class="conic-wheel-swatch" :class="{ selected: !isPresetColor }" :title="t.customColorTitle">
                      <span class="conic-inner-dot" :style="{ backgroundColor: settings.themeColor }"></span>
                      <input id="ui-color" class="sr-color-input" type="color" v-model="settings.themeColor" />
                    </label>
                  </div>
                </div>

                <div class="grid-2">
                  <div class="field-block">
                    <label for="ui-font">{{ t.font }}</label>
                    <select id="ui-font" class="glass-select" v-model="settings.fontFamily">
                      <option :value="defaultFont">{{ t.fontOptions.spatial }}</option>
                      <option value="'Segoe UI', 'Microsoft YaHei', sans-serif">{{ t.fontOptions.segoe }}</option>
                      <option value="Helvetica, Arial, sans-serif">{{ t.fontOptions.helvetica }}</option>
                      <option value="'Georgia', 'Songti SC', 'Times New Roman', serif">{{ t.fontOptions.serif }}</option>
                      <option value="'JetBrains Mono', 'Cascadia Code', 'Courier New', monospace">{{ t.fontOptions.mono }}</option>
                    </select>
                  </div>
                  <div class="field-block">
                    <label>{{ t.ambientLabel }}</label>
                    <button
                      type="button"
                      class="glass-pill-btn"
                      :class="{ 'primary-btn': settings.ambientMotion }"
                      @click="settings.ambientMotion = !settings.ambientMotion"
                      data-testid="ambient-toggle"
                    >
                      {{ settings.ambientMotion ? t.ambientOn : t.ambientOff }}
                    </button>
                  </div>
                </div>
              </div>
            </section>

            <!-- TAB 3: ENGINE & LOCAL AI TELEMETRY -->
            <section v-show="activeTab === 'engine'" class="pref-pane" :aria-label="t.analysisConsole">
              <p v-if="!connected" class="hint-copy">{{ t.connectHint }}</p>
              <template v-else>
                <div class="pane-section">
                  <div class="grid-3">
                    <div class="field-block">
                      <label for="analysis-days">{{ t.windowDaysLabel }}</label>
                      <select id="analysis-days" class="glass-select" v-model.number="analysisOptions.days" :disabled="analysisLoading" data-testid="analysis-days">
                        <option :value="7">7 {{ t.daysUnit }}</option>
                        <option :value="14">14 {{ t.daysUnit }}</option>
                        <option :value="30">30 {{ t.daysUnit }}</option>
                        <option :value="90">90 {{ t.daysUnit }}</option>
                      </select>
                    </div>
                    <div class="field-block">
                      <label for="analysis-timezone">{{ t.timezoneLabel }}</label>
                      <select id="analysis-timezone" class="glass-select" v-model="analysisOptions.timezone" :disabled="analysisLoading" data-testid="analysis-timezone">
                        <option value="utc">UTC</option>
                        <option value="local">{{ t.localTzOption }}</option>
                      </select>
                    </div>
                    <div class="field-block">
                      <label for="analysis-cache-mode">{{ t.cacheModeLabel }}</label>
                      <select id="analysis-cache-mode" class="glass-select" v-model="analysisOptions.cacheMode" :disabled="analysisLoading" data-testid="analysis-cache-mode">
                        <option value="force">{{ t.forceRecompute }}</option>
                        <option value="reuse">{{ t.reuseCache }}</option>
                      </select>
                    </div>
                  </div>
                </div>

                <div class="pane-section separated">
                  <div class="btn-row">
                    <button type="button" class="glass-pill-btn primary-btn" @click="$emit('run-summary')" :disabled="maintenance || summaryLoading" data-testid="run-summary">
                      {{ summaryLoading ? t.loading : t.runSummary }}
                    </button>
                    <button type="button" class="glass-pill-btn" @click="$emit('run-attention')" :disabled="maintenance || attentionLoading" data-testid="run-attention">
                      {{ attentionLoading ? t.loading : t.runAttention }}
                    </button>
                    <button type="button" class="glass-pill-btn" @click="$emit('load-history')" :disabled="maintenance || historyLoading" data-testid="load-history">
                      {{ historyLoading ? t.loading : t.loadHistory }}
                    </button>
                  </div>
                  <div class="btn-row">
                    <button type="button" class="glass-pill-btn" @click="$emit('check-inference')" :disabled="maintenance || inferenceLoading" data-testid="check-inference">
                      {{ inferenceLoading ? t.loading : t.checkInferenceBtn }}
                    </button>
                    <button type="button" class="glass-pill-btn" @click="$emit('reindex-embeddings')" :disabled="maintenance" data-testid="reindex-embeddings">
                      {{ t.reindexBtn }}
                    </button>
                  </div>

                  <div v-if="inferenceData" class="telemetry-card" data-testid="inference-status">
                    <div class="telemetry-kv">
                      <span>{{ t.infEmbedLabel }}: <strong>{{ inferenceData.embeddingModel }} ({{ inferenceData.embeddingDim }}d)</strong></span>
                      <span>ORT: <strong>{{ inferenceData.onnxInstalled ? 'ONNX Runtime' : t.infBuiltin }}</strong></span>
                    </div>
                    <div class="telemetry-kv">
                      <span>{{ t.infSyncedLabel }}: <strong>{{ inferenceData.indexedActive }}/{{ inferenceData.totalItems }}</strong></span>
                      <span>{{ t.infClsLabel }}: <strong>{{ inferenceData.classifierBackend }}</strong></span>
                    </div>
                  </div>

                  <div v-if="summaryData" class="telemetry-card" data-testid="library-summary">
                    <div class="telemetry-kv">
                      <span>{{ t.summaryTotal }}: <strong>{{ summaryData.totalCount }}</strong></span>
                      <span>{{ t.summaryRepeat }}: <strong>{{ summaryData.repeatPercent !== null ? `${summaryData.repeatPercent}%` : '—' }}</strong></span>
                    </div>
                    <div class="mini-pills">
                      <span v-for="(val, chKey) in summaryData.channels" :key="chKey" class="micro-pill">
                        {{ t.channelNames[chKey] || chKey }}: {{ val }}
                      </span>
                    </div>
                  </div>

                  <div v-if="attentionData" class="telemetry-card" data-testid="attention-summary">
                    <div class="telemetry-kv">
                      <span>{{ t.attVisits }}: <strong>{{ attentionData.totalVisits }}</strong></span>
                      <span>{{ t.attDwell }}: <strong>{{ formatDwell(attentionData.totalDwellMs) || '—' }}</strong></span>
                    </div>
                    <div class="telemetry-kv">
                      <span>{{ t.attDeep }}: <strong>{{ attentionData.deepPercent !== null ? `${attentionData.deepPercent}%` : '—' }}</strong></span>
                      <span>{{ t.attSwitch }}: <strong>{{ attentionData.switchPercent !== null ? `${attentionData.switchPercent}%` : '—' }}</strong></span>
                    </div>
                  </div>

                  <ul v-if="historyData" class="compact-list" data-testid="analysis-history">
                    <li v-if="!historyData.runs.length" class="hint-copy">{{ t.noHistory }}</li>
                    <li v-for="run in historyData.runs" :key="run.id" class="compact-row">
                      <span>#{{ run.id }} ({{ run.day }})</span>
                      <span>{{ run.totalCount }}p / {{ run.repeatPercent !== null ? `${run.repeatPercent}%` : '—' }}</span>
                    </li>
                  </ul>
                  <p v-if="summaryError" class="callout-banner" role="status">{{ summaryError }}</p>
                </div>

                <!-- Optional Sidecar AI Nutritionist -->
                <div v-if="nutritionDraft" class="pane-section separated" data-testid="llm-nutrition-panel">
                  <div class="group-header">
                    <h4>{{ t.llmSectionTitle }}</h4>
                    <span v-if="nutritionConfig && nutritionConfig.analyzed_count > 0" class="micro-pill accent-micro-pill">
                      {{ t.llmAnalyzedBadge.replace('{n}', nutritionConfig.analyzed_count) }}
                    </span>
                  </div>
                  <p class="hint-copy">{{ t.llmSectionHint }}</p>

                  <div class="llm-mode-tabs" role="radiogroup" data-testid="llm-provider-switch">
                    <button
                      type="button"
                      class="llm-mode-tab"
                      :class="{ active: nutritionDraft.provider === 'disabled' }"
                      @click="selectLlmProvider('disabled')"
                    >{{ t.llmModeOff }}</button>
                    <button
                      type="button"
                      class="llm-mode-tab"
                      :class="{ active: nutritionDraft.provider === 'ollama' }"
                      @click="selectLlmProvider('ollama')"
                    >{{ t.llmModeOllama }}</button>
                    <button
                      type="button"
                      class="llm-mode-tab"
                      :class="{ active: nutritionDraft.provider === 'openai_compatible' }"
                      @click="selectLlmProvider('openai_compatible')"
                    >{{ t.llmModeCustom }}</button>
                  </div>

                  <template v-if="nutritionDraft.provider === 'ollama'">
                    <div class="grid-2">
                      <div class="field-block">
                        <label for="llm-ollama-url">{{ t.llmBaseUrl }}</label>
                        <input
                          id="llm-ollama-url"
                          class="glass-input"
                          v-model="nutritionDraft.baseUrl"
                          type="url"
                          placeholder="http://127.0.0.1:11434"
                          data-testid="llm-base-url"
                        />
                      </div>
                      <div class="field-block">
                        <label for="llm-ollama-model">{{ t.llmModelName }}</label>
                        <input
                          id="llm-ollama-model"
                          class="glass-input"
                          v-model="nutritionDraft.model"
                          list="ollama-models-datalist"
                          placeholder="qwen2.5:3b"
                          data-testid="llm-model"
                        />
                        <datalist id="ollama-models-datalist">
                          <option v-for="m in (nutritionConfig?.ollama_models || [])" :key="m" :value="m"></option>
                        </datalist>
                      </div>
                    </div>
                    <p v-if="nutritionConfig?.ollama_detected === true" class="status-micro ok-micro">
                      {{ t.llmOllamaDetected.replace('{models}', (nutritionConfig.ollama_models || []).slice(0, 4).join(', ') || nutritionDraft.model) }}
                    </p>
                    <p v-else-if="nutritionConfig?.ollama_detected === false" class="status-micro warn-micro">
                      {{ t.llmOllamaOffline }}
                    </p>
                  </template>

                  <template v-else-if="nutritionDraft.provider === 'openai_compatible'">
                    <div class="mini-pills preset-pills">
                      <button
                        v-for="p in llmPresets"
                        :key="p.id"
                        type="button"
                        class="micro-pill clickable-preset"
                        @click="applyPreset(p)"
                      >{{ p.label }}</button>
                    </div>
                    <div class="grid-2">
                      <div class="field-block">
                        <label for="llm-custom-url">{{ t.llmBaseUrl }}</label>
                        <input
                          id="llm-custom-url"
                          class="glass-input"
                          v-model="nutritionDraft.baseUrl"
                          type="url"
                          placeholder="https://api.deepseek.com/v1"
                          data-testid="llm-base-url"
                        />
                      </div>
                      <div class="field-block">
                        <label for="llm-custom-model">{{ t.llmModelName }}</label>
                        <input
                          id="llm-custom-model"
                          class="glass-input"
                          v-model="nutritionDraft.model"
                          placeholder="deepseek-chat"
                          data-testid="llm-model"
                        />
                      </div>
                    </div>
                    <div class="field-block">
                      <label for="llm-api-key">{{ t.llmApiKey }}</label>
                      <input
                        id="llm-api-key"
                        class="glass-input"
                        v-model="nutritionDraft.apiKey"
                        type="password"
                        autocomplete="off"
                        :placeholder="nutritionConfig?.has_api_key ? t.llmApiKeySavedPlaceholder.replace('{mask}', nutritionConfig.api_key_masked || '••••') : t.llmApiKeyPlaceholder"
                        data-testid="llm-api-key"
                      />
                    </div>
                    <label class="consent-check-row">
                      <input type="checkbox" v-model="nutritionDraft.allowRemoteApi" data-testid="llm-remote-consent" />
                      <span>{{ t.llmRemoteConsent }}</span>
                    </label>
                  </template>

                  <div class="btn-row">
                    <button
                      type="button"
                      class="glass-pill-btn primary-btn"
                      :disabled="maintenance || nutritionSaving"
                      @click="$emit('save-nutrition-config')"
                      data-testid="save-llm-config"
                    >{{ nutritionSaving ? t.loading : t.llmSaveBtn }}</button>
                    <button
                      v-if="nutritionDraft.provider === 'ollama'"
                      type="button"
                      class="glass-pill-btn"
                      :disabled="maintenance || nutritionSaving"
                      @click="$emit('probe-ollama')"
                      data-testid="probe-ollama"
                    >{{ t.llmProbeBtn }}</button>
                    <button
                      v-if="nutritionConfig?.enabled"
                      type="button"
                      class="glass-pill-btn"
                      :disabled="maintenance || nutritionBatchLoading"
                      @click="$emit('run-batch-nutrition')"
                      data-testid="batch-nutrition"
                    >{{ nutritionBatchLoading ? t.running : t.llmBatchBtn }}</button>
                  </div>
                  <p v-if="nutritionMessage" class="callout-banner" role="status" data-testid="llm-status-msg">{{ nutritionMessage }}</p>
                </div>
              </template>
            </section>

            <!-- TAB 4: DATA VAULT -->
            <section v-show="activeTab === 'vault'" class="pref-pane" :aria-label="t.dataManagement">
              <p v-if="!connected" class="hint-copy">{{ t.connectHint }}</p>
              <template v-else>
                <div class="pane-section">
                  <h4>{{ t.ioConsole }}</h4>
                  <p class="hint-copy">{{ t.ioHint }}</p>
                  <div class="grid-2 align-end">
                    <div class="field-block">
                      <label for="import-file">{{ t.importLabel }}</label>
                      <input
                        id="import-file"
                        class="glass-input file-input"
                        type="file"
                        accept=".csv,.json,.jsonl,text/csv,application/json"
                        @change="$emit('select-import', $event)"
                        :disabled="maintenance"
                        data-testid="import-file"
                      />
                    </div>
                    <button
                      type="button"
                      class="glass-pill-btn primary-btn"
                      @click="$emit('submit-import')"
                      :disabled="maintenance || !hasImportFile"
                      data-testid="import-submit"
                    >
                      {{ t.importBtn }}
                    </button>
                  </div>

                  <div class="grid-3 align-end">
                    <div class="field-block">
                      <label for="export-view">{{ t.exportViewLabel }}</label>
                      <select id="export-view" class="glass-select" v-model="exportOptions.view" :disabled="maintenance" data-testid="export-view">
                        <option value="analysis">{{ t.exportViews.analysis }}</option>
                        <option value="raw">{{ t.exportViews.raw }}</option>
                        <option value="training">{{ t.exportViews.training }}</option>
                        <option value="curated">{{ t.exportViews.curated }}</option>
                      </select>
                    </div>
                    <div class="field-block">
                      <label for="export-format">{{ t.exportFormatLabel }}</label>
                      <select id="export-format" class="glass-select" v-model="exportOptions.fmt" :disabled="maintenance" data-testid="export-format">
                        <option value="csv">CSV</option>
                        <option value="json">JSON</option>
                        <option value="jsonl">JSONL</option>
                      </select>
                    </div>
                    <button type="button" class="glass-pill-btn" @click="$emit('export-download')" :disabled="maintenance" data-testid="export-download">
                      {{ t.exportBtn }}
                    </button>
                  </div>
                </div>

                <div class="pane-section separated">
                  <h4>{{ t.dataManagement }}</h4>
                  <p class="hint-copy">{{ t.backupHint }}</p>
                  <p class="hint-copy">{{ t.deletionHint }}</p>
                  <div class="grid-2">
                    <div class="field-block">
                      <label for="backup-scope">{{ t.backupScopeLabel }}</label>
                      <select id="backup-scope" class="glass-select" v-model="backupOptions.scope" :disabled="maintenance" data-testid="backup-scope">
                        <option value="all">{{ t.backupScopeAll }}</option>
                        <option value="window">{{ t.backupScopeWindow.replace('{n}', analysisOptions.days) }}</option>
                      </select>
                    </div>
                    <div class="field-block">
                      <label for="restore-mode">{{ t.restoreModeLabel }}</label>
                      <select id="restore-mode" class="glass-select" v-model="backupOptions.restoreMode" :disabled="maintenance" data-testid="restore-mode">
                        <option value="replace">{{ t.restoreModeReplace }}</option>
                        <option value="merge">{{ t.restoreModeMerge }}</option>
                      </select>
                    </div>
                  </div>

                  <div class="btn-row">
                    <button type="button" class="glass-pill-btn" @click="$emit('refresh-records')" :disabled="maintenance || recordsLoading" data-testid="refresh-records">
                      {{ recordsLoading ? t.loading : t.refresh }}
                    </button>
                    <button type="button" class="glass-pill-btn primary-btn" @click="$emit('backup')" :disabled="maintenance" data-testid="backup">
                      {{ t.backup }}
                    </button>
                  </div>

                  <div class="grid-2 align-end">
                    <div class="field-block">
                      <label for="restore-file">{{ t.restoreFile }}</label>
                      <input
                        id="restore-file"
                        class="glass-input file-input"
                        type="file"
                        accept=".json,application/json"
                        @change="$emit('select-backup', $event)"
                        :disabled="maintenance"
                        data-testid="restore-file"
                      />
                    </div>
                    <button type="button" class="glass-pill-btn" @click="$emit('restore')" :disabled="maintenance || !hasRestoreFile" data-testid="restore">
                      {{ backupOptions.restoreMode === 'merge' ? t.restoreMergeBtn : t.restore }}
                    </button>
                  </div>

                  <div class="field-block">
                    <label for="delete-record-id">{{ t.chooseRecord }}</label>
                    <select
                      id="delete-record-id"
                      class="glass-select"
                      :value="deleteRecordId"
                      @change="$emit('update:deleteRecordId', $event.target.value)"
                      :disabled="maintenance"
                      data-testid="delete-record-id"
                    >
                      <option value="">{{ t.chooseRecord }}</option>
                      <option v-for="item in items" :key="item.id" :value="String(item.id)">
                        #{{ item.id }} {{ item.title || t.untitled }}
                      </option>
                    </select>
                    <span class="hint-copy">{{ t.selectionHint }}</span>
                  </div>

                  <div class="btn-row">
                    <button
                      type="button"
                      class="glass-pill-btn"
                      @click="$emit('delete-record', deleteRecordId)"
                      :disabled="maintenance || !deleteRecordId"
                      data-testid="delete-record"
                    >
                      {{ t.deleteRecord }}
                    </button>
                    <button
                      type="button"
                      class="glass-pill-btn danger-btn"
                      @click="$emit('delete-all')"
                      :disabled="maintenance"
                      data-testid="delete-all"
                    >
                      {{ t.deleteAll }}
                    </button>
                  </div>
                </div>
              </template>
            </section>

            <p v-if="maintenanceMessage" class="callout-banner" role="status" data-testid="data-result">
              {{ maintenanceMessage }}
            </p>
          </div>
        </div>
      </div>
    </div>
  </transition>
</template>

<script setup>
import { ref, computed, watch, nextTick } from 'vue'
import { formatDwellDuration } from '../dashboard-data.js'
import { ACCENT_PRESETS, DEFAULT_FONT } from '../i18n/messages.js'

const props = defineProps({
  open: { type: Boolean, default: false },
  activeTab: { type: String, default: 'connection' },
  settings: { type: Object, required: true },
  t: { type: Object, required: true },
  serviceOnline: { type: Boolean, default: null },
  healthChecking: { type: Boolean, default: false },
  connected: { type: Boolean, default: false },
  pairing: { type: Boolean, default: false },
  keyDraft: { type: String, default: '' },
  connectionMessage: { type: String, default: '' },
  pendingPairings: { type: Array, default: null },
  pairingsLoading: { type: Boolean, default: false },
  maintenance: { type: Boolean, default: false },
  maintenanceMessage: { type: String, default: '' },
  analysisLoading: { type: Boolean, default: false },
  analysisOptions: { type: Object, required: true },
  exportOptions: { type: Object, required: true },
  backupOptions: { type: Object, required: true },
  summaryData: { type: Object, default: null },
  summaryLoading: { type: Boolean, default: false },
  attentionData: { type: Object, default: null },
  attentionLoading: { type: Boolean, default: false },
  historyData: { type: Object, default: null },
  historyLoading: { type: Boolean, default: false },
  inferenceData: { type: Object, default: null },
  inferenceLoading: { type: Boolean, default: false },
  summaryError: { type: String, default: '' },
  recordsLoading: { type: Boolean, default: false },
  hasImportFile: { type: Boolean, default: false },
  hasRestoreFile: { type: Boolean, default: false },
  items: { type: Array, default: () => [] },
  deleteRecordId: { type: String, default: '' },
  nutritionConfig: { type: Object, default: null },
  nutritionDraft: {
    type: Object,
    default: () => ({
      provider: 'disabled',
      baseUrl: 'http://127.0.0.1:11434',
      model: 'qwen2.5:3b',
      apiKey: '',
      allowRemoteApi: false,
    }),
  },
  nutritionSaving: { type: Boolean, default: false },
  nutritionBatchLoading: { type: Boolean, default: false },
  nutritionMessage: { type: String, default: '' },
})

defineEmits([
  'close',
  'update:activeTab',
  'update:keyDraft',
  'update:deleteRecordId',
  'connect',
  'disconnect',
  'probe-health',
  'check-pairings',
  'resolve-pairing',
  'toggle-theme',
  'run-summary',
  'run-attention',
  'load-history',
  'check-inference',
  'reindex-embeddings',
  'save-nutrition-config',
  'probe-ollama',
  'run-batch-nutrition',
  'select-import',
  'submit-import',
  'export-download',
  'refresh-records',
  'backup',
  'select-backup',
  'restore',
  'delete-record',
  'delete-all',
])

const modalRef = ref(null)
const scrollAreaRef = ref(null)
const accentPresets = ACCENT_PRESETS
const defaultFont = DEFAULT_FONT
const formatDwell = ms => formatDwellDuration(ms)

const llmPresets = [
  { id: 'deepseek', label: 'DeepSeek', url: 'https://api.deepseek.com/v1', model: 'deepseek-chat', remote: true },
  { id: 'qwen', label: '通义千问 Qwen', url: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-plus', remote: true },
  { id: 'silicon', label: 'SiliconFlow', url: 'https://api.siliconflow.cn/v1', model: 'Qwen/Qwen2.5-7B-Instruct', remote: true },
  { id: 'lmstudio', label: 'LM Studio (127.0.0.1)', url: 'http://127.0.0.1:1234/v1', model: 'local-model', remote: false },
]

function selectLlmProvider(provider) {
  if (!props.nutritionDraft) return
  props.nutritionDraft.provider = provider
  if (provider === 'ollama' && (!props.nutritionDraft.baseUrl || props.nutritionDraft.baseUrl.includes('api.'))) {
    props.nutritionDraft.baseUrl = 'http://127.0.0.1:11434'
    props.nutritionDraft.model = props.nutritionConfig?.ollama_models?.[0] || 'qwen2.5:3b'
  } else if (provider === 'openai_compatible' && props.nutritionDraft.baseUrl === 'http://127.0.0.1:11434') {
    props.nutritionDraft.baseUrl = 'https://api.deepseek.com/v1'
    props.nutritionDraft.model = 'deepseek-chat'
    props.nutritionDraft.allowRemoteApi = true
  }
}

function applyPreset(preset) {
  if (!props.nutritionDraft) return
  props.nutritionDraft.baseUrl = preset.url
  props.nutritionDraft.model = preset.model
  props.nutritionDraft.allowRemoteApi = preset.remote
}

const isPresetColor = computed(() => (
  accentPresets.some(p => p.hex.toLowerCase() === String(props.settings.themeColor || '').toLowerCase())
))

const currentHeading = computed(() => {
  if (props.activeTab === 'appearance') return props.t.sysUi
  if (props.activeTab === 'engine') return props.t.analysisConsole
  if (props.activeTab === 'vault') return props.t.dataManagement
  return props.t.connection
})

watch(
  () => props.activeTab,
  () => {
    if (scrollAreaRef.value) scrollAreaRef.value.scrollTop = 0
  }
)

watch(
  () => props.open,
  async isOpen => {
    if (isOpen) {
      await nextTick()
      if (scrollAreaRef.value) scrollAreaRef.value.scrollTop = 0
      modalRef.value?.focus()
    }
  }
)
</script>

<style scoped>
.pref-backdrop {
  position: fixed;
  inset: 0;
  z-index: 1050;
  background: var(--backdrop-scrim);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 20px;
  overscroll-behavior: contain;
}

.preferences-modal {
  width: min(780px, 94vw);
  height: min(640px, 86dvh);
  min-height: min(360px, 86dvh);
  max-height: 86dvh;
  background: var(--glass-bg-elevated);
  box-shadow: var(--glass-inner-bevel), var(--glass-shadow);
  display: grid;
  grid-template-columns: 204px minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr);
  overflow: hidden;
  outline: none;
}

.pref-sidebar {
  padding: 22px 14px 18px;
  border-right: 1px solid var(--hairline);
  background: var(--glass-bg-subtle);
  display: flex;
  flex-direction: column;
  gap: 18px;
  min-height: 0;
  overflow-y: auto;
  overscroll-behavior: contain;
}

.pref-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 0 10px;
}
.pref-orb {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}
.pref-brand-title {
  font-size: 0.86rem;
  font-weight: 640;
  color: var(--text-primary);
}

.pref-nav {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.pref-tab-btn {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  padding: 9px 12px;
  border-radius: 10px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-secondary);
  font: inherit;
  font-size: 0.84rem;
  font-weight: 520;
  cursor: pointer;
  text-align: left;
  transition: background-color 0.18s ease, color 0.18s ease;
}
.pref-tab-btn:hover {
  background: var(--glass-bg-subtle);
  color: var(--text-primary);
}
.pref-tab-btn.active {
  background: color-mix(in srgb, var(--primary-color) 14%, transparent);
  border-color: color-mix(in srgb, var(--primary-color) 34%, transparent);
  color: var(--text-primary);
  font-weight: 600;
}
.pref-tab-btn svg {
  flex-shrink: 0;
  opacity: 0.82;
}
.pref-tab-btn.active svg {
  color: var(--primary-color);
  opacity: 1;
}

.pref-sidebar-foot {
  margin-top: auto;
  padding: 0 8px;
}

.service-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.74rem;
  padding: 3px 10px;
  border-radius: 999px;
  border: 1px solid var(--hairline);
  color: var(--text-tertiary);
}
.service-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}
.service-pill.is-online {
  color: #10b981;
  border-color: rgba(16, 185, 129, 0.34);
  background: rgba(16, 185, 129, 0.08);
}
.service-pill.is-offline {
  color: #f43f5e;
  border-color: rgba(244, 63, 94, 0.34);
  background: rgba(244, 63, 94, 0.08);
}

.pref-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  height: 100%;
  overflow: hidden;
}

.pref-header {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 18px 24px 14px;
  border-bottom: 1px solid var(--hairline);
}
.pref-header h3 {
  margin: 0;
  font-size: 1.02rem;
  font-weight: 640;
  letter-spacing: -0.015em;
}
.icon-close-btn {
  width: 30px;
  height: 30px;
  padding: 0;
}

.pref-scroll-area {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overscroll-behavior: contain;
  scrollbar-gutter: stable;
  scrollbar-width: thin;
  scrollbar-color: color-mix(in srgb, var(--text-tertiary) 45%, transparent) transparent;
  padding: 20px 20px 28px 24px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.pref-scroll-area::-webkit-scrollbar {
  width: 8px;
}
.pref-scroll-area::-webkit-scrollbar-track {
  background: transparent;
  margin: 6px 0;
}
.pref-scroll-area::-webkit-scrollbar-thumb {
  background: color-mix(in srgb, var(--text-tertiary) 42%, transparent);
  border-radius: 999px;
  border: 2px solid transparent;
  background-clip: padding-box;
}
.pref-scroll-area::-webkit-scrollbar-thumb:hover {
  background: color-mix(in srgb, var(--primary-color) 65%, var(--text-secondary));
  border: 2px solid transparent;
  background-clip: padding-box;
}

.pref-pane,
.pane-section {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.pane-section.separated {
  padding-top: 16px;
  border-top: 1px solid var(--hairline);
}
.pane-section h4 {
  margin: 0;
  font-size: 0.88rem;
  font-weight: 620;
  color: var(--text-primary);
}
.group-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.stack-form,
.field-block {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.field-block label {
  font-size: 0.78rem;
  font-weight: 560;
  color: var(--text-secondary);
}

.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
}
.align-end {
  align-items: end;
}

.btn-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.hint-copy {
  margin: 0;
  font-size: 0.79rem;
  line-height: 1.55;
  color: var(--text-tertiary);
}
.status-micro {
  font-size: 0.77rem;
  color: var(--text-tertiary);
}

.callout-banner {
  margin: 0;
  padding: 8px 12px;
  border-radius: 10px;
  font-size: 0.81rem;
  background: color-mix(in srgb, var(--primary-color) 10%, var(--glass-bg-subtle));
  border-left: 2px solid var(--primary-color);
  color: var(--text-primary);
}

.segmented-switch {
  display: grid;
  grid-template-columns: 1fr 1fr;
  padding: 3px;
  border-radius: 10px;
  background: var(--input-bg);
  border: 1px solid var(--hairline-strong);
  cursor: pointer;
}
.seg-option {
  text-align: center;
  padding: 5px 8px;
  border-radius: 7px;
  font-size: 0.8rem;
  color: var(--text-tertiary);
  transition: all 0.18s ease;
}
.seg-option.active {
  background: color-mix(in srgb, var(--primary-color) 20%, transparent);
  color: var(--text-primary);
  font-weight: 600;
}

/* Circular Swatch Bar + Conic Prism Wheel (replaces ugly rectangular browser color input) */
.swatch-bar {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.swatch-dot {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  border: 2px solid transparent;
  cursor: pointer;
  transition: transform 0.18s var(--spring-out);
}
.swatch-dot.selected {
  transform: scale(1.12);
  border-color: var(--text-primary);
}

.conic-wheel-swatch {
  position: relative;
  width: 26px;
  height: 26px;
  border-radius: 50%;
  padding: 3px;
  background: conic-gradient(from 90deg, #38bdf8, #818cf8, #c084fc, #f43f5e, #f59e0b, #10b981, #38bdf8);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
}
.conic-wheel-swatch.selected {
  box-shadow: 0 0 0 2px var(--text-primary);
}
.conic-inner-dot {
  width: 100%;
  height: 100%;
  border-radius: 50%;
  border: 1.5px solid var(--glass-bg-elevated);
}
.sr-color-input {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  opacity: 0;
  cursor: pointer;
  border: none;
  padding: 0;
}

.telemetry-card {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border-radius: 10px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
  font-size: 0.8rem;
}
.telemetry-kv {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}
.mini-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}
.micro-pill {
  font-size: 0.72rem;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--glass-bg-subtle);
  border: 1px solid var(--hairline);
  color: var(--text-secondary);
}

.compact-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.compact-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 7px 11px;
  border-radius: 9px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
  font-size: 0.79rem;
}
.code-chip {
  color: var(--primary-color);
}
.inline-actions {
  display: inline-flex;
  gap: 6px;
}
.mini-btn {
  padding: 3px 10px;
  font-size: 0.74rem;
}
.file-input {
  padding: 6px 8px;
  font-size: 0.78rem;
}

.llm-mode-tabs {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 5px;
  padding: 4px;
  border-radius: 10px;
  background: var(--input-bg);
  border: 1px solid var(--hairline);
}
.llm-mode-tab {
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-secondary);
  border-radius: 7px;
  padding: 6px 8px;
  font: inherit;
  font-size: 0.76rem;
  font-weight: 560;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}
.llm-mode-tab.active {
  background: color-mix(in srgb, var(--primary-color) 18%, transparent);
  border-color: color-mix(in srgb, var(--primary-color) 48%, transparent);
  color: var(--text-primary);
  font-weight: 640;
}
.preset-pills {
  margin-top: 2px;
}
.clickable-preset {
  cursor: pointer;
  border: 1px solid var(--hairline-strong);
  transition: border-color 0.16s ease, color 0.16s ease;
}
.clickable-preset:hover {
  border-color: var(--primary-color);
  color: var(--text-primary);
}
.consent-check-row {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  font-size: 0.76rem;
  line-height: 1.45;
  color: var(--text-secondary);
  cursor: pointer;
}
.consent-check-row input[type="checkbox"] {
  margin-top: 2px;
  accent-color: var(--primary-color);
}
.accent-micro-pill {
  border-color: color-mix(in srgb, var(--primary-color) 42%, transparent);
  color: var(--primary-color);
}
.ok-micro {
  color: #10b981;
}
.warn-micro {
  color: #f59e0b;
}

.pref-fade-enter-active,
.pref-fade-leave-active {
  transition: opacity 0.22s var(--spring-out);
}
.pref-fade-enter-from,
.pref-fade-leave-to {
  opacity: 0;
}

@media (max-width: 720px) {
  .preferences-modal {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto minmax(0, 1fr);
    height: min(680px, 88dvh);
    max-height: 88dvh;
  }
  .pref-sidebar {
    border-right: none;
    border-bottom: 1px solid var(--hairline);
    padding: 12px;
    gap: 10px;
  }
  .pref-nav {
    flex-direction: row;
    overflow-x: auto;
  }
  .grid-2,
  .grid-3 {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
