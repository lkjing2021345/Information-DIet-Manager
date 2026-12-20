<template>
  <div class="dashboard-container" :style="customStyles" :class="{'light-mode': settings.isLightMode}">
    <div class="global-loading" v-if="analysis.status === 'loading'" role="status">
      <div class="cyber-spinner"></div><div class="loading-text">{{ t.running }}</div>
    </div>
    <header class="tech-header" :inert="drawerOpen">
      <h1 class="glow-text">Information Diet Manager <span class="version-tag">v2.0 PRO</span></h1>
      <div class="header-actions">
        <div class="settings-wrapper" @keydown.esc.stop="closeSettings">
          <button ref="settingsButton" class="icon-btn" @click="showSettings = !showSettings" title="设置 / Settings" aria-label="设置 / Settings" :aria-expanded="showSettings" aria-controls="ui-settings" data-testid="settings-toggle">
            <svg viewBox="0 0 24 24" width="24" height="24" stroke="currentColor" stroke-width="2" fill="none"><circle cx="12" cy="12" r="3"></circle><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"></path></svg>
          </button>
          <div id="ui-settings" class="settings-panel tech-card" v-show="showSettings">
            <h3>{{ t.sysUi }}</h3>
            <div class="console-group">
              <div class="setting-item"><label for="ui-language">{{ t.langLabel }}</label>
                <select id="ui-language" v-model="settings.lang"><option value="zh">🇨🇳 简体中文 (Chinese)</option><option value="en">🇺🇸 English (英文)</option></select>
              </div>
              <div class="setting-item"><label id="ui-mode-label">{{ t.visMode }}</label>
                <div class="theme-switch" role="switch" tabindex="0" aria-labelledby="ui-mode-label" :aria-checked="settings.isLightMode" data-testid="theme-toggle" @click="toggleTheme" @keydown.space.prevent="toggleTheme" @keydown.enter.prevent="toggleTheme">
                  <div class="switch-bg" :class="{ 'is-light': settings.isLightMode }"></div>
                  <span class="switch-label" :class="{ active: !settings.isLightMode }">{{ t.dark }}</span><span class="switch-label" :class="{ active: settings.isLightMode }">{{ t.light }}</span>
                </div>
              </div>
              <div class="setting-item"><label for="ui-color">{{ t.color }}</label><input id="ui-color" type="color" v-model="settings.themeColor"></div>
              <div class="setting-item compact-bottom"><label for="ui-font">{{ t.font }}</label>
                <select id="ui-font" v-model="settings.fontFamily">
                  <option value="'Segoe UI', 'Microsoft YaHei', sans-serif">UI Sans-serif (现代无衬线)</option>
                  <option value="Helvetica, Arial, sans-serif">Helvetica (经典纯净)</option>
                  <option value="'Times New Roman', Times, serif">Times New Roman (衬线阅读)</option>
                  <option value="'Courier New', Courier, monospace">Courier Code (极客等宽)</option>
                </select>
              </div>
            </div>

            <section class="api-settings" :aria-label="t.connection">
              <div class="section-head">
                <h3>{{ t.connection }}</h3>
                <span class="service-pill" :class="serviceOnline === true ? 'is-online' : serviceOnline === false ? 'is-offline' : ''" data-testid="service-health">
                  {{ serviceOnline === true ? t.serviceOnline : serviceOnline === false ? t.serviceOffline : t.serviceChecking }}
                </span>
              </div>
              <p class="interface-hint">{{ t.keyHint }}</p>
              <form class="setting-item compact-bottom" @submit.prevent="connect">
                <input v-if="!connected" v-model="keyDraft" type="password" autocomplete="off" :aria-label="t.adminKey" :placeholder="t.adminKey" data-testid="admin-key">
                <div class="btn-row">
                  <button v-if="!connected" class="interface-btn" :disabled="pairing || !keyDraft.trim()" data-testid="connect">{{ pairing ? t.loading : t.connect }}</button>
                  <button v-else type="button" class="interface-btn" @click="disconnect" data-testid="disconnect">{{ t.disconnect }}</button>
                  <button type="button" class="interface-btn ghost-btn" @click="probeHealth" :disabled="healthChecking" data-testid="check-health">{{ t.pingBtn }}</button>
                </div>
                <div v-if="connected" class="btn-row">
                  <button type="button" class="interface-btn ghost-btn" @click="loadPendingPairings" :disabled="maintenance || pairingsLoading" data-testid="check-pairings">{{ pairingsLoading ? t.loading : t.checkPairingsBtn }}</button>
                </div>
                <ul v-if="connected && pendingPairings !== null" class="history-list" data-testid="pending-pairings">
                  <li v-if="!pendingPairings.length" class="interface-hint">{{ t.noPendingPairings }}</li>
                  <li v-for="req in pendingPairings" :key="req.requestId" class="history-row">
                    <span>{{ req.clientName }} · <strong>{{ req.verificationCode }}</strong></span>
                    <span>
                      <button type="button" class="interface-btn" style="padding: 2px 8px; font-size: 0.74rem;" @click="resolvePairing(req.requestId, true)" :data-testid="'approve-pairing-' + req.requestId">{{ t.approvePairBtn }}</button>
                      <button type="button" class="interface-btn danger-btn" style="padding: 2px 8px; font-size: 0.74rem; margin-left: 4px;" @click="resolvePairing(req.requestId, false)" :data-testid="'reject-pairing-' + req.requestId">{{ t.rejectPairBtn }}</button>
                    </span>
                  </li>
                </ul>
                <span class="interface-hint">{{ connected ? t.connected : t.disconnected }}</span>
              </form>
              <p v-if="connectionMessage" class="interface-hint" role="status">{{ connectionMessage }}</p>
            </section>

            <section v-if="connected" class="api-settings" :aria-label="t.analysisConsole">
              <h3>{{ t.analysisConsole }}</h3>
              <div class="console-group">
                <div class="setting-grid-2">
                  <div class="setting-item compact-bottom">
                    <label for="analysis-days">{{ t.windowDaysLabel }}</label>
                    <select id="analysis-days" v-model.number="analysisOptions.days" :disabled="analysis.status === 'loading'" data-testid="analysis-days">
                      <option :value="7">7 {{ t.daysUnit }}</option>
                      <option :value="14">14 {{ t.daysUnit }}</option>
                      <option :value="30">30 {{ t.daysUnit }}</option>
                      <option :value="90">90 {{ t.daysUnit }}</option>
                    </select>
                  </div>
                  <div class="setting-item compact-bottom">
                    <label for="analysis-timezone">{{ t.timezoneLabel }}</label>
                    <select id="analysis-timezone" v-model="analysisOptions.timezone" :disabled="analysis.status === 'loading'" data-testid="analysis-timezone">
                      <option value="utc">UTC</option>
                      <option value="local">{{ t.localTzOption }}</option>
                    </select>
                  </div>
                </div>
                <div class="setting-item compact-bottom">
                  <label for="analysis-cache-mode">{{ t.cacheModeLabel }}</label>
                  <select id="analysis-cache-mode" v-model="analysisOptions.cacheMode" :disabled="analysis.status === 'loading'" data-testid="analysis-cache-mode">
                    <option value="force">{{ t.forceRecompute }}</option>
                    <option value="reuse">{{ t.reuseCache }}</option>
                  </select>
                </div>
              </div>
              <div class="console-group">
                <div class="btn-row">
                  <button type="button" class="interface-btn" @click="runLibrarySummary" :disabled="maintenance || summaryLoading" data-testid="run-summary">{{ summaryLoading ? t.loading : t.runSummary }}</button>
                  <button type="button" class="interface-btn ghost-btn" @click="runAttentionSummary" :disabled="maintenance || attentionLoading" data-testid="run-attention">{{ attentionLoading ? t.loading : t.runAttention }}</button>
                  <button type="button" class="interface-btn ghost-btn" @click="loadAnalysisHistory" :disabled="maintenance || historyLoading" data-testid="load-history">{{ historyLoading ? t.loading : t.loadHistory }}</button>
                </div>
                <div class="btn-row">
                  <button type="button" class="interface-btn ghost-btn" @click="loadInferenceStatus" :disabled="maintenance || inferenceLoading" data-testid="check-inference">{{ inferenceLoading ? t.loading : t.checkInferenceBtn }}</button>
                  <button type="button" class="interface-btn ghost-btn" @click="reindexEmbeddings" :disabled="maintenance" data-testid="reindex-embeddings">{{ t.reindexBtn }}</button>
                </div>
                <div v-if="inferenceData" class="mini-stat-box" data-testid="inference-status">
                  <div class="mini-stat-row">
                    <span>{{ t.infEmbedLabel }}: <strong>{{ inferenceData.embeddingModel }} ({{ inferenceData.embeddingDim }}d)</strong></span>
                    <span>ORT: <strong>{{ inferenceData.onnxInstalled ? 'ONNX' : t.infBuiltin }}</strong></span>
                  </div>
                  <div class="mini-stat-row">
                    <span>{{ t.infSyncedLabel }}: <strong>{{ inferenceData.indexedActive }}/{{ inferenceData.totalItems }}</strong></span>
                    <span>{{ t.infClsLabel }}: <strong>{{ inferenceData.classifierBackend }}</strong></span>
                  </div>
                </div>
                <div v-if="summaryData" class="mini-stat-box" data-testid="library-summary">
                  <div class="mini-stat-row">
                    <span>{{ t.summaryTotal }}: <strong>{{ summaryData.totalCount }}</strong></span>
                    <span>{{ t.summaryRepeat }}: <strong>{{ summaryData.repeatPercent !== null ? `${summaryData.repeatPercent}%` : '—' }}</strong></span>
                  </div>
                  <div class="mini-pills">
                    <span v-for="(val, chKey) in summaryData.channels" :key="chKey" class="mini-pill">{{ t.channelNames[chKey] || chKey }}: {{ val }}</span>
                  </div>
                </div>
                <div v-if="attentionData" class="mini-stat-box" data-testid="attention-summary">
                  <div class="mini-stat-row">
                    <span>{{ t.attVisits }}: <strong>{{ attentionData.totalVisits }}</strong></span>
                    <span>{{ t.attDwell }}: <strong>{{ formatDwellDuration(attentionData.totalDwellMs) || '—' }}</strong></span>
                  </div>
                  <div class="mini-stat-row">
                    <span>{{ t.attDeep }}: <strong>{{ attentionData.deepPercent !== null ? `${attentionData.deepPercent}%` : '—' }}</strong></span>
                    <span>{{ t.attSwitch }}: <strong>{{ attentionData.switchPercent !== null ? `${attentionData.switchPercent}%` : '—' }}</strong></span>
                  </div>
                </div>
                <ul v-if="historyData" class="history-list" data-testid="analysis-history">
                  <li v-if="!historyData.runs.length" class="interface-hint">{{ t.noHistory }}</li>
                  <li v-for="run in historyData.runs" :key="run.id" class="history-row">
                    <span>#{{ run.id }} · {{ run.day }}</span>
                    <span>{{ run.totalCount }}p · {{ run.repeatPercent !== null ? `${run.repeatPercent}%` : '—' }}</span>
                  </li>
                </ul>
                <p v-if="summaryError" class="interface-hint" role="status">{{ summaryError }}</p>
              </div>
            </section>

            <section v-if="connected" class="api-settings" :aria-label="t.ioConsole">
              <h3>{{ t.ioConsole }}</h3>
              <p class="interface-hint">{{ t.ioHint }}</p>
              <div class="console-group">
                <div class="setting-item compact-bottom">
                  <label for="import-file">{{ t.importLabel }}</label>
                  <input id="import-file" type="file" accept=".csv,.json,.jsonl,text/csv,application/json" @change="selectImportFile" :disabled="maintenance" data-testid="import-file">
                  <button type="button" class="interface-btn" @click="submitImport" :disabled="maintenance || !importFile" data-testid="import-submit">{{ t.importBtn }}</button>
                </div>
              </div>
              <div class="console-group">
                <div class="setting-grid-2">
                  <div class="setting-item compact-bottom">
                    <label for="export-view">{{ t.exportViewLabel }}</label>
                    <select id="export-view" v-model="exportOptions.view" :disabled="maintenance" data-testid="export-view">
                      <option value="analysis">{{ t.exportViews.analysis }}</option>
                      <option value="raw">{{ t.exportViews.raw }}</option>
                      <option value="training">{{ t.exportViews.training }}</option>
                    </select>
                  </div>
                  <div class="setting-item compact-bottom">
                    <label for="export-format">{{ t.exportFormatLabel }}</label>
                    <select id="export-format" v-model="exportOptions.fmt" :disabled="maintenance" data-testid="export-format">
                      <option value="csv">CSV</option>
                      <option value="json">JSON</option>
                      <option value="jsonl">JSONL</option>
                    </select>
                  </div>
                </div>
                <button type="button" class="interface-btn" @click="downloadExport" :disabled="maintenance" data-testid="export-download">{{ t.exportBtn }}</button>
              </div>
            </section>

            <section v-if="connected" class="api-settings" :aria-label="t.dataManagement">
              <h3>{{ t.dataManagement }}</h3>
              <div class="console-group">
                <div class="setting-item compact-bottom">
                  <label for="records-query">{{ t.searchLabel }}</label>
                  <input id="records-query" type="search" v-model="filterDraft.q" :placeholder="t.searchPlaceholder" maxlength="200" :disabled="maintenance || recordsLoading || rankedLoading" @keydown.enter.prevent="applyRecordFilters" data-testid="records-query">
                  <div class="dual-row">
                    <select v-model="filterDraft.mode" :aria-label="t.searchModeLabel" :disabled="maintenance || recordsLoading || rankedLoading" data-testid="search-mode">
                      <option value="snapshot">{{ t.searchModes.snapshot }}</option>
                      <option value="hybrid">{{ t.searchModes.hybrid }}</option>
                      <option value="semantic">{{ t.searchModes.semantic }}</option>
                      <option value="fts">{{ t.searchModes.fts }}</option>
                    </select>
                    <select v-model="filterDraft.source" :aria-label="t.sourceFilterLabel" :disabled="maintenance || recordsLoading || rankedLoading" data-testid="records-source">
                      <option value="">{{ t.allSources }}</option>
                      <option value="plugin">{{ t.plugin }}</option>
                      <option value="import">{{ t.imported }}</option>
                    </select>
                  </div>
                  <div class="btn-row">
                    <button type="button" class="interface-btn" @click="applyRecordFilters" :disabled="maintenance || recordsLoading || rankedLoading" data-testid="apply-filter">{{ t.filterBtn }}</button>
                    <button type="button" class="interface-btn ghost-btn" @click="clearRecordFilters" :disabled="maintenance || recordsLoading || rankedLoading || (!hasActiveFilters && !filterDraft.q && !filterDraft.source && !rankedData)" data-testid="clear-filter">{{ t.resetFilterBtn }}</button>
                  </div>
                  <ul v-if="rankedData" class="history-list" data-testid="ranked-search-results">
                    <li v-if="!rankedData.items.length" class="interface-hint">{{ t.noRecords }}</li>
                    <li v-for="hit in rankedData.items" :key="hit.id" class="history-row">
                      <span>{{ (hit.title || t.untitled).slice(0, 26) }}</span>
                      <span>{{ hit.search_meta?.match_type || rankedData.mode }} · {{ hit.search_meta?.score?.toFixed?.(3) ?? '—' }}</span>
                    </li>
                  </ul>
                </div>
              </div>
              <p class="interface-hint">{{ t.backupHint }}</p>
              <p class="interface-hint">{{ t.deletionHint }}</p>
              <div class="setting-item compact-bottom">
                <div class="dual-row">
                  <div class="setting-item compact-bottom">
                    <label for="backup-scope">{{ t.backupScopeLabel }}</label>
                    <select id="backup-scope" v-model="backupOptions.scope" :disabled="maintenance" data-testid="backup-scope">
                      <option value="all">{{ t.backupScopeAll }}</option>
                      <option value="window">{{ t.backupScopeWindow.replace('{n}', analysisOptions.days) }}</option>
                    </select>
                  </div>
                  <div class="setting-item compact-bottom">
                    <label for="restore-mode">{{ t.restoreModeLabel }}</label>
                    <select id="restore-mode" v-model="backupOptions.restoreMode" :disabled="maintenance" data-testid="restore-mode">
                      <option value="replace">{{ t.restoreModeReplace }}</option>
                      <option value="merge">{{ t.restoreModeMerge }}</option>
                    </select>
                  </div>
                </div>
                <div class="btn-row">
                  <button class="interface-btn" @click="fetchRecords()" :disabled="maintenance || recordsLoading" data-testid="refresh-records">{{ recordsLoading ? t.loading : t.refresh }}</button>
                  <button class="interface-btn" @click="downloadBackup" :disabled="maintenance" data-testid="backup">{{ t.backup }}</button>
                </div>
                <label for="restore-file">{{ t.restoreFile }}</label><input id="restore-file" type="file" accept=".json,application/json" @change="selectBackup" :disabled="maintenance" data-testid="restore-file">
                <button class="interface-btn" @click="restoreBackup" :disabled="maintenance || !restoreFile" data-testid="restore">{{ backupOptions.restoreMode === 'merge' ? t.restoreMergeBtn : t.restore }}</button>
                <label for="delete-record-id">{{ t.chooseRecord }}</label>
                <select id="delete-record-id" v-model="deleteRecordId" :disabled="maintenance" data-testid="delete-record-id">
                  <option value="">{{ t.chooseRecord }}</option><option v-for="item in records.items" :key="item.id" :value="String(item.id)">{{ item.id }} · {{ item.title || t.untitled }}</option>
                </select>
                <p class="interface-hint">{{ t.selectionHint }}</p>
                <button type="button" class="interface-btn ghost-btn" @click="loadSimilarRecords(deleteRecordId)" :disabled="maintenance || !deleteRecordId || similarLoading" data-testid="find-similar">{{ similarLoading ? t.loading : t.findSimilarBtn }}</button>
                <ul v-if="similarData" class="history-list" data-testid="similar-records">
                  <li v-if="!similarData.items.length" class="interface-hint">{{ t.noSimilar }}</li>
                  <li v-for="sim in similarData.items" :key="sim.id" class="history-row">
                    <span>{{ (sim.title || t.untitled).slice(0, 28) }}</span>
                    <span>{{ sim.similarity_score != null ? `${Math.round(sim.similarity_score * 100)}%` : '—' }}</span>
                  </li>
                </ul>
                <div class="btn-row">
                  <button class="interface-btn" @click="deleteRecord(deleteRecordId)" :disabled="maintenance || !deleteRecordId" data-testid="delete-record">{{ t.deleteRecord }}</button>
                  <button class="interface-btn danger-btn" @click="deleteAll" :disabled="maintenance" data-testid="delete-all">{{ t.deleteAll }}</button>
                </div>
              </div>
              <p v-if="maintenanceMessage" class="interface-hint status-callout" role="status" data-testid="data-result">{{ maintenanceMessage }}</p>
            </section>
          </div>
        </div>
        <div class="status-badge status-normal">{{ t.experimental }}: <span class="score">{{ connected ? t.connected : t.disconnected }}</span></div>
      </div>
    </header>
    <div class="summary-card tech-card" :inert="drawerOpen" :style="{ borderLeftColor: settings.themeColor }">
      <div class="icon-pulse" :style="{ backgroundColor: settings.themeColor, boxShadow: `0 0 0 0 ${settings.themeColor}80` }"></div>
      <div class="summary-content" style="flex: 1;">
        <div class="card-title-row">
          <h2>{{ t.report }}: {{ categoryLabel(category) }} <span class="hint-text">{{ t.hint }}</span></h2>
          <div class="card-actions">
            <button class="force-refresh-btn" :style="accentStyle" @click="runAnalysis" :disabled="!connected || maintenance || analysis.status === 'loading'" :title="t.analysisLimit" data-testid="run-analysis">
              <svg viewBox="0 0 24 24" width="14" height="14" stroke="currentColor" stroke-width="2" fill="none" :class="{ 'spin-anim': analysis.status === 'loading' }"><polyline points="23 4 23 10 17 10"></polyline><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path></svg>
              {{ analysis.status === 'loading' ? t.running : t.run }}
            </button>
            <button ref="recordsButton" class="trace-btn" :style="{ ...accentStyle, backgroundColor: `${settings.themeColor}15` }" @click="openRecords" :disabled="!connected || maintenance" data-testid="records-toggle">
              <svg viewBox="0 0 24 24" width="16" height="16" stroke="currentColor" stroke-width="2" fill="none"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>{{ t.traceBtn }}
            </button>
          </div>
        </div>
        <p class="summary-text"><strong data-testid="saved-total">{{ records.total ?? '—' }}</strong> {{ hasActiveFilters ? t.filteredPages : t.savedPages }} · {{ t.recordLimit }}<br>
          <span v-if="!connected">{{ t.connectHint }} </span><span role="status" aria-live="polite" data-testid="analysis-status">{{ analysisMessage }}</span>
        </p>
        <div v-if="hasActiveFilters" class="telemetry-strip" data-testid="active-filter-strip">
          <span class="cyber-pill">{{ t.activeFilterBadge }}: {{ activeFilterSummary }}</span>
        </div>
        <div v-if="analysis.status === 'ready'" class="telemetry-strip" data-testid="analysis-telemetry">
          <span class="cyber-pill">{{ analysis.dateTimezone }} · {{ analysis.cached ? t.cachedHitBadge : t.freshComputeBadge }}</span>
          <span v-if="peakHourLabel" class="cyber-pill">{{ t.peakHour }}: {{ peakHourLabel }}</span>
          <span v-if="highSimilarityCount !== null" class="cyber-pill">{{ t.highSimPairs }}: {{ highSimilarityCount }}</span>
          <span v-if="sentimentMixLabel" class="cyber-pill">{{ sentimentMixLabel }}</span>
        </div>
        <p v-if="recordsError" class="interface-hint" role="alert">{{ t.recordsError }}</p>
        <p v-if="recordsUpdatedAt" class="interface-hint" data-testid="records-status">{{ t.updated }} {{ formatTime(records.snapshotAt) }} · {{ recordsRefreshed ? t.recordsRefreshed : t.snapshotHint }}<span v-if="recordsError"> · {{ t.stale }}</span></p>
        <p v-if="analysis.generatedAt" class="interface-hint">{{ t.snapshot }} {{ formatTime(analysis.generatedAt) }}</p>
        <p v-if="analysis.window.from_ts != null" class="interface-hint">{{ t.window }} {{ formatZoneTime(analysis.window.from_ts, analysis.dateTimezone) }} — {{ formatZoneTime(analysis.window.to_ts, analysis.dateTimezone) }} ({{ analysis.dateTimezone }})</p>
        <p v-if="analysis.window.truncated" role="alert" class="interface-hint">{{ t.truncated.replace('{n}', analysis.window.input_count).replace('{total}', analysis.window.available_count) }}</p>
        <p v-if="analysis.status === 'ready'" class="interface-hint">{{ t.coverage.replace('{n}', analysis.window.processed_count).replace('{total}', analysis.window.available_count) }}</p>
      </div>
    </div>
    <main class="dashboard-grid" :inert="drawerOpen" :aria-label="t.charts">
      <div class="tech-card interactive-card"><div class="card-header"><span class="dot"></span><h2 :title="t.categoriesHint">{{ t.categories }}</h2></div><div ref="pieRef" class="chart-container" role="img" :aria-label="t.categories"></div></div>
      <div class="tech-card"><div class="card-header"><span class="dot"></span><h2 :title="t.graphHint">{{ categoryLabel(category) }} - {{ t.graph }} <span class="mock-hint">{{ t.structureHint }}</span></h2></div><div ref="graphRef" class="chart-container" role="img" :aria-label="t.graphHint"></div></div>
      <div class="tech-card"><div class="card-header"><span class="dot"></span><h2 :title="t.repetitionHint">{{ categoryLabel(category) }} - {{ t.repetition }}</h2></div><div ref="repeatRef" class="chart-container" role="img" :aria-label="t.repetitionHint"></div></div>
      <div class="tech-card"><div class="card-header"><span class="dot"></span><h2 :title="t.sentimentHint">{{ categoryLabel(category) }} - {{ t.sentiment }}</h2></div><div ref="sentimentRef" class="chart-container" role="img" :aria-label="t.sentimentHint"></div></div>
    </main>
    <transition name="fade"><div class="drawer-overlay" v-if="drawerOpen" @click="closeRecords"></div></transition>
    <transition name="slide">
      <aside ref="recordsDialog" class="drawer-panel tech-card" v-if="drawerOpen" :style="{ borderLeftColor: settings.themeColor, boxShadow: `-10px 0 40px ${settings.themeColor}30` }" role="dialog" aria-modal="true" aria-labelledby="drawer-title" tabindex="-1" @keydown="onDrawerKeydown">
        <div class="drawer-header"><h3 id="drawer-title" :style="{ color: settings.themeColor }">{{ hasActiveFilters ? `${t.records} (${t.filteredShort})` : t.records }}</h3><button class="icon-btn close-btn" @click="closeRecords" :title="t.close" :aria-label="t.close" data-testid="drawer-close">✕</button></div>
        <p v-if="recordsError" class="interface-hint" role="alert">{{ t.recordsError }}</p>
        <div class="drawer-loading" v-if="recordsLoading && !records.items.length"><div class="cyber-spinner small-spinner"></div><p>{{ t.loading }}</p></div>
        <div class="drawer-content" v-else-if="records.items.length">
          <div class="drawer-section" v-if="recordTags.length"><h4 class="section-title">🧬 {{ t.kwTitle }}</h4><div class="tags-container"><span class="cyber-tag" v-for="tag in recordTags" :key="tag" :style="{ ...accentStyle, backgroundColor: `${settings.themeColor}15` }"># {{ tag }}</span></div></div>
          <div class="drawer-section"><h4 class="section-title">💊 {{ t.recordExplanation }}</h4><div class="rx-box" :style="{ borderLeftColor: settings.themeColor, backgroundColor: `${settings.themeColor}0A` }">{{ t.rawHint }}</div></div>
          <div class="drawer-section timeline-section"><h4 class="section-title">⏱️ {{ t.tlTitle }}</h4>
            <ul class="cyber-timeline"><li v-for="item in records.items" :key="item.id" data-testid="record-row">
              <div class="timeline-dot" :style="{ borderColor: settings.themeColor }"></div>
              <div class="timeline-content">
                <div class="timeline-meta">
                  <time class="time">{{ formatTime(item.ts) }}</time>
                  <span v-if="hostnameOf(item.url)" class="domain-chip">{{ hostnameOf(item.url) }}</span>
                </div>
                <a v-if="safeHttpUrl(item.url)" :href="safeHttpUrl(item.url)" target="_blank" rel="noopener noreferrer" class="title">{{ item.title || t.untitled }}</a><span v-else class="title">{{ item.title || t.untitled }}</span>
                <p v-if="excerptOf(item)" class="record-excerpt">{{ excerptOf(item) }}</p>
                <div class="timeline-tags-row">
                  <span class="source-tag">{{ t.source }}: {{ sourceLabel(item.source) }}</span>
                  <span v-if="item.channel" class="source-tag">{{ t.channel }}: {{ item.channel }}</span>
                  <span v-if="item.attention?.visit_count >= 2" class="source-tag">{{ t.visitsBadge.replace('{n}', item.attention.visit_count) }}</span>
                  <span v-if="formatDwellDuration(item.attention?.total_dwell_ms)" class="source-tag">{{ t.dwellBadge }}: {{ formatDwellDuration(item.attention.total_dwell_ms) }}</span>
                  <span v-if="item.attention?.max_scroll_pct != null" class="source-tag">{{ t.scrollBadge }}: {{ item.attention.max_scroll_pct }}%</span>
                </div>
              </div>
            </li></ul>
          </div>
        </div>
        <div class="drawer-empty" v-else-if="!recordsError"><svg viewBox="0 0 24 24" width="64" height="64" stroke="var(--text-muted)" stroke-width="1" fill="none"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg><p>{{ t.noRecords }}</p><span class="empty-hint">{{ t.rawHint }}</span></div>
        <div class="pagination" v-if="records.total !== null"><p class="interface-hint">{{ t.loaded.replace('{n}', records.items.length).replace('{total}', records.total) }}</p><button v-if="records.hasMore" class="interface-btn" @click="fetchRecords(true)" :disabled="recordsLoading" data-testid="load-more">{{ recordsLoading ? t.loading : t.loadMore }}</button></div>
      </aside>
    </transition>
  </div>
</template>

<script setup>
import { ref, reactive, computed, onMounted, onUnmounted, watch, nextTick } from 'vue'
import { createCyberCharts } from './cyber-charts.js'
import { createLocalApi } from './local-api.js'
import {
  analysisSnapshot, emptyAnalysis, recordsPage, mergeRecordsPage, safeHttpUrl,
  librarySummary, analysisHistory, importAcknowledgement, parseTimezoneOffsetMinutes,
  formatDwellDuration, attentionSummary, rankedSearchResults, similarItemsList,
  inferenceEngineStatus, reindexAcknowledgement, pendingPairingsList,
} from './dashboard-data.js'

const UI_PREFS_KEY = 'idm_ui_prefs_v1'
const ALLOWED_FONTS = new Set([
  "'Segoe UI', 'Microsoft YaHei', sans-serif",
  'Helvetica, Arial, sans-serif',
  "'Times New Roman', Times, serif",
  "'Courier New', Courier, monospace",
])

function loadUiPrefs() {
  const defaults = { lang: 'zh', isLightMode: false, themeColor: '#00f3ff', fontFamily: "'Segoe UI', 'Microsoft YaHei', sans-serif" }
  try {
    const raw = JSON.parse(localStorage.getItem(UI_PREFS_KEY) || 'null')
    if (!raw || typeof raw !== 'object') return defaults
    return {
      lang: raw.lang === 'en' ? 'en' : 'zh',
      isLightMode: Boolean(raw.isLightMode),
      themeColor: typeof raw.themeColor === 'string' && /^#[0-9a-fA-F]{6}$/.test(raw.themeColor) ? raw.themeColor : defaults.themeColor,
      fontFamily: ALLOWED_FONTS.has(raw.fontFamily) ? raw.fontFamily : defaults.fontFamily,
    }
  } catch {
    return defaults
  }
}

// Appearance preserves the owner's approved 4d0bcd9 cyber design; API lifecycle stays isolated.
const settings = reactive(loadUiPrefs())
watch(settings, value => {
  try {
    localStorage.setItem(UI_PREFS_KEY, JSON.stringify({
      lang: value.lang, isLightMode: value.isLightMode, themeColor: value.themeColor, fontFamily: value.fontFamily,
    }))
  } catch { /* Non-critical UI preference persistence */ }
}, { deep: true })

const lang = computed(() => settings.lang), showSettings = ref(false)
const copy = {
  zh: {
    connection: '连接本机服务', adminKey: '本机管理密钥（admin_token）', connect: '连接', disconnect: '断开并清除当前页面数据', connected: '已连接', disconnected: '尚未连接',
    serviceOnline: '服务在线', serviceOffline: '服务未响应', serviceChecking: '检测中', pingBtn: '探测服务',
    checkPairingsBtn: '检查扩展配对请求', noPendingPairings: '当前无待审批的扩展配对请求。', approvePairBtn: '允许', rejectPairBtn: '拒绝',
    pairApprovedMsg: '已授权扩展一键配对（仅只写采集权限）。', pairRejectedMsg: '已拒绝该扩展配对请求。',
    keyHint: '从本机服务启动时提示的密钥文件复制管理密钥。密钥仅在当前页面内存中保存；刷新后需要重新连接。',
    analysisConsole: '分析参数与全库概览', windowDaysLabel: '时间窗口', daysUnit: '天', timezoneLabel: '日期归属时区', localTzOption: '本地时区',
    cacheModeLabel: '快照计算策略', forceRecompute: '强制重算 (force=true)', reuseCache: '优先复用缓存 (force=false)',
    runSummary: '计算全库概览', runAttention: '注意力时序', loadHistory: '最近运行记录', summaryTotal: '全库页面', summaryRepeat: '内容哈希重复率',
    attVisits: '窗口访问流水', attDwell: '累计可见阅读', attDeep: '深度精读比', attSwitch: '高频跳切比',
    checkInferenceBtn: '推理引擎状态', reindexBtn: '重建语义向量', infEmbedLabel: '语义向量', infBuiltin: '内置双语投影',
    infSyncedLabel: '当前模型覆盖', infClsLabel: '分类后端', reindexDone: '语义向量索引已同步：更新 {reindexed} 条（{model} · {dim}d）。',
    channelNames: { ent: '娱乐', edu: '学习', news: '新闻', soc: '社交', other: '其他' }, noHistory: '尚无运行历史记录。',
    ioConsole: '增量导入与多格式导出', ioHint: '支持导入 CSV / JSON / JSONL（上限 10 MiB），或按分析/原始/脱敏训练视图导出。',
    importLabel: '选择待导入文件', importBtn: '增量导入记录', largeImport: '导入文件超过 10 MiB 上限。',
    importDone: '导入完成：新增 {inserted} 条，已存在 {duplicates} 条，格式失败 {failed} 条。',
    exportViewLabel: '导出视图', exportFormatLabel: '导出格式', exportBtn: '导出数据集',
    exportViews: { analysis: '分析视图', raw: '原始字段', training: '脱敏训练' },
    exportDone: '数据导出下载已发起。',
    dataManagement: '数据筛选与生命周期', searchLabel: '服务端记录检索', searchPlaceholder: '搜索标题 / URL / 正文摘要…',
    searchModeLabel: '检索模式', searchModes: { snapshot: '快照筛选', hybrid: '混合语义', semantic: '纯向量召回', fts: 'BM25 全文' },
    sourceFilterLabel: '来源筛选', allSources: '全部来源', filterBtn: '应用筛选', resetFilterBtn: '重置筛选',
    findSimilarBtn: '探索语义相似页面', noSimilar: '暂无高于阈值的相似页面记录。',
    visitsBadge: '访问 {n} 次', dwellBadge: '阅读', scrollBadge: '完读',
    activeFilterBadge: '当前记录筛选', filteredPages: '条匹配页面记录', filteredShort: '筛选视图',
    backup: '下载页面记录备份', restoreFile: '选择备份文件', restore: '替换恢复', restoreMergeBtn: '增量合并恢复', deleteAll: '删除全部已保存记录', deleteRecord: '删除此记录',
    backupScopeLabel: '备份范围', backupScopeAll: '全量记录', backupScopeWindow: '近 {n} 天窗口',
    restoreModeLabel: '恢复策略', restoreModeReplace: '全库替换', restoreModeMerge: '增量合并',
    backupHint: '备份是含网页内容的明文 JSON，单次最多 10,000 条 / 20 MiB（超量库可切换窗口备份）。备份不含密钥、扩展队列或分析缓存；支持全库替换或增量合并恢复。',
    deletionHint: '删除或恢复前，请先暂停扩展并清空其待同步队列，避免旧内容重新入库。分析缓存会一并清除；已下载备份需自行删除。',
    confirmDelete: '删除全部已保存页面记录和分析缓存？此操作不可撤销，请先按需下载备份。', confirmRecord: '删除此页面记录及全部分析缓存？', confirmRestore: '用所选备份替换当前全部页面记录？请先按需备份现有数据。', confirmMergeRestore: '将所选备份增量合并至当前记录库（自动跳过重复页面）？',
    backupDone: '备份下载已发起。请检查浏览器下载结果并妥善保管。', deleteDone: '删除完成，分析缓存已清除。', restoreDone: '恢复完成，分析缓存已清除。', restoreMergeDone: '增量合并完成：新增 {restored} 条，跳过重复 {duplicates} 条。',
    failedOperation: '操作结果未确认，请检查服务、备份文件并刷新核对数据；不要连续重复提交。', keyError: '连接失败：请使用有效的管理密钥，并检查本机接口和来源配置。', largeBackup: '备份文件超过 20 MiB。',
    subtitle: '本地页面记录与实验性文本统计', dark: '深色', light: '浅色',
    records: '已保存记录 · 全部', refresh: '刷新记录', viewRecords: '查看记录', savedPages: '条已保存页面记录',
    recordLimit: '当前记录按页面去重，不能代表访问次数、阅读时长或完整浏览历史。',
    loading: '正在读取…', recordsError: '读取记录失败，请检查本地服务后重试。已有显示值来自上次读取。', updated: '记录快照时间：', stale: '数据可能已过时',
    snapshotHint: '翻页保持同一份记录快照，重新打开抽屉或刷新记录可查看新增记录。', recordsRefreshed: '记录已发生变化，已重新读取第一页；实验图表已清空。',
    analysis: '时间窗文本统计', experimental: '实验功能', run: '运行实验分析', running: '分析中…',
    analysisLimit: '仅在点击后按所选时间窗分析已保存记录。结果不用于判断信息茧房、心理状态或健康程度。',
    states: { not_requested: '尚未运行实验分析。原始记录可独立查看。', loading: '正在分析，旧图表已清空。', empty: '所选时间范围内没有记录。', insufficient_data: '所选范围样本不足，至少需要 {n} 条记录；未生成分析结论。', unavailable: '实验分析暂不可用，请检查分析依赖和配置。原始记录仍可查看。', failed: '实验分析失败，未生成有效结果。', snapshot_expired: '分析期间记录发生变化，本次结果已丢弃，请重新运行。', request_error: '分析请求失败或响应格式不兼容，请检查服务后重试。', ready: '实验统计已生成。图表展示本次快照；新记录不会自动加入，请按需重新运行。' },
    snapshot: '快照生成时间：', window: '分析范围：', truncated: '范围内共有 {total} 条记录，本次仅读取按时间升序排列的前 {n} 条，不能代表全部记录。', coverage: '本次处理记录 {n} 条；时间范围内已保存记录共 {total} 条。',
    metricCoverage: '分类有效 {categories}/{n} 条；情感有效 {sentiments}/{n} 条；日期有效 {timestamps}/{n} 条；相邻比较有效 {comparisons}/{pairs} 对。比较按后一条记录的 {tz} 日期和分类归属。',
    cachedHitBadge: '复用有效缓存', freshComputeBadge: '实时计算快照', peakHour: '活跃峰值时段', highSimPairs: '高相似相邻对 (0.8–1.0)',
    charts: '实验统计图表', categories: '实验分类分布', categoriesHint: '同一次分析的有效样本数；点击分类可切换趋势。',
    selectedCategory: '趋势分类', allCategories: '全部分类', repetition: '相邻文本高相似比例', repetitionHint: '实验指标：相邻文本相似度 ≥ 0.85。', sentiment: '文本情感标签比例', sentimentHint: '使用实际标签比例。',
    positive: '积极', neutral: '中性', negative: '消极', noData: '暂无可展示的实验数据', missingMetric: '所选分类缺少有效指标',
    cats: { entertainment: '娱乐', learning: '学习', news: '新闻', social: '社交', shopping: '购物', tools: '工具', other: '其他' },
    close: '关闭', rawHint: '这里展示已保存的原始页面记录，与上方实验分类筛选独立。接口尚未提供逐条情感、访问次数或缓存状态。', noRecords: '尚无已保存记录。', untitled: '未命名页面', unknown: '未知', source: '来源', channel: '采集频道', plugin: '扩展', imported: '导入', loaded: '已显示 {n} / {total} 条记录', loadMore: '加载更多',
  },
  en: {
    connection: 'Connect to local service', adminKey: 'Local admin key (admin_token)', connect: 'Connect', disconnect: 'Disconnect and clear page data', connected: 'Connected', disconnected: 'Disconnected',
    serviceOnline: 'Service Online', serviceOffline: 'Unreachable', serviceChecking: 'Checking', pingBtn: 'Check Health',
    checkPairingsBtn: 'Extension Pairings', noPendingPairings: 'No pending extension pairing requests.', approvePairBtn: 'Approve', rejectPairBtn: 'Reject',
    pairApprovedMsg: 'Extension pairing approved (collector scope only).', pairRejectedMsg: 'Extension pairing rejected.',
    keyHint: 'Copy the admin key from the local file reported at service startup. It stays in page memory only; reconnect after refreshing.',
    analysisConsole: 'Analysis Options & Summary', windowDaysLabel: 'Window', daysUnit: 'days', timezoneLabel: 'Date Timezone', localTzOption: 'Local Timezone',
    cacheModeLabel: 'Snapshot Policy', forceRecompute: 'Force Recompute (force=true)', reuseCache: 'Reuse Valid Cache (force=false)',
    runSummary: 'Library Summary', runAttention: 'Attention Stats', loadHistory: 'Run History', summaryTotal: 'Total Pages', summaryRepeat: 'Content Duplicate Ratio',
    attVisits: 'Window Visits', attDwell: 'Active Dwell', attDeep: 'Deep Read', attSwitch: 'Rapid Switch',
    checkInferenceBtn: 'Engine Status', reindexBtn: 'Reindex Vectors', infEmbedLabel: 'Embedder', infBuiltin: 'Built-in Hybrid',
    infSyncedLabel: 'Active Vectors', infClsLabel: 'Classifier', reindexDone: 'Vector index synced: {reindexed} updated ({model} · {dim}d).',
    channelNames: { ent: 'Ent', edu: 'Edu', news: 'News', soc: 'Social', other: 'Other' }, noHistory: 'No analysis history rows yet.',
    ioConsole: 'Incremental Import & Export', ioHint: 'Import CSV / JSON / JSONL (up to 10 MiB), or export records in analysis, raw, or training view.',
    importLabel: 'Choose import file', importBtn: 'Import Records', largeImport: 'Import file exceeds 10 MiB limit.',
    importDone: 'Import complete: {inserted} inserted, {duplicates} duplicates, {failed} invalid.',
    exportViewLabel: 'Export View', exportFormatLabel: 'Format', exportBtn: 'Export Dataset',
    exportViews: { analysis: 'Analysis', raw: 'Raw Fields', training: 'Training' },
    exportDone: 'Dataset export download started.',
    dataManagement: 'Record Filter & Lifecycle', searchLabel: 'Server-side Search', searchPlaceholder: 'Search title / URL / text…',
    searchModeLabel: 'Search Mode', searchModes: { snapshot: 'Snapshot', hybrid: 'Hybrid RRF', semantic: 'Semantic', fts: 'BM25 FTS' },
    sourceFilterLabel: 'Source Filter', allSources: 'All sources', filterBtn: 'Apply Filter', resetFilterBtn: 'Reset',
    findSimilarBtn: 'Find Similar Pages', noSimilar: 'No similar pages above threshold.',
    visitsBadge: '{n} visits', dwellBadge: 'Read', scrollBadge: 'Scroll',
    activeFilterBadge: 'Active Filter', filteredPages: 'matching page records', filteredShort: 'Filtered',
    backup: 'Download page-record backup', restoreFile: 'Select backup', restore: 'Replace from backup', restoreMergeBtn: 'Merge from backup', deleteAll: 'Delete all saved records', deleteRecord: 'Delete this record',
    backupScopeLabel: 'Backup Scope', backupScopeAll: 'All Records', backupScopeWindow: 'Last {n}d Window',
    restoreModeLabel: 'Restore Mode', restoreModeReplace: 'Replace All', restoreModeMerge: 'Merge New',
    backupHint: 'Backups are plaintext JSON containing page content, up to 10,000 records / 20 MiB per archive (use windowed backup for larger libraries). Keys, queues and caches are excluded.',
    deletionHint: 'Pause the extension and clear its pending queue before deleting or restoring, to prevent old content being uploaded again. Analysis caches are cleared; downloaded backups must be deleted separately.',
    confirmDelete: 'Delete all saved records and analysis caches? This cannot be undone. Download a backup first if needed.', confirmRecord: 'Delete this page record and all analysis caches?', confirmRestore: 'Replace all current page records with this backup? Back up current data first if needed.', confirmMergeRestore: 'Merge new page records from this backup into the current library?',
    backupDone: 'Backup download started. Check the browser download and store it safely.', deleteDone: 'Deletion complete; analysis caches cleared.', restoreDone: 'Restore complete; analysis caches cleared.', restoreMergeDone: 'Merge complete: {restored} added, {duplicates} skipped.',
    failedOperation: 'Operation not confirmed. Check the service and backup, then refresh to verify the data before retrying.', keyError: 'Connection failed. Use a valid admin key and check the local API and origin configuration.', largeBackup: 'Backup exceeds 20 MiB.',
    subtitle: 'Local page records and experimental text statistics', dark: 'Dark', light: 'Light',
    records: 'Saved records · All', refresh: 'Refresh records', viewRecords: 'View records', savedPages: 'saved page records',
    recordLimit: 'Records are currently deduplicated by page. They do not measure visits, reading time, or complete browsing history.',
    loading: 'Loading…', recordsError: 'Could not read records. Check the local service and retry. Existing values are from the previous request.', updated: 'Records snapshot:', stale: 'May be outdated',
    snapshotHint: 'Pages share one snapshot. Reopen the drawer or refresh records to include new arrivals.', recordsRefreshed: 'Records changed. Reloaded the first page and cleared the experimental charts.',
    analysis: 'Text statistics', experimental: 'Experimental', run: 'Run experimental analysis', running: 'Analyzing…',
    analysisLimit: 'Runs only on request over the selected window. These results do not assess echo chambers, mental state, or health.',
    states: { not_requested: 'Analysis has not been run. Raw records are available independently.', loading: 'Analyzing. Previous charts have been cleared.', empty: 'No records in this time window.', insufficient_data: 'At least {n} records are required in this window. No analysis was produced.', unavailable: 'Experimental analysis is unavailable. Check its dependencies and configuration. Raw records remain available.', failed: 'Experimental analysis failed. No valid result was produced.', snapshot_expired: 'Records changed during analysis; stale output was discarded. Run again.', request_error: 'Analysis request failed or the response is incompatible. Check the service and retry.', ready: 'This is an experimental snapshot. Run analysis again to include new records.' },
    snapshot: 'Snapshot generated:', window: 'Window:', truncated: 'The window contains {total} records. Only the first {n} in ascending timestamp order were read; this does not represent all records.', coverage: '{n} records processed; {total} saved records in the window.',
    metricCoverage: 'Valid categories: {categories}/{n} records; sentiment: {sentiments}/{n}; dates: {timestamps}/{n}; adjacent comparisons: {comparisons}/{pairs} pairs. Each comparison belongs to the later record’s {tz} date and category.',
    cachedHitBadge: 'Cache Hit', freshComputeBadge: 'Fresh Snapshot', peakHour: 'Peak Hour', highSimPairs: 'High-Similarity Pairs (0.8–1.0)',
    charts: 'Experimental charts', categories: 'Experimental categories', categoriesHint: 'Valid sample counts from this analysis. Click a category to filter trends.',
    selectedCategory: 'Trend category', allCategories: 'All categories', repetition: 'High adjacent-text similarity', repetitionHint: 'Experimental: adjacent-text similarity ≥ 0.85.', sentiment: 'Text sentiment proportions', sentimentHint: 'Actual label proportions.',
    positive: 'Positive', neutral: 'Neutral', negative: 'Negative', noData: 'No experimental data to display', missingMetric: 'No valid metric for this category',
    cats: { entertainment: 'Entertainment', learning: 'Learning', news: 'News', social: 'Social', shopping: 'Shopping', tools: 'Tools', other: 'Other' },
    close: 'Close', rawHint: 'Saved raw page records, independent of the experimental category filter. Per-record sentiment, visit counts and cache status are not provided.', noRecords: 'No saved records.', untitled: 'Untitled page', unknown: 'Unknown', source: 'Source', channel: 'Captured channel', plugin: 'Extension', imported: 'Import', loaded: 'Showing {n} of {total} records', loadMore: 'Load more',
  },
}

const uiCopy = {
  zh: { sysUi: '系统 UI 引擎', langLabel: '系统语言 / Language', visMode: '视觉模式', color: '全局高亮色', font: '界面字体', report: '实验统计', hint: '(点击环形图下钻)', traceBtn: '深度溯源', connectHint: '请从右上角设置连接本机服务。', graph: '统计结构', structureHint: '(示意)', graphHint: '全局展示本次样本分类数量；分类视图展示实际日期的相邻文本高相似比例。这是统计结构示意，不是语义关系图。', graphRoot: '本次样本', returnGlobal: '返回全局', chooseRecord: '选择待删除记录', selectionHint: '这里列出当前加载/筛选结果；更多记录可在右侧抽屉加载或使用上方检索。', kwTitle: '已加载记录标签', recordExplanation: '记录口径说明', tlTitle: '真实页面记录' },
  en: { sysUi: 'System UI Engine', langLabel: 'System Language', visMode: 'Visual Mode', color: 'Highlight Color', font: 'Interface Font', report: 'Experimental Statistics', hint: '(Click chart to explore)', traceBtn: 'Trace Records', connectHint: 'Connect to your local service in the top-right settings.', graph: 'Statistical Structure', structureHint: '(illustration)', graphHint: 'Global: category sample counts. Category: actual dated adjacent-text similarity proportions. This illustrates statistics, not semantic relationships.', graphRoot: 'Current samples', returnGlobal: 'Back to global', chooseRecord: 'Choose a record to delete', selectionHint: 'Lists currently loaded/filtered records. Load more in the drawer or use search above.', kwTitle: 'Loaded Record Tags', recordExplanation: 'About These Records', tlTitle: 'Saved Page Timeline' },
}
const t = computed(() => ({ ...copy[lang.value], ...uiCopy[lang.value] }))
watch(lang, value => { document.documentElement.lang = value === 'zh' ? 'zh-CN' : 'en' }, { immediate: true })
const customStyles = computed(() => ({
  '--primary-color': settings.themeColor, '--font-family': settings.fontFamily,
  '--bg-gradient': settings.isLightMode ? 'linear-gradient(135deg, #f0f2f5 0%, #e2e8f0 100%)' : 'radial-gradient(circle at center, #111827 0%, #030712 100%)',
  '--card-bg': settings.isLightMode ? 'rgba(255, 255, 255, 0.85)' : 'rgba(17, 25, 40, 0.65)',
  '--card-border': settings.isLightMode ? 'rgba(0, 0, 0, 0.08)' : 'rgba(255, 255, 255, 0.05)',
  '--subcard-bg': settings.isLightMode ? 'rgba(15, 23, 42, 0.03)' : 'rgba(255, 255, 255, 0.03)',
  '--text-main': settings.isLightMode ? '#1e293b' : '#f8fafc', '--text-muted': settings.isLightMode ? '#64748b' : '#94a3b8',
}))
const accentStyle = computed(() => ({ color: settings.themeColor, borderColor: settings.themeColor }))
const toggleTheme = () => { settings.isLightMode = !settings.isLightMode }
function closeSettings() { showSettings.value = false; settingsButton.value?.focus() }

let api
const runtimeSameOrigin = typeof document !== 'undefined' && Boolean(document.querySelector('meta[name="idm-same-origin-api"]'))
try { api = createLocalApi(import.meta.env.VITE_API_BASE_URL || (runtimeSameOrigin ? window.location.origin : 'http://127.0.0.1:8000')) } catch { /* Show connection failure without sending keys anywhere. */ }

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

let dataGeneration = 0
const emptyRecords = () => ({ items: [], total: null, page: 0, pageSize: 50, hasMore: false, nextCursor: null, snapshotAt: null })
const records = reactive(emptyRecords())
const recordsLoading = ref(false), recordsError = ref(false), recordsUpdatedAt = ref(null), recordsRefreshed = ref(false)
const analysis = ref(emptyAnalysis()), category = ref('global'), drawerOpen = ref(false)
const recordsDialog = ref(null), recordsButton = ref(null), settingsButton = ref(null)
const deleteRecordId = ref('')
const pieRef = ref(null), graphRef = ref(null), repeatRef = ref(null), sentimentRef = ref(null)
let recordController, analysisController, timer, charts
let recordBackground = false
let disposed = false

const analysisMessage = computed(() => {
  const state = analysis.value
  const message = (t.value.states[state.status] || t.value.states.request_error).replace('{n}', state.minimumRecords ?? '—')
  if (state.status !== 'ready' || !state.coverage) return message
  const coverage = state.coverage
  const values = {
    n: coverage.record_count, categories: coverage.category_count, sentiments: coverage.sentiment_count,
    timestamps: coverage.timestamp_count, comparisons: coverage.comparison_count,
    pairs: Math.max(0, coverage.record_count - 1), tz: state.dateTimezone || 'UTC',
  }
  return message + ' ' + t.value.metricCoverage.replace(/\{(\w+)\}/g, (_, key) => values[key])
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
  return `${t.value.positive} ${dist.positive ?? 0}% · ${t.value.neutral} ${dist.neutral ?? 0}% · ${t.value.negative} ${dist.negative ?? 0}%`
})

const categoryLabel = key => key === 'global' ? t.value.allCategories : (t.value.cats[key] || key)
const sourceLabel = source => source === 'plugin' ? t.value.plugin : source === 'import' ? t.value.imported : (source || t.value.unknown)
const formatTime = value => typeof value === 'number' && Number.isFinite(new Date(value).getTime()) ? new Date(value).toLocaleString(lang.value === 'zh' ? 'zh-CN' : 'en-GB') : t.value.unknown
const formatZoneTime = (value, tzLabel = 'UTC') => {
  if (typeof value !== 'number' || !Number.isFinite(new Date(value).getTime())) return t.value.unknown
  const offset = parseTimezoneOffsetMinutes(tzLabel)
  return new Date(value + offset * 60000).toISOString().replace('T', ' ').slice(0, 16)
}
function hostnameOf(value) {
  try { return new URL(value).hostname } catch { return '' }
}
function excerptOf(item) {
  const body = typeof item?.text === 'string' ? item.text.trim() : ''
  const title = typeof item?.title === 'string' ? item.title.trim() : ''
  if (!body || body === title) return ''
  return body.length > 120 ? body.slice(0, 120) + '…' : body
}

function resetData({ preserveFilters = false } = {}) {
  dataGeneration++; recordController?.abort(); analysisController?.abort()
  recordController = undefined; recordBackground = false
  Object.assign(records, emptyRecords())
  recordsLoading.value = false; recordsError.value = false; recordsUpdatedAt.value = null; recordsRefreshed.value = false
  analysis.value = emptyAnalysis(); category.value = 'global'; deleteRecordId.value = ''
  summaryData.value = null; historyData.value = null; summaryError.value = ''
  attentionData.value = null; inferenceData.value = null; pendingPairings.value = null; rankedData.value = null; similarData.value = null
  if (!preserveFilters) {
    filterDraft.q = ''; filterDraft.source = ''; filterDraft.mode = 'snapshot'
    activeFilters.q = ''; activeFilters.source = ''
  }
}
function disconnect() {
  api?.disconnect(); connected.value = false; keyDraft.value = ''; resetData()
  restoreFile.value = null; importFile.value = null; maintenanceMessage.value = ''; drawerOpen.value = false; showSettings.value = true
}
async function connect() {
  if (pairing.value || connected.value) return
  pairing.value = true; connectionMessage.value = ''; resetData()
  try {
    if (!api) throw new Error('INVALID_LOCAL_API')
    await api.pair(keyDraft.value.trim()); connected.value = true; serviceOnline.value = true; keyDraft.value = ''; await fetchRecords()
  } catch { connected.value = false; connectionMessage.value = t.value.keyError }
  finally { pairing.value = false }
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
    if (connected.value && clearView) await fetchRecords()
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
    const path = view === 'training' ? '/export/lsj/training' : '/export/lsj'
    const params = view === 'training' ? { fmt } : { view, fmt }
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
  if (window.confirm(t.value.confirmDelete)) await dataAction(() => api.delete('/data', { headers: { 'X-IDM-Confirm': 'delete-all' } }), t.value.deleteDone)
}
async function deleteRecord(id) {
  if (!records.items.some(item => String(item.id) === String(id))) return
  if (window.confirm(t.value.confirmRecord)) await dataAction(() => api.delete('/items/' + id, { headers: { 'X-IDM-Confirm': 'delete-record' } }), t.value.deleteDone)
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

async function applyRecordFilters() {
  if (!connected.value || maintenance.value) return
  const query = filterDraft.q.trim()
  deleteRecordId.value = ''; similarData.value = null
  if (filterDraft.mode !== 'snapshot' && query) {
    rankedLoading.value = true
    const epoch = dataGeneration
    try {
      const params = { q: query, mode: filterDraft.mode, limit: 20 }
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
  filterDraft.q = ''; filterDraft.source = ''; filterDraft.mode = 'snapshot'
  activeFilters.q = ''; activeFilters.source = ''
  rankedData.value = null; similarData.value = null; deleteRecordId.value = ''
  await fetchRecords(false, false)
}

function buildItemsParams(append) {
  const params = { pagination: 'cursor', page_size: 50, include_attention: true }
  if (append) params.cursor = records.nextCursor
  if (activeFilters.q) params.q = activeFilters.q
  if (activeFilters.source) params.source = activeFilters.source
  return params
}

async function fetchRecords(append = false, background = false) {
  if (disposed || !connected.value || maintenance.value || (append && !records.hasMore)) return
  if (recordController) {
    // Explicit reads take priority over polling. Foreground reads remain
    // serialized so two page requests cannot append the same cursor.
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
      // The old set can contain deleted or replaced records. Clear it before
      // the single recovery request; never merge across snapshots or retry in a loop.
      dataGeneration++; epoch = dataGeneration; analysisController?.abort()
      Object.assign(records, emptyRecords()); recordsUpdatedAt.value = null
      deleteRecordId.value = ''; analysis.value = emptyAnalysis(); category.value = 'global'
      recordsRefreshed.value = false; refreshed = true; append = false
      response = await api.get('/items', { params: buildItemsParams(false), signal: controller.signal })
    }
    // An already-started poll must not replace loaded pages while the user
    // is choosing a record in settings or reading the drawer.
    if (!current() || (background && (showSettings.value || drawerOpen.value))) return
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
    if (epoch === dataGeneration) analysis.value = analysisSnapshot(response.data)
  } catch (error) {
    if (epoch === dataGeneration && error.message === 'HTTP_401') { disconnect(); connectionMessage.value = t.value.keyError }
    else if (epoch === dataGeneration && error.code === 'analysis_snapshot_expired') analysis.value = emptyAnalysis('snapshot_expired')
    else if (epoch === dataGeneration && error.name !== 'AbortError') analysis.value = emptyAnalysis('request_error')
  }
}

const recordTags = computed(() => [...new Set(records.items.flatMap(item => Array.isArray(item.tags) ? item.tags.filter(tag => typeof tag === 'string' && tag.trim()) : []))].slice(0, 20))
let restoreBodyScroll
watch(drawerOpen, open => {
  if (open) {
    const body = document.body, overflow = body.style.overflow, padding = body.style.paddingRight
    const gutter = window.innerWidth - document.documentElement.clientWidth
    if (gutter > 0) body.style.paddingRight = `${parseFloat(getComputedStyle(body).paddingRight) + gutter}px`
    body.style.overflow = 'hidden'
    restoreBodyScroll = () => { body.style.overflow = overflow; body.style.paddingRight = padding }
  } else { restoreBodyScroll?.(); restoreBodyScroll = undefined }
})
async function openRecords() {
  if (!connected.value || maintenance.value) return
  showSettings.value = false; drawerOpen.value = true
  await nextTick(); recordsDialog.value?.focus(); fetchRecords()
}
async function closeRecords() { drawerOpen.value = false; await nextTick(); recordsButton.value?.focus() }
function onDrawerKeydown(event) {
  if (event.key === 'Escape') { event.preventDefault(); closeRecords(); return }
  if (event.key !== 'Tab') return
  const focusable = [...recordsDialog.value.querySelectorAll('button:not(:disabled), a[href], [tabindex="0"]')]
  const first = focusable[0], last = focusable.at(-1)
  if (!first) { event.preventDefault(); recordsDialog.value.focus(); return }
  if (event.shiftKey && (document.activeElement === first || document.activeElement === recordsDialog.value)) { event.preventDefault(); last.focus() }
  else if (!event.shiftKey && (document.activeElement === last || document.activeElement === recordsDialog.value)) { event.preventDefault(); first.focus() }
}
function updateCharts() {
  if (disposed || !charts) return
  charts.render({ analysis: analysis.value, category: category.value, settings, labels: {
    categoryName: categoryLabel, noData: t.value.noData, missingMetric: t.value.missingMetric,
    returnGlobal: t.value.returnGlobal, sent: [t.value.positive, t.value.neutral, t.value.negative], graphRoot: t.value.graphRoot,
  } })
}
watch([analysis, category, settings], () => nextTick(updateCharts), { deep: true })
const resize = () => charts?.resize()
onMounted(() => {
  charts = createCyberCharts({ pie: pieRef.value, graph: graphRef.value, repetition: repeatRef.value, sentiment: sentimentRef.value }, key => { category.value = key })
  updateCharts(); window.addEventListener('resize', resize)
  const rawHash = window.location.hash || ''
  if (rawHash.startsWith('#idm-bootstrap=')) {
    const bootstrapCode = decodeURIComponent(rawHash.slice('#idm-bootstrap='.length)).trim()
    window.history.replaceState(null, '', window.location.pathname + window.location.search)
    if (api && bootstrapCode) {
      pairing.value = true
      api.exchangeDesktopBootstrap(bootstrapCode)
        .then(() => { connected.value = true; serviceOnline.value = true; return fetchRecords() })
        .catch(() => { probeHealth() })
        .finally(() => { pairing.value = false })
    } else {
      probeHealth()
    }
  } else {
    probeHealth()
  }
  timer = setInterval(() => { if (!drawerOpen.value && !showSettings.value) fetchRecords(false, true) }, 30000)
})
onUnmounted(() => {
  disposed = true; api?.disconnect(); clearInterval(timer); recordController?.abort(); analysisController?.abort()
  restoreBodyScroll?.()
  window.removeEventListener('resize', resize); charts?.dispose()
})
</script>

<style scoped>
/* =========== 基础架构 UI（呼吸感与科技质感层） =========== */
.dashboard-container { min-height: 100vh; background: var(--bg-gradient); color: var(--text-main); font-family: var(--font-family) !important; padding: 2rem; position: relative; transition: all 0.5s cubic-bezier(0.4, 0, 0.2, 1); overflow-x: hidden; }
.dashboard-container::before { content: ''; position: fixed; inset: 0; pointer-events: none; background-image: linear-gradient(rgba(0, 243, 255, 0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(0, 243, 255, 0.03) 1px, transparent 1px); background-size: 40px 40px; z-index: 0; }
.light-mode.dashboard-container::before { background-image: linear-gradient(rgba(15, 23, 42, 0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(15, 23, 42, 0.03) 1px, transparent 1px); }
h1, h2, h3, h4, p, span, div, button, input, select, a { font-family: inherit; }

.global-loading { position: fixed; top: 0; left: 0; width: 100vw; height: 100vh; background: rgba(15, 23, 42, 0.8); backdrop-filter: blur(10px); z-index: 999; display: flex; flex-direction: column; justify-content: center; align-items: center; }
.light-mode .global-loading { background: rgba(255, 255, 255, 0.7); }
.cyber-spinner { width: 60px; height: 60px; border: 4px solid transparent; border-top-color: var(--primary-color); border-bottom-color: var(--primary-color); border-radius: 50%; animation: spin 1s linear infinite; position: relative; }
.cyber-spinner::before { content: ''; position: absolute; top: 10px; left: 10px; right: 10px; bottom: 10px; border: 4px solid transparent; border-left-color: #ff00ea; border-right-color: #ff00ea; border-radius: 50%; animation: spin-reverse 0.5s linear infinite; }
@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
@keyframes spin-reverse { 0% { transform: rotate(360deg); } 100% { transform: rotate(0deg); } }
.loading-text { margin-top: 20px; font-weight: bold; color: var(--primary-color); letter-spacing: 2px; text-transform: uppercase; }

.tech-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 2rem; position: relative; z-index: 20; }
.glow-text { font-size: 2.2rem; margin: 0; font-weight: 900; background: linear-gradient(to right, var(--primary-color), #ff00ea); -webkit-background-clip: text; color: transparent; text-shadow: 0 4px 20px rgba(0,0,0,0.1); letter-spacing: 0.5px; }
.version-tag { font-size: 1rem; color: #fff; background: linear-gradient(45deg, #ff00ea, var(--primary-color)); padding: 2px 8px; border-radius: 4px; vertical-align: middle; margin-left: 10px; }
.header-actions { display: flex; align-items: center; gap: 1.5rem; }

.tech-card { background: var(--card-bg); backdrop-filter: blur(20px); border: 1px solid var(--card-border); border-radius: 16px; padding: 1.5rem; box-shadow: 0 10px 30px rgba(0,0,0,0.1); position: relative; z-index: 1; transition: all 0.3s ease; }
.tech-card:not(.drawer-panel):not(.settings-panel):hover { transform: translateY(-3px); box-shadow: 0 15px 40px rgba(0,0,0,0.15); border-color: rgba(0, 243, 255, 0.22); }
.interactive-card { border: 1px dashed var(--primary-color); cursor: pointer; }
.interactive-card:hover { border: 1px solid var(--primary-color); background: rgba(0, 243, 255, 0.05); }

/* =========== 概览与遥测卡片 =========== */
.summary-card { margin-bottom: 2rem; display: flex; align-items: center; gap: 2rem; border-left: 6px solid var(--primary-color); }
.icon-pulse { width: 24px; height: 24px; border-radius: 50%; animation: pulse 2s infinite cubic-bezier(0.4, 0, 0.2, 1); flex-shrink: 0; }
@keyframes pulse { 0% { transform: scale(0.9); box-shadow: 0 0 0 0 inherit; } 70% { transform: scale(1.1); box-shadow: 0 0 0 15px transparent; } 100% { transform: scale(0.9); box-shadow: 0 0 0 0 transparent; } }

.card-title-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.65rem; }
.card-title-row h2 { margin: 0; font-size: 1.3rem; color: var(--text-main); }

.card-actions { display: flex; gap: 12px; align-items: center; }
.force-refresh-btn, .trace-btn { display: flex; align-items: center; gap: 6px; background: transparent; border: 1px solid; padding: 6px 16px; border-radius: 20px; font-size: 0.9rem; font-weight: bold; cursor: pointer; transition: all 0.2s; }
.force-refresh-btn:hover:not(:disabled), .trace-btn:hover:not(:disabled) { background: rgba(255,255,255,0.1); transform: scale(1.04); box-shadow: 0 0 16px rgba(0, 243, 255, 0.2); }
.force-refresh-btn:disabled { opacity: 0.6; cursor: not-allowed; }
.spin-anim { animation: spin 1s linear infinite; }

.summary-text { margin: 0; font-size: 1.05rem; line-height: 1.7; color: var(--text-muted); }
.hint-text { font-size: 0.8rem; color: #888; font-weight: normal; margin-left: 10px; animation: blink 2s infinite; }
@keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0.4; } }

.telemetry-strip { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 0.75rem; }
.cyber-pill { display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; color: var(--primary-color); background: rgba(0, 243, 255, 0.08); border: 1px solid rgba(0, 243, 255, 0.28); letter-spacing: 0.2px; }
.light-mode .cyber-pill { background: rgba(15, 23, 42, 0.05); border-color: rgba(15, 23, 42, 0.16); color: var(--text-main); }

/* =========== 图表网格 =========== */
.dashboard-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 2rem; }
.card-header { display: flex; align-items: center; margin-bottom: 1rem; border-bottom: 1px solid var(--card-border); padding-bottom: 0.8rem; }
.dot { width: 8px; height: 8px; background: var(--primary-color); border-radius: 50%; margin-right: 12px; box-shadow: 0 0 8px var(--primary-color); }
.card-header h2 { font-size: 1.1rem; margin: 0; color: var(--text-main); font-weight: bold; }
.chart-container { width: 100%; height: 320px; }

.status-badge { padding: 0.6rem 1.2rem; border-radius: 50px; font-size: 0.95rem; font-weight: bold; border: 1px solid transparent; }
.status-normal { background: rgba(0, 243, 255, 0.1); border-color: var(--primary-color); color: var(--primary-color); }

/* =========== 设置控制台（呼吸感分组） =========== */
.settings-wrapper { position: relative; z-index: 100; }
.icon-btn { background: var(--card-bg); border: 1px solid var(--primary-color); color: var(--primary-color); padding: 0.6rem; border-radius: 50%; cursor: pointer; transition: all 0.3s ease; display: flex; align-items: center; justify-content: center; }
.icon-btn:hover { transform: rotate(180deg) scale(1.1); box-shadow: 0 0 15px var(--primary-color); }

.settings-panel { position: absolute; top: calc(100% + 15px); right: 0; width: 320px; padding: 1.5rem; z-index: 101; transform-origin: top right; max-height: calc(100dvh - 140px); overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin; }
.settings-panel h3 { margin: 0 0 0.65rem 0; font-size: 0.98rem; letter-spacing: 0.4px; color: var(--primary-color); border-bottom: 1px solid var(--card-border); padding-bottom: 0.45rem; }
.section-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; border-bottom: 1px solid var(--card-border); padding-bottom: 0.45rem; margin-bottom: 0.65rem; }
.section-head h3 { margin: 0; border-bottom: none; padding-bottom: 0; }
.service-pill { font-size: 0.72rem; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--card-border); color: var(--text-muted); white-space: nowrap; }
.service-pill.is-online { color: #00ffaa; border-color: rgba(0, 255, 170, 0.45); background: rgba(0, 255, 170, 0.08); }
.service-pill.is-offline { color: #ff4d4f; border-color: rgba(255, 77, 79, 0.45); background: rgba(255, 77, 79, 0.08); }
.light-mode .service-pill.is-online { color: #059669; }

.console-group { background: var(--subcard-bg); border: 1px solid var(--card-border); border-radius: 12px; padding: 0.85rem; margin-bottom: 0.85rem; display: flex; flex-direction: column; gap: 0.65rem; }
.setting-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }
.setting-item { margin-bottom: 1rem; display: flex; flex-direction: column; gap: 0.45rem; }
.setting-item.compact-bottom { margin-bottom: 0; }
.setting-item label { font-size: 0.82rem; color: var(--text-muted); font-weight: 600; }
.setting-item input[type="color"] { width: 100%; height: 36px; border: none; border-radius: 8px; cursor: pointer; background: none; }
.setting-item select { width: 100%; padding: 0.52rem 0.6rem; background: var(--card-bg); color: var(--text-main); border: 1px solid var(--card-border); border-radius: 8px; outline: none; cursor: pointer; font-size: 0.85rem; font-family: inherit; }
.theme-switch { position: relative; display: flex; align-items: center; justify-content: space-between; background: rgba(0,0,0,0.1); border-radius: 30px; padding: 4px; cursor: pointer; border: 1px solid var(--card-border); height: 36px; }
.switch-bg { position: absolute; width: 50%; height: calc(100% - 8px); background: var(--primary-color); border-radius: 30px; transition: transform 0.3s ease; z-index: 1; left: 4px; }
.switch-bg.is-light { transform: translateX(100%); }
.switch-label { flex: 1; text-align: center; font-size: 0.82rem; z-index: 2; color: var(--text-muted); transition: color 0.3s; }
.switch-label.active { color: #fff; font-weight: bold; }

.api-settings { border-top: 1px solid var(--card-border); padding-top: 1.05rem; margin-top: 1.05rem; }
.interface-hint { color: var(--text-muted); font-size: 0.82rem; line-height: 1.55; margin: 0.25rem 0; overflow-wrap: anywhere; }
.status-callout { padding: 0.5rem 0.65rem; border-radius: 8px; background: var(--subcard-bg); border-left: 3px solid var(--primary-color); }
.api-settings input { box-sizing: border-box; width: 100%; min-width: 0; color: var(--text-main); background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 8px; padding: 0.52rem 0.6rem; font-size: 0.84rem; }
.btn-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.btn-row > .interface-btn { flex: 1 1 auto; text-align: center; justify-content: center; }
.interface-btn { color: var(--primary-color); background: transparent; border: 1px solid var(--primary-color); border-radius: 20px; padding: 6px 14px; cursor: pointer; font: inherit; font-size: 0.83rem; font-weight: 600; transition: all 0.2s ease; }
.interface-btn:hover:not(:disabled) { background: rgba(0, 243, 255, 0.1); box-shadow: 0 0 12px rgba(0, 243, 255, 0.18); }
.ghost-btn { border-color: var(--card-border); color: var(--text-muted); }
.ghost-btn:hover:not(:disabled) { border-color: var(--primary-color); color: var(--primary-color); }
.danger-btn { border-color: rgba(255, 77, 79, 0.7); color: #ff4d4f; }
.danger-btn:hover:not(:disabled) { background: rgba(255, 77, 79, 0.12); box-shadow: 0 0 12px rgba(255, 77, 79, 0.25); }

.mini-stat-box { display: flex; flex-direction: column; gap: 0.45rem; font-size: 0.8rem; color: var(--text-main); padding-top: 0.25rem; }
.mini-stat-row { display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.mini-pills { display: flex; flex-wrap: wrap; gap: 4px; }
.mini-pill { font-size: 0.72rem; padding: 2px 6px; border-radius: 6px; background: rgba(128, 128, 128, 0.12); color: var(--text-muted); }
.history-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 4px; }
.history-row { display: flex; justify-content: space-between; font-size: 0.76rem; font-family: monospace; color: var(--text-muted); padding: 4px 6px; border-radius: 6px; background: rgba(128, 128, 128, 0.07); }

/* =========== 深度侧滑抽屉 =========== */
.drawer-overlay { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.4); backdrop-filter: blur(5px); z-index: 1000; }
.drawer-panel { position: fixed; top: 0; right: 0; width: 450px; max-width: 90vw; height: 100vh; max-height: calc(100dvh - 4rem); z-index: 1001; border-radius: 20px 0 0 20px; border-top: none; border-right: none; border-bottom: none; border-left-width: 4px; border-left-style: solid; padding: 2rem; overflow-y: auto; overscroll-behavior: contain; display: flex; flex-direction: column; gap: 2rem; color: var(--text-main); background: var(--card-bg); backdrop-filter: blur(20px); scrollbar-width: thin; }
.light-mode .drawer-panel { background: rgba(255, 255, 255, 0.95); }
.drawer-panel:focus { outline: none; }

.drawer-header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--card-border); padding-bottom: 1rem; }
.drawer-header h3 { margin: 0; font-size: 1.4rem; }
.close-btn { width: 36px; height: 36px; padding: 0; }

.drawer-section { margin-bottom: 2rem; }
.section-title { font-size: 1.1rem; color: var(--text-main); margin: 0 0 1rem 0; font-weight: bold; }

.tags-container { display: flex; flex-wrap: wrap; gap: 10px; }
.cyber-tag { padding: 6px 14px; border-radius: 20px; border: 1px solid; font-size: 0.9rem; font-weight: bold; box-shadow: 0 4px 10px rgba(0,0,0,0.1); transition: transform 0.2s; max-width: 100%; box-sizing: border-box; overflow-wrap: anywhere; }
.cyber-tag:hover { transform: translateY(-2px); }

.rx-box { padding: 1rem; border-left: 4px solid; border-radius: 0 8px 8px 0; font-size: 0.95rem; line-height: 1.65; color: var(--text-muted); font-weight: 500; }

.cyber-timeline { list-style: none; padding: 0; margin: 0; position: relative; }
.cyber-timeline::before { content: ''; position: absolute; left: 5px; top: 10px; bottom: 0; width: 2px; background: var(--card-border); }
.cyber-timeline li { position: relative; padding-left: 25px; margin-bottom: 1.8rem; }

.timeline-dot { position: absolute; left: 0; top: 5px; width: 12px; height: 12px; border-radius: 50%; background: var(--card-bg); border: 3px solid; transition: all 0.3s; }
.timeline-content, .summary-content, .dashboard-grid > .tech-card { min-width: 0; }
.timeline-content { display: flex; flex-direction: column; gap: 6px; overflow-wrap: anywhere; }

.timeline-meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 2px; }
.timeline-meta .time { font-size: 0.82rem; color: var(--text-muted); font-family: monospace; }
.domain-chip { font-size: 0.72rem; padding: 1px 7px; border-radius: 999px; border: 1px solid var(--card-border); color: var(--primary-color); background: var(--subcard-bg); max-width: 100%; overflow-wrap: anywhere; }

.timeline-content .title { font-size: 1.04rem; color: var(--text-main); text-decoration: none; line-height: 1.45; transition: color 0.2s; cursor: pointer; font-weight: 600; }
.timeline-content .title:hover { color: var(--primary-color); text-decoration: underline; }
.record-excerpt { margin: 0; font-size: 0.84rem; line-height: 1.55; color: var(--text-muted); opacity: 0.9; overflow-wrap: anywhere; }

.timeline-tags-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 2px; }
.source-tag { font-size: 0.75rem; background: rgba(128,128,128,0.1); color: var(--text-muted); padding: 2px 7px; border-radius: 4px; }

.fade-enter-active, .fade-leave-active { transition: opacity 0.4s ease; }
.fade-enter-from, .fade-leave-to { opacity: 0; }
.slide-enter-active, .slide-leave-active { transition: transform 0.4s cubic-bezier(0.4, 0, 0.2, 1); }
.slide-enter-from, .slide-leave-to { transform: translateX(100%); }

.drawer-loading { display: flex; flex-direction: column; align-items: center; justify-content: center; height: 60%; color: var(--primary-color); }
.small-spinner { width: 40px; height: 40px; margin-bottom: 20px; }
.drawer-empty { display: flex; flex-direction: column; align-items: center; justify-content: center; height: 70%; text-align: center; color: var(--text-muted); opacity: 0.8; }
.drawer-empty p { font-size: 1.1rem; font-weight: bold; margin: 15px 0 5px 0; color: var(--text-main); }
.drawer-empty .empty-hint { font-size: 0.85rem; }

button:disabled { opacity: 0.55; cursor: not-allowed; }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, [role="switch"]:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 3px; }
.pagination { margin-top: auto; padding-bottom: 1rem; }
.mock-hint { color: var(--text-muted); font-size: 0.75rem; font-weight: normal; }
@media (max-width: 900px) { .tech-header, .card-title-row { flex-wrap: wrap; gap: 1rem; } .settings-panel { right: auto; left: 0; max-width: calc(100vw - 7rem); } .dashboard-grid { grid-template-columns: minmax(0, 1fr); } .card-actions { flex-wrap: wrap; } .drawer-panel { max-width: calc(100vw - 4rem - 4px); } }
</style>
