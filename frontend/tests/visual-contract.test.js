import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { parse, compileStyle } from '@vue/compiler-sfc'

// Spatial Liquid Glass Architecture Contract:
// Verifies modular component decomposition, valid SFC/CSS compilation,
// optical glass rim & cursor spotlight rules, asymmetric 12-column Bento layout,
// Spotlight (Ctrl+K) command palette, 4-tab Preferences sheet, and right-side drawer.

function loadSfc(relPath) {
  const fileUrl = new URL(relPath, import.meta.url)
  const source = readFileSync(fileUrl, 'utf8')
  const { descriptor, errors } = parse(source, { filename: relPath })
  assert.deepEqual(errors, [], `${relPath} must parse without Vue SFC errors`)
  const cssSource = descriptor.styles.map(s => s.content).join('\n')
  if (cssSource.trim()) {
    const compiled = compileStyle({ source: cssSource, filename: relPath, id: 'contract', scoped: false })
    assert.deepEqual(compiled.errors, [], `${relPath} styles must compile cleanly`)
  }
  return { source, descriptor }
}

const elements = node => (node?.children || []).filter(child => child.type === 1)
const walk = node => [node, ...elements(node).flatMap(walk)]
const attr = (node, name) => node.props?.find(prop => prop.type === 6 && prop.name === name)?.value?.content
const hasClass = (node, value) => (attr(node, 'class') || '').split(/\s+/).includes(value)

test('all modular Spatial Liquid Glass SFCs and optical stylesheets compile cleanly', () => {
  const glassCss = readFileSync(new URL('../src/styles/liquid-glass.css', import.meta.url), 'utf8')
  const compiledGlass = compileStyle({ source: glassCss, filename: 'liquid-glass.css', id: 'glass', scoped: false })
  assert.deepEqual(compiledGlass.errors, [])
  assert.ok(glassCss.includes('backdrop-filter: blur(28px) saturate(185%)'), 'Specular frosted glass blur required')
  assert.ok(glassCss.includes('mask-composite: exclude'), 'Diagonal 1px refractive bevel rim required')
  assert.ok(glassCss.includes('--spot-x') && glassCss.includes('--spot-y'), 'Cursor-reactive spotlight tokens required')
  assert.ok(glassCss.includes('prefers-reduced-motion: reduce'), 'Reduced motion accessibility guard required')

  for (const sfc of [
    '../src/App.vue',
    '../src/components/AmbientParticleField.vue',
    '../src/components/CognitiveMetabolismStudio.vue',
    '../src/components/DietNarrativeReceipt.vue',
    '../src/components/MindfulBreathingOverlay.vue',
    '../src/components/SpotlightModal.vue',
    '../src/components/PreferencesModal.vue',
    '../src/components/RecordsDrawer.vue',
  ]) {
    loadSfc(sfc)
  }
})

test('App.vue orchestrates AmbientParticleField, topbar, Hero strip, and asymmetric 12-col Bento grid', () => {
  const { source, descriptor } = loadSfc('../src/App.vue')
  const root = elements(descriptor.template.ast)[0]
  assert.ok(hasClass(root, 'spatial-shell') && hasClass(root, 'dashboard-container'))

  const allNodes = walk(root)
  assert.ok(allNodes.some(n => n.tag === 'AmbientParticleField'), 'Data-reactive ambient particle canvas must be mounted')
  assert.ok(allNodes.some(n => n.tag === 'DietNarrativeReceipt'), 'Narrative diet receipt must be mounted')
  assert.ok(allNodes.some(n => n.tag === 'SpotlightModal'), 'Ctrl+K Spotlight command palette must be mounted')
  assert.ok(allNodes.some(n => n.tag === 'PreferencesModal'), 'Segmented preferences modal must be mounted')
  assert.ok(allNodes.some(n => n.tag === 'RecordsDrawer'), 'Right-side reading trace drawer must be mounted')

  const grid = allNodes.find(n => hasClass(n, 'bento-grid'))
  assert.ok(grid && grid.tag === 'main', 'Main analytics viewport must use Bento grid')
  const cards = elements(grid)
  assert.equal(cards.length, 4, 'Bento grid renders the four core analytics cards')
  assert.ok(hasClass(cards[0], 'bento-span-5') && hasClass(cards[1], 'bento-span-7'), 'Top Bento row uses asymmetric 5:7 proportion')
  assert.ok(hasClass(cards[2], 'bento-span-6') && hasClass(cards[3], 'bento-span-6'), 'Bottom Bento row uses balanced 6:6 proportion')
  assert.ok(source.includes('grid-template-columns: repeat(12, minmax(0, 1fr))'))
})

test('SpotlightModal and PreferencesModal cleanly separate search/discovery from 4-tab system management', () => {
  const spotlight = loadSfc('../src/components/SpotlightModal.vue')
  const spotlightIds = walk(spotlight.descriptor.template.ast).map(n => attr(n, 'data-testid')).filter(Boolean)
  for (const id of ['records-query', 'search-mode', 'records-source', 'apply-filter', 'clear-filter', 'find-similar']) {
    assert.ok(spotlightIds.includes(id), `SpotlightModal must own ${id}`)
  }

  const prefs = loadSfc('../src/components/PreferencesModal.vue')
  assert.ok(prefs.source.includes("'connection'") && prefs.source.includes("'appearance'") && prefs.source.includes("'engine'") && prefs.source.includes("'vault'"))
  const prefIds = walk(prefs.descriptor.template.ast).map(n => attr(n, 'data-testid')).filter(Boolean)
  for (const id of [
    'admin-key', 'connect', 'disconnect', 'check-health', 'check-pairings',
    'theme-toggle', 'ambient-toggle',
    'analysis-days', 'analysis-timezone', 'analysis-cache-mode', 'run-summary', 'run-attention', 'load-history', 'check-inference', 'reindex-embeddings',
    'import-file', 'import-submit', 'export-view', 'export-format', 'export-download',
    'backup-scope', 'restore-mode', 'backup', 'restore-file', 'restore', 'delete-record-id', 'delete-record', 'delete-all',
  ]) {
    assert.ok(prefIds.includes(id), `PreferencesModal must own ${id}`)
  }
})

test('RecordsDrawer stays fixed on the right with smooth slide/fade transitions and no deletion controls', () => {
  const drawer = loadSfc('../src/components/RecordsDrawer.vue')
  const nodes = walk(drawer.descriptor.template.ast)
  assert.ok(nodes.some(n => hasClass(n, 'drawer-panel')))
  assert.ok(nodes.some(n => hasClass(n, 'drawer-overlay')))
  assert.equal(nodes.some(n => attr(n, 'data-testid') === 'delete-record'), false, 'Drawer must remain read-only')
  assert.ok(drawer.source.includes('position: fixed') && drawer.source.includes('right: 0'))
})
