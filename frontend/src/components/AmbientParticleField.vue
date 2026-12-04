<template>
  <canvas
    ref="canvasRef"
    class="ambient-particle-canvas"
    aria-hidden="true"
    data-testid="ambient-canvas"
  ></canvas>
</template>

<script setup>
import { ref, onMounted, onUnmounted, watch } from 'vue'

const props = defineProps({
  accentColor: { type: String, default: '#38bdf8' },
  secondaryColor: { type: String, default: '#818cf8' },
  isLightMode: { type: Boolean, default: false },
  enabled: { type: Boolean, default: true },
  cadenceHz: { type: Number, default: 0.11 },
  agitation: { type: Number, default: 0.15 },
})

const canvasRef = ref(null)
let rafId = null
let reducedMotionQuery = null
let reducedMotion = false
let width = 0
let height = 0
let dpr = 1
let spores = []

function hexToRgb(hex) {
  const clean = typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex) ? hex.slice(1) : '38bdf8'
  const num = parseInt(clean, 16)
  return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 }
}

function createSpores(count = 52) {
  const list = []
  for (let i = 0; i < count; i++) {
    // Deterministic-seeded distribution with golden-ratio phase for silky uniform depth
    const u = ((i * 0.61803398875) % 1)
    const v = (((i * 0.38196601125) + 0.17) % 1)
    const depth = 0.22 + (i % 7) * 0.12
    list.push({
      x: u,
      y: v,
      depth,
      radius: 0.9 + depth * 2.4,
      phase: i * 1.37,
      driftX: (i % 2 === 0 ? 1 : -1) * (0.004 + depth * 0.008),
      driftY: -(0.006 + depth * 0.014),
      warmBias: i % 5 === 0 ? 1 : 0,
    })
  }
  return list
}

function resizeCanvas() {
  const canvas = canvasRef.value
  if (!canvas || typeof window === 'undefined') return
  dpr = Math.min(window.devicePixelRatio || 1, 2)
  width = Math.max(window.innerWidth || 1280, 320)
  height = Math.max(window.innerHeight || 800, 320)
  canvas.width = Math.floor(width * dpr)
  canvas.height = Math.floor(height * dpr)
  canvas.style.width = `${width}px`
  canvas.style.height = `${height}px`
}

function renderFrame(timestampMs) {
  const canvas = canvasRef.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  ctx.save()
  ctx.scale(dpr, dpr)
  ctx.clearRect(0, 0, width, height)

  const tSec = timestampMs * 0.001
  // Asymmetric calm human breathing wave: ~4s inhale, ~5.5s exhale
  const omega = Math.PI * 2 * Math.max(0.05, Math.min(0.25, props.cadenceHz))
  const rawWave = Math.sin(tSec * omega)
  const breath = 0.5 + 0.5 * (rawWave >= 0 ? Math.pow(rawWave, 0.85) : -Math.pow(-rawWave, 1.15))

  const primary = hexToRgb(props.accentColor)
  const secondary = hexToRgb(props.secondaryColor)
  const warm = { r: 251, g: 146, b: 60 }
  const ag = Math.max(0, Math.min(1, props.agitation))
  const baseAlpha = props.isLightMode ? 0.11 : 0.16

  // Layer 1: Volumetric breathing aurora clouds
  const orbs = [
    {
      cx: width * (0.24 + 0.04 * Math.sin(tSec * 0.17)),
      cy: height * (0.18 + 0.03 * Math.cos(tSec * 0.13)),
      r: Math.max(width, height) * (0.34 + 0.045 * breath),
      rgb: primary,
      alpha: baseAlpha * (0.78 + 0.28 * breath),
    },
    {
      cx: width * (0.78 + 0.04 * Math.cos(tSec * 0.14)),
      cy: height * (0.28 + 0.04 * Math.sin(tSec * 0.19)),
      r: Math.max(width, height) * (0.30 + 0.04 * (1 - breath * 0.5)),
      rgb: ag > 0.45 ? warm : secondary,
      alpha: baseAlpha * (0.62 + 0.25 * ag),
    },
    {
      cx: width * (0.52 + 0.05 * Math.sin(tSec * 0.11 + 1.4)),
      cy: height * (0.84 + 0.03 * Math.cos(tSec * 0.15)),
      r: Math.max(width, height) * (0.32 + 0.035 * breath),
      rgb: secondary,
      alpha: baseAlpha * 0.52,
    },
  ]

  for (const orb of orbs) {
    const grad = ctx.createRadialGradient(orb.cx, orb.cy, 0, orb.cx, orb.cy, orb.r)
    grad.addColorStop(0, `rgba(${orb.rgb.r}, ${orb.rgb.g}, ${orb.rgb.b}, ${orb.alpha.toFixed(4)})`)
    grad.addColorStop(0.55, `rgba(${orb.rgb.r}, ${orb.rgb.g}, ${orb.rgb.b}, ${(orb.alpha * 0.32).toFixed(4)})`)
    grad.addColorStop(1, `rgba(${orb.rgb.r}, ${orb.rgb.g}, ${orb.rgb.b}, 0)`)
    ctx.fillStyle = grad
    ctx.beginPath()
    ctx.arc(orb.cx, orb.cy, orb.r, 0, Math.PI * 2)
    ctx.fill()
  }

  // Layer 2: Multi-plane depth-of-field bioluminescent spores (no spiderweb lines)
  const speedScale = 0.65 + ag * 1.15
  for (const s of spores) {
    const px = ((s.x + tSec * s.driftX * speedScale + 0.018 * Math.sin(tSec * 0.35 + s.phase)) % 1 + 1) % 1
    const py = ((s.y + tSec * s.driftY * speedScale + 0.012 * Math.cos(tSec * 0.28 + s.phase)) % 1 + 1) % 1
    const x = px * width
    const y = py * height
    const twinkle = 0.55 + 0.45 * Math.sin(tSec * 0.9 + s.phase + breath * 1.5)
    const alpha = (props.isLightMode ? 0.22 : 0.38) * s.depth * twinkle
    const rgb = s.warmBias && ag > 0.35 ? warm : (s.phase % 2 > 1 ? secondary : primary)

    if (s.depth > 0.68) {
      const haloR = s.radius * (2.6 + 0.8 * breath)
      const halo = ctx.createRadialGradient(x, y, 0, x, y, haloR)
      halo.addColorStop(0, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${(alpha * 0.55).toFixed(4)})`)
      halo.addColorStop(1, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0)`)
      ctx.fillStyle = halo
      ctx.beginPath()
      ctx.arc(x, y, haloR, 0, Math.PI * 2)
      ctx.fill()
    }

    ctx.fillStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha.toFixed(4)})`
    ctx.beginPath()
    ctx.arc(x, y, s.radius, 0, Math.PI * 2)
    ctx.fill()
  }

  ctx.restore()
}

function stopLoop() {
  if (rafId !== null) {
    cancelAnimationFrame(rafId)
    rafId = null
  }
}

function tick(ts) {
  renderFrame(ts)
  if (shouldAnimate()) {
    rafId = requestAnimationFrame(tick)
  } else {
    rafId = null
  }
}

function shouldAnimate() {
  if (typeof document === 'undefined') return false
  return props.enabled && !reducedMotion && document.visibilityState !== 'hidden'
}

function syncPlayback() {
  stopLoop()
  renderFrame(typeof performance !== 'undefined' ? performance.now() : 0)
  if (shouldAnimate()) {
    rafId = requestAnimationFrame(tick)
  }
}

function onVisibilityChange() {
  syncPlayback()
}

function onMotionPrefChange(e) {
  reducedMotion = Boolean(e.matches)
  syncPlayback()
}

onMounted(() => {
  spores = createSpores(52)
  resizeCanvas()
  if (typeof window !== 'undefined' && window.matchMedia) {
    reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
    reducedMotion = Boolean(reducedMotionQuery.matches)
    reducedMotionQuery.addEventListener?.('change', onMotionPrefChange)
  }
  window.addEventListener('resize', resizeCanvas, { passive: true })
  document.addEventListener('visibilitychange', onVisibilityChange)
  syncPlayback()
})

watch(
  () => [props.accentColor, props.secondaryColor, props.isLightMode, props.enabled, props.cadenceHz, props.agitation],
  () => syncPlayback()
)

onUnmounted(() => {
  stopLoop()
  window.removeEventListener('resize', resizeCanvas)
  document.removeEventListener('visibilitychange', onVisibilityChange)
  reducedMotionQuery?.removeEventListener?.('change', onMotionPrefChange)
})
</script>

<style scoped>
.ambient-particle-canvas {
  position: fixed;
  inset: 0;
  width: 100vw;
  height: 100vh;
  pointer-events: none;
  z-index: 0;
}
</style>
