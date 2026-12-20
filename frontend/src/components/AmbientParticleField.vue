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
  cadenceHz: { type: Number, default: 0.10 },
  agitation: { type: Number, default: 0.14 },
})

const canvasRef = ref(null)
let rafId = null
let reducedMotionQuery = null
let reducedMotion = false
let width = 0
let height = 0
let dpr = 1
let spores = []
let pointerX = 0.5
let pointerY = 0.35
let smoothX = 0.5
let smoothY = 0.35

function hexToRgb(hex) {
  const clean = typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex) ? hex.slice(1) : '38bdf8'
  const num = parseInt(clean, 16)
  return { r: (num >> 16) & 255, g: (num >> 8) & 255, b: num & 255 }
}

function createSpores(count = 64) {
  const list = []
  for (let i = 0; i < count; i++) {
    const u = ((i * 0.61803398875) % 1)
    const v = (((i * 0.38196601125) + 0.13) % 1)
    const depth = 0.18 + (i % 8) * 0.115
    list.push({
      x: u,
      y: v,
      depth,
      radius: 0.8 + depth * 2.5,
      phase: i * 1.41,
      driftX: (i % 2 === 0 ? 1 : -1) * (0.0035 + depth * 0.007),
      driftY: -(0.005 + depth * 0.012),
      warmBias: i % 6 === 0 ? 1 : 0,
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

function onPointerMove(e) {
  if (!width || !height) return
  pointerX = e.clientX / width
  pointerY = e.clientY / height
}

function renderFrame(timestampMs) {
  const canvas = canvasRef.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return

  smoothX += (pointerX - smoothX) * 0.06
  smoothY += (pointerY - smoothY) * 0.06

  ctx.save()
  ctx.scale(dpr, dpr)
  ctx.clearRect(0, 0, width, height)

  const tSec = timestampMs * 0.001
  const omega = Math.PI * 2 * Math.max(0.05, Math.min(0.25, props.cadenceHz))
  const rawWave = Math.sin(tSec * omega)
  const breath = 0.5 + 0.5 * (rawWave >= 0 ? Math.pow(rawWave, 0.85) : -Math.pow(-rawWave, 1.15))

  const primary = hexToRgb(props.accentColor)
  const secondary = hexToRgb(props.secondaryColor)
  const jade = { r: 16, g: 185, b: 129 }
  const warm = { r: 245, g: 158, b: 11 }
  const ag = Math.max(0, Math.min(1, props.agitation))
  const baseAlpha = props.isLightMode ? 0.12 : 0.20

  // Volumetric aurora ribbons with subtle 3D cursor parallax
  const orbs = [
    {
      cx: width * (0.22 + (smoothX - 0.5) * 0.05 + 0.035 * Math.sin(tSec * 0.16)),
      cy: height * (0.20 + (smoothY - 0.5) * 0.04 + 0.025 * Math.cos(tSec * 0.12)),
      r: Math.max(width, height) * (0.38 + 0.045 * breath),
      rgb: primary,
      alpha: baseAlpha * (0.85 + 0.25 * breath),
    },
    {
      cx: width * (0.80 - (smoothX - 0.5) * 0.04 + 0.035 * Math.cos(tSec * 0.13)),
      cy: height * (0.24 - (smoothY - 0.5) * 0.03 + 0.035 * Math.sin(tSec * 0.18)),
      r: Math.max(width, height) * (0.33 + 0.035 * (1 - breath * 0.5)),
      rgb: ag > 0.45 ? warm : secondary,
      alpha: baseAlpha * (0.68 + 0.22 * ag),
    },
    {
      cx: width * (0.48 + 0.045 * Math.sin(tSec * 0.10 + 1.2)),
      cy: height * (0.78 + 0.03 * Math.cos(tSec * 0.14)),
      r: Math.max(width, height) * (0.34 + 0.03 * breath),
      rgb: jade,
      alpha: baseAlpha * 0.45,
    },
  ]

  for (const orb of orbs) {
    const grad = ctx.createRadialGradient(orb.cx, orb.cy, 0, orb.cx, orb.cy, orb.r)
    grad.addColorStop(0, `rgba(${orb.rgb.r}, ${orb.rgb.g}, ${orb.rgb.b}, ${orb.alpha.toFixed(4)})`)
    grad.addColorStop(0.5, `rgba(${orb.rgb.r}, ${orb.rgb.g}, ${orb.rgb.b}, ${(orb.alpha * 0.34).toFixed(4)})`)
    grad.addColorStop(1, `rgba(${orb.rgb.r}, ${orb.rgb.g}, ${orb.rgb.b}, 0)`)
    ctx.fillStyle = grad
    ctx.beginPath()
    ctx.arc(orb.cx, orb.cy, orb.r, 0, Math.PI * 2)
    ctx.fill()
  }

  // Depth-of-field bioluminescent spores with multi-plane parallax
  const speedScale = 0.6 + ag * 1.1
  const parallaxDx = (smoothX - 0.5) * 28
  const parallaxDy = (smoothY - 0.5) * 20

  for (const s of spores) {
    const px = ((s.x + tSec * s.driftX * speedScale + 0.015 * Math.sin(tSec * 0.32 + s.phase)) % 1 + 1) % 1
    const py = ((s.y + tSec * s.driftY * speedScale + 0.011 * Math.cos(tSec * 0.26 + s.phase)) % 1 + 1) % 1
    const x = px * width + parallaxDx * s.depth
    const y = py * height + parallaxDy * s.depth
    const twinkle = 0.52 + 0.48 * Math.sin(tSec * 0.85 + s.phase + breath * 1.4)
    const alpha = (props.isLightMode ? 0.24 : 0.44) * s.depth * twinkle
    const rgb = s.warmBias && ag > 0.38 ? warm : (s.phase % 3 > 1.8 ? jade : (s.phase % 2 > 1 ? secondary : primary))

    if (s.depth > 0.64) {
      const haloR = s.radius * (3.0 + 0.9 * breath)
      const halo = ctx.createRadialGradient(x, y, 0, x, y, haloR)
      halo.addColorStop(0, `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${(alpha * 0.62).toFixed(4)})`)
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

function shouldAnimate() {
  if (typeof document === 'undefined') return false
  return props.enabled && !reducedMotion && document.visibilityState !== 'hidden'
}

function tick(ts) {
  renderFrame(ts)
  if (shouldAnimate()) rafId = requestAnimationFrame(tick)
  else rafId = null
}

function syncPlayback() {
  stopLoop()
  renderFrame(typeof performance !== 'undefined' ? performance.now() : 0)
  if (shouldAnimate()) rafId = requestAnimationFrame(tick)
}

function onVisibilityChange() { syncPlayback() }
function onMotionPrefChange(e) { reducedMotion = Boolean(e.matches); syncPlayback() }

onMounted(() => {
  spores = createSpores(64)
  resizeCanvas()
  if (typeof window !== 'undefined' && window.matchMedia) {
    reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
    reducedMotion = Boolean(reducedMotionQuery.matches)
    reducedMotionQuery.addEventListener?.('change', onMotionPrefChange)
  }
  window.addEventListener('resize', resizeCanvas, { passive: true })
  window.addEventListener('pointermove', onPointerMove, { passive: true })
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
  window.removeEventListener('pointermove', onPointerMove)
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
