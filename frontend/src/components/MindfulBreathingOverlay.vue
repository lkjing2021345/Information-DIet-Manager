<template>
  <transition name="sanctuary-fade">
    <div
      v-if="open"
      class="mindful-sanctuary"
      role="dialog"
      aria-modal="true"
      :aria-label="lang === 'zh' ? '正念呼吸校准舱' : 'Mindful Breathing Sanctuary'"
      tabindex="-1"
      ref="rootRef"
      @keydown.esc.stop.prevent="$emit('close')"
      data-testid="mindful-sanctuary"
    >
      <div class="bloom-stage" :class="`phase-${phase}`">
        <div
          v-for="idx in 6"
          :key="idx"
          class="optical-petal"
          :style="{ '--petal-idx': idx, '--petal-color': accentColor }"
        ></div>
        <div class="bloom-core">
          <span class="countdown-digits">{{ remainingSec }}s</span>
        </div>
      </div>

      <div class="sanctuary-copy">
        <h2 class="phase-heading">{{ phaseTitle }}</h2>
        <p class="phase-sub">{{ phaseSubtitle }}</p>
      </div>

      <button
        type="button"
        class="glass-pill-btn finish-btn"
        @click="$emit('close')"
        data-testid="mindful-close"
      >
        {{ lang === 'zh' ? '结束校准并返回 (ESC)' : 'Exit Sanctuary (ESC)' }}
      </button>
    </div>
  </transition>
</template>

<script setup>
import { ref, computed, watch, onUnmounted, nextTick } from 'vue'

const props = defineProps({
  open: { type: Boolean, default: false },
  lang: { type: String, default: 'zh' },
  accentColor: { type: String, default: '#34d399' },
})

const emit = defineEmits(['close'])
const rootRef = ref(null)
const elapsedTicks = ref(0)
const TOTAL_SEC = 60
let intervalId = null

const remainingSec = computed(() => Math.max(0, TOTAL_SEC - elapsedTicks.value))

// 12-second physiological sigh / vagal cycle: 4s inhale -> 2s hold -> 6s exhale
const cycleSecond = computed(() => elapsedTicks.value % 12)
const phase = computed(() => {
  if (cycleSecond.value < 4) return 'inhale'
  if (cycleSecond.value < 6) return 'hold'
  return 'exhale'
})

const phaseTitle = computed(() => {
  if (props.lang === 'zh') {
    if (phase.value === 'inhale') return '吸气 · 舒展觉知'
    if (phase.value === 'hold') return '屏息 · 沉淀思绪'
    return '呼气 · 释放信息过载'
  }
  if (phase.value === 'inhale') return 'Inhale · Expand Awareness'
  if (phase.value === 'hold') return 'Hold · Settle Attention'
  return 'Exhale · Release Cognitive Noise'
})

const phaseSubtitle = computed(() => (
  props.lang === 'zh'
    ? '4 秒深吸 · 2 秒轻停 · 6 秒缓呼 —— 让前额叶从高频跳切恢复平静专注'
    : '4s Inhale · 2s Hold · 6s Slow Exhale — Restore calm prefrontal focus'
))

function stopTimer() {
  if (intervalId !== null) {
    clearInterval(intervalId)
    intervalId = null
  }
}

watch(
  () => props.open,
  async isOpen => {
    stopTimer()
    if (isOpen) {
      elapsedTicks.value = 0
      await nextTick()
      rootRef.value?.focus()
      intervalId = setInterval(() => {
        elapsedTicks.value += 1
        if (elapsedTicks.value >= TOTAL_SEC) {
          stopTimer()
          emit('close')
        }
      }, 1000)
    }
  }
)

onUnmounted(() => stopTimer())
</script>

<style scoped>
.mindful-sanctuary {
  position: fixed;
  inset: 0;
  z-index: 1200;
  background: radial-gradient(circle at center, rgba(10, 18, 34, 0.90) 0%, rgba(3, 6, 14, 0.96) 100%);
  backdrop-filter: blur(36px) saturate(180%);
  -webkit-backdrop-filter: blur(36px) saturate(180%);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 36px;
  padding: 24px;
  color: #f8fafc;
  outline: none;
}

.bloom-stage {
  position: relative;
  width: 220px;
  height: 220px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.optical-petal {
  position: absolute;
  width: 118px;
  height: 118px;
  border-radius: 50%;
  background: radial-gradient(circle at 35% 35%, rgba(52, 211, 153, 0.42), rgba(56, 189, 248, 0.14));
  border: 1px solid rgba(255, 255, 255, 0.18);
  mix-blend-mode: screen;
  transform: rotate(calc(var(--petal-idx) * 60deg)) translateY(-34px) scale(1);
  transition: transform 3.8s cubic-bezier(0.37, 0, 0.63, 1), opacity 3.8s ease;
}

.bloom-stage.phase-inhale .optical-petal {
  transform: rotate(calc(var(--petal-idx) * 60deg + 24deg)) translateY(-48px) scale(1.18);
  opacity: 0.95;
}
.bloom-stage.phase-hold .optical-petal {
  transform: rotate(calc(var(--petal-idx) * 60deg + 32deg)) translateY(-50px) scale(1.20);
  opacity: 1;
  transition-duration: 1.9s;
}
.bloom-stage.phase-exhale .optical-petal {
  transform: rotate(calc(var(--petal-idx) * 60deg)) translateY(-16px) scale(0.72);
  opacity: 0.52;
  transition-duration: 5.6s;
}

.bloom-core {
  position: relative;
  z-index: 2;
  width: 78px;
  height: 78px;
  border-radius: 50%;
  background: rgba(15, 23, 42, 0.58);
  border: 1px solid rgba(255, 255, 255, 0.24);
  backdrop-filter: blur(12px);
  display: flex;
  align-items: center;
  justify-content: center;
}
.countdown-digits {
  font-size: 1.15rem;
  font-weight: 650;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}

.sanctuary-copy {
  text-align: center;
  max-width: 460px;
}
.phase-heading {
  margin: 0 0 8px;
  font-size: 1.55rem;
  font-weight: 680;
  letter-spacing: -0.025em;
}
.phase-sub {
  margin: 0;
  font-size: 0.88rem;
  color: rgba(226, 232, 240, 0.72);
  line-height: 1.6;
}

.finish-btn {
  color: #f8fafc;
  border-color: rgba(255, 255, 255, 0.2);
  background: rgba(255, 255, 255, 0.06);
}

.sanctuary-fade-enter-active,
.sanctuary-fade-leave-active {
  transition: opacity 0.45s ease;
}
.sanctuary-fade-enter-from,
.sanctuary-fade-leave-to {
  opacity: 0;
}

@media (prefers-reduced-motion: reduce) {
  .optical-petal {
    transform: none !important;
    transition: opacity 0.5s ease !important;
  }
}
</style>
