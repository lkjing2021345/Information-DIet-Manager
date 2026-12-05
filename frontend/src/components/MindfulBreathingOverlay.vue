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
      <div class="mandala-stage" :class="`phase-${phase}`">
        <div class="outer-guide-ring"></div>
        <div class="ambient-glow"></div>
        <div
          v-for="idx in 8"
          :key="idx"
          class="aurora-petal"
          :style="{ '--petal-idx': idx }"
        ></div>
        <div class="mandala-core">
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
        {{ lang === 'zh' ? '结束校准并返回 (Esc)' : 'Exit sanctuary (Esc)' }}
      </button>
    </div>
  </transition>
</template>

<script setup>
import { ref, computed, watch, onUnmounted, nextTick } from 'vue'

const props = defineProps({
  open: { type: Boolean, default: false },
  lang: { type: String, default: 'zh' },
  accentColor: { type: String, default: '#10b981' },
})

const emit = defineEmits(['close'])
const rootRef = ref(null)
const elapsedTicks = ref(0)
const TOTAL_SEC = 60
let intervalId = null

const remainingSec = computed(() => Math.max(0, TOTAL_SEC - elapsedTicks.value))
const cycleSecond = computed(() => elapsedTicks.value % 12)
const phase = computed(() => {
  if (cycleSecond.value < 4) return 'inhale'
  if (cycleSecond.value < 6) return 'hold'
  return 'exhale'
})

const phaseTitle = computed(() => {
  if (props.lang === 'zh') {
    if (phase.value === 'inhale') return '吸气，舒展觉知'
    if (phase.value === 'hold') return '屏息，沉淀思绪'
    return '呼气，释放碎片过载'
  }
  if (phase.value === 'inhale') return 'Inhale, expand awareness'
  if (phase.value === 'hold') return 'Hold, settle attention'
  return 'Exhale, release cognitive noise'
})

const phaseSubtitle = computed(() => (
  props.lang === 'zh'
    ? '4 秒深吸，2 秒轻停，6 秒缓呼。让注意力从高频切换回归平静专注。'
    : '4s inhale, 2s hold, 6s slow exhale. Restore calm prefrontal focus.'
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
  background: radial-gradient(circle at 50% 44%, rgba(12, 22, 38, 0.96) 0%, rgba(5, 7, 14, 0.99) 100%);
  backdrop-filter: blur(28px);
  -webkit-backdrop-filter: blur(28px);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 38px;
  padding: 24px;
  color: #f1f5f9;
  outline: none;
}

.mandala-stage {
  position: relative;
  width: 248px;
  height: 248px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.outer-guide-ring {
  position: absolute;
  inset: 6px;
  border-radius: 50%;
  border: 1px dashed rgba(148, 163, 184, 0.22);
}

.ambient-glow {
  position: absolute;
  inset: 28px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(16, 185, 129, 0.28) 0%, rgba(56, 189, 248, 0.12) 55%, transparent 75%);
  filter: blur(18px);
}

.aurora-petal {
  position: absolute;
  width: 112px;
  height: 112px;
  border-radius: 50%;
  background: radial-gradient(circle at 32% 32%, rgba(52, 211, 153, 0.46), rgba(56, 189, 248, 0.22) 65%, rgba(129, 140, 248, 0.08));
  border: 1px solid rgba(255, 255, 255, 0.22);
  transform: rotate(calc(var(--petal-idx) * 45deg)) translateY(-38px) scale(0.96);
  transition: transform 3.6s cubic-bezier(0.37, 0, 0.63, 1), opacity 3.6s ease;
}

.mandala-stage.phase-inhale .aurora-petal {
  transform: rotate(calc(var(--petal-idx) * 45deg + 22deg)) translateY(-48px) scale(1.12);
  opacity: 0.96;
}
.mandala-stage.phase-hold .aurora-petal {
  transform: rotate(calc(var(--petal-idx) * 45deg + 30deg)) translateY(-50px) scale(1.15);
  opacity: 1;
  transition-duration: 1.9s;
}
.mandala-stage.phase-exhale .aurora-petal {
  transform: rotate(calc(var(--petal-idx) * 45deg)) translateY(-18px) scale(0.76);
  opacity: 0.58;
  transition-duration: 5.5s;
}

.mandala-core {
  position: relative;
  z-index: 2;
  width: 78px;
  height: 78px;
  border-radius: 50%;
  background: rgba(8, 12, 22, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.26);
  box-shadow: 0 0 28px rgba(16, 185, 129, 0.25);
  display: flex;
  align-items: center;
  justify-content: center;
}
.countdown-digits {
  font-size: 1.15rem;
  font-weight: 660;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}

.sanctuary-copy {
  text-align: center;
  max-width: 440px;
}
.phase-heading {
  margin: 0 0 8px;
  font-size: 1.48rem;
  font-weight: 660;
  letter-spacing: -0.025em;
}
.phase-sub {
  margin: 0;
  font-size: 0.87rem;
  color: #94a3b8;
  line-height: 1.6;
}

.finish-btn {
  color: #e2e8f0;
  border-color: rgba(255, 255, 255, 0.18);
  background: rgba(255, 255, 255, 0.05);
}

.sanctuary-fade-enter-active,
.sanctuary-fade-leave-active {
  transition: opacity 0.22s ease;
}
.sanctuary-fade-enter-from,
.sanctuary-fade-leave-to {
  opacity: 0;
}

@media (prefers-reduced-motion: reduce) {
  .aurora-petal {
    transform: rotate(calc(var(--petal-idx) * 45deg)) translateY(-34px) !important;
    transition: opacity 0.4s ease !important;
  }
}
</style>
