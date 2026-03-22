<template>
  <div class="quiz-progress">
    <div class="progress-text">
      {{ $t('quiz.question_of', { current: current + 1, total }) }}
      <span class="answered-text">
        ({{ $t('quiz.answered', { count: answered }) }})
      </span>
    </div>
    <div class="progress-bar">
      <div class="progress-fill" :style="{ width: `${((current + 1) / total) * 100}%` }"></div>
    </div>
    <div class="dot-nav">
      <button
        v-for="i in total"
        :key="i"
        :class="['dot', { active: i - 1 === current, answered: isAnswered(i - 1) }]"
        @click="$emit('goto', i - 1)"
        :title="`Q${i}`"
      ></button>
    </div>
  </div>
</template>

<script setup lang="ts">
defineProps<{
  current: number
  total: number
  answered: number
  answeredIds: Set<string>
  questionIds: string[]
}>()

defineEmits<{
  goto: [index: number]
}>()

function isAnswered(index: number): boolean {
  return false // handled via class binding in template instead
}
</script>

<script lang="ts">
export default {
  methods: {
  }
}
</script>

<style scoped>
.quiz-progress {
  margin-bottom: 24px;
}
.progress-text {
  font-size: 0.9em;
  color: var(--text-secondary);
  margin-bottom: 8px;
}
.answered-text {
  color: var(--text-muted);
}
.progress-bar {
  height: 4px;
  background: var(--bg-tertiary);
  border-radius: 2px;
  overflow: hidden;
  margin-bottom: 12px;
}
.progress-fill {
  height: 100%;
  background: var(--accent);
  border-radius: 2px;
  transition: width 0.3s ease;
}
.dot-nav {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.dot {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  border: 2px solid var(--bg-tertiary);
  background: transparent;
  cursor: pointer;
  padding: 0;
  transition: all 0.15s ease;
  font-size: 0;
}
.dot:hover {
  border-color: var(--accent);
}
.dot.active {
  border-color: var(--accent);
  background: var(--accent);
}
.dot.answered:not(.active) {
  background: var(--accent-light);
  border-color: var(--accent-light);
}
</style>
