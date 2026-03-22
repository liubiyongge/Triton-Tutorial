<template>
  <div class="question-card">
    <div class="question-header">
      <span :class="['badge', `badge-${question.difficulty}`]">{{ question.difficulty }}</span>
    </div>
    <p class="question-text">{{ question.question }}</p>
    <div class="options">
      <button
        v-for="opt in question.options"
        :key="opt.key"
        :class="optionClass(opt.key)"
        :disabled="submitted"
        @click="$emit('select', question.id, opt.key)"
      >
        <span class="option-key">{{ opt.key }}</span>
        <span class="option-text">{{ opt.text }}</span>
        <span v-if="submitted && opt.key === correctAnswer" class="option-icon correct-icon">&#10003;</span>
        <span v-else-if="submitted && opt.key === selected && opt.key !== correctAnswer" class="option-icon wrong-icon">&#10007;</span>
      </button>
    </div>
    <div v-if="submitted && explanation" class="explanation">
      <strong>{{ $t('quiz.explanation') }}:</strong> {{ explanation }}
    </div>
  </div>
</template>

<script setup lang="ts">
import type { QuizQuestion } from '@/types'

const props = defineProps<{
  question: QuizQuestion
  selected: string | null
  submitted: boolean
  correctAnswer: string | null
  explanation: string | null
}>()

defineEmits<{
  select: [questionId: string, optionKey: string]
}>()

function optionClass(key: string) {
  const cls = ['option-btn']
  if (props.selected === key) cls.push('selected')
  if (props.submitted) {
    if (key === props.correctAnswer) cls.push('correct')
    else if (key === props.selected && key !== props.correctAnswer) cls.push('wrong')
  }
  return cls
}
</script>

<style scoped>
.question-card {
  padding: 4px 0;
}
.question-header {
  margin-bottom: 12px;
}
.question-text {
  font-size: 1.1em;
  line-height: 1.6;
  margin-bottom: 20px;
  color: var(--text-primary);
}
.options {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.option-btn {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 14px 16px;
  background: var(--bg-secondary);
  border: 2px solid transparent;
  border-radius: var(--radius);
  cursor: pointer;
  text-align: left;
  color: var(--text-primary);
  font-size: 0.95em;
  transition: all 0.15s ease;
}
.option-btn:not(:disabled):hover {
  border-color: var(--accent);
  background: var(--bg-tertiary);
}
.option-btn.selected {
  border-color: var(--accent);
  background: rgba(124, 110, 240, 0.1);
}
.option-btn.correct {
  border-color: var(--success) !important;
  background: rgba(76, 175, 80, 0.1) !important;
}
.option-btn.wrong {
  border-color: var(--error) !important;
  background: rgba(244, 67, 54, 0.1) !important;
}
.option-btn:disabled {
  cursor: default;
}
.option-key {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  background: var(--bg-tertiary);
  font-weight: 600;
  font-size: 0.85em;
  flex-shrink: 0;
}
.option-text {
  flex: 1;
}
.option-icon {
  font-weight: bold;
  font-size: 1.1em;
  flex-shrink: 0;
}
.correct-icon { color: var(--success); }
.wrong-icon { color: var(--error); }
.explanation {
  margin-top: 16px;
  padding: 14px;
  background: var(--bg-tertiary);
  border-radius: var(--radius);
  border-left: 3px solid var(--accent);
  font-size: 0.9em;
  line-height: 1.6;
  color: var(--text-secondary);
}
</style>
