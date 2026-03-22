<template>
  <div class="quiz-result">
    <div class="score-card">
      <div class="score-circle" :class="scoreLevel">
        <span class="score-number">{{ score }}</span>
        <span class="score-divider">/</span>
        <span class="score-total">{{ total }}</span>
      </div>
      <div class="score-info">
        <div class="score-percentage">{{ percentage }}%</div>
        <div class="score-label">{{ levelText }}</div>
      </div>
    </div>

    <div class="review-list">
      <div v-for="(q, i) in questions" :key="q.id" class="review-item">
        <div class="review-header">
          <span class="review-number">{{ i + 1 }}</span>
          <span :class="['review-status', isCorrect(q.id) ? 'status-correct' : 'status-wrong']">
            {{ isCorrect(q.id) ? $t('quiz.correct') : $t('quiz.incorrect') }}
          </span>
        </div>
        <p class="review-question">{{ q.question }}</p>
        <div class="review-answers">
          <div v-if="!isCorrect(q.id)" class="review-your">
            <span class="review-label">{{ $t('quiz.your_answer') }}:</span>
            <span class="review-value wrong-text">{{ getOptionText(q, userAnswers[q.id]) || $t('quiz.not_answered') }}</span>
          </div>
          <div class="review-correct">
            <span class="review-label">{{ $t('quiz.correct_answer') }}:</span>
            <span class="review-value correct-text">{{ getOptionText(q, getCorrectAnswer(q.id)) }}</span>
          </div>
        </div>
        <div class="review-explanation">
          {{ getExplanation(q.id) }}
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { QuizQuestion, QuizAnswer } from '@/types'

const { t } = useI18n()

const props = defineProps<{
  score: number
  total: number
  percentage: number
  questions: QuizQuestion[]
  answers: QuizAnswer[]
  userAnswers: Record<string, string>
}>()

const scoreLevel = computed(() => {
  if (props.percentage >= 80) return 'level-excellent'
  if (props.percentage >= 60) return 'level-good'
  return 'level-learn'
})

const levelText = computed(() => {
  if (props.percentage >= 80) return t('quiz.excellent')
  if (props.percentage >= 60) return t('quiz.good')
  return t('quiz.keep_learning')
})

function isCorrect(id: string): boolean {
  const ans = props.answers.find(a => a.id === id)
  return ans ? props.userAnswers[id] === ans.correct_answer : false
}

function getCorrectAnswer(id: string): string {
  return props.answers.find(a => a.id === id)?.correct_answer ?? ''
}

function getExplanation(id: string): string {
  return props.answers.find(a => a.id === id)?.explanation ?? ''
}

function getOptionText(q: QuizQuestion, key: string | undefined): string {
  if (!key) return ''
  return q.options.find(o => o.key === key)?.text ?? key
}
</script>

<style scoped>
.score-card {
  display: flex;
  align-items: center;
  gap: 24px;
  padding: 24px;
  background: var(--bg-secondary);
  border-radius: var(--radius-lg);
  margin-bottom: 32px;
}
.score-circle {
  width: 80px;
  height: 80px;
  border-radius: 50%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  flex-shrink: 0;
}
.score-circle.level-excellent {
  background: rgba(76, 175, 80, 0.15);
  border: 3px solid var(--success);
  color: var(--success);
}
.score-circle.level-good {
  background: rgba(255, 152, 0, 0.15);
  border: 3px solid var(--warning);
  color: var(--warning);
}
.score-circle.level-learn {
  background: rgba(244, 67, 54, 0.15);
  border: 3px solid var(--error);
  color: var(--error);
}
.score-number { font-size: 1.6em; line-height: 1; }
.score-divider { font-size: 0.8em; opacity: 0.5; }
.score-total { font-size: 0.9em; opacity: 0.7; }
.score-percentage { font-size: 1.8em; font-weight: 700; color: var(--text-primary); }
.score-label { color: var(--text-secondary); font-size: 1em; }

.review-list {
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.review-item {
  padding: 16px;
  background: var(--bg-secondary);
  border-radius: var(--radius);
}
.review-header {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}
.review-number {
  font-weight: 600;
  color: var(--text-muted);
  font-size: 0.85em;
}
.review-status {
  font-size: 0.8em;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 4px;
}
.status-correct {
  background: rgba(76, 175, 80, 0.15);
  color: var(--success);
}
.status-wrong {
  background: rgba(244, 67, 54, 0.15);
  color: var(--error);
}
.review-question {
  font-size: 0.95em;
  line-height: 1.5;
  margin-bottom: 10px;
  color: var(--text-primary);
}
.review-answers {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin-bottom: 10px;
  font-size: 0.9em;
}
.review-label {
  color: var(--text-muted);
  margin-right: 6px;
}
.correct-text { color: var(--success); font-weight: 600; }
.wrong-text { color: var(--error); text-decoration: line-through; }
.review-explanation {
  font-size: 0.85em;
  color: var(--text-secondary);
  line-height: 1.5;
  padding: 10px;
  background: var(--bg-tertiary);
  border-radius: var(--radius-sm);
  border-left: 3px solid var(--accent);
}
</style>
