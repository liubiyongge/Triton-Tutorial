<template>
  <div class="quiz-view">
    <div v-if="quizStore.isLoading" class="loading">{{ $t('common.loading') }}</div>

    <template v-else-if="quizStore.currentQuiz">
      <!-- Quiz Header -->
      <div class="quiz-header">
        <router-link to="/quiz" class="back-link">&larr; {{ $t('quiz.back_to_list') }}</router-link>
        <h1>{{ quizStore.currentQuiz.category.icon }} {{ quizStore.currentQuiz.category.title }}</h1>
      </div>

      <!-- Results Mode -->
      <div v-if="quizStore.isSubmitted && quizStore.answers" class="results-section">
        <QuizResult
          :score="quizStore.score"
          :total="quizStore.totalQuestions"
          :percentage="quizStore.scorePercentage"
          :questions="quizStore.currentQuiz.questions"
          :answers="quizStore.answers"
          :userAnswers="quizStore.userAnswers"
        />
        <div class="result-actions">
          <button class="btn btn-primary" @click="retake">{{ $t('quiz.retake') }}</button>
          <router-link to="/quiz" class="btn btn-secondary">{{ $t('quiz.back_to_list') }}</router-link>
        </div>
      </div>

      <!-- Quiz Mode -->
      <div v-else class="quiz-section">
        <QuizProgress
          :current="quizStore.currentQuestionIndex"
          :total="quizStore.totalQuestions"
          :answered="quizStore.answeredCount"
          :answeredIds="answeredIdSet"
          :questionIds="questionIds"
          @goto="quizStore.goToQuestion"
        />

        <QuestionCard
          v-if="quizStore.currentQuestion"
          :question="quizStore.currentQuestion"
          :selected="quizStore.userAnswers[quizStore.currentQuestion.id] || null"
          :submitted="false"
          :correctAnswer="null"
          :explanation="null"
          @select="quizStore.selectAnswer"
        />

        <div class="nav-buttons">
          <button
            class="btn btn-secondary"
            :disabled="quizStore.currentQuestionIndex === 0"
            @click="quizStore.prevQuestion()"
          >
            {{ $t('quiz.prev') }}
          </button>

          <button
            v-if="quizStore.currentQuestionIndex < quizStore.totalQuestions - 1"
            class="btn btn-primary"
            @click="quizStore.nextQuestion()"
          >
            {{ $t('quiz.next') }}
          </button>

          <button
            v-else
            class="btn btn-success"
            @click="handleSubmit"
          >
            {{ $t('quiz.submit') }}
          </button>
        </div>
      </div>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, watch } from 'vue'
import { useRoute } from 'vue-router'
import { useQuizStore } from '@/stores/quiz'
import { useLocaleStore } from '@/stores/locale'
import QuestionCard from '@/components/quiz/QuestionCard.vue'
import QuizProgress from '@/components/quiz/QuizProgress.vue'
import QuizResult from '@/components/quiz/QuizResult.vue'

const route = useRoute()
const quizStore = useQuizStore()
const localeStore = useLocaleStore()

const slug = computed(() => route.params.slug as string)

const answeredIdSet = computed(() => new Set(Object.keys(quizStore.userAnswers)))
const questionIds = computed(() =>
  quizStore.currentQuiz?.questions.map(q => q.id) ?? []
)

async function loadQuiz() {
  await quizStore.loadQuiz(slug.value, localeStore.currentLocale)
}

function retake() {
  quizStore.reset()
}

async function handleSubmit() {
  if (!quizStore.isComplete) {
    const confirmed = window.confirm(
      `You answered ${quizStore.answeredCount} of ${quizStore.totalQuestions} questions. Submit anyway?`
    )
    if (!confirmed) return
  }
  await quizStore.submitQuiz(slug.value, localeStore.currentLocale)
}

onMounted(loadQuiz)
watch(slug, loadQuiz)
watch(() => localeStore.currentLocale, loadQuiz)
</script>

<style scoped>
.quiz-view {
  max-width: 800px;
  margin: 0 auto;
  padding: 32px 24px;
}
.quiz-header {
  margin-bottom: 24px;
}
.back-link {
  color: var(--text-muted);
  text-decoration: none;
  font-size: 0.9em;
  display: inline-block;
  margin-bottom: 8px;
}
.back-link:hover {
  color: var(--accent);
}
h1 {
  font-size: 1.6em;
}
.nav-buttons {
  display: flex;
  justify-content: space-between;
  margin-top: 24px;
  gap: 12px;
}
.result-actions {
  display: flex;
  gap: 12px;
  margin-top: 24px;
  justify-content: center;
}
.loading {
  text-align: center;
  padding: 48px;
  color: var(--text-muted);
}
</style>
