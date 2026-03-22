import { ref, computed } from 'vue'
import { defineStore } from 'pinia'
import type { QuizDetail, QuizAnswer } from '@/types'
import { getQuiz, getQuizAnswers } from '@/api'
import { useUserStore } from '@/stores/user'

export const useQuizStore = defineStore('quiz', () => {
  const currentQuiz = ref<QuizDetail | null>(null)
  const userAnswers = ref<Record<string, string>>({})
  const answers = ref<QuizAnswer[] | null>(null)
  const isSubmitted = ref(false)
  const currentQuestionIndex = ref(0)
  const isLoading = ref(false)

  const totalQuestions = computed(() => currentQuiz.value?.questions.length ?? 0)
  const answeredCount = computed(() => Object.keys(userAnswers.value).length)
  const isComplete = computed(() => answeredCount.value === totalQuestions.value)

  const currentQuestion = computed(() => {
    if (!currentQuiz.value) return null
    return currentQuiz.value.questions[currentQuestionIndex.value] ?? null
  })

  const score = computed(() => {
    if (!answers.value) return 0
    let correct = 0
    for (const a of answers.value) {
      if (userAnswers.value[a.id] === a.correct_answer) correct++
    }
    return correct
  })

  const scorePercentage = computed(() => {
    if (totalQuestions.value === 0) return 0
    return Math.round((score.value / totalQuestions.value) * 100)
  })

  async function loadQuiz(slug: string, lang: string) {
    isLoading.value = true
    try {
      currentQuiz.value = await getQuiz(slug, lang)
      userAnswers.value = {}
      answers.value = null
      isSubmitted.value = false
      currentQuestionIndex.value = 0
    } finally {
      isLoading.value = false
    }
  }

  function selectAnswer(questionId: string, optionKey: string) {
    if (isSubmitted.value) return
    userAnswers.value[questionId] = optionKey
  }

  async function submitQuiz(slug: string, lang: string) {
    answers.value = await getQuizAnswers(slug, lang)
    isSubmitted.value = true
    const userStore = useUserStore()
    userStore.recordQuizSubmission(slug, score.value, totalQuestions.value, userAnswers.value)
  }

  function nextQuestion() {
    if (currentQuestionIndex.value < totalQuestions.value - 1) {
      currentQuestionIndex.value++
    }
  }

  function prevQuestion() {
    if (currentQuestionIndex.value > 0) {
      currentQuestionIndex.value--
    }
  }

  function goToQuestion(index: number) {
    if (index >= 0 && index < totalQuestions.value) {
      currentQuestionIndex.value = index
    }
  }

  function reset() {
    userAnswers.value = {}
    answers.value = null
    isSubmitted.value = false
    currentQuestionIndex.value = 0
  }

  return {
    currentQuiz,
    userAnswers,
    answers,
    isSubmitted,
    currentQuestionIndex,
    isLoading,
    totalQuestions,
    answeredCount,
    isComplete,
    currentQuestion,
    score,
    scorePercentage,
    loadQuiz,
    selectAnswer,
    submitQuiz,
    nextQuestion,
    prevQuestion,
    goToQuestion,
    reset,
  }
})
