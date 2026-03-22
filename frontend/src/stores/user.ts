import { ref } from 'vue'
import { defineStore } from 'pinia'
import type { UserProgressSummary } from '@/types'
import {
  registerUser,
  getUserProgress,
  saveQuizSubmission,
  saveCodeSubmission,
  saveTutorialProgress,
} from '@/api'

const STORAGE_KEY = 'triton_user_uid'

export const useUserStore = defineStore('user', () => {
  const uid = ref<string | null>(null)
  const isRegistered = ref(false)
  const progress = ref<UserProgressSummary | null>(null)

  async function initUser() {
    let storedUid = localStorage.getItem(STORAGE_KEY)
    if (!storedUid) {
      storedUid = crypto.randomUUID()
      localStorage.setItem(STORAGE_KEY, storedUid)
    }
    uid.value = storedUid
    try {
      await registerUser(storedUid)
      isRegistered.value = true
      await loadProgress()
    } catch (e) {
      console.error('User registration failed:', e)
    }
  }

  async function loadProgress() {
    if (!uid.value) return
    try {
      progress.value = await getUserProgress(uid.value)
    } catch (e) {
      console.error('Failed to load progress:', e)
    }
  }

  async function recordQuizSubmission(
    quizSlug: string,
    score: number,
    total: number,
    answers: Record<string, string>,
  ) {
    if (!uid.value) return
    try {
      await saveQuizSubmission(uid.value, { quiz_slug: quizSlug, score, total, answers })
      await loadProgress()
    } catch (e) {
      console.error('Failed to save quiz submission:', e)
    }
  }

  async function recordCodeSubmission(
    problemSlug: string,
    code: string,
    status: string,
    passedTests: number | null,
    totalTests: number | null,
    timeMs: number,
  ) {
    if (!uid.value) return
    try {
      await saveCodeSubmission(uid.value, {
        problem_slug: problemSlug,
        code,
        status,
        passed_tests: passedTests,
        total_tests: totalTests,
        time_ms: timeMs,
      })
      await loadProgress()
    } catch (e) {
      console.error('Failed to save code submission:', e)
    }
  }

  async function recordTutorialView(tutorialSlug: string) {
    if (!uid.value) return
    try {
      await saveTutorialProgress(uid.value, tutorialSlug)
    } catch (e) {
      console.error('Failed to save tutorial progress:', e)
    }
  }

  return {
    uid,
    isRegistered,
    progress,
    initUser,
    loadProgress,
    recordQuizSubmission,
    recordCodeSubmission,
    recordTutorialView,
  }
})
