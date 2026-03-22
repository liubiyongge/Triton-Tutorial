import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { ExecuteResponse } from '@/types'
import { executeCode, submitCode } from '@/api'
import { useUserStore } from '@/stores/user'

export const useExecutionStore = defineStore('execution', () => {
  const isRunning = ref(false)
  const result = ref<ExecuteResponse | null>(null)
  const error = ref<string | null>(null)

  async function run(code: string) {
    isRunning.value = true
    result.value = null
    error.value = null
    try {
      result.value = await executeCode(code)
    } catch (e: any) {
      if (e.response?.status === 429) {
        error.value = 'GPU is busy, please try again later.'
      } else {
        error.value = e.response?.data?.detail || e.message || 'Execution failed'
      }
    } finally {
      isRunning.value = false
    }
  }

  async function submit(code: string, problemSlug: string) {
    isRunning.value = true
    result.value = null
    error.value = null
    try {
      result.value = await submitCode(code, problemSlug)
      if (result.value) {
        const tests = result.value.test_results ?? []
        const passed = tests.filter(t => t.passed).length
        const total = tests.length
        const userStore = useUserStore()
        userStore.recordCodeSubmission(
          problemSlug, code, result.value.status,
          total > 0 ? passed : null,
          total > 0 ? total : null,
          result.value.time_ms,
        )
      }
    } catch (e: any) {
      if (e.response?.status === 429) {
        error.value = 'GPU is busy, please try again later.'
      } else {
        error.value = e.response?.data?.detail || e.message || 'Submission failed'
      }
    } finally {
      isRunning.value = false
    }
  }

  function reset() {
    result.value = null
    error.value = null
  }

  return { isRunning, result, error, run, submit, reset }
})
