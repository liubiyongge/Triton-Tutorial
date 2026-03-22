import axios from 'axios'
import type {
  TutorialMeta, TutorialDetail, ProblemMeta, ProblemDetail, ExecuteResponse,
  QuizCategoryMeta, QuizDetail, QuizAnswer,
  UserProfile, QuizSubmission, CodeSubmission, TutorialProgress, UserProgressSummary,
} from '@/types'

const api = axios.create({
  baseURL: '/api',
  timeout: 60000
})

export async function getTutorials(lang: string): Promise<TutorialMeta[]> {
  const { data } = await api.get('/tutorials', { params: { lang } })
  return data
}

export async function getTutorial(slug: string, lang: string): Promise<TutorialDetail> {
  const { data } = await api.get(`/tutorials/${slug}`, { params: { lang } })
  return data
}

export async function getProblems(lang: string): Promise<ProblemMeta[]> {
  const { data } = await api.get('/problems', { params: { lang } })
  return data
}

export async function getProblem(slug: string, lang: string): Promise<ProblemDetail> {
  const { data } = await api.get(`/problems/${slug}`, { params: { lang } })
  return data
}

export async function getProblemSolution(slug: string): Promise<string> {
  const { data } = await api.get(`/problems/${slug}/solution`)
  return data.code
}

export async function executeCode(code: string): Promise<ExecuteResponse> {
  const { data } = await api.post('/execute/run', { code, mode: 'run' })
  return data
}

export async function submitCode(code: string, problemSlug: string): Promise<ExecuteResponse> {
  const { data } = await api.post('/execute/submit', { code, problem_slug: problemSlug, mode: 'submit' })
  return data
}

export async function getQuizCategories(lang: string): Promise<QuizCategoryMeta[]> {
  const { data } = await api.get('/quizzes', { params: { lang } })
  return data
}

export async function getQuiz(slug: string, lang: string): Promise<QuizDetail> {
  const { data } = await api.get(`/quizzes/${slug}`, { params: { lang } })
  return data
}

export async function getQuizAnswers(slug: string, lang: string): Promise<QuizAnswer[]> {
  const { data } = await api.get(`/quizzes/${slug}/answers`, { params: { lang } })
  return data
}

// --------------- User Activity ---------------

export async function registerUser(uid: string): Promise<UserProfile> {
  const { data } = await api.post('/user/register', { uid })
  return data
}

export async function getUserProgress(uid: string): Promise<UserProgressSummary> {
  const { data } = await api.get(`/user/${uid}/progress`)
  return data
}

export async function saveQuizSubmission(
  uid: string,
  payload: { quiz_slug: string; score: number; total: number; answers: Record<string, string> },
): Promise<QuizSubmission> {
  const { data } = await api.post(`/user/${uid}/quiz-submissions`, payload)
  return data
}

export async function getQuizSubmissions(uid: string, quizSlug?: string): Promise<QuizSubmission[]> {
  const { data } = await api.get(`/user/${uid}/quiz-submissions`, { params: { quiz_slug: quizSlug } })
  return data
}

export async function saveCodeSubmission(
  uid: string,
  payload: {
    problem_slug: string
    code: string
    status: string
    passed_tests: number | null
    total_tests: number | null
    time_ms: number
  },
): Promise<CodeSubmission> {
  const { data } = await api.post(`/user/${uid}/code-submissions`, payload)
  return data
}

export async function getCodeSubmissions(uid: string, problemSlug?: string, limit?: number): Promise<CodeSubmission[]> {
  const { data } = await api.get(`/user/${uid}/code-submissions`, { params: { problem_slug: problemSlug, limit } })
  return data
}

export async function saveTutorialProgress(
  uid: string,
  tutorialSlug: string,
  status: string = 'viewed',
): Promise<void> {
  await api.post(`/user/${uid}/tutorial-progress`, { tutorial_slug: tutorialSlug, status })
}

export async function getTutorialProgress(uid: string): Promise<TutorialProgress[]> {
  const { data } = await api.get(`/user/${uid}/tutorial-progress`)
  return data
}
