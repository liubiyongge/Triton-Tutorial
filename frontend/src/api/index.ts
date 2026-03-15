import axios from 'axios'
import type { TutorialMeta, TutorialDetail, ProblemMeta, ProblemDetail, ExecuteResponse } from '@/types'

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
