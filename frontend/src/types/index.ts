export interface TutorialMeta {
  slug: string
  title: string
  order: number
  summary: string
  tags: string[]
}

export interface TutorialDetail {
  meta: TutorialMeta
  content: string
}

export interface ProblemMeta {
  slug: string
  title: string
  order: number
  difficulty: 'easy' | 'medium' | 'hard'
  tags: string[]
}

export interface ProblemDetail {
  meta: ProblemMeta
  description: string
  template_code: string
  test_cases: TestCaseDisplay[]
}

export interface TestCaseDisplay {
  name: string
  input_summary: string
}

export interface TestResult {
  test_id: number
  name: string
  passed: boolean
  time_ms: number
  error?: string
}

export interface ExecuteResponse {
  status: 'success' | 'error' | 'timeout'
  stdout: string
  stderr: string
  time_ms: number
  test_results?: TestResult[]
}
