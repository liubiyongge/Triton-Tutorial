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

export interface QuizCategoryMeta {
  slug: string
  title: string
  description: string
  order: number
  icon: string
  question_count: number
}

export interface QuizOption {
  key: string
  text: string
}

export interface QuizQuestion {
  id: string
  question: string
  options: QuizOption[]
  difficulty: 'easy' | 'medium' | 'hard'
}

export interface QuizDetail {
  category: QuizCategoryMeta
  questions: QuizQuestion[]
}

export interface QuizAnswer {
  id: string
  correct_answer: string
  explanation: string
}

// --------------- User Activity Types ---------------

export interface UserProfile {
  uid: string
  created_at: string
  last_seen_at: string
}

export interface QuizSubmission {
  id: number
  quiz_slug: string
  score: number
  total: number
  answers: Record<string, string>
  submitted_at: string
}

export interface CodeSubmission {
  id: number
  problem_slug: string
  code: string
  status: string
  passed_tests: number | null
  total_tests: number | null
  time_ms: number
  submitted_at: string
}

export interface TutorialProgress {
  tutorial_slug: string
  status: 'viewed' | 'completed'
  first_viewed_at: string
  last_viewed_at: string
}

export interface UserProgressSummary {
  tutorials_viewed: number
  tutorials_completed: number
  quizzes_attempted: number
  quiz_best_scores: Record<string, { score: number; total: number }>
  problems_attempted: number
  problems_solved: number
  code_submissions_count: number
}
