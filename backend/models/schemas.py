from pydantic import BaseModel
from typing import Optional


class ExecuteRequest(BaseModel):
    code: str
    problem_slug: Optional[str] = None
    mode: str = "run"  # "run" or "submit"


class TestResult(BaseModel):
    test_id: int
    name: str
    passed: bool
    time_ms: float
    error: Optional[str] = None


class ExecuteResponse(BaseModel):
    status: str  # "success", "error", "timeout"
    stdout: str = ""
    stderr: str = ""
    time_ms: float = 0
    test_results: Optional[list[TestResult]] = None


class TutorialMeta(BaseModel):
    slug: str
    title: str
    order: int
    summary: str
    tags: list[str]


class TutorialDetail(BaseModel):
    meta: TutorialMeta
    content: str


class ProblemMeta(BaseModel):
    slug: str
    title: str
    order: int
    difficulty: str
    tags: list[str]


class TestCaseDisplay(BaseModel):
    name: str
    input_summary: str


class ProblemDetail(BaseModel):
    meta: ProblemMeta
    description: str
    template_code: str
    test_cases: list[TestCaseDisplay]


class SolutionResponse(BaseModel):
    code: str


class QuizCategoryMeta(BaseModel):
    slug: str
    title: str
    description: str
    order: int
    icon: str
    question_count: int


class QuizOption(BaseModel):
    key: str
    text: str


class QuizQuestion(BaseModel):
    id: str
    question: str
    options: list[QuizOption]
    difficulty: str


class QuizDetail(BaseModel):
    category: QuizCategoryMeta
    questions: list[QuizQuestion]


class QuizAnswer(BaseModel):
    id: str
    correct_answer: str
    explanation: str


# --------------- User Activity Models ---------------

class UserRegisterRequest(BaseModel):
    uid: str


class QuizSubmissionRequest(BaseModel):
    quiz_slug: str
    score: int
    total: int
    answers: dict[str, str]


class CodeSubmissionRequest(BaseModel):
    problem_slug: str
    code: str
    status: str
    passed_tests: Optional[int] = None
    total_tests: Optional[int] = None
    time_ms: float = 0


class TutorialProgressRequest(BaseModel):
    tutorial_slug: str
    status: str = "viewed"


class UserProfile(BaseModel):
    uid: str
    created_at: str
    last_seen_at: str


class QuizSubmissionResponse(BaseModel):
    id: int
    quiz_slug: str
    score: int
    total: int
    answers: dict[str, str]
    submitted_at: str


class CodeSubmissionResponse(BaseModel):
    id: int
    problem_slug: str
    code: str
    status: str
    passed_tests: Optional[int] = None
    total_tests: Optional[int] = None
    time_ms: float
    submitted_at: str


class TutorialProgressResponse(BaseModel):
    tutorial_slug: str
    status: str
    first_viewed_at: str
    last_viewed_at: str


class UserProgressSummary(BaseModel):
    tutorials_viewed: int
    tutorials_completed: int
    quizzes_attempted: int
    quiz_best_scores: dict[str, dict]
    problems_attempted: int
    problems_solved: int
    code_submissions_count: int
