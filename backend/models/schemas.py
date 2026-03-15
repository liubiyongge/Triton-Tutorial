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
