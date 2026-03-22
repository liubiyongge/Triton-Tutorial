from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from models.schemas import (
    UserRegisterRequest,
    UserProfile,
    QuizSubmissionRequest,
    QuizSubmissionResponse,
    CodeSubmissionRequest,
    CodeSubmissionResponse,
    TutorialProgressRequest,
    TutorialProgressResponse,
    UserProgressSummary,
)
from services.database import (
    upsert_user,
    get_user,
    save_quiz_submission,
    get_quiz_submissions,
    save_code_submission,
    get_code_submissions,
    upsert_tutorial_progress,
    get_tutorial_progress,
    get_user_progress_summary,
)

router = APIRouter()


def _require_user(uid: str) -> dict:
    user = get_user(uid)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.post("/register", response_model=UserProfile)
async def register_user(req: UserRegisterRequest):
    user = upsert_user(req.uid)
    return user


@router.get("/{uid}/progress", response_model=UserProgressSummary)
async def get_progress(uid: str):
    _require_user(uid)
    return get_user_progress_summary(uid)


@router.post("/{uid}/quiz-submissions", response_model=QuizSubmissionResponse)
async def save_quiz(uid: str, req: QuizSubmissionRequest):
    _require_user(uid)
    row = save_quiz_submission(uid, req.quiz_slug, req.score, req.total, req.answers)
    return row


@router.get("/{uid}/quiz-submissions", response_model=list[QuizSubmissionResponse])
async def list_quizzes(uid: str, quiz_slug: Optional[str] = Query(None)):
    _require_user(uid)
    return get_quiz_submissions(uid, quiz_slug)


@router.post("/{uid}/code-submissions", response_model=CodeSubmissionResponse)
async def save_code(uid: str, req: CodeSubmissionRequest):
    _require_user(uid)
    row = save_code_submission(
        uid, req.problem_slug, req.code, req.status,
        req.passed_tests, req.total_tests, req.time_ms,
    )
    return row


@router.get("/{uid}/code-submissions", response_model=list[CodeSubmissionResponse])
async def list_code(
    uid: str,
    problem_slug: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
):
    _require_user(uid)
    return get_code_submissions(uid, problem_slug, limit)


@router.post("/{uid}/tutorial-progress")
async def mark_tutorial(uid: str, req: TutorialProgressRequest):
    _require_user(uid)
    upsert_tutorial_progress(uid, req.tutorial_slug, req.status)
    return {"ok": True}


@router.get("/{uid}/tutorial-progress", response_model=list[TutorialProgressResponse])
async def list_tutorial_progress(uid: str):
    _require_user(uid)
    return get_tutorial_progress(uid)
