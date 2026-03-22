from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from services.quiz_loader import list_categories, get_quiz, get_answers
from models.schemas import QuizCategoryMeta, QuizDetail, QuizAnswer

router = APIRouter()


@router.get("", response_model=list[QuizCategoryMeta])
async def get_quiz_categories(lang: Optional[str] = Query(None)):
    return list_categories(lang)


@router.get("/{slug}", response_model=QuizDetail)
async def get_quiz_detail(slug: str, lang: Optional[str] = Query(None)):
    quiz = get_quiz(slug, lang)
    if not quiz:
        raise HTTPException(status_code=404, detail="Quiz category not found")
    return quiz


@router.get("/{slug}/answers", response_model=list[QuizAnswer])
async def get_quiz_answers(slug: str, lang: Optional[str] = Query(None)):
    answers = get_answers(slug, lang)
    if not answers:
        raise HTTPException(status_code=404, detail="Quiz category not found")
    return answers
