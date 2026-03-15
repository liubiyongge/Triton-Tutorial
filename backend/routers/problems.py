from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from services.problem_loader import list_problems, get_problem, get_problem_solution
from models.schemas import ProblemMeta, ProblemDetail, SolutionResponse

router = APIRouter()


@router.get("", response_model=list[ProblemMeta])
async def get_problems(lang: Optional[str] = Query(None)):
    return list_problems(lang)


@router.get("/{slug}", response_model=ProblemDetail)
async def get_problem_detail(slug: str, lang: Optional[str] = Query(None)):
    problem = get_problem(slug, lang)
    if not problem:
        raise HTTPException(status_code=404, detail="Problem not found")
    return problem


@router.get("/{slug}/solution", response_model=SolutionResponse)
async def get_solution(slug: str):
    code = get_problem_solution(slug)
    if code is None:
        raise HTTPException(status_code=404, detail="Solution not found")
    return SolutionResponse(code=code)
