from fastapi import APIRouter, HTTPException, Query
from typing import Optional

from services.tutorial_loader import list_tutorials, get_tutorial
from models.schemas import TutorialMeta, TutorialDetail

router = APIRouter()


@router.get("", response_model=list[TutorialMeta])
async def get_tutorials(lang: Optional[str] = Query(None)):
    return list_tutorials(lang)


@router.get("/{slug}", response_model=TutorialDetail)
async def get_tutorial_detail(slug: str, lang: Optional[str] = Query(None)):
    tutorial = get_tutorial(slug, lang)
    if not tutorial:
        raise HTTPException(status_code=404, detail="Tutorial not found")
    return tutorial
