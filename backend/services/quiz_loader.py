import json
from pathlib import Path
from typing import Optional

from config import QUIZZES_DIR, ALLOWED_LANGS, DEFAULT_LANG
from models.schemas import QuizCategoryMeta, QuizQuestion, QuizOption, QuizDetail, QuizAnswer


def _resolve_lang(lang: Optional[str]) -> str:
    if lang and lang in ALLOWED_LANGS:
        return lang
    return DEFAULT_LANG


def _localize(obj: dict, lang: str) -> str:
    if isinstance(obj, dict):
        return obj.get(lang, obj.get(DEFAULT_LANG, ""))
    return str(obj)


def _load_category_questions(slug: str) -> list[dict]:
    path = QUIZZES_DIR / f"{slug}.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_categories(lang: Optional[str] = None) -> list[QuizCategoryMeta]:
    lang = _resolve_lang(lang)
    cat_path = QUIZZES_DIR / "categories.json"
    if not cat_path.exists():
        return []
    with open(cat_path, "r", encoding="utf-8") as f:
        categories = json.load(f)

    result = []
    for cat in categories:
        questions = _load_category_questions(cat["slug"])
        result.append(QuizCategoryMeta(
            slug=cat["slug"],
            title=_localize(cat["title"], lang),
            description=_localize(cat["description"], lang),
            order=cat["order"],
            icon=cat["icon"],
            question_count=len(questions),
        ))
    return sorted(result, key=lambda c: c.order)


def get_quiz(slug: str, lang: Optional[str] = None) -> Optional[QuizDetail]:
    lang = _resolve_lang(lang)
    cat_path = QUIZZES_DIR / "categories.json"
    if not cat_path.exists():
        return None
    with open(cat_path, "r", encoding="utf-8") as f:
        categories = json.load(f)

    cat_data = None
    for cat in categories:
        if cat["slug"] == slug:
            cat_data = cat
            break
    if not cat_data:
        return None

    raw_questions = _load_category_questions(slug)
    if not raw_questions:
        return None

    questions = []
    for q in raw_questions:
        options = [
            QuizOption(key=o["key"], text=_localize(o["text"], lang))
            for o in q["options"]
        ]
        questions.append(QuizQuestion(
            id=q["id"],
            question=_localize(q["question"], lang),
            options=options,
            difficulty=q["difficulty"],
        ))

    category = QuizCategoryMeta(
        slug=cat_data["slug"],
        title=_localize(cat_data["title"], lang),
        description=_localize(cat_data["description"], lang),
        order=cat_data["order"],
        icon=cat_data["icon"],
        question_count=len(questions),
    )

    return QuizDetail(category=category, questions=questions)


def get_answers(slug: str, lang: Optional[str] = None) -> Optional[list[QuizAnswer]]:
    lang = _resolve_lang(lang)
    raw_questions = _load_category_questions(slug)
    if not raw_questions:
        return None

    return [
        QuizAnswer(
            id=q["id"],
            correct_answer=q["answer"],
            explanation=_localize(q["explanation"], lang),
        )
        for q in raw_questions
    ]
