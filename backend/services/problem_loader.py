"""Problem definition loader: reads problem metadata, descriptions, templates, and test cases."""

import json
from pathlib import Path
from typing import Optional

from config import PROBLEMS_DIR, ALLOWED_LANGS, DEFAULT_LANG
from models.schemas import ProblemMeta, ProblemDetail, TestCaseDisplay


def _resolve_lang(lang: Optional[str]) -> str:
    if lang and lang in ALLOWED_LANGS:
        return lang
    return DEFAULT_LANG


def list_problems(lang: Optional[str] = None) -> list[ProblemMeta]:
    """List all problems sorted by order."""
    lang = _resolve_lang(lang)
    problems = []

    if not PROBLEMS_DIR.is_dir():
        return []

    for d in sorted(PROBLEMS_DIR.iterdir()):
        if not d.is_dir():
            continue
        meta_path = d / "meta.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text())
        title = meta.get("title", {})
        if isinstance(title, dict):
            title = title.get(lang, title.get(DEFAULT_LANG, d.name))

        problems.append(
            ProblemMeta(
                slug=meta.get("slug", d.name),
                title=title,
                order=meta.get("order", 0),
                difficulty=meta.get("difficulty", "medium"),
                tags=meta.get("tags", []),
            )
        )

    problems.sort(key=lambda p: p.order)
    return problems


def get_problem(slug: str, lang: Optional[str] = None) -> Optional[ProblemDetail]:
    """Get a single problem by slug, including description, template, and test case display info."""
    lang = _resolve_lang(lang)

    problem_dir = _find_problem_dir(slug)
    if not problem_dir:
        return None

    meta_data = json.loads((problem_dir / "meta.json").read_text())
    title = meta_data.get("title", {})
    if isinstance(title, dict):
        title = title.get(lang, title.get(DEFAULT_LANG, slug))

    meta = ProblemMeta(
        slug=meta_data.get("slug", slug),
        title=title,
        order=meta_data.get("order", 0),
        difficulty=meta_data.get("difficulty", "medium"),
        tags=meta_data.get("tags", []),
    )

    # Description
    desc_path = problem_dir / f"description.{lang}.md"
    if not desc_path.is_file():
        desc_path = problem_dir / f"description.{DEFAULT_LANG}.md"
    description = desc_path.read_text() if desc_path.is_file() else ""

    # Template code
    template_path = problem_dir / "template.py"
    template_code = template_path.read_text() if template_path.is_file() else ""

    # Test cases display info
    tc_path = problem_dir / "test_cases.json"
    test_cases_display = []
    if tc_path.is_file():
        tc_data = json.loads(tc_path.read_text())
        for case in tc_data.get("cases", []):
            test_cases_display.append(
                TestCaseDisplay(
                    name=case.get("name", ""),
                    input_summary=case.get("args_gen", ""),
                )
            )

    return ProblemDetail(
        meta=meta,
        description=description,
        template_code=template_code,
        test_cases=test_cases_display,
    )


def get_problem_solution(slug: str) -> Optional[str]:
    """Get the reference solution code for a problem."""
    problem_dir = _find_problem_dir(slug)
    if not problem_dir:
        return None
    sol_path = problem_dir / "solution.py"
    if sol_path.is_file():
        return sol_path.read_text()
    return None


def get_problem_test_config(slug: str) -> Optional[dict]:
    """Get the test configuration for problem submission."""
    problem_dir = _find_problem_dir(slug)
    if not problem_dir:
        return None
    tc_path = problem_dir / "test_cases.json"
    if tc_path.is_file():
        return json.loads(tc_path.read_text())
    return None


def _find_problem_dir(slug: str) -> Optional[Path]:
    """Find problem directory by slug (directories may be prefixed with numbers)."""
    if not PROBLEMS_DIR.is_dir():
        return None
    for d in PROBLEMS_DIR.iterdir():
        if not d.is_dir():
            continue
        meta_path = d / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            if meta.get("slug") == slug:
                return d
    return None
