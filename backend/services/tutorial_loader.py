"""Tutorial content loader: parses markdown files with YAML frontmatter."""

import frontmatter
from pathlib import Path
from typing import Optional

from config import TUTORIALS_DIR, ALLOWED_LANGS, DEFAULT_LANG
from models.schemas import TutorialMeta, TutorialDetail


def _resolve_lang(lang: Optional[str]) -> str:
    if lang and lang in ALLOWED_LANGS:
        return lang
    return DEFAULT_LANG


def list_tutorials(lang: Optional[str] = None) -> list[TutorialMeta]:
    """List all tutorials sorted by order."""
    lang = _resolve_lang(lang)
    lang_dir = TUTORIALS_DIR / lang

    if not lang_dir.is_dir():
        return []

    tutorials = []
    for f in sorted(lang_dir.glob("*.md")):
        post = frontmatter.load(str(f))
        tutorials.append(
            TutorialMeta(
                slug=f.stem,
                title=post.metadata.get("title", f.stem),
                order=post.metadata.get("order", 0),
                summary=post.metadata.get("summary", ""),
                tags=post.metadata.get("tags", []),
            )
        )

    tutorials.sort(key=lambda t: t.order)
    return tutorials


def get_tutorial(slug: str, lang: Optional[str] = None) -> Optional[TutorialDetail]:
    """Get a single tutorial by slug."""
    lang = _resolve_lang(lang)
    path = TUTORIALS_DIR / lang / f"{slug}.md"

    if not path.is_file():
        return None

    post = frontmatter.load(str(path))
    meta = TutorialMeta(
        slug=slug,
        title=post.metadata.get("title", slug),
        order=post.metadata.get("order", 0),
        summary=post.metadata.get("summary", ""),
        tags=post.metadata.get("tags", []),
    )

    return TutorialDetail(meta=meta, content=post.content)
