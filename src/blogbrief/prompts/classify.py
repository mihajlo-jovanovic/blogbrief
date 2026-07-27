"""Preview classification prompt (spec 11.8), version `preview-classifier-v1`.

Inputs spec 11.8 enumerates: title, source name, source tags, feed categories,
feed excerpt, configured interests, editorial weights. Everything but the
title and excerpt is BlogBrief's own configuration and is therefore trusted;
the title and excerpt come off a third-party page and are fenced.

**What this stage does *not* see.** Plan §3 orders the pipeline
discovery -> classify -> fetch, so at classification time no article body
exists yet (spec 11.6's feed lookup happens inside `FetchExtractAgent`, after
this stage). The classifier is judging a headline plus whatever excerpt a
previous run already stored, which is exactly what "preliminary" means -- and
why spec 11.8's threshold is deliberately generous: `fetch_full_text_threshold`
defaults to 0.40 against a `minimum_relevance` of 0.55.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from blogbrief.config import Config
from blogbrief.prompts import context

VERSION = "preview-classifier-v1"

SYSTEM_INSTRUCTION = f"""\
You are the preliminary triage stage of BlogBrief, a daily technical-blog
briefing tool. You are given article previews -- a title, the blog they came
from, and sometimes a short feed excerpt -- and you score each one so the
application can decide which articles are worth retrieving in full.

{context.UNTRUSTED_DATA_RULE}

How to score:
- Score each dimension in [0, 1] independently. Use the full range; a wall of
  0.5s is useless triage.
- You are seeing a preview, not the article. Judge the likely article, and be
  honest that a bare title is weak evidence: prefer a mid score with a clear
  reason over a confident extreme.
- relevance is against the reader's stated interests only, not general quality.
- technical_depth is concrete substance: mechanisms, measurements, code,
  architecture. commentary_value is the worth of the argument or perspective.
- practical_value is how directly a practitioner could act on it.
- novelty is how much is new rather than a restatement of common knowledge.
- Set fetch_full_text true when the full text is worth retrieving even though
  the relevance score alone would not justify it (for example a terse title on
  an obviously in-scope topic).
- Marketing copy, release announcements with no substance, and link roundups
  score low on technical_depth and novelty.

{context.NO_INVENTION_RULE}

Output contract:
- Return exactly one score object per article you were given -- no more, no
  fewer.
- article_id must be copied verbatim from the input. Never renumber, never use
  list position, never invent an id.
- reason is one sentence of at most 200 characters.
{context.OUTPUT_RULE}
"""


@dataclass(frozen=True)
class PreviewInput:
    """One article preview, as spec 11.8 defines the classifier's inputs."""

    article_id: str
    title: str
    source_name: str
    source_tags: tuple[str, ...] = ()
    feed_categories: tuple[str, ...] = ()
    feed_excerpt: str | None = None
    published_at: str | None = None

    def render(self) -> str:
        """One article's block. Untrusted fields are fenced individually."""
        lines = [
            f"article_id: {self.article_id}",
            f"source: {context.render_source_line(self.source_name, self.source_tags)}",
        ]
        if self.published_at:
            lines.append(f"published: {self.published_at}")
        if self.feed_categories:
            lines.append(f"feed_categories: {', '.join(self.feed_categories)}")
        lines.append(context.fenced("title", self.title))
        if self.feed_excerpt and self.feed_excerpt.strip():
            lines.append(context.fenced("excerpt", self.feed_excerpt))
        else:
            lines.append("(no feed excerpt available; judge from the title and source)")
        return "\n".join(lines)


@dataclass(frozen=True)
class ClassificationPrompt:
    """A built prompt plus the identity of what it was built from."""

    payload: str
    article_ids: tuple[str, ...]
    version: str = VERSION
    system_instruction: str = field(default=SYSTEM_INSTRUCTION, repr=False)


def build_prompt(previews: Sequence[PreviewInput], *, config: Config) -> ClassificationPrompt:
    """Build one batch's user turn (spec 11.8, spec 13.5's batching)."""
    blocks = "\n\n".join(preview.render() for preview in previews)
    payload = (
        "READER INTERESTS\n"
        f"{context.render_interests(config)}\n\n"
        "EDITORIAL CALIBRATION\n"
        f"{context.render_editorial_context(config)}\n\n"
        f"ARTICLE PREVIEWS ({len(previews)} to score)\n\n"
        f"{blocks}\n\n"
        f"Return exactly {len(previews)} score object(s), one per article_id above."
    )
    return ClassificationPrompt(
        payload=payload,
        article_ids=tuple(preview.article_id for preview in previews),
    )


__all__ = [
    "SYSTEM_INSTRUCTION",
    "VERSION",
    "ClassificationPrompt",
    "PreviewInput",
    "build_prompt",
]
