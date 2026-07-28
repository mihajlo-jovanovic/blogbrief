"""Pydantic structured-output schemas for the ADK LLM stages.

These are the *wire* contracts between BlogBrief and the model: every one of
them is handed to an `LlmAgent` as `output_schema` (or to
`llm.client.StructuredLlmClient` as the equivalent for a driven call), which
turns it into the provider's `response_schema` and validates the JSON that
comes back. They are deliberately separate from the SQLAlchemy models in
`db/models.py`: the database stores derived and bookkeeping columns
(`final_score`, `provider`, `prompt_version`, timestamps) that the model must
never supply.

Field sets follow spec 11.8 (preview classification), 11.11 (full-content
score + summary), and 11.14 (daily synthesis) exactly, with two deliberate
departures, both required by plan §1:

- **No `final_score` anywhere.** The LLM supplies dimension values only;
  application code computes the final score with spec 11.12's formula
  (`scoring.formula.compute_final_score`). That is what keeps the daily brief
  reproducible.
- **Every collection is wrapped in a model** (`ClassificationBatch`,
  `DailyBrief`) rather than passed as a bare `list[...]`, per plan §3 rule 2.

Scores arrive clamped to `[0, 1]`: spec 11.12 requires clamping, and clamping
an out-of-range dimension is strictly better than rejecting an otherwise-good
batch because one number came back as `1.05`.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from blogbrief import constants


def _clamp_unit(value: object) -> object:
    """Clamp a numeric dimension into `[0, 1]` (spec 11.12).

    Non-numeric input is passed through untouched so pydantic produces its own
    (much better) type error rather than a confusing `TypeError` from here.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return min(1.0, max(0.0, number))


UnitInterval = Annotated[float, BeforeValidator(_clamp_unit)]
"""A scoring dimension in `[0, 1]`, clamped on the way in (spec 11.12)."""


def _trim_bullets(value: object) -> object:
    """Normalize a bullet list: drop blanks, collapse space, cap the length.

    Trimming rather than rejecting, for the same reason `_clamp_unit` clamps: a
    hard `max_length` would fail the whole article -- and cost its whole LLM
    call -- because the model was enthusiastic. Non-list input is passed through
    so pydantic produces its own type error.
    """
    if not isinstance(value, list):
        return value
    cleaned = [" ".join(str(item).split()) for item in value]
    return [item for item in cleaned if item][: constants.MAX_TECHNICAL_DETAIL_BULLETS]


BulletList = Annotated[list[str], BeforeValidator(_trim_bullets)]
"""Short factual bullets, normalized and capped at `MAX_TECHNICAL_DETAIL_BULLETS`."""


class _Schema(BaseModel):
    """Base for the wire schemas.

    `extra='ignore'`: a model that volunteers an extra key should not fail the
    whole batch. `populate_by_name` is off -- these are plain snake_case JSON.
    """

    model_config = ConfigDict(extra="ignore")


class ArticleScore(_Schema):
    """One article's scoring dimensions (spec 11.8, reused by spec 11.11).

    `fetch_full_text` is the preview stage's explicit "this is worth reading in
    full" vote. It carries no meaning for the full-content stage, where the
    text has already been fetched, so it defaults to `False` and that stage's
    prompt does not ask for it.
    """

    article_id: str = Field(
        description=(
            "The exact article id given in the input. Copy it verbatim; never "
            "invent one and never use the article's position in the list."
        )
    )
    topics: list[str] = Field(
        default_factory=list,
        description=(
            "One to three short topic labels, lowercase, e.g. 'databases', "
            "'llm-inference'. The first one is treated as the primary topic."
        ),
    )
    relevance: UnitInterval = Field(
        description="0-1: how well the article matches the reader's stated interests."
    )
    technical_depth: UnitInterval = Field(
        description="0-1: depth of concrete technical substance (mechanisms, data, code)."
    )
    commentary_value: UnitInterval = Field(
        description="0-1: value of the argument or perspective, independent of technical depth."
    )
    practical_value: UnitInterval = Field(
        description="0-1: how directly a practitioner could act on this."
    )
    novelty: UnitInterval = Field(
        description="0-1: how much of this is new rather than restated common knowledge."
    )
    fetch_full_text: bool = Field(
        default=False,
        description=(
            "True when the full article is worth retrieving even if the "
            "relevance score alone would not justify it."
        ),
    )
    reason: str = Field(
        description="One sentence, at most 200 characters, justifying the scores."
    )


class ClassificationBatch(_Schema):
    """One preview-classification call's worth of scores (spec 11.8).

    The wrapper exists because `output_schema` may not be a bare list
    (plan §3 rule 2).
    """

    scores: list[ArticleScore] = Field(
        description="Exactly one entry per article in the input, in any order."
    )


class ArticleSummary(_Schema):
    """The summary half of the full-content call (spec 11.11).

    Retuned on 2026-07-27 for the dense report format. The rendered entry is a
    framing sentence and a few bullets, so the fields now map onto it one for
    one instead of onto three prose paragraphs:

    - `summary` is the framing sentence,
    - `technical_details` are the first bullets,
    - `why_it_matters` is the last bullet
      (`report.render.ReportArticle.bullets` assembles them),
    - `key_takeaway` is unchanged and still carries the "Worth noting" one-liner
      and the synthesis stage's shortest handle on the article.

    The field *names* survived a format change that made two of them slightly
    inapt, because `article_summaries` stores each one in a column of the same
    name and a rename would have cost a migration for no behavioural gain.
    """

    article_id: str = Field(
        description="The exact article id given in the input, copied verbatim."
    )
    primary_topic: str = Field(
        description="A single short topic label for this article, lowercase."
    )
    key_takeaway: str = Field(
        description="One sentence a reader could repeat from memory. No preamble."
    )
    summary: str = Field(
        description=(
            "ONE sentence, at most 30 words, framing what the article is and "
            "what it found. Not a paragraph. The details belong in "
            "technical_details. No Markdown, no bullet characters."
        )
    )
    why_it_matters: str = Field(
        description=(
            "One short bullet-length clause on the consequence for a "
            "practitioner. At most 25 words. It is rendered as a bullet, so no "
            "'This matters because' preamble."
        )
    )
    technical_details: BulletList = Field(
        default_factory=list,
        description=(
            "Two or three bullet-length facts drawn only from the article: "
            "numbers, mechanisms, tradeoffs. At most 20 words each, no "
            "sentence padding. One is acceptable for a short commentary piece."
        ),
    )
    estimated_report_words: int = Field(
        description=(
            "How many words this article deserves in a shared daily briefing, "
            "between 30 for a minor item and 120 for a substantial one."
        )
    )


class ScoredArticleSummary(_Schema):
    """The full-content call's complete result (spec 11.11, spec 13.1).

    Spec 11.11 requires the full-content pass to return "a validated score and
    summary", and spec 13.1's provider interface names the pair
    `ScoredArticleSummary`. Asking for both in one call is also the cheaper
    reading of spec 18's "do not load all raw article bodies into a single LLM
    request": the body is sent once and scored and summarized together, rather
    than being sent twice.
    """

    score: ArticleScore = Field(
        description="Scores for this article, judged from its full text."
    )
    summary: ArticleSummary = Field(description="The summary of this article.")


class BriefSection(_Schema):
    """One themed section of the daily brief (spec 11.14)."""

    title: str = Field(description="A short plain-text section title. No Markdown.")
    overview: str = Field(
        description=(
            "One or two sentences tying this section's articles together, and "
            "nothing the entries below already say. Plain text only."
        )
    )
    article_ids: list[str] = Field(
        description="Ids of the articles in this section, drawn only from the supplied ids."
    )


class DailyBrief(_Schema):
    """The whole synthesized brief (spec 11.14)."""

    headline: str = Field(
        description="One plain-text line characterizing the day. No Markdown, no date."
    )
    key_themes: str = Field(
        description=(
            "At most two sentences naming the day's themes. Plain text. This is "
            "the report's only editorial paragraph; keep it that way."
        )
    )
    sections: list[BriefSection] = Field(
        description="Coherent themed groupings. Every supplied article id appears exactly once."
    )
    worth_noting_article_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Ids that deserve a mention but no section of their own. These "
            "must not also appear inside a section."
        ),
    )

    def all_article_ids(self) -> list[str]:
        """Every id the model referenced, in the order it referenced them."""
        ids = [article_id for section in self.sections for article_id in section.article_ids]
        ids.extend(self.worth_noting_article_ids)
        return ids


__all__ = [
    "ArticleScore",
    "ArticleSummary",
    "BriefSection",
    "BulletList",
    "ClassificationBatch",
    "DailyBrief",
    "ScoredArticleSummary",
    "UnitInterval",
]
