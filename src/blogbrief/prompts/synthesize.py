"""Daily synthesis prompt (spec 11.14), version `daily-synthesis-v2`.

One call per report (spec 13.5: "Synthesis MUST be one call per report"). The
input is *summaries*, not article bodies: spec 11.14 says "call the provider
once with structured article summaries and scores", which also keeps this
single largest-fan-in call small.

Those summaries are BlogBrief's own earlier LLM output rather than raw page
text, but they are still model-generated text derived from an untrusted page,
so they are fenced exactly as article bodies are.

Spec 11.14's two hard application-side rules -- "Use only selected article IDs"
and "The application MUST reject a synthesis response containing unknown or
duplicate article IDs" -- are enforced in `llm.synthesis.validate_brief`, not
here. A prompt cannot enforce anything.

### v1 -> v2 (2026-07-27)

This stage writes only the connective tissue -- the per-article text is
rendered from the stored summaries, never from here -- so densifying the report
changes it in three ways rather than one:

1. there are now 12-15 articles to group instead of 4, so the sectioning advice
   is about a handful of real themes rather than pairs;
2. the connective prose is a much smaller slice of a larger budget (an eighth,
   `constants.CONNECTIVE_WORDS_DIVISOR`), and the prompt states the number it is
   actually held to;
3. the entries below each overview are now bullets, which makes an overview that
   previews them pure duplication -- so the rule against restating is explicit.

`llm_calls.prompt_version` records which contract produced a call, so this is a
version bump, not an edit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from blogbrief.config import Config
from blogbrief.prompts import context
from blogbrief.scoring.selector import connective_word_reserve

VERSION = "daily-synthesis-v2"

SYSTEM_INSTRUCTION = f"""\
You are the editorial stage of BlogBrief, a daily technical-blog briefing tool.
You are given the summaries of the articles that have already been selected for
today's briefing. You group them into coherent themed sections and write the
short connective prose that opens the report.

The report is dense and scannable. Under each of your section headings the
application renders every article as a linked heading, one framing sentence,
and two to four bullets -- all of it from the summaries you are reading, none
of it from you. Your prose is the thin thread between those entries, and every
word you write is a word taken from an article that would otherwise fit.

{context.UNTRUSTED_DATA_RULE}

Rules (these are contractual):
- Use only the article ids you were given. Never invent an id, never omit one,
  and never repeat one. Every supplied id must appear exactly once -- in
  exactly one section, or in worth_noting_article_ids, but never both.
- {context.NO_INVENTION_RULE} You have only the summaries; do not add facts
  that are not in them.
- Group by coherent themes, not by source and not by score. Aim for three to
  five sections of two to four articles each; a single article that fits no
  theme belongs in worth_noting_article_ids. Do not manufacture a theme to
  avoid leaving something there.
- key_themes is at most two sentences naming what the day was about. It is the
  report's only paragraph of editorial voice.
- A section overview is one or two sentences saying what the section is *for*.
  Never preview, list, or restate the entries under it -- the reader can see
  them. Never repeat a fact that appears in an article's bullets, and never say
  the same thing in key_themes and an overview.
- headline is one plain line characterizing the day. No date, no article title
  copied verbatim, no hype.
- Stay within the word allocation the application gives you below. It is small
  on purpose; coming in under it is a good outcome.
- Return plain text only. No Markdown: no '#', no '*', no '-', no links. The
  application renders the Markdown itself.
{context.OUTPUT_RULE}
"""


@dataclass(frozen=True)
class SelectedArticleInput:
    """One selected article as spec 11.14 supplies it: summary plus scores."""

    article_id: str
    title: str
    source_name: str
    primary_topic: str
    key_takeaway: str
    summary: str
    why_it_matters: str
    technical_details: tuple[str, ...] = ()
    relevance: float | None = None
    final_score: float | None = None
    estimated_report_words: int | None = None

    def render(self) -> str:
        """One article's block. Model-written prose is fenced as untrusted."""
        lines = [
            f"article_id: {self.article_id}",
            f"source: {self.source_name}",
            f"primary_topic: {self.primary_topic}",
        ]
        if self.relevance is not None and self.final_score is not None:
            lines.append(
                f"scores: relevance={self.relevance:.2f} final={self.final_score:.2f}"
            )
        if self.estimated_report_words:
            lines.append(f"suggested_words: {self.estimated_report_words}")
        lines.append(context.fenced("title", self.title))
        lines.append(context.fenced("key takeaway", self.key_takeaway))
        lines.append(context.fenced("summary", self.summary))
        lines.append(context.fenced("why it matters", self.why_it_matters))
        if self.technical_details:
            lines.append(context.fenced("technical details", "\n".join(self.technical_details)))
        return "\n".join(lines)


@dataclass(frozen=True)
class SynthesisPrompt:
    """A built prompt plus the id set the response is validated against."""

    payload: str
    article_ids: tuple[str, ...]
    version: str = VERSION
    system_instruction: str = field(default=SYSTEM_INSTRUCTION, repr=False)


def build_prompt(
    articles: Sequence[SelectedArticleInput],
    *,
    config: Config,
    word_budget: int | None = None,
) -> SynthesisPrompt:
    """Build the single synthesis user turn (spec 11.14).

    `word_budget` overrides `editorial.report_word_budget`. The share of it the
    model is asked to stay within is `scoring.selector.connective_word_reserve`
    -- the same function the selector subtracts before spending the rest on
    articles, so the two halves of the budget cannot drift apart.
    """
    budget = word_budget if word_budget is not None else config.editorial.report_word_budget
    ids = tuple(article.article_id for article in articles)
    blocks = "\n\n".join(article.render() for article in articles)

    payload = (
        "READER INTERESTS\n"
        f"{context.render_interests(config)}\n\n"
        "WORD ALLOCATION\n"
        f"- The whole report body is {budget} words, nearly all of it spent on "
        f"the {len(articles)} article entries the application renders from the "
        "summaries below.\n"
        "- Your headline, key_themes, and section overviews together must fit "
        f"within roughly {connective_word_reserve(budget)} words. None of the "
        "per-article text comes from you.\n\n"
        f"SELECTED ARTICLES ({len(articles)})\n"
        f"- Use exactly these {len(ids)} article id(s), each exactly once: "
        f"{', '.join(ids) if ids else '(none)'}\n\n"
        f"{blocks}"
    )
    return SynthesisPrompt(payload=payload, article_ids=ids)


EMPTY_PAYLOAD_NOTE = (
    "No articles qualified for today's briefing. Return a DailyBrief with an "
    "empty sections list, an empty worth_noting_article_ids list, a headline "
    "stating that nothing sufficiently relevant was published, and key_themes "
    "saying the same in one sentence."
)
"""Spec 11.16's empty report still needs a brief; this is what it is given."""


__all__ = [
    "EMPTY_PAYLOAD_NOTE",
    "SYSTEM_INSTRUCTION",
    "VERSION",
    "SelectedArticleInput",
    "SynthesisPrompt",
    "build_prompt",
]
