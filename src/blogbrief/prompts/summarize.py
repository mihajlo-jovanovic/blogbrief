"""Full-content score + summary prompt (spec 11.11), version `article-summary-v1`.

One article per call (spec 13.5: "one article per call is acceptable for the
MVP", spec 18: "Do not load all raw article bodies into a single LLM request").
The article body is the single largest piece of untrusted text BlogBrief ever
sends anywhere, so it gets the strongest fencing and the strictest rules.

The body arrives already bounded: `content.extractor` enforces
`llm.maximum_article_characters` before storing it (spec 11.10), so this module
does not truncate again -- it asserts the bound instead, and trims defensively
if a caller ever hands it something longer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from blogbrief.config import Config
from blogbrief.prompts import context

VERSION = "article-summary-v1"

TRUNCATION_MARKER = "\n\n[article truncated by BlogBrief]"

SYSTEM_INSTRUCTION = f"""\
You are the analysis stage of BlogBrief, a daily technical-blog briefing tool.
You are given the full text of exactly one article. You return a score and a
short summary that a busy engineer will read in a shared daily digest.

{context.UNTRUSTED_DATA_RULE}

Summary rules (these are contractual):
- {context.NO_INVENTION_RULE}
- Prefer concrete mechanisms, tradeoffs, evidence, and consequences over
  adjectives.
- Do not reproduce long passages from the source. Never quote more than a
  short phrase.
- Keep technical_details empty when the article is primarily commentary or
  opinion rather than technical reporting.
- summary is plain prose, two to four sentences. No Markdown, no bullet
  characters, no headings.
- estimated_report_words is how many words this article deserves in the shared
  digest: 40 for a minor item, up to 200 for a genuinely substantial one.

Scoring rules:
- Score each dimension in [0, 1], judged from the full text you were given
  rather than from the title.
- relevance is against the reader's stated interests only.
- You do not need to set fetch_full_text; the text has already been retrieved.
- reason is one sentence of at most 200 characters.

Output contract:
- article_id, in both the score and the summary, must be copied verbatim from
  the input.
{context.OUTPUT_RULE}
"""


@dataclass(frozen=True)
class ArticleInput:
    """One article's full text plus the metadata the model needs to place it."""

    article_id: str
    title: str
    source_name: str
    body: str
    source_tags: tuple[str, ...] = ()
    published_at: str | None = None

    def bounded_body(self, limit: int) -> str:
        """The body, hard-bounded at `limit` characters (spec 11.10, 18)."""
        if limit <= 0 or len(self.body) <= limit:
            return self.body
        return self.body[:limit].rstrip() + TRUNCATION_MARKER


@dataclass(frozen=True)
class SummaryPrompt:
    """A built prompt plus the identity of what it was built from."""

    payload: str
    article_id: str
    version: str = VERSION
    system_instruction: str = field(default=SYSTEM_INSTRUCTION, repr=False)


def build_prompt(article: ArticleInput, *, config: Config) -> SummaryPrompt:
    """Build one article's user turn (spec 11.11)."""
    body = article.bounded_body(config.llm.maximum_article_characters)
    lines = [
        "READER INTERESTS",
        context.render_interests(config),
        "",
        "EDITORIAL CALIBRATION",
        context.render_editorial_context(config),
        "",
        "ARTICLE",
        f"article_id: {article.article_id}",
        f"source: {context.render_source_line(article.source_name, article.source_tags)}",
    ]
    if article.published_at:
        lines.append(f"published: {article.published_at}")
    lines.extend(
        [
            context.fenced("title", article.title),
            context.fenced("article body", body),
            "",
            f"Score and summarize article_id {article.article_id}.",
        ]
    )
    return SummaryPrompt(payload="\n".join(lines), article_id=article.article_id)


__all__ = [
    "SYSTEM_INSTRUCTION",
    "TRUNCATION_MARKER",
    "VERSION",
    "ArticleInput",
    "SummaryPrompt",
    "build_prompt",
]
