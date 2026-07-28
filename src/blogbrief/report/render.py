"""Assemble, render, write, and persist the daily report (spec 11.15, 11.16, 12).

Four separable steps, in the order spec 11.15 lists them:

1. `build_report` -- turn the validated `DailyBrief` (spec 11.14) plus the
   selected ids into a `Report`: sections, articles, worth-noting mentions, and
   the footer counts. Every word of article prose comes from `article_summaries`
   in SQLite, never from session state (plan §3 rule 3).
2. `render_markdown` -- Jinja2, per spec 11.15. The model produced structured
   plain text; the Markdown syntax is entirely the application's, which is what
   makes the report format testable against a golden file.
3. `write_report` -- render to a temporary file *in the report directory*,
   flush, close, rename (spec 11.15's four steps, in that order). Never a
   partial append to an existing report.
4. `persist_report` -- the `reports` and `report_items` rows, and the
   `reported` transition for the selected articles (spec 9.2, 15.4).

Splitting them this way is what lets the golden test render without a
filesystem and the atomic-write test write without a database.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.content.titles import sanitize_title
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import ArticleSummary as ArticleSummaryRow
from blogbrief.db.models import Report as ReportRow
from blogbrief.db.models import ReportItem as ReportItemRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.errors import ReportGenerationError
from blogbrief.logging_config import get_logger
from blogbrief.schemas import DailyBrief
from blogbrief.scoring.selector import allocated_words_for

_logger = get_logger("report.render")

TEMPLATE_DIR = Path(__file__).parent / "templates"
TEMPLATE_NAME = "daily_brief.md.jinja"

WORTH_NOTING_SECTION = "Worth noting"
"""`report_items.section` for an article rendered as a one-line mention."""

EMPTY_STATEMENT = "No sufficiently relevant updates were found today."
"""Spec 11.16's required statement. Application text, not model text.

An empty report must say the same thing every time, so it does not depend on
what the synthesis stage happened to write for a day with nothing in it.
"""


# ---------------------------------------------------------------------------
# The rendered shape
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportArticle:
    """One article as the report renders it. No scores (spec 12).

    The rendered entry is a linked heading, `summary` as one framing sentence,
    and `bullets`. The field names still match `article_summaries`' columns;
    `bullets` is the composition the template actually consumes.
    """

    article_id: str
    title: str
    url: str
    summary: str
    why_it_matters: str
    key_takeaway: str
    technical_details: tuple[str, ...] = ()
    allocated_words: int = constants.MINIMUM_ARTICLE_REPORT_WORDS

    @property
    def bullets(self) -> tuple[str, ...]:
        """The entry's bullet list: the facts, then the consequence.

        `why_it_matters` goes last rather than into a labelled paragraph of its
        own -- the 2026-07-27 feedback asked for "less verbose prose and more
        dense information", and a one-line "Why it matters:" paragraph under
        every entry was the most repetitive prose in the report. Putting it last
        also guarantees every entry has at least one bullet, so a commentary
        piece with no hard facts still renders as an entry and not as a naked
        heading.
        """
        consequence = self.why_it_matters.strip()
        facts = [item for item in self.technical_details if item.strip()]
        room = constants.MAX_ARTICLE_BULLETS - (1 if consequence else 0)
        items = facts[: max(room, 0)]
        if consequence:
            items.append(consequence)
        return tuple(items)

    @property
    def entry_words(self) -> int:
        """Words contributed when this renders as a full entry, under a section."""
        return _count_words(self.summary, *self.bullets)

    @property
    def mention_words(self) -> int:
        """Words contributed when this renders as a "Worth noting" one-liner.

        The two are counted separately because an article renders as one or the
        other, never both, and counting all of every field would inflate the
        reading time by a sentence per article -- which at fifteen articles is a
        visible minute of lie in the subtitle.
        """
        return _count_words(self.key_takeaway)


@dataclass(frozen=True)
class ReportSection:
    """One themed section (spec 11.14's `BriefSection`, rendered)."""

    title: str
    overview: str
    articles: tuple[ReportArticle, ...] = ()


@dataclass(frozen=True)
class ReportCounts:
    """Spec 12's footer, which is also spec 14.3's stdout summary."""

    sources_checked: int = 0
    new_articles: int = 0
    analyzed: int = 0
    included: int = 0
    failed: int = 0

    def footer_lines(self) -> tuple[str, ...]:
        """The footer, bottom section of spec 12's format.

        "Articles failed" is omitted when it is zero: spec 11.16 asks for the
        "failure count, if nonzero", and a line of zeroes is noise on a day
        when nothing went wrong.
        """
        lines = [
            f"Sources checked: {self.sources_checked}",
            f"New articles discovered: {self.new_articles}",
            f"Articles analyzed: {self.analyzed}",
            f"Articles included: {self.included}",
        ]
        if self.failed:
            lines.append(f"Articles failed: {self.failed}")
        return tuple(lines)


@dataclass(frozen=True)
class Report:
    """Everything the template needs, and nothing it does not."""

    report_date: date
    key_themes: str = ""
    sections: tuple[ReportSection, ...] = ()
    worth_noting: tuple[ReportArticle, ...] = ()
    counts: ReportCounts = ReportCounts()

    @property
    def articles(self) -> tuple[ReportArticle, ...]:
        """Every rendered article, sections first, in rendered order."""
        placed = [article for section in self.sections for article in section.articles]
        placed.extend(self.worth_noting)
        return tuple(placed)

    @property
    def is_empty(self) -> bool:
        """Spec 11.16's case: nothing qualified, but the run still succeeded."""
        return not self.articles

    @property
    def long_date(self) -> str:
        """`July 20, 2026`. Built by hand because `%-d` is not portable."""
        return f"{self.report_date:%B} {self.report_date.day}, {self.report_date.year}"

    @property
    def word_count(self) -> int:
        """Words of report *body*: the model's prose plus the summaries.

        Counted from the content rather than from the rendered file, because
        the rendered file contains the reading time, which is derived from this
        number -- counting the output would make it circular. Headings, links,
        and the footer are chrome and are not counted, and an article is counted
        as whichever of its two shapes it was actually rendered in.
        """
        return (
            _count_words(self.key_themes, *(section.overview for section in self.sections))
            + sum(
                article.entry_words
                for section in self.sections
                for article in section.articles
            )
            + sum(article.mention_words for article in self.worth_noting)
        )

    @property
    def reading_minutes(self) -> int:
        return max(1, round(self.word_count / constants.READING_WORDS_PER_MINUTE))

    @property
    def subtitle(self) -> str:
        """`7 posts selected from 19 new items · approximately 5 minutes`."""
        included = len(self.articles)
        discovered = self.counts.new_articles
        return (
            f"{included} {_plural(included, 'post')} selected from "
            f"{discovered} new {_plural(discovered, 'item')} · "
            f"approximately {self.reading_minutes} "
            f"{_plural(self.reading_minutes, 'minute')}"
        )

    @property
    def footer_lines(self) -> tuple[str, ...]:
        return self.counts.footer_lines()

    def items(self) -> tuple[tuple[ReportArticle, int, str], ...]:
        """`(article, rank, section)` for every rendered article.

        Rank is the article's position in the report, which is spec 11.13's
        rank order: `selected_ids` arrives ranked and placement preserves it
        within each section.
        """
        placements: list[tuple[ReportArticle, int, str]] = []
        rank = 0
        for section in self.sections:
            for article in section.articles:
                rank += 1
                placements.append((article, rank, section.title))
        for article in self.worth_noting:
            rank += 1
            placements.append((article, rank, WORTH_NOTING_SECTION))
        return tuple(placements)


# ---------------------------------------------------------------------------
# 1. Build
# ---------------------------------------------------------------------------


def load_report_articles(
    session: Session, article_ids: Sequence[str]
) -> dict[str, ReportArticle]:
    """Load the selected articles and their summaries, keyed by id.

    An id with no article row or no summary is dropped with a warning rather
    than rendered as a gap: spec 11.13 forbids selecting an article with a
    missing summary, so reaching here means something upstream is wrong.
    """
    wanted = list(dict.fromkeys(article_ids))
    if not wanted:
        return {}

    rows = {
        row.id: row
        for row in session.scalars(select(ArticleRow).where(ArticleRow.id.in_(wanted))).all()
    }
    summaries = {
        row.article_id: row
        for row in session.scalars(
            select(ArticleSummaryRow).where(ArticleSummaryRow.article_id.in_(wanted))
        ).all()
    }

    loaded: dict[str, ReportArticle] = {}
    for article_id in wanted:
        row = rows.get(article_id)
        summary = summaries.get(article_id)
        if row is None or summary is None:
            _logger.warning(
                "article %s was selected but has no stored %s; it is left out of the report",
                article_id,
                "row" if row is None else "summary",
            )
            continue
        loaded[article_id] = ReportArticle(
            article_id=article_id,
            # Sanitized again here, not just at ingestion: rows stored before
            # `content.titles` existed still hold listing-card run-ons, and a
            # heading is where that becomes visible (`content.titles`).
            title=sanitize_title(row.title),
            # Spec 12: "Links MUST point to original article URLs."
            url=row.original_url,
            # One line, not a paragraph: `summary` is the entry's single
            # framing sentence now, and rows written under `article-summary-v1`
            # hold multi-sentence prose that must still render as one block.
            summary=_oneline(summary.summary),
            why_it_matters=_oneline(summary.why_it_matters),
            key_takeaway=_oneline(summary.key_takeaway),
            technical_details=tuple(
                _oneline(detail) for detail in _load_details(summary) if detail.strip()
            ),
            allocated_words=allocated_words_for(summary.estimated_report_words),
        )
    return loaded


def build_report(
    session: Session,
    *,
    brief: DailyBrief | None,
    selected_ids: Sequence[str],
    counts: ReportCounts,
    report_date: date,
) -> Report:
    """Place the selected articles into the brief's sections (spec 11.14 -> 12).

    The brief decides grouping and prose; the application decides membership.
    Two consequences worth naming:

    - A selected article the brief never mentioned is still reported. Synthesis
      may omit ids (`llm.synthesis.require_valid_brief` warns and continues, and
      says "the renderer will place them"), and silently dropping an article the
      selector chose would make the report disagree with `report_items`. Those
      articles become "Worth noting" mentions, in rank order.
    - A section that ends up with no renderable article is dropped, overview and
      all, rather than rendering a heading with nothing under it.

    Raises:
        ReportGenerationError: articles were selected but no brief was produced.
            An empty day needs no brief (spec 11.16); a non-empty one does.
    """
    ordered_ids = list(dict.fromkeys(selected_ids))
    if brief is None and ordered_ids:
        raise ReportGenerationError(
            f"{len(ordered_ids)} article(s) were selected but the synthesis stage "
            "produced no brief; refusing to render a report without one"
        )

    loaded = load_report_articles(session, ordered_ids)
    placed: set[str] = set()

    sections: list[ReportSection] = []
    for section in brief.sections if brief is not None else ():
        articles = tuple(
            loaded[article_id]
            for article_id in dict.fromkeys(section.article_ids)
            if article_id in loaded and article_id not in placed
        )
        if not articles:
            continue
        placed.update(article.article_id for article in articles)
        sections.append(
            ReportSection(
                title=_oneline(section.title) or "Today's reading",
                overview=_paragraph(section.overview),
                articles=articles,
            )
        )

    worth_noting: list[ReportArticle] = []
    noted_ids: Iterable[str] = brief.worth_noting_article_ids if brief is not None else ()
    for article_id in dict.fromkeys(noted_ids):
        if article_id in loaded and article_id not in placed:
            placed.add(article_id)
            worth_noting.append(loaded[article_id])
    for article_id in ordered_ids:
        if article_id in loaded and article_id not in placed:
            placed.add(article_id)
            worth_noting.append(loaded[article_id])

    report = Report(
        report_date=report_date,
        key_themes=_paragraph(brief.key_themes) if brief is not None else "",
        sections=tuple(sections),
        worth_noting=tuple(worth_noting),
        counts=counts,
    )
    # The footer must describe the report that was actually written, so the
    # included count is the number of articles rendered, not the number chosen.
    return replace(report, counts=replace(counts, included=len(report.articles)))


# ---------------------------------------------------------------------------
# 2. Render
# ---------------------------------------------------------------------------


def _environment() -> Environment:
    """The Jinja2 environment for the report template.

    `autoescape` stays off deliberately: the output is Markdown, and HTML
    escaping would turn every ampersand in a title into `&amp;`. What the
    template does instead is normalize the fields that must stay on one line
    and escape the bracket characters that would break a link (`_link_text`).
    `StrictUndefined` turns a template typo into a loud error rather than a
    silently missing line.
    """
    environment = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=False,  # noqa: S701 - Markdown output, see docstring
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    environment.filters["link_text"] = _link_text
    return environment


def render_markdown(report: Report) -> str:
    """Render spec 12's Markdown. Pure: no database, no filesystem."""
    template = _environment().get_template(TEMPLATE_NAME)
    return template.render(report=report, empty_statement=EMPTY_STATEMENT)


# ---------------------------------------------------------------------------
# 3. Write
# ---------------------------------------------------------------------------


def report_path_for(reports_directory: str | Path, report_date: date) -> Path:
    """Spec 11.15's default path: `reports/YYYY-MM-DD.md`."""
    return Path(reports_directory) / f"{report_date.isoformat()}.md"


def write_report(text: str, *, reports_directory: str | Path, report_date: date) -> Path:
    """Write the report atomically (spec 11.15's steps 1-3).

    "Render to a temporary file in the report directory. Flush and close it.
    Rename it to the final path." The temporary file is a sibling on purpose --
    `os.replace` is only atomic within a filesystem, so a temp directory
    elsewhere would silently degrade to a copy.

    A rerun on the same date replaces the file wholesale, which spec 11.15
    permits ("MAY replace the existing file after generating a complete new
    report") and its next sentence requires ("Never partially append").
    """
    directory = Path(reports_directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = report_path_for(directory, report_date)

    handle, temporary_name = tempfile.mkstemp(
        dir=directory, prefix=f".{report_date.isoformat()}.", suffix=".md.tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ReportGenerationError(f"could not write the report to {target}: {exc}") from exc

    _logger.info("report written: %s (%d bytes)", target, len(text.encode("utf-8")))
    return target


# ---------------------------------------------------------------------------
# 4. Persist
# ---------------------------------------------------------------------------


def persist_report(
    session: Session,
    report: Report,
    *,
    run_id: str,
    file_path: str | Path,
    brief: DailyBrief | None,
    now: datetime | None = None,
) -> ReportRow:
    """Store the `reports` and `report_items` rows and mark the articles
    `reported` (spec 11.15 steps 4-5).

    A rerun on the same date replaces that date's rows rather than accumulating
    alongside them, mirroring what the file itself does. `reports` has no unique
    constraint on `report_date` (spec 9.2), so the replacement is explicit.
    """
    timestamp = _naive(now)
    _delete_existing(session, report.report_date)

    row = ReportRow(
        report_date=report.report_date,
        run_id=run_id,
        file_path=str(file_path),
        word_count=report.word_count,
        source_count=report.counts.sources_checked,
        new_article_count=report.counts.new_articles,
        analyzed_article_count=report.counts.analyzed,
        selected_article_count=report.counts.included,
        # Spec 9.2 keeps the structured synthesis alongside the rendered file,
        # so a report can be re-rendered without a second model call.
        synthesis_json=(
            brief.model_dump_json() if brief is not None else json.dumps({"sections": []})
        ),
        created_at=timestamp,
    )
    session.add(row)
    session.flush()

    for article, rank, section in report.items():
        session.add(
            ReportItemRow(
                report_id=row.id,
                article_id=article.article_id,
                rank=rank,
                section=section,
                allocated_words=article.allocated_words,
            )
        )
        article_row = session.get(ArticleRow, article.article_id)
        if article_row is not None:
            # Spec 15.4: `reported` articles must not appear again unless
            # `--force`. This transition is the entire cross-run dedup.
            article_row.status = constants.ARTICLE_STATE_REPORTED
            article_row.updated_at = timestamp

    session.flush()
    return row


def _delete_existing(session: Session, report_date: date) -> None:
    existing = list(
        session.scalars(select(ReportRow).where(ReportRow.report_date == report_date)).all()
    )
    for row in existing:
        for item in session.scalars(
            select(ReportItemRow).where(ReportItemRow.report_id == row.id)
        ).all():
            session.delete(item)
        session.delete(row)
    if existing:
        session.flush()
        _logger.info(
            "replaced %d existing report row(s) for %s (spec 11.15)",
            len(existing),
            report_date.isoformat(),
        )


def count_enabled_sources(session: Session) -> int:
    """Spec 12's "Sources checked" -- the enabled rows in `sources`."""
    return len(
        list(session.scalars(select(SourceRow.id).where(SourceRow.enabled.is_(True))).all())
    )


def count_new_articles(session: Session, run_id: str) -> int:
    """Spec 12's "New articles discovered" -- rows first seen by this run."""
    return len(
        list(
            session.scalars(
                select(ArticleRow.id).where(ArticleRow.first_seen_run_id == run_id)
            ).all()
        )
    )


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def _oneline(text: str) -> str:
    """Collapse to a single line: these fields sit inside Markdown constructs."""
    return " ".join((text or "").split())


def _paragraph(text: str) -> str:
    """Collapse runs of whitespace but keep paragraph breaks."""
    blocks = [_oneline(block) for block in (text or "").split("\n\n")]
    return "\n\n".join(block for block in blocks if block)


def _link_text(text: str) -> str:
    """Escape the two characters that would break a Markdown link label."""
    return _oneline(text).replace("[", r"\[").replace("]", r"\]")


def _count_words(*texts: str) -> int:
    return sum(len(text.split()) for text in texts if text)


def _plural(count: int, noun: str) -> str:
    return noun if count == 1 else f"{noun}s"


def _load_details(summary: ArticleSummaryRow) -> list[str]:
    try:
        details = json.loads(summary.technical_details_json)
    except (TypeError, ValueError):
        return []
    return [str(item) for item in details] if isinstance(details, list) else []


def _naive(now: datetime | None) -> datetime:
    value = now or datetime.now(UTC)
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


__all__ = [
    "EMPTY_STATEMENT",
    "TEMPLATE_NAME",
    "WORTH_NOTING_SECTION",
    "Report",
    "ReportArticle",
    "ReportCounts",
    "ReportSection",
    "build_report",
    "count_enabled_sources",
    "count_new_articles",
    "load_report_articles",
    "persist_report",
    "render_markdown",
    "report_path_for",
    "write_report",
]
