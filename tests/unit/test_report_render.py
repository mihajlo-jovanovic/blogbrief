"""Unit tests for the pure halves of report rendering (spec 11.15, 11.16, 12).

`render_markdown` needs no database and `write_report` needs no model, so both
are tested here; the database-backed assembly and the golden file live in
`tests/integration/test_render_report_agent.py`.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pytest

from blogbrief import constants
from blogbrief.errors import ReportGenerationError
from blogbrief.report.render import (
    EMPTY_STATEMENT,
    WORTH_NOTING_SECTION,
    Report,
    ReportArticle,
    ReportCounts,
    ReportSection,
    render_markdown,
    report_path_for,
    write_report,
)

DATE = date(2026, 7, 20)


def article(article_id: str = "a1", **overrides: object) -> ReportArticle:
    data: dict[str, object] = {
        "article_id": article_id,
        "title": "Chunking is the whole game",
        "url": "https://blog.example.test/chunking",
        "summary": "Sentence-window retrieval beat fixed-size splitting by eleven points.",
        "why_it_matters": "It changes how a practitioner would build a retrieval index",
        "key_takeaway": "Chunking dominates retrieval quality.",
        "technical_details": ("Recall went from 61% to 72%",),
        "allocated_words": 110,
    }
    data.update(overrides)
    return ReportArticle(**data)  # type: ignore[arg-type]


def report(**overrides: object) -> Report:
    data: dict[str, object] = {
        "report_date": DATE,
        "key_themes": "Retrieval quality is a chunking problem.",
        "sections": (
            ReportSection(
                title="Retrieval systems",
                overview="Two teams measured the same tradeoff.",
                articles=(article(),),
            ),
        ),
        "worth_noting": (),
        "counts": ReportCounts(
            sources_checked=36, new_articles=19, analyzed=13, included=1, failed=0
        ),
    }
    data.update(overrides)
    return Report(**data)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Spec 12's shape
# ---------------------------------------------------------------------------


def test_the_report_has_the_specs_headings_in_the_specs_order() -> None:
    rendered = render_markdown(
        report(worth_noting=(article("a2", title="A shorter one"),))
    )
    headings = [line for line in rendered.splitlines() if line.startswith("#")]

    assert headings == [
        "# Daily Blog Brief — July 20, 2026",
        "## Key themes",
        "## Retrieval systems",
        "### [Chunking is the whole game](https://blog.example.test/chunking)",
        f"## {WORTH_NOTING_SECTION}",
    ]


def test_an_entry_is_a_linked_heading_a_framing_sentence_and_bullets() -> None:
    """The dense format (2026-07-27): no labelled paragraphs, no separate link
    line, and the consequence folded in as the last bullet."""
    rendered = render_markdown(report())

    assert (
        "### [Chunking is the whole game](https://blog.example.test/chunking)\n"
        "\n"
        "Sentence-window retrieval beat fixed-size splitting by eleven points.\n"
        "\n"
        "- Recall went from 61% to 72%\n"
        "- It changes how a practitioner would build a retrieval index\n"
    ) in rendered
    for banished in ("**Why it matters:**", "**Technical details:**", "[Read the original]"):
        assert banished not in rendered


def test_an_article_with_no_technical_details_still_renders_its_consequence() -> None:
    """A commentary piece has no hard facts and must not render as a bare
    heading: `why_it_matters` is always the last bullet, so there is always one."""
    rendered = render_markdown(
        report(sections=(ReportSection("Commentary", "", (article(technical_details=()),)),))
    )
    assert "- It changes how a practitioner would build a retrieval index" in rendered
    assert "- Recall went from 61% to 72%" not in rendered


def test_the_bullet_list_is_capped_and_never_drops_the_consequence() -> None:
    entry = article(
        technical_details=tuple(f"fact {index}" for index in range(6)),
        why_it_matters="the consequence",
    )
    assert len(entry.bullets) == constants.MAX_ARTICLE_BULLETS
    assert entry.bullets[0] == "fact 0"
    assert entry.bullets[-1] == "the consequence"


def test_a_section_with_no_overview_still_renders_its_articles() -> None:
    rendered = render_markdown(
        report(sections=(ReportSection("Retrieval systems", "", (article(),)),))
    )
    assert (
        "## Retrieval systems\n\n"
        "### [Chunking is the whole game](https://blog.example.test/chunking)"
    ) in rendered


def test_worth_noting_is_a_link_and_a_one_line_takeaway() -> None:
    rendered = render_markdown(
        report(
            sections=(),
            worth_noting=(
                article("a2", title="A shorter one", url="https://example.test/other"),
            ),
        )
    )
    assert (
        "- [A shorter one](https://example.test/other) — Chunking dominates retrieval quality."
        in rendered
    )


def test_brackets_in_a_title_cannot_break_the_worth_noting_link() -> None:
    rendered = render_markdown(
        report(sections=(), worth_noting=(article("a2", title="Notes [draft]"),))
    )
    assert r"- [Notes \[draft\]](https://blog.example.test/chunking)" in rendered


# ---------------------------------------------------------------------------
# The subtitle and the footer
# ---------------------------------------------------------------------------


def test_the_subtitle_counts_posts_new_items_and_reading_minutes() -> None:
    subtitle = report().subtitle
    assert subtitle.startswith("1 post selected from 19 new items · approximately ")
    assert subtitle.endswith(" minute") or subtitle.endswith(" minutes")


def test_the_subtitle_pluralizes_correctly() -> None:
    single = report(counts=ReportCounts(new_articles=1)).subtitle
    assert single.startswith("1 post selected from 1 new item ·")


def test_reading_time_is_derived_from_the_body_word_count() -> None:
    long_summary = " ".join(["word"] * 1000)
    sized = report(
        sections=(ReportSection("S", "", (article(summary=long_summary),)),),
    )
    assert sized.word_count > 1000
    assert sized.reading_minutes == round(
        sized.word_count / constants.READING_WORDS_PER_MINUTE
    )


def test_reading_time_is_never_zero_minutes() -> None:
    assert report(key_themes="", sections=(), worth_noting=()).reading_minutes == 1


def test_the_word_count_ignores_headings_links_and_the_footer() -> None:
    """It counts the report's prose, not its chrome -- and it must not count the
    rendered file, which contains the reading time derived from it."""
    counted = report(
        key_themes="one two three",
        sections=(
            ReportSection(
                "A heading that is not counted",
                "four five",
                (
                    article(
                        summary="six seven",
                        why_it_matters="eight",
                        # Rendered only for a "Worth noting" mention, and this
                        # article is in a section, so it does not count here.
                        key_takeaway="not counted",
                        technical_details=("nine",),
                    ),
                ),
            ),
        ),
        worth_noting=(article("a2", key_takeaway="ten"),),
    )
    assert counted.word_count == 10


def test_an_article_is_counted_in_the_shape_it_was_rendered_in() -> None:
    """Counting every field of every article would add a sentence per entry,
    which at fifteen entries is a visible minute in the subtitle."""
    entry = article(
        summary="one two",
        technical_details=("three",),
        why_it_matters="four",
        key_takeaway="five six seven",
    )
    assert entry.entry_words == 4
    assert entry.mention_words == 3


def test_the_footer_carries_the_processing_counts() -> None:
    rendered = render_markdown(
        report(counts=ReportCounts(sources_checked=36, new_articles=19, analyzed=13, failed=1))
    )
    footer = rendered.split("---\n")[-1]

    assert "Sources checked: 36  \n" in footer
    assert "New articles discovered: 19  \n" in footer
    assert "Articles analyzed: 13  \n" in footer
    assert "Articles included: 0  \n" in footer
    assert footer.rstrip("\n").endswith("Articles failed: 1")


def test_the_footer_omits_the_failure_line_when_nothing_failed() -> None:
    """Spec 11.16 asks for the "failure count, if nonzero"."""
    rendered = render_markdown(report(counts=ReportCounts(sources_checked=36, failed=0)))
    footer = rendered.split("---\n")[-1]

    assert "Articles failed" not in footer
    assert footer.rstrip("\n").endswith("Articles included: 0")


def test_the_footer_lines_end_with_markdown_hard_breaks_except_the_last() -> None:
    """Without the two trailing spaces the counts collapse into one paragraph."""
    lines = render_markdown(report()).split("---\n")[-1].strip("\n").split("\n")
    assert all(line.endswith("  ") for line in lines[:-1])
    assert not lines[-1].endswith(" ")


def test_no_internal_score_ever_reaches_the_report() -> None:
    """Spec 12: "Report MUST not expose internal scores unless a debug option
    is enabled"."""
    rendered = render_markdown(report())
    for fragment in ("final_score", "relevance", "0.58", "score"):
        assert fragment not in rendered


# ---------------------------------------------------------------------------
# Spec 11.16's empty report
# ---------------------------------------------------------------------------


def test_an_empty_report_states_that_nothing_qualified_and_keeps_the_counts() -> None:
    empty = Report(
        report_date=DATE,
        counts=ReportCounts(sources_checked=36, new_articles=19, analyzed=0, failed=2),
    )
    rendered = render_markdown(empty)

    assert empty.is_empty
    assert "# Daily Blog Brief — July 20, 2026" in rendered
    assert f"_{EMPTY_STATEMENT}_" in rendered
    assert "Sources checked: 36" in rendered
    assert "New articles discovered: 19" in rendered
    assert "Articles analyzed: 0" in rendered
    assert "Articles failed: 2" in rendered
    # None of the article scaffolding appears.
    assert "## Key themes" not in rendered
    assert "### " not in rendered
    assert "\n- " not in rendered


# ---------------------------------------------------------------------------
# Spec 11.15's atomic write
# ---------------------------------------------------------------------------


def test_the_report_path_is_the_specs_default(tmp_path: Path) -> None:
    assert report_path_for(tmp_path, DATE) == tmp_path / "2026-07-20.md"


def test_writing_creates_the_directory_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "reports"

    path = write_report("# hello\n", reports_directory=directory, report_date=DATE)

    assert path == directory / "2026-07-20.md"
    assert path.read_text(encoding="utf-8") == "# hello\n"
    assert [item.name for item in directory.iterdir()] == ["2026-07-20.md"]


def test_a_rerun_replaces_the_file_rather_than_appending_to_it(tmp_path: Path) -> None:
    """Spec 11.15: "Never partially append to an existing report"."""
    write_report("first\n", reports_directory=tmp_path, report_date=DATE)
    path = write_report("second\n", reports_directory=tmp_path, report_date=DATE)

    assert path.read_text(encoding="utf-8") == "second\n"
    assert len(list(tmp_path.glob("*.md"))) == 1


def test_the_temporary_file_is_written_beside_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`os.replace` is only atomic within a filesystem, so a temporary file in
    some other directory would silently degrade to a copy."""
    seen: list[Path] = []
    real_replace = os.replace

    def replace(source: str, target: str) -> None:  # type: ignore[override]
        seen.append(Path(source))
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", replace)
    write_report("body\n", reports_directory=tmp_path, report_date=DATE)

    assert seen and seen[0].parent == tmp_path


def test_a_failed_rename_cleans_up_and_reports_a_report_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(source: str, target: str) -> None:  # type: ignore[override]
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", explode)

    with pytest.raises(ReportGenerationError, match="could not write the report"):
        write_report("body\n", reports_directory=tmp_path, report_date=DATE)

    assert list(tmp_path.iterdir()) == []


def test_the_report_generation_error_maps_to_the_specs_exit_code() -> None:
    """Spec 14.5: report generation failure is exit code 7."""
    assert ReportGenerationError("x").exit_code == constants.EXIT_REPORT_GENERATION_FAILURE
