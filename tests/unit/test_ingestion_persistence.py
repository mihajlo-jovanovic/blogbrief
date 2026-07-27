"""Unit tests for `blogbrief.ingestion.persistence` (spec 11.5).

The idempotency cases are the point: spec 11.5 makes the `articles` table
the resumption boundary, so a second run over the same BlogWatcher data must
neither duplicate rows nor undo work a previous run recorded on them.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.content.titles import sanitize_title
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Run
from blogbrief.db.repositories import upsert_sources
from blogbrief.ingestion.discovery import Candidate
from blogbrief.ingestion.persistence import persist_candidates
from blogbrief.ingestion.runs import start_run
from tests.conftest import make_config

NOW = datetime(2026, 7, 25, 12, 0, tzinfo=UTC)


def _config(tmp_path: Path) -> Config:
    return make_config(
        tmp_path,
        sources=[
            {"id": "alpha", "name": "Alpha", "url": "https://alpha.example/"},
            {"id": "beta", "name": "Beta", "url": "https://beta.example/"},
        ],
    )


def _candidate(
    number: int,
    *,
    source_id: str = "alpha",
    title: str = "A post",
    published: datetime | None = None,
    original_url: str | None = None,
) -> Candidate:
    return Candidate(
        source_id=source_id,
        blogwatcher_article_id=number,
        title=title,
        original_url=original_url or f"https://alpha.example/post-{number}?utm_source=rss",
        canonical_url=f"https://alpha.example/post-{number}",
        published_at=published,
        discovered_at=NOW,
    )


def _prepare(session: Session, config: Config) -> Run:
    upsert_sources(session, config)
    return start_run(session, config_hash="h")


def test_candidates_are_inserted_as_discovered(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Spec 11.5: candidates land in `articles` before any network or LLM
    work, in the `discovered` state.
    """
    config = _config(tmp_path)
    candidates = [_candidate(1, published=NOW), _candidate(2)]

    with session_factory() as session:
        run = _prepare(session, config)
        result = persist_candidates(session, candidates, run=run, now=NOW)
        session.commit()

    assert result.inserted == 2
    assert result.total == 2
    assert len(set(result.article_ids)) == 2

    with session_factory() as session:
        rows = session.scalars(select(ArticleRow).order_by(ArticleRow.canonical_url)).all()
        assert [row.canonical_url for row in rows] == [
            "https://alpha.example/post-1",
            "https://alpha.example/post-2",
        ]
        assert {row.status for row in rows} == {constants.ARTICLE_STATE_DISCOVERED}
        assert {row.first_seen_run_id for row in rows} == {run.id}
        assert {row.source_id for row in rows} == {"alpha"}
        # The original (tracking-parameter-bearing) URL is kept alongside the
        # canonical one (spec 9.2).
        assert rows[0].original_url.endswith("?utm_source=rss")
        assert rows[0].published_at == datetime(2026, 7, 25, 12, 0)
        assert rows[0].published_at.tzinfo is None
        assert rows[1].published_at is None
        assert rows[0].fetch_attempts == 0


def test_rerunning_the_same_candidates_creates_no_duplicates(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)
    candidates = [_candidate(1), _candidate(2)]

    with session_factory() as session:
        run = _prepare(session, config)
        first = persist_candidates(session, candidates, run=run, now=NOW)
        session.commit()

    with session_factory() as session:
        second_run = start_run(session, config_hash="h")
        second = persist_candidates(session, candidates, run=second_run, now=NOW)
        session.commit()

    assert second.inserted == 0
    assert second.unchanged == 2
    # The same rows come back, so downstream ID lists stay stable.
    assert second.article_ids == first.article_ids

    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(ArticleRow)) == 2
        rows = session.scalars(select(ArticleRow)).all()
        # `first_seen_run_id` still names the run that discovered them.
        assert {row.first_seen_run_id for row in rows} == {run.id}


def test_a_reupsert_never_regresses_a_later_state(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """The documented judgement call: re-upserting an article that has moved
    on (fetched, summarized, ...) must not reset it to `discovered` or wipe
    its stored content.
    """
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1)], run=run, now=NOW)
        row = session.scalars(select(ArticleRow)).one()
        row.status = constants.ARTICLE_STATE_SUMMARIZED
        row.extracted_content = "the full article body"
        row.content_hash = "abc123"
        row.fetch_attempts = 2
        session.commit()
        original_id = row.id
        original_discovered_at = row.discovered_at

    with session_factory() as session:
        later_run = start_run(session, config_hash="h")
        persist_candidates(session, [_candidate(1)], run=later_run, now=NOW)
        session.commit()

    with session_factory() as session:
        row = session.scalars(select(ArticleRow)).one()
        assert row.id == original_id
        assert row.status == constants.ARTICLE_STATE_SUMMARIZED
        assert row.extracted_content == "the full article body"
        assert row.content_hash == "abc123"
        assert row.fetch_attempts == 2
        assert row.first_seen_run_id == run.id
        assert row.discovered_at == original_discovered_at


def test_forced_candidates_do_not_clobber_state_either(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`--force` re-admits a known article as a *candidate* (spec 11.4); it
    is not a licence to discard stored work.
    """
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1)], run=run, now=NOW)
        row = session.scalars(select(ArticleRow)).one()
        row.status = constants.ARTICLE_STATE_REPORTED
        session.commit()

    with session_factory() as session:
        forced_run = start_run(session, config_hash="h")
        result = persist_candidates(session, [_candidate(1)], run=forced_run, now=NOW)
        session.commit()

    # The article ID still comes back, so the forced run can reprocess it.
    assert result.total == 1
    with session_factory() as session:
        assert session.scalars(select(ArticleRow)).one().status == (
            constants.ARTICLE_STATE_REPORTED
        )


def test_descriptive_fields_are_refreshed_when_they_change(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1, title="Old title")], run=run, now=NOW)
        session.commit()

    updated_at_before = None
    with session_factory() as session:
        updated_at_before = session.scalars(select(ArticleRow)).one().updated_at

    later = datetime(2026, 7, 26, 12, 0, tzinfo=UTC)
    with session_factory() as session:
        run2 = start_run(session, config_hash="h")
        result = persist_candidates(
            session,
            [_candidate(1, title="Corrected title", published=NOW)],
            run=run2,
            now=later,
        )
        session.commit()

    assert result.updated == 1
    assert result.inserted == 0

    with session_factory() as session:
        row = session.scalars(select(ArticleRow)).one()
        assert row.title == "Corrected title"
        assert row.published_at == datetime(2026, 7, 25, 12, 0)
        assert row.updated_at == datetime(2026, 7, 26, 12, 0)
        assert row.updated_at != updated_at_before


def test_a_refresh_never_rewrites_the_original_url(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`original_url` is immutable provenance -- the URL exactly as first
    ingested from BlogWatcher.

    Candidate discovery recognizes an already-known article by its
    canonicalized `original_url` as well as by `canonical_url`, so rotating it
    here would throw away the key that survives a redirect-driven canonical
    rewrite, and the article would come back as a duplicate. The other
    descriptive fields stay refreshable.
    """
    config = _config(tmp_path)
    as_ingested = "http://alpha.example/post-1?utm_source=rss"

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(
            session,
            [_candidate(1, title="Old title", original_url=as_ingested)],
            run=run,
            now=NOW,
        )
        session.commit()

    with session_factory() as session:
        run2 = start_run(session, config_hash="h")
        result = persist_candidates(
            session,
            [_candidate(1, title="Corrected title", original_url="https://alpha.example/post-1")],
            run=run2,
            now=NOW,
        )
        session.commit()

    # The title change alone accounts for the update: the differing
    # `original_url` neither contributes to it nor lands on the row.
    assert result.updated == 1
    assert result.inserted == 0
    with session_factory() as session:
        row = session.scalars(select(ArticleRow)).one()
        assert row.original_url == as_ingested
        assert row.title == "Corrected title"


def test_a_differing_original_url_alone_is_not_a_change(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """...and it does not even mark the row as updated."""
    config = _config(tmp_path)
    as_ingested = "http://alpha.example/post-1?utm_source=rss"

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1, original_url=as_ingested)], run=run, now=NOW)
        session.commit()

    with session_factory() as session:
        run2 = start_run(session, config_hash="h")
        result = persist_candidates(
            session,
            [_candidate(1, original_url="https://alpha.example/post-1")],
            run=run2,
            now=NOW,
        )
        session.commit()

    assert result.unchanged == 1
    with session_factory() as session:
        assert session.scalars(select(ArticleRow)).one().original_url == as_ingested


def test_a_lost_publication_date_does_not_erase_a_stored_one(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """A source re-add wipes BlogWatcher's articles (spec 8.4); the
    re-discovered row may come back without its publication date.
    """
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1, published=NOW)], run=run, now=NOW)
        session.commit()

    with session_factory() as session:
        run2 = start_run(session, config_hash="h")
        result = persist_candidates(session, [_candidate(1)], run=run2, now=NOW)
        session.commit()

    assert result.unchanged == 1
    with session_factory() as session:
        assert session.scalars(select(ArticleRow)).one().published_at == datetime(
            2026, 7, 25, 12, 0
        )


def test_a_polluted_title_is_sanitized_on_the_way_in(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """The ingestion-time half of the 2026-07-27 title fix (`content.titles`).

    A *scraped* source yields the whole listing card as the title. Persistence
    is the only writer of `articles.title`, so it is where the bound belongs;
    the exact string below is what BlogWatcher stored for the Anthropic
    Engineering card.
    """
    config = _config(tmp_path)
    polluted = (
        "FeaturedHow we contain Claude across productsAs agents grow more capable, "
        "so does their potential blast radius. The engineering question is how to "
        "cap it. Here’s what we’ve learned building containment for "
        "claude.ai, Claude Code, and Cowork."
    )

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1, title=polluted)], run=run, now=NOW)
        session.commit()

    with session_factory() as session:
        stored = session.scalars(select(ArticleRow)).one().title
    assert stored == sanitize_title(polluted)
    assert len(stored) <= constants.MAX_ARTICLE_TITLE_CHARS
    assert stored.endswith("cap it…")


def test_a_clean_title_is_stored_verbatim(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Sanitation must be invisible for titles that were already titles."""
    config = _config(tmp_path)
    title = "OpenAI’s accidental cyberattack against Hugging Face is science fiction"

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1, title=title)], run=run, now=NOW)
        session.commit()

    with session_factory() as session:
        assert session.scalars(select(ArticleRow)).one().title == title


def test_a_refresh_sanitizes_too_and_can_clean_an_existing_row(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """A row stored before sanitation existed is repaired the next time
    BlogWatcher reports the same article: the sanitized title differs from the
    stored one, so `_refresh` treats it as a change.
    """
    config = _config(tmp_path)
    polluted = "Featured" + "Headline and then a whole teaser. " * 8

    with session_factory() as session:
        run = _prepare(session, config)
        persist_candidates(session, [_candidate(1)], run=run, now=NOW)
        row = session.scalars(select(ArticleRow)).one()
        row.title = polluted  # as an M5-era ingestion would have left it
        session.commit()

    with session_factory() as session:
        run2 = start_run(session, config_hash="h")
        result = persist_candidates(session, [_candidate(1, title=polluted)], run=run2, now=NOW)
        session.commit()

    assert result.updated == 1
    with session_factory() as session:
        stored = session.scalars(select(ArticleRow)).one().title
    assert stored == sanitize_title(polluted)
    assert len(stored) <= constants.MAX_ARTICLE_TITLE_CHARS


def test_persisting_nothing_is_a_no_op(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config)
        result = persist_candidates(session, [], run=run, now=NOW)
        session.commit()

    assert result.total == 0
    assert result.article_ids == ()
