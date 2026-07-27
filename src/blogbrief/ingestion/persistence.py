"""Candidate persistence: idempotent upsert into `articles` (spec 11.5).

Spec 11.5 requires candidates to be written *before* any network or LLM
work, keyed by canonical URL, so a failed run can resume without losing
candidate identity.

Two judgement calls the spec leaves open, both settled here:

1. **A re-upsert never regresses an article's state.** `articles.status`
   moves forward through the pipeline (`discovered` -> ... -> `reported`).
   Rewriting `status = 'discovered'` on a row that has already been fetched
   and summarized would silently discard that work, so an existing row keeps
   its status, its `first_seen_run_id`, its `discovered_at`, and every
   content column. Only externally-sourced descriptive fields (title,
   publication date, BlogWatcher's row id, and the owning source) are
   refreshed, and only when they actually changed.

   `original_url` is deliberately **not** among them. It is immutable
   provenance -- the URL exactly as first ingested from BlogWatcher -- because
   candidate discovery recognizes an already-known article by its canonicalized
   `original_url` as well as by `canonical_url`
   (`ingestion.discovery._load_known_canonical_urls`). Rotating it, whether
   here or from a redirect (`content.acquisition._adopt_redirect_target`),
   throws away the only key that still matches what BlogWatcher reports and
   the article gets re-ingested as a duplicate.

2. **`--force` does not change that.** Spec 11.4 gives `--force` exactly one
   meaning: keep articles whose canonical URL is already in BlogBrief as
   *candidates*. Reprocessing then follows from the candidate id list the
   stages pass through session state, not from a status reset -- so forcing
   re-analysis of an article costs nothing already-stored and cannot corrupt
   a partially-completed run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.content.titles import sanitize_title
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Run
from blogbrief.ingestion.discovery import Candidate
from blogbrief.ingestion.timestamps import to_naive_utc
from blogbrief.logging_config import get_logger

_logger = get_logger("ingestion.persistence")

# Descriptive fields that may be refreshed on an existing row. Deliberately
# excludes status, first_seen_run_id, discovered_at, original_url (immutable
# provenance -- see the module docstring), and every content or error column.
_REFRESHABLE = ("title", "published_at", "blogwatcher_article_id", "source_id")


@dataclass(frozen=True)
class PersistenceResult:
    """Counts and identities from one `persist_candidates` call."""

    article_ids: tuple[str, ...] = ()
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0

    @property
    def total(self) -> int:
        return len(self.article_ids)


def persist_candidates(
    session: Session,
    candidates: Sequence[Candidate],
    *,
    run: Run,
    now: datetime | None = None,
) -> PersistenceResult:
    """Upsert `candidates` into `articles`, keyed by canonical URL.

    Returns the BlogBrief article IDs in candidate order -- the small,
    body-free handles the pipeline passes through session state (plan §3
    rule 3).
    """
    timestamp = _naive(now or datetime.now(UTC))
    existing = _load_existing(session, [candidate.canonical_url for candidate in candidates])

    article_ids: list[str] = []
    inserted = 0
    updated = 0
    unchanged = 0

    for candidate in candidates:
        row = existing.get(candidate.canonical_url)
        if row is None:
            row = ArticleRow(
                source_id=candidate.source_id,
                blogwatcher_article_id=candidate.blogwatcher_article_id,
                # This and `_refresh` are the only writes to `title`: it is
                # sanitized on the way in so nothing downstream has to trust it
                # (see `content.titles`).
                title=sanitize_title(candidate.title),
                # The only write to `original_url` anywhere: it is immutable
                # provenance from here on (see the module docstring).
                original_url=candidate.original_url,
                canonical_url=candidate.canonical_url,
                published_at=_optional_naive(candidate.published_at),
                discovered_at=_naive(candidate.discovered_at),
                first_seen_run_id=run.id,
                status=constants.ARTICLE_STATE_DISCOVERED,
                fetch_attempts=0,
                created_at=timestamp,
                updated_at=timestamp,
            )
            session.add(row)
            session.flush()
            existing[candidate.canonical_url] = row
            inserted += 1
        elif _refresh(row, candidate):
            row.updated_at = timestamp
            session.flush()
            updated += 1
        else:
            unchanged += 1

        article_ids.append(row.id)

    session.flush()

    _logger.info(
        "candidate persistence: %d inserted, %d refreshed, %d unchanged (run=%s)",
        inserted,
        updated,
        unchanged,
        run.id,
    )
    return PersistenceResult(
        article_ids=tuple(article_ids),
        inserted=inserted,
        updated=updated,
        unchanged=unchanged,
    )


def _refresh(row: ArticleRow, candidate: Candidate) -> bool:
    """Copy changed descriptive fields onto an existing row.

    Returns whether anything changed. Never touches `status`,
    `first_seen_run_id`, `discovered_at`, or any content column -- see the
    module docstring.
    """
    incoming = {
        "title": sanitize_title(candidate.title),
        "published_at": _optional_naive(candidate.published_at),
        "blogwatcher_article_id": candidate.blogwatcher_article_id,
        "source_id": candidate.source_id,
    }

    changed = False
    for name in _REFRESHABLE:
        value = incoming[name]
        # A publication date that BlogWatcher has lost (a feed edit, a source
        # re-add) must not erase one already recorded.
        if value is None:
            continue
        if getattr(row, name) != value:
            setattr(row, name, value)
            changed = True

    return changed


def _load_existing(session: Session, canonical_urls: Sequence[str]) -> dict[str, ArticleRow]:
    if not canonical_urls:
        return {}
    rows = session.scalars(
        select(ArticleRow).where(ArticleRow.canonical_url.in_(set(canonical_urls)))
    ).all()
    return {row.canonical_url: row for row in rows}


def _naive(value: datetime) -> datetime:
    return to_naive_utc(value)


def _optional_naive(value: datetime | None) -> datetime | None:
    return None if value is None else to_naive_utc(value)
