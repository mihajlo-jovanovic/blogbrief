"""Repositories over the BlogBrief application database (spec section 9).

Only the `sources` table is covered as of Milestone 2, which is what spec
11.2/14.2 require `sync` to update. The remaining tables get repositories
alongside the pipeline stages that write them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief.blogwatcher.sync import source_config_hash
from blogbrief.config import Config
from blogbrief.content.canonical_url import canonicalize_url
from blogbrief.db.models import Source as SourceRow
from blogbrief.logging_config import get_logger

_logger = get_logger("db.repositories")


@dataclass(frozen=True)
class SourceUpsertResult:
    """Counts from one `upsert_sources` call."""

    inserted: int = 0
    updated: int = 0
    retired: int = 0


def upsert_sources(session: Session, config: Config, *, now: datetime | None = None) -> (
    SourceUpsertResult
):
    """Upsert every configured source into `sources` (spec 11.2).

    All configured sources are stored, disabled ones included, so the table
    is a faithful record of the configuration rather than only of what
    BlogWatcher currently tracks.

    Sources that have disappeared from YAML entirely are marked
    `enabled = false` rather than deleted: `articles.source_id` references
    them, and spec 8.4 relies on BlogBrief's own article history surviving
    BlogWatcher-side removals.
    """
    timestamp = now or datetime.now(UTC).replace(tzinfo=None)
    allowed_schemes = config.network.allowed_schemes

    existing_by_id = {row.id: row for row in session.scalars(select(SourceRow)).all()}
    existing_by_canonical = {row.canonical_url: row for row in existing_by_id.values()}

    inserted = 0
    updated = 0
    configured_ids: set[str] = set()

    for source in config.sources:
        canonical = canonicalize_url(source.url, allowed_schemes=allowed_schemes)
        config_hash = source_config_hash(source, canonical)

        row = existing_by_id.get(source.id)
        if row is None:
            # A row may already hold this canonical URL under a different ID
            # if the YAML `id` was edited. `sources.id` is the target of
            # `articles.source_id`, so the stored ID is kept and only the
            # mutable fields are refreshed; the rename is logged rather than
            # applied.
            row = existing_by_canonical.get(canonical)
            if row is not None and row.id != source.id:
                _logger.warning(
                    "source id changed in configuration (%r -> %r) for %s; keeping the stored "
                    "id to preserve existing article references",
                    row.id,
                    source.id,
                    canonical,
                )

        if row is None:
            session.add(
                SourceRow(
                    id=source.id,
                    name=source.name,
                    url=source.url,
                    canonical_url=canonical,
                    feed_url=source.feed_url,
                    scrape_selector=source.scrape_selector,
                    user_agent=source.user_agent,
                    enabled=source.enabled,
                    config_hash=config_hash,
                    created_at=timestamp,
                    updated_at=timestamp,
                )
            )
            inserted += 1
            configured_ids.add(source.id)
            continue

        configured_ids.add(row.id)
        if row.config_hash == config_hash and row.url == source.url:
            continue

        row.name = source.name
        row.url = source.url
        row.canonical_url = canonical
        row.feed_url = source.feed_url
        row.scrape_selector = source.scrape_selector
        row.user_agent = source.user_agent
        row.enabled = source.enabled
        row.config_hash = config_hash
        row.updated_at = timestamp
        updated += 1

    retired = 0
    for row in existing_by_id.values():
        if row.id in configured_ids or not row.enabled:
            continue
        row.enabled = False
        row.updated_at = timestamp
        retired += 1

    session.flush()
    return SourceUpsertResult(inserted=inserted, updated=updated, retired=retired)
