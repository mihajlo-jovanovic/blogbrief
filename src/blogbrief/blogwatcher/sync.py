"""Source reconciliation between the YAML configuration and BlogWatcher
(spec sections 8.4 and 8.5).

The YAML file is authoritative. Reconciliation is split in two halves on
purpose:

- `plan_sync` is a pure function over (desired sources, current BlogWatcher
  blogs). It performs no I/O, which is what makes `sync --dry-run` provably
  free of side effects (spec 8.4) and makes the diff rules unit-testable.
- `execute_plan` applies a plan through the subprocess client, sequentially
  (spec 8.5), and is the only part that can fail part-way.

Matching is by *canonical* source URL (spec 8.4 step 3) using the one shared
canonicalizer from spec 10, so `https://Example.com` and
`https://example.com/` are the same source rather than a spurious
remove/add pair.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from blogbrief import constants
from blogbrief.blogwatcher.client import BlogWatcherClient
from blogbrief.blogwatcher.repository import BlogWatcherBlog
from blogbrief.config import Config, Source
from blogbrief.content.canonical_url import canonicalize_url, try_canonicalize_url
from blogbrief.errors import BlogWatcherError, BlogWatcherSyncError
from blogbrief.logging_config import get_logger

_logger = get_logger("blogwatcher.sync")

# Removal reasons, kept as constants so the CLI output and the log lines
# cannot drift apart.
REASON_ABSENT_FROM_CONFIG = "not present in configuration"
REASON_DISABLED = "disabled in configuration"
REASON_SETTINGS_CHANGED = "settings changed"
REASON_UNCANONICALIZABLE_URL = "URL cannot be canonicalized under the configured schemes"
REASON_DUPLICATE = "duplicate of another tracked blog after canonicalization"


@dataclass(frozen=True)
class DesiredSource:
    """A configured source in the shape BlogWatcher needs (spec 7.3/8.2)."""

    source_id: str
    name: str
    url: str
    canonical_url: str
    feed_url: str | None = None
    scrape_selector: str | None = None
    user_agent: str | None = None

    @classmethod
    def from_config(
        cls, source: Source, *, allowed_schemes: Sequence[str]
    ) -> DesiredSource:
        return cls(
            source_id=source.id,
            name=source.name,
            url=source.url,
            canonical_url=canonicalize_url(source.url, allowed_schemes=allowed_schemes),
            feed_url=source.feed_url,
            scrape_selector=source.scrape_selector,
            user_agent=source.user_agent,
        )


@dataclass(frozen=True)
class AddAction:
    """Add a source to BlogWatcher (spec 8.4 step 4)."""

    source: DesiredSource

    def describe(self) -> str:
        return f"add    {self.source.source_id}: {self.source.name} <{self.source.url}>"


@dataclass(frozen=True)
class RemoveAction:
    """Remove a blog from BlogWatcher (spec 8.4 step 5).

    Destructive on the BlogWatcher side -- it deletes that blog's stored
    articles -- which is why spec 8.4 makes BlogBrief's own
    `articles.canonical_url` uniqueness, not BlogWatcher's state, the
    authority on what has already been processed.
    """

    blog_name: str
    blog_url: str
    reason: str

    def describe(self) -> str:
        return f"remove {self.blog_name} <{self.blog_url}> ({self.reason})"


@dataclass(frozen=True)
class ReplaceAction:
    """Apply changed settings as remove-then-add (spec 8.4 step 7)."""

    remove: RemoveAction
    add: AddAction
    changed_fields: tuple[str, ...]

    def describe(self) -> str:
        return (
            f"replace {self.add.source.source_id}: {self.remove.blog_name} -> "
            f"{self.add.source.name} <{self.add.source.url}> "
            f"(changed: {', '.join(self.changed_fields)})"
        )


@dataclass(frozen=True)
class SyncPlan:
    """The complete reconciliation plan (spec 8.4)."""

    additions: tuple[AddAction, ...] = ()
    removals: tuple[RemoveAction, ...] = ()
    replacements: tuple[ReplaceAction, ...] = ()
    unchanged: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.additions or self.removals or self.replacements)

    def describe(self) -> list[str]:
        """Human-readable lines for `sync`/`sync --dry-run` output (spec 14.2)."""
        lines = [action.describe() for action in self.removals]
        lines += [action.describe() for action in self.replacements]
        lines += [action.describe() for action in self.additions]
        return lines


@dataclass(frozen=True)
class SyncResult:
    """What `execute_plan` actually applied."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    replaced: tuple[str, ...] = ()
    unchanged: int = 0


@dataclass(frozen=True)
class SourceStatus:
    """One row of `blogbrief sources` output (spec 14.4)."""

    source_id: str
    name: str
    enabled: bool
    url: str
    feed_url: str | None
    last_scanned: str | None
    status: str


@dataclass
class _ExistingIndex:
    """Current BlogWatcher blogs indexed by canonical URL, plus the rows that
    could not be indexed at all."""

    by_canonical: dict[str, BlogWatcherBlog] = field(default_factory=dict)
    unmatchable: list[tuple[BlogWatcherBlog, str]] = field(default_factory=list)


def build_desired_sources(config: Config) -> list[DesiredSource]:
    """Enabled configured sources, canonicalized (spec 8.4 step 1).

    Disabled sources are excluded here and removed from BlogWatcher by
    `plan_sync` (spec 8.4 step 5).
    """
    return [
        DesiredSource.from_config(source, allowed_schemes=config.network.allowed_schemes)
        for source in config.sources
        if source.enabled
    ]


def disabled_canonical_urls(config: Config) -> set[str]:
    """Canonical URLs of sources present in YAML but disabled."""
    urls: set[str] = set()
    for source in config.sources:
        if source.enabled:
            continue
        canonical = try_canonicalize_url(
            source.url, allowed_schemes=config.network.allowed_schemes
        )
        if canonical is not None:
            urls.add(canonical)
    return urls


def source_config_hash(source: Source, canonical_url: str) -> str:
    """Stable hash of the settings that define a source (spec 9.2 `config_hash`).

    Covers exactly the fields that affect ingestion, so an unrelated
    editorial or threshold edit does not churn every `sources` row.
    """
    payload = json.dumps(
        {
            "id": source.id,
            "name": source.name,
            "canonical_url": canonical_url,
            "feed_url": source.feed_url,
            "scrape_selector": source.scrape_selector,
            "user_agent": source.user_agent,
            "enabled": source.enabled,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _index_existing(
    existing: Sequence[BlogWatcherBlog], *, allowed_schemes: Sequence[str]
) -> _ExistingIndex:
    index = _ExistingIndex()
    for blog in existing:
        canonical = try_canonicalize_url(blog.url, allowed_schemes=allowed_schemes)
        if canonical is None:
            index.unmatchable.append((blog, REASON_UNCANONICALIZABLE_URL))
            continue
        if canonical in index.by_canonical:
            index.unmatchable.append((blog, REASON_DUPLICATE))
            continue
        index.by_canonical[canonical] = blog
    return index


def _changed_fields(
    desired: DesiredSource, blog: BlogWatcherBlog, *, allowed_schemes: Sequence[str]
) -> tuple[str, ...]:
    """Which of the settings spec 8.4 step 6 names differ."""
    changed: list[str] = []

    if desired.name != blog.name:
        changed.append("name")

    # Only an explicitly configured feed URL is compared. BlogWatcher
    # auto-discovers a feed during `scan` and writes it back to its own
    # `blogs.feed_url`; treating that discovered value as drift from a YAML
    # source that simply omits `feed_url` would schedule a destructive
    # replacement on every single sync, forever.
    if desired.feed_url is not None and not _same_url(
        desired.feed_url, blog.feed_url, allowed_schemes=allowed_schemes
    ):
        changed.append("feed_url")

    # `scrape_selector` and `user_agent` are never invented by BlogWatcher,
    # so a value there with nothing in YAML is genuine drift from an older
    # configuration and must be cleared.
    if (desired.scrape_selector or None) != blog.scrape_selector:
        changed.append("scrape_selector")
    if (desired.user_agent or None) != blog.user_agent:
        changed.append("user_agent")

    return tuple(changed)


def _same_url(left: str | None, right: str | None, *, allowed_schemes: Sequence[str]) -> bool:
    if left is None or right is None:
        return left == right
    left_canonical = try_canonicalize_url(left, allowed_schemes=allowed_schemes)
    right_canonical = try_canonicalize_url(right, allowed_schemes=allowed_schemes)
    if left_canonical is None or right_canonical is None:
        return left.strip() == right.strip()
    return left_canonical == right_canonical


def plan_sync(
    *,
    desired: Sequence[DesiredSource],
    existing: Sequence[BlogWatcherBlog],
    disabled: Collection[str] = (),
    allowed_schemes: Sequence[str] = constants.DEFAULT_ALLOWED_SCHEMES,
) -> SyncPlan:
    """Compute the reconciliation plan. Pure: no subprocess, no database.

    Args:
        desired: Enabled configured sources (`build_desired_sources`).
        existing: What BlogWatcher currently tracks.
        disabled: Canonical URLs of sources disabled in YAML, used only to
            label their removal reason.
        allowed_schemes: `network.allowed_schemes`.
    """
    index = _index_existing(existing, allowed_schemes=allowed_schemes)
    disabled_set = set(disabled)

    additions: list[AddAction] = []
    replacements: list[ReplaceAction] = []
    unchanged: list[str] = []
    matched_canonicals: set[str] = set()

    for source in desired:
        blog = index.by_canonical.get(source.canonical_url)
        if blog is None:
            additions.append(AddAction(source=source))
            continue

        matched_canonicals.add(source.canonical_url)
        changed = _changed_fields(source, blog, allowed_schemes=allowed_schemes)
        if changed:
            replacements.append(
                ReplaceAction(
                    remove=RemoveAction(
                        blog_name=blog.name,
                        blog_url=blog.url,
                        reason=REASON_SETTINGS_CHANGED,
                    ),
                    add=AddAction(source=source),
                    changed_fields=changed,
                )
            )
        else:
            unchanged.append(source.source_id)

    removals: list[RemoveAction] = []
    for canonical, blog in index.by_canonical.items():
        if canonical in matched_canonicals:
            continue
        reason = REASON_DISABLED if canonical in disabled_set else REASON_ABSENT_FROM_CONFIG
        removals.append(RemoveAction(blog_name=blog.name, blog_url=blog.url, reason=reason))

    removals += [
        RemoveAction(blog_name=blog.name, blog_url=blog.url, reason=reason)
        for blog, reason in index.unmatchable
    ]

    return SyncPlan(
        additions=tuple(additions),
        removals=tuple(removals),
        replacements=tuple(replacements),
        unchanged=tuple(unchanged),
    )


def execute_plan(plan: SyncPlan, client: BlogWatcherClient) -> SyncResult:
    """Apply `plan` through the BlogWatcher binary, sequentially (spec 8.5).

    Plain removals run first so that a name or URL freed by a removal is
    available to any later add. Each replacement then runs its own
    remove-then-add pair back to back, keeping the window in which a source
    is absent as short as possible.

    Raises:
        BlogWatcherSyncError: on any failure. When the failure is an add
            that follows a remove, the message names the source left absent
            (spec 8.5); the next `sync` plans it as a plain addition and
            repairs it.
    """
    added: list[str] = []
    removed: list[str] = []
    replaced: list[str] = []

    for removal in plan.removals:
        _apply_remove(client, removal)
        removed.append(removal.blog_name)

    for replacement in plan.replacements:
        # Spec 8.5: destructive for BlogWatcher (its stored articles for this
        # blog are deleted), non-destructive for BlogBrief (our articles and
        # their canonical URLs are untouched, so nothing is reprocessed).
        _logger.warning(
            "replacing source %s: destructive BlogWatcher operation (blog %r and its stored "
            "articles are deleted), non-destructive BlogBrief operation (changed: %s)",
            replacement.add.source.source_id,
            replacement.remove.blog_name,
            ", ".join(replacement.changed_fields),
        )
        _apply_remove(client, replacement.remove)
        _apply_add(client, replacement.add, removed_first=replacement.remove)
        replaced.append(replacement.add.source.source_id)

    for addition in plan.additions:
        _apply_add(client, addition, removed_first=None)
        added.append(addition.source.source_id)

    return SyncResult(
        added=tuple(added),
        removed=tuple(removed),
        replaced=tuple(replaced),
        unchanged=len(plan.unchanged),
    )


def _apply_remove(client: BlogWatcherClient, removal: RemoveAction) -> None:
    _logger.info("removing BlogWatcher blog %r (%s)", removal.blog_name, removal.reason)
    try:
        client.remove(removal.blog_name)
    except BlogWatcherError as exc:
        raise BlogWatcherSyncError(
            f"failed to remove BlogWatcher blog {removal.blog_name!r} "
            f"({removal.reason}): {exc.message}"
        ) from exc


def _apply_add(
    client: BlogWatcherClient, addition: AddAction, *, removed_first: RemoveAction | None
) -> None:
    source = addition.source
    _logger.info("adding BlogWatcher blog %r <%s>", source.name, source.url)
    try:
        client.add(
            source.name,
            source.url,
            feed_url=source.feed_url,
            scrape_selector=source.scrape_selector,
            user_agent=source.user_agent,
        )
    except BlogWatcherError as exc:
        if removed_first is None:
            raise BlogWatcherSyncError(
                f"failed to add BlogWatcher blog {source.name!r} <{source.url}> "
                f"for source {source.source_id!r}: {exc.message}"
            ) from exc

        _logger.error(
            "source %s is now ABSENT from BlogWatcher: %r was removed but re-adding failed",
            source.source_id,
            removed_first.blog_name,
        )
        raise BlogWatcherSyncError(
            f"source {source.source_id!r} is left ABSENT from BlogWatcher: blog "
            f"{removed_first.blog_name!r} was removed and re-adding {source.name!r} "
            f"<{source.url}> failed: {exc.message}. Re-run `blogbrief sync` to repair it.",
            absent_sources=[source.source_id],
        ) from exc


def source_statuses(config: Config, existing: Sequence[BlogWatcherBlog]) -> list[SourceStatus]:
    """Per-source synchronization status for `blogbrief sources` (spec 14.4).

    Built on top of `plan_sync` so the reported status can never disagree
    with what a subsequent `sync` would actually do.
    """
    allowed_schemes = config.network.allowed_schemes
    desired = build_desired_sources(config)
    plan = plan_sync(
        desired=desired,
        existing=existing,
        disabled=disabled_canonical_urls(config),
        allowed_schemes=allowed_schemes,
    )

    missing_ids = {action.source.source_id for action in plan.additions}
    changed_ids = {action.add.source.source_id for action in plan.replacements}

    existing_by_canonical = _index_existing(existing, allowed_schemes=allowed_schemes).by_canonical
    reported_canonicals: set[str] = set()
    statuses: list[SourceStatus] = []

    for source in config.sources:
        canonical = try_canonicalize_url(source.url, allowed_schemes=allowed_schemes)
        blog = existing_by_canonical.get(canonical) if canonical else None
        if canonical is not None:
            reported_canonicals.add(canonical)

        if not source.enabled:
            status = constants.SYNC_STATUS_DISABLED
        elif source.id in missing_ids:
            status = constants.SYNC_STATUS_MISSING
        elif source.id in changed_ids:
            status = constants.SYNC_STATUS_CHANGED
        else:
            status = constants.SYNC_STATUS_SYNCED

        statuses.append(
            SourceStatus(
                source_id=source.id,
                name=source.name,
                enabled=source.enabled,
                url=source.url,
                # Spec 14.4: "configured or discovered feed URL".
                feed_url=source.feed_url or (blog.feed_url if blog else None),
                last_scanned=blog.last_scanned if blog else None,
                status=status,
            )
        )

    # BlogWatcher blogs with no configured counterpart are surfaced rather
    # than hidden: a `sync` would delete them, so the operator should see
    # them first.
    for canonical, blog in existing_by_canonical.items():
        if canonical in reported_canonicals:
            continue
        statuses.append(
            SourceStatus(
                source_id="-",
                name=blog.name,
                enabled=False,
                url=blog.url,
                feed_url=blog.feed_url,
                last_scanned=blog.last_scanned,
                status=constants.SYNC_STATUS_UNMANAGED,
            )
        )

    return statuses
