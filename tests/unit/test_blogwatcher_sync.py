"""Unit tests for `blogbrief.blogwatcher.sync` (spec sections 8.4 and 8.5).

`plan_sync` is pure, so the diff rules are tested directly against plain
data. `execute_plan` is tested against a recording stub client -- including
spec 8.5's partial-failure path, where an add fails after its remove has
already succeeded and the source is left absent from BlogWatcher.
"""

from __future__ import annotations

import pytest

from blogbrief.blogwatcher.repository import BlogWatcherBlog
from blogbrief.blogwatcher.sync import (
    REASON_ABSENT_FROM_CONFIG,
    REASON_DISABLED,
    DesiredSource,
    build_desired_sources,
    disabled_canonical_urls,
    execute_plan,
    plan_sync,
    source_config_hash,
    source_statuses,
)
from blogbrief.config import Config, Source
from blogbrief.errors import BlogWatcherProcessError, BlogWatcherSyncError


def _desired(
    source_id: str = "alpha",
    *,
    name: str = "Alpha",
    url: str = "https://alpha.example/",
    feed_url: str | None = None,
    scrape_selector: str | None = None,
    user_agent: str | None = None,
) -> DesiredSource:
    return DesiredSource.from_config(
        Source(
            id=source_id,
            name=name,
            url=url,
            feed_url=feed_url,
            scrape_selector=scrape_selector,
            user_agent=user_agent,
        ),
        allowed_schemes=["https", "http"],
    )


def _blog(
    blog_id: int = 1,
    *,
    name: str = "Alpha",
    url: str = "https://alpha.example/",
    feed_url: str | None = None,
    scrape_selector: str | None = None,
    user_agent: str | None = None,
    last_scanned: str | None = None,
) -> BlogWatcherBlog:
    return BlogWatcherBlog(
        id=blog_id,
        name=name,
        url=url,
        feed_url=feed_url,
        scrape_selector=scrape_selector,
        user_agent=user_agent,
        last_scanned=last_scanned,
    )


class _StubClient:
    """Records calls; optionally fails a specific `add`."""

    def __init__(self, *, fail_add_for: str | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._fail_add_for = fail_add_for

    def add(self, name: str, url: str, **_: object) -> None:
        self.calls.append(("add", name))
        if self._fail_add_for == name:
            raise BlogWatcherProcessError(f"simulated add failure for {name!r}")

    def remove(self, name: str) -> None:
        self.calls.append(("remove", name))


# --- planning (spec 8.4) --------------------------------------------------


def test_plans_addition_for_source_missing_from_blogwatcher() -> None:
    plan = plan_sync(desired=[_desired()], existing=[])

    assert [action.source.source_id for action in plan.additions] == ["alpha"]
    assert plan.removals == ()
    assert plan.replacements == ()


def test_plans_removal_for_blog_absent_from_configuration() -> None:
    plan = plan_sync(desired=[], existing=[_blog(name="Stale")])

    assert [action.blog_name for action in plan.removals] == ["Stale"]
    assert plan.removals[0].reason == REASON_ABSENT_FROM_CONFIG


def test_plans_removal_for_disabled_source_with_its_own_reason() -> None:
    plan = plan_sync(
        desired=[],
        existing=[_blog()],
        disabled={"https://alpha.example/"},
    )

    assert plan.removals[0].reason == REASON_DISABLED


def test_plans_no_change_when_everything_matches() -> None:
    plan = plan_sync(desired=[_desired()], existing=[_blog()])

    assert plan.is_empty
    assert plan.unchanged == ("alpha",)


def test_matches_by_canonical_url_not_by_literal_string() -> None:
    """Spec 8.4 step 3 compares canonical URLs, so cosmetic differences must
    not schedule a destructive remove/add pair.
    """
    plan = plan_sync(
        desired=[_desired(url="https://Alpha.example:443/?utm_source=x")],
        existing=[_blog(url="https://alpha.example/")],
    )

    assert plan.is_empty


@pytest.mark.parametrize(
    ("desired_kwargs", "blog_kwargs", "expected_field"),
    [
        ({"name": "Alpha Renamed"}, {}, "name"),
        ({"feed_url": "https://alpha.example/feed.xml"}, {"feed_url": None}, "feed_url"),
        (
            {"feed_url": "https://alpha.example/atom.xml"},
            {"feed_url": "https://alpha.example/rss.xml"},
            "feed_url",
        ),
        ({"scrape_selector": "article h2"}, {}, "scrape_selector"),
        ({}, {"scrape_selector": "stale-selector"}, "scrape_selector"),
        ({"user_agent": "BlogBrief/0.1"}, {}, "user_agent"),
        ({}, {"user_agent": "stale-agent"}, "user_agent"),
    ],
)
def test_plans_replacement_for_each_changed_setting(
    desired_kwargs: dict, blog_kwargs: dict, expected_field: str
) -> None:
    plan = plan_sync(desired=[_desired(**desired_kwargs)], existing=[_blog(**blog_kwargs)])

    assert len(plan.replacements) == 1
    assert expected_field in plan.replacements[0].changed_fields


def test_replacement_is_a_remove_then_add_of_the_same_source() -> None:
    plan = plan_sync(desired=[_desired(name="Alpha Renamed")], existing=[_blog(name="Alpha")])

    replacement = plan.replacements[0]
    assert replacement.remove.blog_name == "Alpha"
    assert replacement.add.source.name == "Alpha Renamed"


def test_discovered_feed_url_is_not_treated_as_drift() -> None:
    """BlogWatcher writes an auto-discovered feed URL back into its own
    `blogs.feed_url`. A YAML source that simply omits `feed_url` must not be
    replaced on every sync because of it.
    """
    plan = plan_sync(
        desired=[_desired(feed_url=None)],
        existing=[_blog(feed_url="https://alpha.example/discovered.xml")],
    )

    assert plan.is_empty


def test_equivalent_feed_urls_are_not_treated_as_drift() -> None:
    plan = plan_sync(
        desired=[_desired(feed_url="https://Alpha.example/feed.xml")],
        existing=[_blog(feed_url="https://alpha.example/feed.xml")],
    )

    assert plan.is_empty


def test_blog_with_uncanonicalizable_url_is_removed() -> None:
    plan = plan_sync(desired=[], existing=[_blog(name="Odd", url="ftp://alpha.example/")])

    assert [action.blog_name for action in plan.removals] == ["Odd"]


def test_duplicate_blogs_after_canonicalization_are_pruned() -> None:
    plan = plan_sync(
        desired=[_desired()],
        existing=[_blog(1, name="Alpha"), _blog(2, name="Alpha Dupe", url="https://alpha.example")],
    )

    assert plan.unchanged == ("alpha",)
    assert [action.blog_name for action in plan.removals] == ["Alpha Dupe"]


def test_plan_mixes_additions_removals_and_replacements() -> None:
    plan = plan_sync(
        desired=[
            _desired("alpha", name="Alpha Renamed"),
            _desired("beta", name="Beta", url="https://beta.example/"),
        ],
        existing=[_blog(1, name="Alpha"), _blog(3, name="Gone", url="https://gone.example/")],
    )

    assert [a.source.source_id for a in plan.additions] == ["beta"]
    assert [r.blog_name for r in plan.removals] == ["Gone"]
    assert [r.add.source.source_id for r in plan.replacements] == ["alpha"]


# --- execution (spec 8.5) -------------------------------------------------


def test_execute_plan_is_sequential_removals_then_replacements_then_additions() -> None:
    plan = plan_sync(
        desired=[
            _desired("alpha", name="Alpha Renamed"),
            _desired("beta", name="Beta", url="https://beta.example/"),
        ],
        existing=[_blog(1, name="Alpha"), _blog(3, name="Gone", url="https://gone.example/")],
    )
    client = _StubClient()

    result = execute_plan(plan, client)

    assert client.calls == [
        ("remove", "Gone"),
        ("remove", "Alpha"),
        ("add", "Alpha Renamed"),
        ("add", "Beta"),
    ]
    assert result.added == ("beta",)
    assert result.removed == ("Gone",)
    assert result.replaced == ("alpha",)


def test_execute_plan_no_ops_cleanly() -> None:
    client = _StubClient()

    result = execute_plan(plan_sync(desired=[_desired()], existing=[_blog()]), client)

    assert client.calls == []
    assert result.unchanged == 1


def test_add_failure_after_remove_fails_sync_and_names_the_absent_source() -> None:
    """Spec 8.5: sync MUST fail and clearly identify the source left absent."""
    plan = plan_sync(desired=[_desired(name="Alpha Renamed")], existing=[_blog(name="Alpha")])
    client = _StubClient(fail_add_for="Alpha Renamed")

    with pytest.raises(BlogWatcherSyncError) as excinfo:
        execute_plan(plan, client)

    error = excinfo.value
    assert error.absent_sources == ["alpha"]
    assert "ABSENT" in error.message
    assert "alpha" in error.message
    assert client.calls == [("remove", "Alpha"), ("add", "Alpha Renamed")]


def test_next_sync_repairs_a_source_left_absent() -> None:
    """Spec 8.5: the next `sync` MUST be able to repair the missing source."""
    desired = _desired(name="Alpha Renamed")
    failed_plan = plan_sync(desired=[desired], existing=[_blog(name="Alpha")])
    failing_client = _StubClient(fail_add_for="Alpha Renamed")
    with pytest.raises(BlogWatcherSyncError):
        execute_plan(failed_plan, failing_client)

    # BlogWatcher now has no blog for this source at all, which is exactly
    # the state the next run observes.
    repair_plan = plan_sync(desired=[desired], existing=[])
    repair_client = _StubClient()
    result = execute_plan(repair_plan, repair_client)

    assert [a.source.source_id for a in repair_plan.additions] == ["alpha"]
    assert repair_plan.replacements == ()
    assert repair_client.calls == [("add", "Alpha Renamed")]
    assert result.added == ("alpha",)


def test_plain_add_failure_reports_no_absent_source() -> None:
    plan = plan_sync(desired=[_desired()], existing=[])
    client = _StubClient(fail_add_for="Alpha")

    with pytest.raises(BlogWatcherSyncError) as excinfo:
        execute_plan(plan, client)

    assert excinfo.value.absent_sources == []


# --- config-derived helpers ----------------------------------------------


def _config(**overrides: object) -> Config:
    payload: dict = {
        "version": 1,
        "sources": [
            {"id": "alpha", "name": "Alpha", "url": "https://alpha.example/"},
            {"id": "gamma", "name": "Gamma", "url": "https://gamma.example/", "enabled": False},
        ],
    }
    payload.update(overrides)
    return Config.model_validate(payload)


def test_build_desired_sources_excludes_disabled() -> None:
    assert [s.source_id for s in build_desired_sources(_config())] == ["alpha"]


def test_disabled_canonical_urls_lists_only_disabled_sources() -> None:
    assert disabled_canonical_urls(_config()) == {"https://gamma.example/"}


def test_source_config_hash_is_stable_and_setting_sensitive() -> None:
    source = Source(id="alpha", name="Alpha", url="https://alpha.example/")
    renamed = Source(id="alpha", name="Alpha Renamed", url="https://alpha.example/")

    assert source_config_hash(source, "https://alpha.example/") == source_config_hash(
        source, "https://alpha.example/"
    )
    assert source_config_hash(source, "https://alpha.example/") != source_config_hash(
        renamed, "https://alpha.example/"
    )


def test_source_statuses_reports_each_state() -> None:
    statuses = source_statuses(
        _config(),
        [_blog(name="Alpha"), _blog(9, name="Unknown", url="https://stranger.example/")],
    )
    by_id = {status.source_id: status for status in statuses}

    assert by_id["alpha"].status == "synced"
    assert by_id["gamma"].status == "disabled"
    assert [s.status for s in statuses if s.source_id == "-"] == ["unmanaged"]


def test_source_statuses_marks_missing_and_changed() -> None:
    statuses = source_statuses(_config(), [_blog(name="Alpha Stale Name")])
    by_id = {status.source_id: status for status in statuses}

    assert by_id["alpha"].status == "changed"

    statuses = source_statuses(_config(), [])
    by_id = {status.source_id: status for status in statuses}

    assert by_id["alpha"].status == "missing"


def test_source_statuses_reports_discovered_feed_url_and_last_scan() -> None:
    statuses = source_statuses(
        _config(),
        [_blog(name="Alpha", feed_url="https://alpha.example/rss", last_scanned="2026-07-25")],
    )
    alpha = next(status for status in statuses if status.source_id == "alpha")

    assert alpha.feed_url == "https://alpha.example/rss"
    assert alpha.last_scanned == "2026-07-25"
