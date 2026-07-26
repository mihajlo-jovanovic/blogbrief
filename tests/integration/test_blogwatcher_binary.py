"""Integration tests against the actual pinned BlogWatcher binary (spec 21.2:
"Integration tests SHOULD invoke the actual pinned BlogWatcher binary where
practical").

Strictly offline. Only `add`, `remove`, and `blogs` are exercised -- `scan`
is the one command that reaches out to live blogs, so it is never run here.
Every test writes to a scratch database under `tmp_path`.

These skip cleanly when the binary is absent: `deployment/bin/*` is
gitignored, so a fresh clone has none until
`deployment/build_blogwatcher.sh` is run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blogbrief.blogwatcher.client import BlogWatcherClient
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.blogwatcher.schema import validate_blogwatcher_schema
from blogbrief.blogwatcher.sync import (
    DesiredSource,
    execute_plan,
    plan_sync,
)
from blogbrief.config import Source
from blogbrief.errors import BlogWatcherProcessError
from tests.conftest import BLOGWATCHER_BINARY, requires_blogwatcher_binary

pytestmark = requires_blogwatcher_binary

# Reserved TLD (RFC 2606): even if something did try to resolve these, they
# cannot reach a real host.
_ALPHA_URL = "https://alpha.invalid/"
_BETA_URL = "https://beta.invalid/posts/"


@pytest.fixture
def client(tmp_path: Path) -> BlogWatcherClient:
    return BlogWatcherClient(
        BLOGWATCHER_BINARY, tmp_path / "blogwatcher.db", timeout_seconds=30
    )


@pytest.fixture
def repository(tmp_path: Path) -> BlogWatcherRepository:
    return BlogWatcherRepository(tmp_path / "blogwatcher.db")


def _desired(source_id: str, name: str, url: str, **kwargs: object) -> DesiredSource:
    return DesiredSource.from_config(
        Source(id=source_id, name=name, url=url, **kwargs),  # type: ignore[arg-type]
        allowed_schemes=["https", "http"],
    )


def test_add_then_read_back_through_the_repository(
    client: BlogWatcherClient, repository: BlogWatcherRepository
) -> None:
    client.add(
        "Alpha",
        _ALPHA_URL,
        feed_url="https://alpha.invalid/feed.xml",
        scrape_selector="article h2",
        user_agent="BlogBrief/0.1",
    )

    blogs = repository.list_sources()

    assert len(blogs) == 1
    assert blogs[0].name == "Alpha"
    assert blogs[0].url == _ALPHA_URL
    assert blogs[0].feed_url == "https://alpha.invalid/feed.xml"
    assert blogs[0].scrape_selector == "article h2"
    assert blogs[0].user_agent == "BlogBrief/0.1"


def test_add_without_a_feed_url_does_not_populate_one(
    client: BlogWatcherClient, repository: BlogWatcherRepository
) -> None:
    """Confirms the auto-discovery exception in `sync._changed_fields` is
    about *scan* time, not *add* time: `add` stores nothing, so a fresh sync
    of a source without `feed_url` is immediately in sync.
    """
    client.add("Beta", _BETA_URL)

    assert repository.list_sources()[0].feed_url is None


def test_remove_deletes_the_blog(
    client: BlogWatcherClient, repository: BlogWatcherRepository
) -> None:
    client.add("Alpha", _ALPHA_URL)
    client.remove("Alpha")

    assert repository.list_sources() == []


def test_remove_of_an_unknown_blog_raises_a_typed_error(client: BlogWatcherClient) -> None:
    client.add("Alpha", _ALPHA_URL)

    with pytest.raises(BlogWatcherProcessError) as excinfo:
        client.remove("Nonexistent")

    assert "not found" in excinfo.value.message


def test_schema_check_passes_against_a_real_blogwatcher_database(
    client: BlogWatcherClient, tmp_path: Path
) -> None:
    client.add("Alpha", _ALPHA_URL)

    result = validate_blogwatcher_schema(
        tmp_path / "blogwatcher.db",
        application_database_path=tmp_path / "blogbrief.db",
        version_resolver=client.version,
    )

    assert result.initialized is True


def test_version_of_the_pinned_binary_is_reported_verbatim(client: BlogWatcherClient) -> None:
    """The pinned build carries no version ldflags, so it prints `dev`.
    Spec 8.3 only requires naming it, and nothing may parse it as semver.
    """
    assert client.version() == "dev"


def test_full_reconciliation_cycle_against_the_real_binary(
    client: BlogWatcherClient, repository: BlogWatcherRepository
) -> None:
    """Add, then rename (remove-then-add), then remove -- driven end to end
    through `plan_sync`/`execute_plan` (spec 8.4).
    """
    alpha = _desired("alpha", "Alpha", _ALPHA_URL)
    beta = _desired("beta", "Beta", _BETA_URL)

    execute_plan(plan_sync(desired=[alpha, beta], existing=repository.list_sources()), client)
    assert sorted(blog.name for blog in repository.list_sources()) == ["Alpha", "Beta"]

    # A second pass with unchanged configuration must be a no-op.
    second = plan_sync(desired=[alpha, beta], existing=repository.list_sources())
    assert second.is_empty

    renamed = _desired("alpha", "Alpha Renamed", _ALPHA_URL)
    replace_plan = plan_sync(desired=[renamed, beta], existing=repository.list_sources())
    assert len(replace_plan.replacements) == 1
    execute_plan(replace_plan, client)
    assert sorted(blog.name for blog in repository.list_sources()) == ["Alpha Renamed", "Beta"]

    execute_plan(plan_sync(desired=[renamed], existing=repository.list_sources()), client)
    assert [blog.name for blog in repository.list_sources()] == ["Alpha Renamed"]


def test_canonically_equivalent_url_does_not_trigger_a_replacement(
    client: BlogWatcherClient, repository: BlogWatcherRepository
) -> None:
    """The stored URL and the configured URL differ textually but agree after
    canonicalization (spec 10), so nothing must be removed.
    """
    client.add("Alpha", _ALPHA_URL)

    plan = plan_sync(
        desired=[_desired("alpha", "Alpha", "https://ALPHA.invalid:443/?utm_source=nl")],
        existing=repository.list_sources(),
    )

    assert plan.is_empty
