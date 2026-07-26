"""Shared test fixtures for the BlogBrief suite.

The BlogWatcher helpers here seed scratch databases from
`tests/fixtures/blogwatcher_schema.sql`, which is the pinned binary's real
schema. That keeps the unit tests honest about the external schema (spec
8.3) while remaining runnable on a machine that does not have the
platform-specific binary -- `deployment/bin/*` is gitignored, so a fresh
clone has none.
"""

from __future__ import annotations

import os
import platform
import sqlite3
import stat
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from blogbrief.config import Config
from blogbrief.db.engine import create_application_engine
from blogbrief.db.migrations import upgrade_to_head

FIXTURES_DIR = Path(__file__).parent / "fixtures"
BLOGWATCHER_SCHEMA_SQL = FIXTURES_DIR / "blogwatcher_schema.sql"
CONTENT_FIXTURES_DIR = FIXTURES_DIR / "content"

REPO_ROOT = Path(__file__).resolve().parents[1]

# The pinned binary for this platform, when it has been built. Tests that
# need the real executable skip cleanly when it is absent.
_BINARY_NAMES = {
    ("darwin", "arm64"): "blogwatcher-darwin-arm64",
    ("linux", "x86_64"): "blogwatcher-linux-amd64",
}


def _platform_binary() -> Path | None:
    name = _BINARY_NAMES.get((sys.platform, platform.machine()))
    if name is None:
        return None
    candidate = REPO_ROOT / "deployment" / "bin" / name
    return candidate if candidate.is_file() and os.access(candidate, os.X_OK) else None


BLOGWATCHER_BINARY = _platform_binary()

requires_blogwatcher_binary = pytest.mark.skipif(
    BLOGWATCHER_BINARY is None,
    reason="pinned BlogWatcher binary not built (see deployment/build_blogwatcher.sh)",
)


def create_blogwatcher_database(
    path: Path,
    *,
    blogs: Sequence[dict] = (),
    articles: Sequence[dict] = (),
) -> Path:
    """Create a BlogWatcher-shaped database seeded with `blogs`/`articles`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.executescript(BLOGWATCHER_SCHEMA_SQL.read_text(encoding="utf-8"))
        for blog in blogs:
            connection.execute(
                "INSERT INTO blogs (id, name, url, feed_url, scrape_selector, user_agent, "
                "last_scanned) VALUES (:id, :name, :url, :feed_url, :scrape_selector, "
                ":user_agent, :last_scanned)",
                {
                    "feed_url": None,
                    "scrape_selector": None,
                    "user_agent": None,
                    "last_scanned": None,
                    **blog,
                },
            )
        for article in articles:
            connection.execute(
                "INSERT INTO articles (id, blog_id, title, url, published_date, "
                "discovered_date, is_read) VALUES (:id, :blog_id, :title, :url, "
                ":published_date, :discovered_date, :is_read)",
                {
                    "published_date": None,
                    "discovered_date": None,
                    "is_read": 0,
                    **article,
                },
            )
        connection.commit()
    finally:
        connection.close()
    return path


@pytest.fixture
def blogwatcher_db_factory(tmp_path: Path) -> Callable[..., Path]:
    """Factory for scratch BlogWatcher databases under `tmp_path`."""

    def factory(
        name: str = "blogwatcher.db",
        *,
        blogs: Sequence[dict] = (),
        articles: Sequence[dict] = (),
    ) -> Path:
        return create_blogwatcher_database(tmp_path / name, blogs=blogs, articles=articles)

    return factory


@pytest.fixture
def fake_binary_factory(tmp_path: Path) -> Callable[[str], Path]:
    """Factory for throwaway executables standing in for the BlogWatcher binary.

    Used by the client tests so process handling (timeouts, nonzero exits,
    the `BLOGWATCHER_DB` environment variable, argv passed without a shell)
    can be exercised deterministically and offline.
    """

    def factory(body: str, name: str = "fake-blogwatcher") -> Path:
        script = tmp_path / name
        script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return script

    return factory


def make_config(tmp_path: Path, **overrides: Any) -> Config:
    """Build a validated `Config` pointing at scratch paths under `tmp_path`.

    Used by the ingestion tests (M3 onward), which need a real `Config`
    object but not a YAML file on disk.
    """
    data: dict[str, Any] = {
        "version": 1,
        "sources": [],
        "paths": {
            "blogwatcher_binary": "blogwatcher",
            "blogwatcher_database": str(tmp_path / "blogwatcher.db"),
            "application_database": str(tmp_path / "blogbrief.db"),
            "reports_directory": str(tmp_path / "reports"),
            "lock_file": str(tmp_path / "blogbrief.lock"),
        },
    }
    data.update(overrides)
    return Config.model_validate(data)


# ---------------------------------------------------------------------------
# Content-pipeline helpers (M4).
#
# The whole content suite is offline by construction: HTTP goes through an
# `httpx.MockTransport` and every hostname is resolved by `fake_resolver`, so no
# test performs a DNS query, let alone a request.
# ---------------------------------------------------------------------------

# A globally-routable address used purely as "something the SSRF guard must
# accept". RFC 5737's TEST-NET ranges would be the obvious choice, but Python's
# `ipaddress` classifies 192.0.2.0/24, 198.51.100.0/24, and 203.0.113.0/24 as
# `is_private`, so the guard rejects them -- correctly. Nothing ever connects to
# this address: every test's HTTP goes through an `httpx.MockTransport`.
PUBLIC_TEST_ADDRESS = "93.184.216.34"


def content_fixture(name: str) -> bytes:
    """Read one of `tests/fixtures/content/`'s HTML or feed files."""
    return (CONTENT_FIXTURES_DIR / name).read_bytes()


def fake_resolver(
    mapping: dict[str, Sequence[str]] | None = None,
    *,
    default: Sequence[str] | None = (PUBLIC_TEST_ADDRESS,),
) -> Callable[[str], Sequence[str]]:
    """Build a `content.urlguard.Resolver` backed by a dictionary.

    `default=None` makes an unmapped host raise `DnsResolutionError`, which is
    how the "hostname does not resolve" path is exercised.
    """
    table = dict(mapping or {})

    def resolve(host: str) -> Sequence[str]:
        if host in table:
            return table[host]
        if default is None:
            from blogbrief.errors import DnsResolutionError

            raise DnsResolutionError(f"no fake resolver entry for {host!r}")
        return default

    return resolve


def make_fetcher(
    handler: Callable[[Any], Any],
    *,
    policy: Any = None,
    resolver: Callable[[str], Sequence[str]] | None = None,
    sleeps: list[float] | None = None,
) -> Any:
    """An `ArticleFetcher` wired to a `MockTransport` and a fake resolver.

    `sleeps`, when given, collects the backoff delays instead of waiting for
    them, so the retry schedule can be asserted without slowing the suite.
    """
    import httpx

    from blogbrief.content.fetcher import ArticleFetcher, FetchPolicy

    def sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)

    return ArticleFetcher(
        policy=policy or FetchPolicy(retry_count=0, retry_backoff_seconds=0.0),
        transport=httpx.MockTransport(handler),
        resolver=resolver or fake_resolver(),
        sleep=sleep,
    )


@pytest.fixture
def application_engine(tmp_path: Path) -> Iterator[Engine]:
    """A migrated, empty BlogBrief application database under `tmp_path`.

    Goes through Alembic rather than `Base.metadata.create_all` so the tests
    exercise the same schema path a real run does (spec 11.1 step 6).
    """
    database_path = tmp_path / "blogbrief.db"
    upgrade_to_head(database_path)
    engine = create_application_engine(database_path)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def session_factory(application_engine: Engine) -> Callable[[], Session]:
    return sessionmaker(bind=application_engine, expire_on_commit=False)


@pytest.fixture(autouse=True)
def _isolate_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's own `BLOGBRIEF_CONFIG`/`BLOGBRIEF_DATABASE_PATH`
    out of the tests (spec 7.1's env-var precedence tier)."""
    monkeypatch.delenv("BLOGBRIEF_CONFIG", raising=False)
    monkeypatch.delenv("BLOGBRIEF_DATABASE_PATH", raising=False)
