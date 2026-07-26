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
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
BLOGWATCHER_SCHEMA_SQL = FIXTURES_DIR / "blogwatcher_schema.sql"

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


@pytest.fixture(autouse=True)
def _isolate_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's own `BLOGBRIEF_CONFIG`/`BLOGBRIEF_DATABASE_PATH`
    out of the tests (spec 7.1's env-var precedence tier)."""
    monkeypatch.delenv("BLOGBRIEF_CONFIG", raising=False)
    monkeypatch.delenv("BLOGBRIEF_DATABASE_PATH", raising=False)
