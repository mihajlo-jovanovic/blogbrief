"""The dependency bundle the ingestion stage agents are constructed with.

ADK agents are long-lived objects assembled once (plan §3's `root_agent`),
while a stage's collaborators -- the ingestion adapter, the application
database, the effective configuration -- are chosen by whoever assembles
them. Passing them in through the constructor is what lets tests inject a
fake `IngestionAdapter` and a scratch database instead of shelling out to
the real binary.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from blogbrief.blogwatcher.client import BlogWatcherClient, BlogWatcherIngestion, IngestionAdapter
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.config import Config
from blogbrief.db.engine import create_application_engine


@dataclass(frozen=True)
class IngestionDependencies:
    """Everything the ingestion stages need from the outside world."""

    config: Config
    adapter: IngestionAdapter
    session_factory: Callable[[], Session]

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """A transactional session: commit on success, roll back on error.

        Each stage commits its own work, so a later stage failing cannot
        undo the candidate rows spec 11.5 requires to survive a failed run.
        """
        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def build_ingestion_dependencies(
    config: Config, *, engine: Engine | None = None
) -> IngestionDependencies:
    """Assemble the production dependencies from configuration.

    The caller owns the engine's lifetime (`engine.dispose()`); pass one in
    to share it with the rest of a run, or let this create one.
    """
    application_engine = engine or create_application_engine(config.paths.application_database)
    client = BlogWatcherClient(
        config.paths.blogwatcher_binary,
        config.paths.blogwatcher_database,
        timeout_seconds=config.processing.request_timeout_seconds,
    )
    repository = BlogWatcherRepository(config.paths.blogwatcher_database)
    return IngestionDependencies(
        config=config,
        adapter=BlogWatcherIngestion(client, repository),
        session_factory=sessionmaker(bind=application_engine, expire_on_commit=False),
    )
