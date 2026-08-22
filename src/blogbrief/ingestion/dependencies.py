"""The dependency bundle the ingestion stage agents are constructed with.

ADK agents are long-lived objects assembled once (plan §3's `root_agent`),
while a stage's collaborators -- the ingestion adapter, the application
database, the effective configuration -- are chosen by whoever assembles
them. Passing them in through the constructor is what lets tests inject a
fake `IngestionAdapter` and a scratch database instead of shelling out to
the real binary.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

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

    def dispose_connections(self) -> None:
        """Return every pooled connection to the database, keeping this usable.

        SQLAlchemy pools connections, so a run keeps connections open against
        `blogbrief.db` long after the last session was closed -- for the whole
        command locally, and for the life of the container when deployed. One
        of them holding a lock (an open cursor, an uncommitted transaction) is
        what makes `PRAGMA wal_checkpoint(TRUNCATE)` report BUSY and refuse to
        fold the log in, which on 2026-08-22 cost a run its data (see
        `sub_agents.state_sync`).

        `Engine.dispose()` closes the pool and leaves the engine usable -- the
        next session reconnects -- so this is safe to call mid-process, and
        `PushStateAgent` calls it through `before_checkpoint` immediately before
        it checkpoints. It is deliberately a *bound method of the dependency
        bundle* rather than a closure over an engine: `agent_engines.create`
        deep-copies and cloudpickles the assembled tree, and a bound method of a
        picklable dataclass survives that where a lambda would not.

        Duck-typed over the two factories that exist, and a no-op for anything
        else (a bare `sessionmaker()` in a test, a hand-written fake): failing
        to dispose costs a stale upload, raising here would cost the push.
        """
        factory = self.session_factory
        dispose = getattr(factory, "dispose", None)
        if callable(dispose):  # LazySessionFactory
            dispose()
            return
        # `sessionmaker(bind=engine)`, which is what the CLI's shared engine
        # arrives as. `.kw` is how a sessionmaker exposes what it was
        # configured with; there is no narrower public accessor for its bind.
        bind = getattr(factory, "kw", {}).get("bind")
        if isinstance(bind, Engine):
            bind.dispose()


class LazySessionFactory:
    """A session factory that defers engine creation until first use.

    `agent_engines.create` deep-copies and cloudpickles the whole agent tree
    (observed live on the first M7 deploy, 2026-07-27: `clone()` deep-copies
    the `AdkApp`, and a `sessionmaker` bound to an `Engine` dies there with
    ``TypeError: cannot pickle 'module' object``). A database *path* travels
    fine; a connected engine never will. So the deployed path ships the path
    and builds the engine in the process that will actually use it.

    Copies and pickles deliberately carry only the path: each deserialized
    instance starts unconnected, which is exactly right -- the engine must
    belong to the container the pipeline runs in, not the laptop it was
    packaged on.
    """

    def __init__(self, database_path: str) -> None:
        self._database_path = database_path
        self._lock = threading.Lock()
        self._factory: sessionmaker[Session] | None = None
        self._engine: Engine | None = None

    def __call__(self) -> Session:
        if self._factory is None:
            with self._lock:
                if self._factory is None:
                    engine = create_application_engine(self._database_path)
                    self._engine = engine
                    self._factory = sessionmaker(bind=engine, expire_on_commit=False)
        return self._factory()

    def dispose(self) -> None:
        """Close the pooled connections, keeping the factory usable.

        The engine and the sessionmaker are deliberately kept: `dispose()`
        empties the pool and the next `__call__` reconnects, which is what makes
        this safe in a warm container where the engine outlives the run. An
        unconnected factory has nothing to dispose of.
        """
        with self._lock:
            if self._engine is not None:
                self._engine.dispose()

    def __getstate__(self) -> dict[str, Any]:
        return {"_database_path": self._database_path}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._database_path = state["_database_path"]
        self._lock = threading.Lock()
        self._factory = None
        self._engine = None

    def __deepcopy__(self, memo: dict[int, Any]) -> LazySessionFactory:
        return LazySessionFactory(self._database_path)


def build_ingestion_dependencies(
    config: Config, *, engine: Engine | None = None
) -> IngestionDependencies:
    """Assemble the production dependencies from configuration.

    The caller owns the engine's lifetime (`engine.dispose()`); pass one in
    to share it with the rest of a run. Without one, the session factory is a
    `LazySessionFactory`: no engine exists until the first session is asked
    for, which is what lets `agent_engines.create` deep-copy and pickle the
    assembled agent tree.
    """
    client = BlogWatcherClient(
        config.paths.blogwatcher_binary,
        config.paths.blogwatcher_database,
        timeout_seconds=config.processing.request_timeout_seconds,
    )
    repository = BlogWatcherRepository(config.paths.blogwatcher_database)
    session_factory: Callable[[], Session]
    if engine is not None:
        session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    else:
        session_factory = LazySessionFactory(config.paths.application_database)
    return IngestionDependencies(
        config=config,
        adapter=BlogWatcherIngestion(client, repository),
        session_factory=session_factory,
    )
