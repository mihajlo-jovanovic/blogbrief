"""BlogBrief command-line interface (spec section 14).

All four commands are implemented: `validate`, `sync`, `sources`, and -- since
M6 -- `run`, which drives plan §3's assembled `root_agent` locally and writes
`reports/YYYY-MM-DD.md`.

`run` owns spec 11.1's preconditions, in the spec's order with one unavoidable
inversion: the configuration has to be read before the lock can be taken,
because `paths.lock_file` is *in* the configuration. Everything else follows --
lock, environment check, BlogWatcher availability and schema, migrations, then
the `runs` row whose id is seeded into the ADK session as its initial state.

Exception handling: command functions let `BlogBriefError` propagate rather
than catching it themselves. The single top-level handler lives in
`_ExceptionHandlingGroup.invoke` below (the Typer app's underlying Click
group), which maps any such error to its `exit_code` (spec 14.5). It has to
live at the Click-group level rather than around a top-level `main()`
wrapper: Click's own `BaseCommand.main()` only catches its own
`ClickException`/`Abort`, but re-raising as `SystemExit` from *inside*
`invoke()` (rather than letting other exception types propagate past it)
means the mapping applies uniformly whether the app is run as the installed
console script, via `python -m blogbrief`, or through Typer's `CliRunner` in
tests -- there is exactly one place that translates `BlogBriefError` to a
process exit code.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import click
import typer
from filelock import FileLock, Timeout
from google.adk.agents import BaseAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types
from sqlalchemy import Engine
from sqlalchemy.orm import Session
from typer.core import TyperGroup

from blogbrief import constants
from blogbrief.agent import build_root_agent
from blogbrief.blogwatcher.client import BlogWatcherClient
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.blogwatcher.schema import validate_blogwatcher_schema
from blogbrief.blogwatcher.sync import (
    SyncPlan,
    SyncResult,
    build_desired_sources,
    disabled_canonical_urls,
    execute_plan,
    plan_sync,
    source_statuses,
)
from blogbrief.config import (
    Config,
    get_unresolved_llm_placeholders,
    load_config,
    resolve_config_path,
)
from blogbrief.db.engine import create_application_engine
from blogbrief.db.migrations import upgrade_to_head
from blogbrief.db.repositories import SourceUpsertResult, upsert_sources
from blogbrief.errors import (
    BlogBriefError,
    ConfigurationError,
    ConfigValidationError,
    LLMConfigurationError,
    LockHeldError,
)
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion.dependencies import IngestionDependencies, build_ingestion_dependencies
from blogbrief.ingestion.discovery import discover_candidates
from blogbrief.logging_config import configure_logging, get_logger, set_run_id
from blogbrief.sub_agents import state_keys


class _ExceptionHandlingGroup(TyperGroup):
    """Translates any escaping `BlogBriefError` into its mapped exit code
    (spec 14.5), printing `ConfigValidationError`'s full error list.
    """

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except ConfigValidationError as exc:
            count = len(exc.errors)
            click.echo(
                f"Configuration invalid: {count} error{'' if count == 1 else 's'} found.",
                err=True,
            )
            for error in exc.errors:
                click.echo(f"  - {error}", err=True)
            raise SystemExit(exc.exit_code) from None
        except BlogBriefError as exc:
            get_logger("cli").error("%s: %s", exc.error_code, exc.message)
            click.echo(f"Error: {exc.message}", err=True)
            raise SystemExit(exc.exit_code) from None


app = typer.Typer(
    name="blogbrief",
    help="Generate a concise daily Markdown briefing from configured blog sources.",
    add_completion=False,
    cls=_ExceptionHandlingGroup,
)

_logger = get_logger("cli")

_CONFIG_OPTION = typer.Option(
    None,
    "--config",
    help="Path to the BlogBrief YAML configuration file "
    f"(default: {constants.CONFIG_PATH_ENV_VAR} env var, else {constants.DEFAULT_CONFIG_PATH}).",
)
_VERBOSE_OPTION = typer.Option(
    False,
    "--verbose",
    help="Include additional diagnostics in log output.",
)


def _make_client(loaded: Config) -> BlogWatcherClient:
    """Build the subprocess client. Binary resolution stays lazy, so a
    `--dry-run` never requires the executable to be installed.
    """
    return BlogWatcherClient(
        loaded.paths.blogwatcher_binary,
        loaded.paths.blogwatcher_database,
        timeout_seconds=loaded.processing.request_timeout_seconds,
    )


def _open_blogwatcher_repository(loaded: Config) -> BlogWatcherRepository:
    """Validate the BlogWatcher schema (spec 8.3), then return a read-only
    repository over it.
    """
    client = _make_client(loaded)
    validate_blogwatcher_schema(
        loaded.paths.blogwatcher_database,
        application_database_path=loaded.paths.application_database,
        version_resolver=client.version,
    )
    return BlogWatcherRepository(loaded.paths.blogwatcher_database)


@app.command()
def validate(
    config: str | None = _CONFIG_OPTION,
    verbose: bool = _VERBOSE_OPTION,
) -> None:
    """Validate the YAML configuration and environment substitution (spec 14.1).

    Prints all collected validation errors together and exits 0 only when
    the configuration is fully valid.
    """
    configure_logging(verbose=verbose)
    path = resolve_config_path(config)
    _logger.info("validating configuration: %s", path)

    loaded = load_config(path)  # raises ConfigValidationError; handled at the top level

    typer.echo(f"Configuration valid: {path}")
    unresolved = get_unresolved_llm_placeholders(loaded)
    if unresolved:
        typer.echo(
            "Warning: the following LLM model fields still hold unresolved "
            f"environment-variable placeholders: {', '.join(unresolved)}. "
            "This is fine for `validate` but `run` will fail until they are set."
        )
    raise typer.Exit(code=constants.EXIT_SUCCESS)


@app.command()
def sync(
    config: str | None = _CONFIG_OPTION,
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the reconciliation plan only."),
    verbose: bool = _VERBOSE_OPTION,
) -> None:
    """Reconcile YAML sources into BlogWatcher and the `sources` table (spec 14.2)."""
    configure_logging(verbose=verbose)
    path = resolve_config_path(config)
    loaded = load_config(path)
    _logger.info("synchronizing sources from %s (dry_run=%s)", path, dry_run)

    repository = _open_blogwatcher_repository(loaded)
    plan = plan_sync(
        desired=build_desired_sources(loaded),
        existing=repository.list_sources(),
        disabled=disabled_canonical_urls(loaded),
        allowed_schemes=loaded.network.allowed_schemes,
    )

    if dry_run:
        # Spec 8.4: printing the plan must not change BlogWatcher state --
        # so nothing below this point runs, including the application
        # database migration and `sources` upsert.
        typer.echo("Dry run: no BlogWatcher or BlogBrief state was changed.")
        _echo_plan(plan)
        raise typer.Exit(code=constants.EXIT_SUCCESS)

    upgrade_to_head(loaded.paths.application_database)
    engine = create_application_engine(loaded.paths.application_database)
    try:
        upsert, result = _reconcile_sources(loaded, plan, engine=engine)
    finally:
        engine.dispose()

    _echo_plan(plan)
    _echo_sync_result(upsert, result)
    raise typer.Exit(code=constants.EXIT_SUCCESS)


def _reconcile_sources(
    loaded: Config, plan: SyncPlan, *, engine: Engine
) -> tuple[SourceUpsertResult, SyncResult]:
    """Spec 11.2's synchronization, shared by `sync` and `run`.

    The order is the spec's: the application `sources` table first, then
    BlogWatcher reconciliation. Both `sync` and `run` need exactly this, and
    `run` must abort before its scan if it fails -- which it does by letting the
    error propagate.
    """
    with Session(engine) as session:
        upsert = upsert_sources(session, loaded)
        session.commit()
    result = execute_plan(plan, _make_client(loaded))
    return upsert, result


def _echo_sync_result(upsert: SourceUpsertResult, result: SyncResult) -> None:
    typer.echo(
        f"BlogWatcher: {len(result.added)} added, {len(result.removed)} removed, "
        f"{len(result.replaced)} replaced, {result.unchanged} unchanged."
    )
    typer.echo(
        f"BlogBrief sources table: {upsert.inserted} inserted, {upsert.updated} updated, "
        f"{upsert.retired} retired."
    )


def _echo_plan(plan: SyncPlan) -> None:
    """Print planned additions, removals, and replacements (spec 14.2)."""
    if plan.is_empty:
        typer.echo(f"Plan: no changes ({len(plan.unchanged)} source(s) already in sync).")
        return

    typer.echo(
        f"Plan: {len(plan.additions)} addition(s), {len(plan.removals)} removal(s), "
        f"{len(plan.replacements)} replacement(s), {len(plan.unchanged)} unchanged."
    )
    for line in plan.describe():
        typer.echo(f"  {line}")


@app.command()
def run(
    config: str | None = _CONFIG_OPTION,
    since: str | None = typer.Option(None, "--since", help="Restrict candidates (YYYY-MM-DD)."),
    force: bool = typer.Option(False, "--force", help="Allow reprocessing known articles."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan only; no LLM calls or writes."),
    verbose: bool = _VERBOSE_OPTION,
) -> None:
    """Run the end-to-end pipeline and write the daily report (spec 14.3)."""
    configure_logging(verbose=verbose)
    path = resolve_config_path(config)

    # Spec 11.1 step 2. It comes before step 1 for one reason: the lock's own
    # path is a configuration value.
    loaded = load_config(path)
    since_date = _parse_since(since)
    if not dry_run:
        _require_llm_models(loaded)  # step 3

    with _run_lock(loaded):  # step 1
        if not dry_run:
            # Step 4. Resolving the binary is lazy everywhere else -- a
            # `--dry-run` and a `sync --dry-run` must work without it -- so a
            # real run asks for it explicitly rather than discovering it is
            # missing three stages in, after a `runs` row already exists.
            _logger.info("using BlogWatcher binary %s", _make_client(loaded).binary_path)
        repository = _open_blogwatcher_repository(loaded)  # step 5
        upgrade_to_head(loaded.paths.application_database)  # step 6
        engine = create_application_engine(loaded.paths.application_database)
        try:
            plan = plan_sync(
                desired=build_desired_sources(loaded),
                existing=repository.list_sources(),
                disabled=disabled_canonical_urls(loaded),
                allowed_schemes=loaded.network.allowed_schemes,
            )
            if dry_run:
                _dry_run(loaded, plan, engine=engine, since=since_date, force=force)
            else:
                _execute_run(loaded, plan, engine=engine, since=since_date, force=force)
        finally:
            engine.dispose()

    raise typer.Exit(code=constants.EXIT_SUCCESS)


def _execute_run(
    loaded: Config,
    plan: SyncPlan,
    *,
    engine: Engine,
    since: date | None,
    force: bool,
) -> None:
    """Create the run, synchronize sources, drive the pipeline, print the summary.

    The `runs` row is created here rather than by any stage: spec 11.1 step 7
    makes it a precondition, and every stage reads its id out of session state
    (`sub_agents.base.IngestionStageAgent._activate_run`). Seeding it as the ADK
    session's *initial* state is what connects the two.
    """
    with Session(engine) as session:
        record = run_records.start_run(
            session, config_hash=run_records.effective_config_hash(loaded)
        )
        run_id = record.id
        session.commit()
    set_run_id(run_id)

    try:
        # Spec 11.2, which must complete before the scan.
        upsert, result = _reconcile_sources(loaded, plan, engine=engine)
        _echo_sync_result(upsert, result)

        deps = build_ingestion_dependencies(loaded, engine=engine)
        agent = _build_pipeline(deps, force=force, since=since)
        state = _drive_pipeline(
            agent,
            initial_state={
                state_keys.RUN_ID: run_id,
                state_keys.FORCE: force,
                state_keys.SINCE: since.isoformat() if since else None,
            },
            session_id=run_id,
        )
    except BaseException as exc:
        # Every stage marks its own failure, but an error raised between them
        # (or by the runner itself) would otherwise leave a `running` row
        # behind forever, and spec 11.4's "first successful run" query reads
        # that table. Best-effort, and never masks the original error.
        _fail_unfinished_run(engine, run_id, exc)
        raise

    _echo_run_summary(state)


def _build_pipeline(
    deps: IngestionDependencies, *, force: bool, since: date | None
) -> BaseAgent:
    """The one seam the CLI tests substitute.

    Assembling the pipeline is a single call (`agent.build_root_agent`); giving
    it a name here means an offline test can drive the *whole* command --
    preconditions, lock, run record, output -- with a `FakeLlm` and a mocked
    HTTP transport injected, without the command itself growing test-only
    parameters.
    """
    return build_root_agent(deps=deps, force=force, since=since)


def _drive_pipeline(
    agent: BaseAgent, *, initial_state: dict[str, Any], session_id: str
) -> dict[str, Any]:
    """Run the pipeline once through an ADK `Runner` and return final state."""
    return asyncio.run(
        _drive_pipeline_async(agent, initial_state=initial_state, session_id=session_id)
    )


async def _drive_pipeline_async(
    agent: BaseAgent, *, initial_state: dict[str, Any], session_id: str
) -> dict[str, Any]:
    """One session per pipeline run (plan §2's "Sessions/Memory" decision).

    `InMemorySessionService` is deliberate: a daily batch has nothing to
    remember between runs that is not already in SQLite, and every stage's
    durable output is a database row.
    """
    session_service = InMemorySessionService()
    runner = Runner(
        app_name=constants.ADK_APP_NAME,
        agent=agent,
        session_service=session_service,
    )
    await session_service.create_session(
        app_name=constants.ADK_APP_NAME,
        user_id=constants.ADK_USER_ID,
        session_id=session_id,
        state=initial_state,
    )
    message = genai_types.Content(
        role="user", parts=[genai_types.Part(text="Produce today's briefing.")]
    )
    async for _event in runner.run_async(
        user_id=constants.ADK_USER_ID, session_id=session_id, new_message=message
    ):
        pass

    session = await session_service.get_session(
        app_name=constants.ADK_APP_NAME,
        user_id=constants.ADK_USER_ID,
        session_id=session_id,
    )
    return dict(session.state) if session is not None else {}


def _dry_run(
    loaded: Config,
    plan: SyncPlan,
    *,
    engine: Engine,
    since: date | None,
    force: bool,
) -> None:
    """Spec 14.3's `--dry-run`: "validate, show source reconciliation plan, and
    show candidate count without LLM calls, page fetching, state mutation, or
    report writing".

    Discovery reads two things a dry run has not written: the `sources` table
    (spec 11.2's upsert) and a `runs` row (to answer "did an earlier run ever
    succeed?"). Both are created inside a transaction that is then **rolled
    back**, so the count is the one a real run would get and nothing survives
    the command -- which is what "without state mutation" has to mean if the
    number is to be worth printing. There is no scan either, so the count is
    against what BlogWatcher already knows.
    """
    typer.echo("Dry run: no BlogWatcher or BlogBrief state was changed.")
    _echo_plan(plan)

    deps = build_ingestion_dependencies(loaded, engine=engine)
    articles = deps.adapter.list_articles()

    with Session(engine) as session:
        try:
            upsert_sources(session, loaded)
            record = run_records.start_run(
                session,
                config_hash=run_records.effective_config_hash(loaded),
                trigger=constants.RUN_TRIGGER_MANUAL,
            )
            outcome = discover_candidates(
                session,
                articles,
                config=loaded,
                run=record,
                force=force,
                since=since,
            )
        finally:
            session.rollback()

    typer.echo(f"BlogWatcher articles available: {len(articles)}")
    typer.echo(f"Candidates: {outcome.candidate_count}")
    if outcome.skipped:
        for reason, count in sorted(outcome.skipped.items()):
            typer.echo(f"  skipped {reason}: {count}")


def _echo_run_summary(state: dict[str, Any]) -> None:
    """Spec 14.3's "normal successful output"."""
    report = state.get(state_keys.REPORT)
    if not isinstance(report, dict):
        typer.echo("Run finished, but no report summary was recorded.", err=True)
        return

    typer.echo(f"Report written: {report.get('path', '-')}")
    typer.echo(f"Sources checked: {report.get('sources_checked', 0)}")
    typer.echo(f"New articles: {report.get('new_articles', 0)}")
    typer.echo(f"Analyzed: {report.get('analyzed', 0)}")
    typer.echo(f"Included: {report.get('articles', 0)}")
    typer.echo(f"Failed: {report.get('failed', 0)}")


def _fail_unfinished_run(engine: Engine, run_id: str, exc: BaseException) -> None:
    try:
        with Session(engine) as session:
            record = run_records.get_run(session, run_id)
            if record.status != constants.RUN_STATUS_RUNNING:
                return
            run_records.finalize_run(
                session,
                record,
                status=constants.RUN_STATUS_FAILED,
                failure=run_records.RunFailure.from_exception(exc),
            )
            session.commit()
    except Exception:  # noqa: BLE001 - never mask the original failure
        _logger.exception("could not record the failure of run %s", run_id)


@contextmanager
def _run_lock(loaded: Config) -> Iterator[None]:
    """Spec 11.1 step 1's exclusive process lock.

    Non-blocking on purpose: spec 11.1 says "If another run holds the lock, exit
    with a nonzero code and an actionable message. The MVP MUST NOT queue
    concurrent runs."
    """
    lock_path = Path(loaded.paths.lock_file)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path), timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise LockHeldError(
            f"another blogbrief run holds {lock_path}. Wait for it to finish, or "
            "remove the lock file if no run is actually in progress."
        ) from exc
    try:
        yield
    finally:
        lock.release()


def _require_llm_models(loaded: Config) -> None:
    """Spec 11.1 step 3: verify required environment variables.

    `validate` deliberately tolerates unresolved model placeholders (spec 14.1
    makes no provider call); a run cannot, so this is where they become fatal.
    """
    unresolved = get_unresolved_llm_placeholders(loaded)
    if unresolved:
        raise LLMConfigurationError(
            "the following LLM model fields still hold unresolved "
            f"environment-variable placeholders: {', '.join(unresolved)}"
        )


def _parse_since(since: str | None) -> date | None:
    """Spec 14.3's `--since YYYY-MM-DD`."""
    if since is None:
        return None
    try:
        return date.fromisoformat(since.strip())
    except ValueError as exc:
        raise ConfigurationError(
            f"--since must be an ISO date (YYYY-MM-DD), got {since!r}"
        ) from exc


@app.command()
def sources(
    config: str | None = _CONFIG_OPTION,
) -> None:
    """List configured sources and their sync status (spec 14.4)."""
    configure_logging()
    path = resolve_config_path(config)
    loaded = load_config(path)

    repository = _open_blogwatcher_repository(loaded)
    statuses = source_statuses(loaded, repository.list_sources())

    if not statuses:
        typer.echo(f"No sources configured in {path}.")
        raise typer.Exit(code=constants.EXIT_SUCCESS)

    headers = ("ID", "NAME", "ENABLED", "STATUS", "URL", "FEED URL", "LAST SCAN")
    rows = [
        (
            status.source_id,
            status.name,
            "yes" if status.enabled else "no",
            status.status,
            status.url,
            status.feed_url or "-",
            status.last_scanned or "-",
        )
        for status in statuses
    ]

    widths = [max(len(cell) for cell in column) for column in zip(headers, *rows, strict=True)]

    def _format(cells: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths, strict=True))

    typer.echo(_format(headers))
    for row in rows:
        typer.echo(_format(row))
    raise typer.Exit(code=constants.EXIT_SUCCESS)
