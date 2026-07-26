"""BlogBrief command-line interface (spec section 14).

`validate`, `sync`, and `sources` are implemented. `run` remains a stub that
prints a clear "not implemented until M<n>" message and exits with
`constants.EXIT_OTHER_FAILURE` rather than faking pipeline behavior that does
not exist yet.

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

from typing import Any

import click
import typer
from sqlalchemy.orm import Session
from typer.core import TyperGroup

from blogbrief import constants
from blogbrief.blogwatcher.client import BlogWatcherClient
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.blogwatcher.schema import validate_blogwatcher_schema
from blogbrief.blogwatcher.sync import (
    SyncPlan,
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
from blogbrief.db.repositories import upsert_sources
from blogbrief.errors import BlogBriefError, ConfigValidationError
from blogbrief.logging_config import configure_logging, get_logger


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


def _stub(command: str, milestone: str) -> None:
    """Report that `command` is not implemented yet and exit non-zero.

    Deliberately does not attempt any part of the command's real behavior
    (spec 14.2-14.4) -- a partial/faked implementation would be misleading.
    """
    typer.echo(f"blogbrief {command}: not implemented until {milestone}", err=True)
    raise typer.Exit(code=constants.EXIT_OTHER_FAILURE)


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

    # Spec 11.2 order: the application `sources` table first, then
    # BlogWatcher reconciliation.
    upgrade_to_head(loaded.paths.application_database)
    engine = create_application_engine(loaded.paths.application_database)
    try:
        with Session(engine) as session:
            upsert = upsert_sources(session, loaded)
            session.commit()
    finally:
        engine.dispose()

    _echo_plan(plan)
    result = execute_plan(plan, _make_client(loaded))

    typer.echo(
        f"BlogWatcher: {len(result.added)} added, {len(result.removed)} removed, "
        f"{len(result.replaced)} replaced, {result.unchanged} unchanged."
    )
    typer.echo(
        f"BlogBrief sources table: {upsert.inserted} inserted, {upsert.updated} updated, "
        f"{upsert.retired} retired."
    )
    raise typer.Exit(code=constants.EXIT_SUCCESS)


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
    del config, since, force, dry_run, verbose
    _stub("run", "M6")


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
