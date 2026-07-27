"""Markdown report rendering and persistence (spec 11.15, 11.16, 12).

Plan §6's layout sketch has no `report/` entry -- rendering is only named
inside plan §3's `RenderReportAgent(BaseAgent)` row ("Jinja2 + atomic write").
It gets a package of its own for the same reason `content/` and `scoring/` do:
the stage agent is bookkeeping, the decisions are here, and the Jinja2 template
needs somewhere to live that ships with the wheel.

- `render.py` -- assemble the report from the brief plus SQLite, render it with
  Jinja2 (spec 11.15: "The LLM MUST NOT generate final Markdown syntax"), write
  it atomically, and persist `reports`/`report_items`.
- `templates/daily_brief.md.jinja` -- spec 12's format, and the only place it
  is written down.
"""

from __future__ import annotations

from blogbrief.report.render import (
    Report,
    ReportArticle,
    ReportCounts,
    ReportSection,
    build_report,
    persist_report,
    render_markdown,
    report_path_for,
    write_report,
)

__all__ = [
    "Report",
    "ReportArticle",
    "ReportCounts",
    "ReportSection",
    "build_report",
    "persist_report",
    "render_markdown",
    "report_path_for",
    "write_report",
]
