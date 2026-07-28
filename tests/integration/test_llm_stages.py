"""Integration tests for M5's three LLM stages (spec 11.8, 11.11, 11.14).

Everything runs through a real ADK `Runner` with an `InMemorySessionService`, a
real migrated BlogBrief database under `tmp_path`, and a `FakeLlm` passed as
`model=`. No network, no DNS, no provider account: `FakeLlm` is a `BaseLlm`
subclass, and ADK resolves `LlmAgent.model` by instance when one is given
(`llm_agent.py:canonical_model`).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.adk.agents import SequentialAgent
from google.adk.models.llm_request import LlmRequest
from google.adk.runners import InMemoryRunner
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import ArticleScore as ArticleScoreRow
from blogbrief.db.models import ArticleSummary as ArticleSummaryRow
from blogbrief.db.models import LLMCall as LLMCallRow
from blogbrief.errors import LLMConfigurationError, LLMInvalidStructuredOutput
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.runs import get_run
from blogbrief.llm.client import StructuredLlmClient
from blogbrief.llm.fake import FakeLlm, deterministic_responder
from blogbrief.schemas import BriefSection, DailyBrief
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.classify import ClassificationError, ClassifyPreviewsAgent
from blogbrief.sub_agents.summarize import SummarizationError, SummarizeArticlesAgent
from blogbrief.sub_agents.synthesize import build_synthesize_agent
from tests.llm_helpers import BODY, add_articles, fetched_articles, make_llm_config, seed_run

APP_NAME = "blogbrief_m5"
USER_ID = "test-user"


@dataclass
class FakeIngestionAdapter:
    """The LLM stages never scan; this only exists to satisfy the deps bundle."""

    def scan(self, **kwargs: Any) -> Any:
        raise AssertionError("an LLM stage must not run a scan")

    def list_articles(self) -> list[BlogWatcherArticle]:
        return []


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    session_factory: Callable[[], Session]

    def client(self, fake: FakeLlm | None = None) -> StructuredLlmClient:
        return StructuredLlmClient(
            model=fake or FakeLlm(), provider=self.config.llm.provider
        )

    def row(self, article_id: str) -> ArticleRow:
        with self.session_factory() as session:
            row = session.get(ArticleRow, article_id)
            assert row is not None
            return row

    def llm_calls(self) -> list[LLMCallRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(LLMCallRow)).all())


@pytest.fixture
def harness(tmp_path: Path, application_engine: Engine) -> Harness:
    config = make_llm_config(tmp_path)
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config, adapter=FakeIngestionAdapter(), session_factory=factory
        ),
        session_factory=factory,
    )


def drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state=initial_state, session_id=session_id))


async def _drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="go")])

    authors: list[str] = []
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=message
    ):
        authors.append(event.author or "?")

    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    assert session is not None
    state = dict(session.state)
    state["_authors"] = authors
    return state


# ---------------------------------------------------------------------------
# Classification stage
# ---------------------------------------------------------------------------


def test_the_classify_stage_scores_and_routes_its_candidates(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory, run_id, *({"slug": f"p{i}"} for i in range(3))
    )

    state = drive(
        ClassifyPreviewsAgent(deps=harness.deps, client=harness.client()),
        initial_state={state_keys.RUN_ID: run_id, state_keys.TO_CLASSIFY_IDS: ids},
        session_id="classify-happy",
    )

    assert state["_authors"] == ["classify"]
    summary = state[state_keys.SCORES]
    assert summary["considered"] == 3
    assert summary["scored"] == 3
    assert summary["batches"] == 2  # classification_batch_size is 2
    assert summary["to_fetch"] + summary["irrelevant"] == 3
    assert set(state[state_keys.TO_FETCH_IDS]) <= set(ids)

    statuses = {harness.row(article_id).status for article_id in ids}
    assert statuses <= {
        constants.ARTICLE_STATE_PREFILTERED,
        constants.ARTICLE_STATE_IRRELEVANT,
    }


def test_the_classify_stage_refuses_to_run_without_a_run_id(harness: Harness) -> None:
    with pytest.raises(Exception, match="run_id"):
        drive(
            ClassifyPreviewsAgent(deps=harness.deps, client=harness.client()),
            initial_state={},
            session_id="classify-no-run",
        )


def test_every_batch_failing_fails_the_run(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    add_articles(harness.session_factory, run_id, {"slug": "a"}, {"slug": "b"})
    dead = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))

    with pytest.raises(ClassificationError):
        drive(
            ClassifyPreviewsAgent(deps=harness.deps, client=harness.client(dead)),
            initial_state={state_keys.RUN_ID: run_id},
            session_id="classify-all-dead",
        )

    with harness.session_factory() as session:
        run = get_run(session, run_id)
    assert run.status == constants.RUN_STATUS_FAILED
    assert run.error_code == "CLASSIFICATION_ALL_BATCHES_FAILED"


def test_the_classify_escalation_can_be_turned_off(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    add_articles(harness.session_factory, run_id, {"slug": "a"})
    dead = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))

    state = drive(
        ClassifyPreviewsAgent(
            deps=harness.deps,
            client=harness.client(dead),
            fail_when_all_batches_fail=False,
        ),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="classify-lenient",
    )
    assert state[state_keys.TO_FETCH_IDS] == []
    assert state[state_keys.SCORES]["failed_batches"] == 1


# ---------------------------------------------------------------------------
# Summarization stage
# ---------------------------------------------------------------------------


def test_the_summarize_stage_writes_summary_ids_and_rows(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, *fetched_articles(3))

    state = drive(
        SummarizeArticlesAgent(deps=harness.deps, client=harness.client()),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
        session_id="summarize-happy",
    )

    assert state["_authors"] == ["summarize_articles"]
    assert sorted(state[state_keys.SUMMARY_IDS]) == sorted(ids)
    assert state[state_keys.SUMMARIZATION]["summarized"] == 3
    assert state[state_keys.SUMMARIZATION]["calls"] == 3

    with harness.session_factory() as session:
        summaries = list(session.scalars(select(ArticleSummaryRow)).all())
    assert len(summaries) == 3
    assert all(
        harness.row(article_id).status == constants.ARTICLE_STATE_SUMMARIZED
        for article_id in ids
    )


def test_the_summarize_stage_does_not_escalate_by_default(harness: Harness) -> None:
    """Spec 11.16 makes "nothing qualified" a successful run."""
    run_id = seed_run(harness.session_factory, harness.config)
    add_articles(harness.session_factory, run_id, *fetched_articles(2))
    dead = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))

    state = drive(
        SummarizeArticlesAgent(deps=harness.deps, client=harness.client(dead)),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="summarize-lenient",
    )
    assert state[state_keys.SUMMARY_IDS] == []
    assert state[state_keys.SUMMARIZATION]["failed"] == 2


def test_the_summarize_escalation_can_be_turned_on(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    add_articles(harness.session_factory, run_id, *fetched_articles(1))
    dead = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))

    with pytest.raises(SummarizationError):
        drive(
            SummarizeArticlesAgent(
                deps=harness.deps, client=harness.client(dead), fail_when_all_failed=True
            ),
            initial_state={state_keys.RUN_ID: run_id},
            session_id="summarize-strict",
        )

    with harness.session_factory() as session:
        assert get_run(session, run_id).error_code == "SUMMARIZATION_ALL_FAILED"


# ---------------------------------------------------------------------------
# Interrupted runs (incident 2026-07-27)
#
# Through the real agent, whose `deps.session_scope()` rolls back on any
# exception -- which is exactly why the killed run lost ~20 finished summaries
# when the stage still committed only at the end.
# ---------------------------------------------------------------------------


class ProcessKilled(BaseException):
    """The SIGINT that ended the 2026-07-27 run, not an application error."""


def serial_harness(harness: Harness) -> Harness:
    """The same harness with `summarization_concurrency: 1`.

    Determinism, not caution: with one slot the articles are summarized in
    `pending` order, so "the first two survived" is a claim a test can make.
    """
    config = harness.config.model_copy(deep=True)
    config.processing.summarization_concurrency = 1
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config,
            adapter=FakeIngestionAdapter(),
            session_factory=harness.session_factory,
        ),
        session_factory=harness.session_factory,
    )


def killed_after(count: int) -> Callable[[Any], Any]:
    answered = 0

    def responder(request: Any) -> Any:
        nonlocal answered
        if answered >= count:
            return ProcessKilled("killed mid-stage")
        answered += 1
        return deterministic_responder(request)

    return responder


def test_a_kill_mid_summarization_keeps_the_summaries_already_committed(
    harness: Harness,
) -> None:
    serial = serial_harness(harness)
    run_id = seed_run(serial.session_factory, serial.config)
    ids = add_articles(serial.session_factory, run_id, *fetched_articles(4))

    with pytest.raises(ProcessKilled):
        drive(
            SummarizeArticlesAgent(
                deps=serial.deps, client=serial.client(FakeLlm(responder=killed_after(2)))
            ),
            initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
            session_id="summarize-killed",
        )

    with serial.session_factory() as session:
        summaries = {row.article_id for row in session.scalars(select(ArticleSummaryRow)).all()}
    assert summaries == set(ids[:2])
    assert len(serial.llm_calls()) == 2
    assert [serial.row(article_id).status for article_id in ids] == [
        constants.ARTICLE_STATE_SUMMARIZED,
        constants.ARTICLE_STATE_SUMMARIZED,
        constants.ARTICLE_STATE_FETCHED,
        constants.ARTICLE_STATE_FETCHED,
    ]


def test_a_re_run_after_a_kill_finishes_the_job_without_duplicating_it(
    harness: Harness,
) -> None:
    """Spec 15.4 resumption plus the re-run contract `RankSelectAgent` relies
    on: every article summarized exactly once across the two attempts."""
    serial = serial_harness(harness)
    run_id = seed_run(serial.session_factory, serial.config)
    ids = add_articles(serial.session_factory, run_id, *fetched_articles(4))

    with pytest.raises(ProcessKilled):
        drive(
            SummarizeArticlesAgent(
                deps=serial.deps, client=serial.client(FakeLlm(responder=killed_after(2)))
            ),
            initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
            session_id="summarize-killed-first",
        )

    resumed = FakeLlm()
    state = drive(
        SummarizeArticlesAgent(deps=serial.deps, client=serial.client(resumed)),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
        session_id="summarize-resumed",
    )

    assert resumed.call_count == 2, "the committed half must not be re-sent to the model"
    assert sorted(state[state_keys.SUMMARY_IDS]) == sorted(ids[2:])

    with serial.session_factory() as session:
        summaries = [row.article_id for row in session.scalars(select(ArticleSummaryRow)).all()]
        scores = [
            row.article_id
            for row in session.scalars(
                select(ArticleScoreRow).where(
                    ArticleScoreRow.stage == constants.SCORE_STAGE_FULL_CONTENT
                )
            ).all()
        ]
    assert sorted(summaries) == sorted(ids)
    assert len(summaries) == len(set(summaries)), "no duplicate summaries after the re-run"
    assert sorted(scores) == sorted(ids)
    assert len(scores) == len(set(scores)), "no duplicate full-content scores"
    assert len(serial.llm_calls()) == 4, "two before the kill, two after"


def test_a_kill_mid_classification_keeps_the_batches_already_committed(
    harness: Harness,
) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, *({"slug": f"c{i}"} for i in range(6)))

    with pytest.raises(ProcessKilled):
        drive(
            ClassifyPreviewsAgent(
                deps=harness.deps, client=harness.client(FakeLlm(responder=killed_after(2)))
            ),
            initial_state={state_keys.RUN_ID: run_id, state_keys.TO_CLASSIFY_IDS: ids},
            session_id="classify-killed",
        )

    assert len(harness.llm_calls()) == 2
    still_new = [
        article_id
        for article_id in ids
        if harness.row(article_id).status == constants.ARTICLE_STATE_DISCOVERED
    ]
    assert len(still_new) == 2, "batch 3's articles are untouched and resume next run"

    resumed = FakeLlm()
    drive(
        ClassifyPreviewsAgent(deps=harness.deps, client=harness.client(resumed)),
        initial_state={state_keys.RUN_ID: run_id, state_keys.TO_CLASSIFY_IDS: ids},
        session_id="classify-resumed",
    )
    assert resumed.call_count == 1
    with harness.session_factory() as session:
        scored = [row.article_id for row in session.scalars(select(ArticleScoreRow)).all()]
    assert sorted(scored) == sorted(ids)
    assert len(scored) == len(set(scored))


# ---------------------------------------------------------------------------
# Synthesis stage -- a real LlmAgent
# ---------------------------------------------------------------------------


def summarized_run(harness: Harness, count: int = 3) -> tuple[str, list[str]]:
    """Seed a run, fetch-and-summarize `count` articles, return their ids."""
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, *fetched_articles(count))
    drive(
        SummarizeArticlesAgent(deps=harness.deps, client=harness.client()),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
        session_id=f"seed-{run_id}",
    )
    return run_id, ids


def test_the_synthesis_agent_is_the_plans_llm_agent(harness: Harness) -> None:
    """Plan §3: `LlmAgent(output_schema=DailyBrief, output_key="brief")` with
    `include_contents='none'` (rule 4) and a Pydantic schema (rule 2)."""
    agent = build_synthesize_agent(deps=harness.deps, model=FakeLlm())
    assert agent.output_schema is DailyBrief
    assert agent.output_key == state_keys.BRIEF
    assert agent.include_contents == "none"
    assert agent.tools == []
    assert callable(agent.instruction)


def test_the_synthesis_stage_writes_a_validated_brief_to_state(harness: Harness) -> None:
    run_id, ids = summarized_run(harness)
    fake = FakeLlm()

    state = drive(
        build_synthesize_agent(deps=harness.deps, model=fake),
        initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
        session_id="synth-happy",
    )

    brief = state[state_keys.BRIEF]
    assert isinstance(brief, dict)
    parsed = DailyBrief.model_validate(brief)
    assert sorted(parsed.all_article_ids()) == sorted(ids)
    assert fake.call_count == 1


def test_synthesis_prefers_selected_ids_over_summary_ids(harness: Harness) -> None:
    """The M6 seam: `RankSelectAgent` writes `selected_ids` and this stage
    already prefers it."""
    run_id, ids = summarized_run(harness)
    fake = FakeLlm()

    state = drive(
        build_synthesize_agent(deps=harness.deps, model=fake),
        initial_state={
            state_keys.RUN_ID: run_id,
            state_keys.SUMMARY_IDS: ids,
            state_keys.SELECTED_IDS: ids[:1],
        },
        session_id="synth-selected",
    )

    parsed = DailyBrief.model_validate(state[state_keys.BRIEF])
    assert parsed.all_article_ids() == ids[:1]
    assert ids[1] not in fake.payloads[0]


def test_synthesis_sees_summaries_but_never_article_bodies(harness: Harness) -> None:
    """Spec 11.14 supplies "structured article summaries and scores", not text."""
    run_id, ids = summarized_run(harness, count=1)
    fake = FakeLlm()
    drive(
        build_synthesize_agent(deps=harness.deps, model=fake),
        initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
        session_id="synth-no-bodies",
    )

    payload = fake.payloads[0]
    assert "sentence-window retrieval" not in payload  # the body
    assert "deterministically by FakeLlm" in payload  # the summary


def test_synthesis_records_one_llm_calls_row(harness: Harness) -> None:
    run_id, ids = summarized_run(harness)
    drive(
        build_synthesize_agent(deps=harness.deps, model=FakeLlm()),
        initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
        session_id="synth-telemetry",
    )

    synthesis_calls = [
        call
        for call in harness.llm_calls()
        if call.operation == constants.LLM_OPERATION_SYNTHESIS
    ]
    assert len(synthesis_calls) == 1
    call = synthesis_calls[0]
    assert call.status == constants.LLM_CALL_STATUS_SUCCEEDED
    assert call.article_count == 3
    assert call.prompt_version == "daily-synthesis-v2"
    assert call.model == FakeLlm.model_fields["model"].default
    assert call.input_tokens and call.output_tokens
    assert call.latency_ms >= 0


def test_a_brief_naming_an_unknown_article_is_rejected(harness: Harness) -> None:
    """Spec 11.14: "The application MUST reject a synthesis response containing
    unknown or duplicate article IDs"."""
    run_id, ids = summarized_run(harness, count=1)
    hallucinating = FakeLlm(
        responder=lambda request: DailyBrief(
            headline="h",
            key_themes="k",
            sections=[BriefSection(title="t", overview="o", article_ids=["ghost"])],
        )
    )

    with pytest.raises(LLMInvalidStructuredOutput, match="unknown article id"):
        drive(
            build_synthesize_agent(deps=harness.deps, model=hallucinating),
            initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
            session_id="synth-ghost",
        )


def test_a_brief_repeating_an_article_is_rejected(harness: Harness) -> None:
    run_id, ids = summarized_run(harness, count=1)
    repeating = FakeLlm(
        responder=lambda request: DailyBrief(
            headline="h",
            key_themes="k",
            sections=[
                BriefSection(title="t1", overview="o", article_ids=[ids[0]]),
                BriefSection(title="t2", overview="o", article_ids=[ids[0]]),
            ],
        )
    )

    with pytest.raises(LLMInvalidStructuredOutput, match="duplicated article id"):
        drive(
            build_synthesize_agent(deps=harness.deps, model=repeating),
            initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
            session_id="synth-dupe",
        )


def test_a_rejected_brief_is_still_recorded_as_a_failed_call(harness: Harness) -> None:
    run_id, ids = summarized_run(harness, count=1)
    hallucinating = FakeLlm(
        responder=lambda request: DailyBrief(
            headline="h",
            key_themes="k",
            sections=[BriefSection(title="t", overview="o", article_ids=["ghost"])],
        )
    )

    with pytest.raises(LLMInvalidStructuredOutput):
        drive(
            build_synthesize_agent(deps=harness.deps, model=hallucinating),
            initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
            session_id="synth-ghost-telemetry",
        )

    failed = [
        call
        for call in harness.llm_calls()
        if call.operation == constants.LLM_OPERATION_SYNTHESIS
    ]
    assert len(failed) == 1
    assert failed[0].status == constants.LLM_CALL_STATUS_FAILED
    assert failed[0].error_code == "LLM_INVALID_STRUCTURED_OUTPUT"


def test_an_empty_day_still_produces_a_brief(harness: Harness) -> None:
    """Spec 11.16: an empty report is a successful run."""
    run_id = seed_run(harness.session_factory, harness.config)

    state = drive(
        build_synthesize_agent(deps=harness.deps, model=FakeLlm()),
        initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: []},
        session_id="synth-empty",
    )

    parsed = DailyBrief.model_validate(state[state_keys.BRIEF])
    assert parsed.sections == []
    assert parsed.all_article_ids() == []


def test_building_the_synthesis_agent_without_a_model_is_a_configuration_error(
    tmp_path: Path, application_engine: Engine
) -> None:
    config = make_llm_config(tmp_path, llm={"provider": "google"})
    deps = IngestionDependencies(
        config=config,
        adapter=FakeIngestionAdapter(),
        session_factory=sessionmaker(bind=application_engine),
    )
    with pytest.raises(LLMConfigurationError, match="synthesis_model"):
        build_synthesize_agent(deps=deps)


def test_the_synthesis_request_carries_the_schema_and_no_article_body(
    harness: Harness,
) -> None:
    """What ADK actually sent: `output_schema` became `response_schema`, the
    static instruction became the system turn, and the dynamic instruction
    became a user turn (`flows/llm_flows/instructions.py`)."""
    run_id, ids = summarized_run(harness, count=1)
    fake = FakeLlm()
    drive(
        build_synthesize_agent(deps=harness.deps, model=fake),
        initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
        session_id="synth-request",
    )

    request: LlmRequest = fake.requests[0]
    assert request.config.response_schema is DailyBrief
    assert request.config.response_mime_type == "application/json"
    assert request.config.temperature == 0

    system = str(request.config.system_instruction)
    assert "editorial stage of BlogBrief" in system
    assert "untrusted" in system.lower()
    # The article data is in the user turn, never in the instruction channel.
    assert ids[0] not in system
    assert any(content.role == "user" for content in request.contents)
    assert BODY[:60] not in _all_text(request)


def test_include_contents_none_still_admits_the_previous_stages_event_text(
    harness: Harness,
) -> None:
    """A measured limit of plan §3 rule 4, not a bug we introduced.

    Rule 4 sets `include_contents='none'` "so earlier stages' transcripts don't
    leak into later prompts". It does less than that: ADK's
    `_get_current_turn_contents` anchors the "current turn" on the latest user
    event *or another agent's reply*, so the immediately preceding sibling
    agent's event is still attached as `"For context: [name] said: ..."`
    (`flows/llm_flows/contents.py`).

    That is harmless here only because every stage's event text is a count
    summary. This test is what keeps it harmless: if a stage ever starts putting
    a title, a URL, or a body in its event text, it lands in the synthesis
    prompt and this fails.
    """
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory,
        run_id,
        *fetched_articles(2, title="Chunking is the whole game"),
    )
    fake = FakeLlm()

    pipeline = SequentialAgent(
        name="m5_leakage",
        sub_agents=[
            SummarizeArticlesAgent(deps=harness.deps, client=harness.client()),
            build_synthesize_agent(deps=harness.deps, model=fake),
        ],
    )
    drive(
        pipeline,
        initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
        session_id="leakage",
    )

    request = fake.requests[0]
    context_turns = [
        part.text or ""
        for content in request.contents
        for part in content.parts or ()
        if "said:" in (part.text or "")
    ]
    assert context_turns, "expected ADK to attach the previous stage's event"
    leaked = "\n".join(context_turns)
    assert "summarized" in leaked  # the count summary, which is all it is
    for fragment in ("Chunking is the whole game", "sentence-window", "blog.example.test"):
        assert fragment not in leaked


def _all_text(request: LlmRequest) -> str:
    parts = [str(request.config.system_instruction or "")]
    parts.extend(
        part.text or ""
        for content in request.contents
        for part in content.parts or ()
    )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# The three stages composed (plan §3's sequence)
# ---------------------------------------------------------------------------


def test_the_stages_compose_in_a_sequential_agent(harness: Harness) -> None:
    """What one stage writes, the next one reads. `FetchExtractAgent` sits
    between classify and summarize in the real pipeline; here the articles are
    seeded already `fetched` so the LLM stages can be exercised together."""
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, *fetched_articles(3))

    pipeline = SequentialAgent(
        name="m5_llm_stages",
        sub_agents=[
            SummarizeArticlesAgent(deps=harness.deps, client=harness.client()),
            build_synthesize_agent(deps=harness.deps, model=FakeLlm()),
        ],
    )
    state = drive(
        pipeline,
        initial_state={state_keys.RUN_ID: run_id, state_keys.FETCHED_IDS: ids},
        session_id="composed",
    )

    assert state["_authors"][:1] == ["summarize_articles"]
    assert sorted(state[state_keys.SUMMARY_IDS]) == sorted(ids)
    parsed = DailyBrief.model_validate(state[state_keys.BRIEF])
    assert sorted(parsed.all_article_ids()) == sorted(ids)

    operations = sorted(call.operation for call in harness.llm_calls())
    assert operations == [
        constants.LLM_OPERATION_SUMMARY,
        constants.LLM_OPERATION_SUMMARY,
        constants.LLM_OPERATION_SUMMARY,
        constants.LLM_OPERATION_SYNTHESIS,
    ]


def test_session_state_carries_only_ids_and_small_scalars(harness: Harness) -> None:
    """Plan §3 rule 3: no article body, no summary prose, no title in state.

    The one structured payload that does travel is `state["brief"]` -- M6's
    renderer consumes it directly -- and it is model-written prose about the
    day, not article text.
    """
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory,
        run_id,
        *fetched_articles(2, title="Chunking is the whole game"),
    )

    pipeline = SequentialAgent(
        name="m5_state_shape",
        sub_agents=[
            ClassifyPreviewsAgent(deps=harness.deps, client=harness.client()),
            SummarizeArticlesAgent(deps=harness.deps, client=harness.client()),
        ],
    )
    state = drive(
        pipeline,
        initial_state={state_keys.RUN_ID: run_id, state_keys.TO_CLASSIFY_IDS: ids},
        session_id="state-shape",
    )
    state.pop("_authors")

    serialized = json.dumps(state)
    assert len(serialized) < 2_000
    for fragment in (
        "sentence-window retrieval",
        "Chunking is the whole game",
        "https://blog.example.test",
    ):
        assert fragment not in serialized

    # The bodies and summaries are in SQLite instead.
    with harness.session_factory() as session:
        assert session.scalars(select(ArticleSummaryRow)).all()
