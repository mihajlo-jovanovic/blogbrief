"""Unit tests for `llm.summarization` -- spec 11.11, minus the ADK."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from google.adk.models.llm_request import LlmRequest
from google.genai import errors as genai_errors
from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import ArticleScore as ArticleScoreRow
from blogbrief.db.models import ArticleSummary as ArticleSummaryRow
from blogbrief.db.models import LLMCall as LLMCallRow
from blogbrief.llm.client import StructuredLlmClient
from blogbrief.llm.fake import FakeLlm, article_ids_in, deterministic_responder
from blogbrief.llm.summarization import SummarizationOutcome, summarize_articles
from blogbrief.prompts import summarize as summarize_prompt
from blogbrief.schemas import ArticleScore, ArticleSummary, ScoredArticleSummary
from tests.llm_helpers import (
    BODY,
    NOW,
    add_articles,
    fetched_articles,
    make_llm_config,
    seed_run,
)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_llm_config(tmp_path)


@pytest.fixture
def run_id(session_factory: Callable[[], Session], config: Config) -> str:
    return seed_run(session_factory, config)


def a_client(fake: FakeLlm | None = None, **kwargs: Any) -> StructuredLlmClient:
    return StructuredLlmClient(
        model=fake or FakeLlm(), provider=constants.LLM_PROVIDER_GOOGLE, **kwargs
    )


def run_stage(
    session_factory: Callable[[], Session],
    *,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    **kwargs: Any,
) -> SummarizationOutcome:
    async def go() -> SummarizationOutcome:
        with session_factory() as session:
            outcome = await summarize_articles(
                session, config=config, client=client, run_id=run_id, now=NOW, **kwargs
            )
            session.commit()
            return outcome

    return asyncio.run(go())


def article(session_factory: Callable[[], Session], article_id: str) -> ArticleRow:
    with session_factory() as session:
        row = session.get(ArticleRow, article_id)
        assert row is not None
        return row


def fixed(article_id: str, **overrides: Any) -> ScoredArticleSummary:
    return ScoredArticleSummary(
        score=ArticleScore(
            article_id=article_id,
            topics=overrides.get("topics", ["rag"]),
            relevance=overrides.get("relevance", 0.8),
            technical_depth=overrides.get("technical_depth", 0.6),
            commentary_value=overrides.get("commentary_value", 0.4),
            practical_value=overrides.get("practical_value", 0.5),
            novelty=overrides.get("novelty", 0.2),
            reason="fixed",
        ),
        summary=ArticleSummary(
            article_id=article_id,
            primary_topic=overrides.get("primary_topic", "rag"),
            key_takeaway="Sentence-window retrieval wins on recall.",
            summary="A measured comparison of three chunking strategies.",
            why_it_matters="It changes how you build a retrieval index.",
            technical_details=overrides.get("technical_details", ["11 points of recall"]),
            estimated_report_words=overrides.get("estimated_report_words", 90),
        ),
    )


# ---------------------------------------------------------------------------
# Nothing to do
# ---------------------------------------------------------------------------


def test_no_fetched_articles_makes_no_call(session_factory, config, run_id) -> None:
    fake = FakeLlm()
    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert outcome == SummarizationOutcome()
    assert fake.call_count == 0


def test_an_already_summarized_article_is_left_alone(session_factory, config, run_id) -> None:
    add_articles(
        session_factory,
        run_id,
        {"status": constants.ARTICLE_STATE_SUMMARIZED, "extracted_content": BODY},
    )
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert fake.call_count == 0


# ---------------------------------------------------------------------------
# Spec 11.11 / 13.5 / 18: one call per article
# ---------------------------------------------------------------------------


def test_each_article_gets_its_own_call(session_factory, config, run_id) -> None:
    """Spec 18: "Do not load all raw article bodies into a single LLM request"."""
    ids = add_articles(session_factory, run_id, *fetched_articles(4))
    fake = FakeLlm()

    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    assert fake.call_count == 4
    assert sorted(outcome.summary_ids) == sorted(ids)
    for payload in fake.payloads:
        assert len(article_ids_in(payload)) == 1


def test_no_single_request_carries_two_bodies(session_factory, config, run_id) -> None:
    add_articles(session_factory, run_id, *fetched_articles(3))
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    for payload in fake.payloads:
        assert payload.count("<<<BLOGBRIEF ARTICLE_BODY >>>") == 1


def test_the_body_reaches_the_prompt_from_sqlite(session_factory, config, run_id) -> None:
    add_articles(session_factory, run_id, *fetched_articles(1))
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert "sentence-window retrieval" in fake.payloads[0]


def test_concurrency_is_bounded_by_the_configured_limit(
    session_factory, tmp_path, run_id
) -> None:
    """Plan §3 rule 1: bounded by `summarization_concurrency`."""
    config = make_llm_config(tmp_path, processing={"summarization_concurrency": 2})
    add_articles(session_factory, run_id, *fetched_articles(6))

    in_flight = 0
    peak = 0

    class Counting(FakeLlm):
        async def generate_content_async(self, llm_request, stream=False):  # type: ignore[override]
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            try:
                await asyncio.sleep(0)
                async for response in super().generate_content_async(llm_request, stream):
                    yield response
            finally:
                in_flight -= 1

    run_stage(session_factory, config=config, client=a_client(Counting()), run_id=run_id)
    assert peak <= 2
    assert peak > 1  # it really did run concurrently


def test_calls_do_run_concurrently(session_factory, tmp_path, run_id) -> None:
    config = make_llm_config(tmp_path, processing={"summarization_concurrency": 4})
    add_articles(session_factory, run_id, *fetched_articles(4))

    order: list[str] = []

    class Slow(FakeLlm):
        async def generate_content_async(self, llm_request, stream=False):  # type: ignore[override]
            order.append("start")
            await asyncio.sleep(0.01)
            order.append("end")
            async for response in super().generate_content_async(llm_request, stream):
                yield response

    run_stage(session_factory, config=config, client=a_client(Slow()), run_id=run_id)
    # Interleaved: all four started before the first one finished.
    assert order[:4] == ["start"] * 4


# ---------------------------------------------------------------------------
# Persistence (spec 9.2, 11.12)
# ---------------------------------------------------------------------------


def test_a_summary_a_score_and_a_state_transition_are_written(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    fake = FakeLlm(responder=lambda request: fixed(ids[0]))

    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    with session_factory() as session:
        summary = session.get(ArticleSummaryRow, ids[0])
        scores = list(session.scalars(select(ArticleScoreRow)).all())

    assert summary is not None
    assert summary.primary_topic == "rag"
    assert summary.key_takeaway.startswith("Sentence-window")
    assert json.loads(summary.technical_details_json) == ["11 points of recall"]
    assert summary.estimated_report_words == 90
    assert summary.provider == constants.LLM_PROVIDER_GOOGLE
    assert summary.prompt_version == summarize_prompt.VERSION

    assert len(scores) == 1
    assert scores[0].stage == constants.SCORE_STAGE_FULL_CONTENT
    expected = 0.50 * 0.8 + 0.25 * (0.70 * 0.6 + 0.30 * 0.4) + 0.15 * 0.5 + 0.10 * 0.2
    assert scores[0].final_score == pytest.approx(expected)

    assert article(session_factory, ids[0]).status == constants.ARTICLE_STATE_SUMMARIZED


def test_the_full_content_score_is_a_separate_row_from_the_preview_score(
    session_factory, config, run_id
) -> None:
    """`article_scores.stage` distinguishes them, so both survive (spec 9.2)."""
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    with session_factory() as session:
        session.add(
            ArticleScoreRow(
                article_id=ids[0],
                stage=constants.SCORE_STAGE_PREVIEW,
                topics_json="[]",
                relevance=0.5,
                technical_depth=0.5,
                commentary_value=0.5,
                practical_value=0.5,
                novelty=0.5,
                final_score=0.5,
                reason="preview",
                provider=constants.LLM_PROVIDER_GOOGLE,
                model=FakeLlm.model_fields["model"].default,
                prompt_version="preview-classifier-v1",
                created_at=NOW.replace(tzinfo=None),
            )
        )
        session.commit()

    run_stage(session_factory, config=config, client=a_client(), run_id=run_id)

    with session_factory() as session:
        stages = sorted(row.stage for row in session.scalars(select(ArticleScoreRow)).all())
    assert stages == [constants.SCORE_STAGE_FULL_CONTENT, constants.SCORE_STAGE_PREVIEW]


def test_resummarizing_replaces_the_stored_summary(session_factory, config, run_id) -> None:
    """`article_summaries` is keyed by `article_id` alone: exactly one summary
    per article, because the report renders exactly one."""
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=lambda r: fixed(ids[0], primary_topic="first"))),
        run_id=run_id,
    )
    with session_factory() as session:
        row = session.get(ArticleRow, ids[0])
        assert row is not None
        row.status = constants.ARTICLE_STATE_FETCHED
        session.commit()

    run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=lambda r: fixed(ids[0], primary_topic="second"))),
        run_id=run_id,
    )

    with session_factory() as session:
        summaries = list(session.scalars(select(ArticleSummaryRow)).all())
    assert len(summaries) == 1
    assert summaries[0].primary_topic == "second"


def test_one_llm_calls_row_per_article(session_factory, config, run_id) -> None:
    add_articles(session_factory, run_id, *fetched_articles(3))
    run_stage(session_factory, config=config, client=a_client(), run_id=run_id)

    with session_factory() as session:
        calls = list(session.scalars(select(LLMCallRow)).all())

    assert len(calls) == 3
    assert {call.operation for call in calls} == {constants.LLM_OPERATION_SUMMARY}
    assert {call.article_count for call in calls} == {1}
    assert all(call.prompt_version == summarize_prompt.VERSION for call in calls)


# ---------------------------------------------------------------------------
# Spec 13.5: the application owns article identity
# ---------------------------------------------------------------------------


def test_a_mis_echoed_article_id_is_overwritten_with_ours(
    session_factory, config, run_id
) -> None:
    """Trusting the echo would write a summary onto the wrong row -- or, given
    the foreign key, abort the run."""
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    wrong = fixed("00000000-0000-0000-0000-000000000000")
    fake = FakeLlm(responder=lambda request: wrong)

    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    assert outcome.summary_ids == (ids[0],)
    with session_factory() as session:
        assert session.get(ArticleSummaryRow, ids[0]) is not None
        assert session.get(ArticleSummaryRow, "00000000-0000-0000-0000-000000000000") is None


# ---------------------------------------------------------------------------
# Spec 15.2: item-level failure isolation
# ---------------------------------------------------------------------------


def test_one_articles_failure_does_not_disturb_the_others(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(3))
    failing = ids[0]

    def responder(request: LlmRequest) -> Any:
        payload = "\n".join(
            part.text or "" for content in request.contents for part in content.parts or ()
        )
        if failing in payload:
            return genai_errors.APIError(503, {"error": {"message": "down"}})
        return deterministic_responder(request)

    outcome = run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=responder)),
        run_id=run_id,
    )

    assert outcome.failed_ids == (failing,)
    assert sorted(outcome.summary_ids) == sorted(ids[1:])
    assert outcome.errors == {"LLM_TRANSIENT_PROVIDER_ERROR": 1}
    # The failed one stays `fetched`, so the next run retries it (spec 15.4).
    assert article(session_factory, failing).status == constants.ARTICLE_STATE_FETCHED


def test_a_failed_article_still_records_its_llm_calls_row(
    session_factory, config, run_id
) -> None:
    add_articles(session_factory, run_id, *fetched_articles(1))
    fake = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    with session_factory() as session:
        calls = list(session.scalars(select(LLMCallRow)).all())
    assert len(calls) == 1
    assert calls[0].status == constants.LLM_CALL_STATUS_FAILED


def test_all_failed_is_reported_to_the_caller(session_factory, config, run_id) -> None:
    add_articles(session_factory, run_id, *fetched_articles(2))
    fake = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))
    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert outcome.all_failed


def test_a_fetched_article_with_no_body_is_marked_failed_not_sent(
    session_factory, config, run_id
) -> None:
    """Sending an empty prompt to a model is worse than admitting the bug."""
    ids = add_articles(
        session_factory,
        run_id,
        {"status": constants.ARTICLE_STATE_FETCHED, "extracted_content": "   "},
    )
    fake = FakeLlm()

    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    assert fake.call_count == 0
    assert outcome.skipped_empty_body == (ids[0],)
    row = article(session_factory, ids[0])
    assert row.status == constants.ARTICLE_STATE_FAILED
    assert row.last_error_code == constants.ERROR_CONTENT_EXTRACTION_EMPTY


def test_a_carry_over_fetched_article_resumes(session_factory, config, run_id) -> None:
    """Spec 15.4: an article left `fetched` by an interrupted run is summarized
    even though this run fetched nothing."""
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    outcome = run_stage(
        session_factory, config=config, client=a_client(), run_id=run_id, article_ids=[]
    )
    assert outcome.summary_ids == (ids[0],)


# ---------------------------------------------------------------------------
# Durable progress (incident 2026-07-27)
#
# The stage used to write everything at stage end, so the single commit was
# all-or-nothing: the real run was killed 8 minutes into 62 articles and lost
# ~20 finished summaries plus their telemetry. These tests pin the per-article
# commit and the resumption that only becomes true once it exists.
# ---------------------------------------------------------------------------


class ProcessKilled(BaseException):
    """Stands in for the SIGINT that ended the 2026-07-27 run.

    A `BaseException` on purpose. Anything deriving from `Exception` is caught
    by the client and turned into an ordinary failed `CallOutcome`, which is
    emphatically *not* what an interrupted process looks like.
    """


def crash_after(count: int) -> Callable[[LlmRequest], Any]:
    """A responder that answers `count` calls, then dies on every one after."""
    answered = 0

    def responder(request: LlmRequest) -> Any:
        nonlocal answered
        if answered >= count:
            return ProcessKilled("killed mid-stage")
        answered += 1
        return deterministic_responder(request)

    return responder


def run_stage_until_killed(
    session_factory: Callable[[], Session],
    *,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    **kwargs: Any,
) -> None:
    """Drive the stage through a session scoped exactly like the real one.

    `IngestionDependencies.session_scope` rolls back and closes on any
    exception, so anything the stage did not commit itself is gone -- which is
    the whole point of the assertions below.
    """

    async def go() -> None:
        session = session_factory()
        try:
            await summarize_articles(
                session, config=config, client=client, run_id=run_id, now=NOW, **kwargs
            )
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    asyncio.run(go())


@pytest.fixture
def serial_config(tmp_path: Path) -> Config:
    """Concurrency 1, so "the first two articles" is a deterministic claim."""
    return make_llm_config(tmp_path, processing={"summarization_concurrency": 1})


def test_summaries_completed_before_a_kill_survive_the_rollback(
    session_factory, serial_config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(4))

    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=serial_config,
            client=a_client(FakeLlm(responder=crash_after(2))),
            run_id=run_id,
        )

    with session_factory() as session:
        summaries = list(session.scalars(select(ArticleSummaryRow)).all())
        scores = list(session.scalars(select(ArticleScoreRow)).all())
    assert {row.article_id for row in summaries} == set(ids[:2])
    assert {row.article_id for row in scores} == set(ids[:2])

    assert [article(session_factory, i).status for i in ids] == [
        constants.ARTICLE_STATE_SUMMARIZED,
        constants.ARTICLE_STATE_SUMMARIZED,
        constants.ARTICLE_STATE_FETCHED,
        constants.ARTICLE_STATE_FETCHED,
    ]


def test_the_telemetry_of_completed_calls_survives_a_kill(
    session_factory, serial_config, run_id
) -> None:
    """The run also lost its `llm_calls` rows, which is what made the incident
    hard to reconstruct afterwards."""
    add_articles(session_factory, run_id, *fetched_articles(4))

    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=serial_config,
            client=a_client(FakeLlm(responder=crash_after(3))),
            run_id=run_id,
        )

    with session_factory() as session:
        calls = list(session.scalars(select(LLMCallRow)).all())
    assert len(calls) == 3
    assert {row.status for row in calls} == {constants.LLM_CALL_STATUS_SUCCEEDED}


def test_a_re_run_after_a_kill_summarizes_only_what_is_left(
    session_factory, serial_config, run_id
) -> None:
    """Spec 15.4's resumption: the state filter must make the second run do the
    remaining work and nothing else."""
    ids = add_articles(session_factory, run_id, *fetched_articles(4))
    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=serial_config,
            client=a_client(FakeLlm(responder=crash_after(2))),
            run_id=run_id,
        )

    resumed = FakeLlm()
    outcome = run_stage(
        session_factory, config=serial_config, client=a_client(resumed), run_id=run_id
    )

    assert outcome.considered == 2
    assert resumed.call_count == 2, "the two committed articles must not be re-sent"
    assert set(outcome.summary_ids) == set(ids[2:])
    assert set(article_ids_in("\n".join(resumed.payloads))) == set(ids[2:])


def test_a_kill_then_a_re_run_leaves_no_duplicate_rows(
    session_factory, serial_config, run_id
) -> None:
    """The re-run contract `RankSelectAgent` depends on: exactly one summary and
    one full-content score per article, however many times the stage crashed."""
    ids = add_articles(session_factory, run_id, *fetched_articles(4))
    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=serial_config,
            client=a_client(FakeLlm(responder=crash_after(2))),
            run_id=run_id,
        )
    run_stage(session_factory, config=serial_config, client=a_client(), run_id=run_id)

    with session_factory() as session:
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
    assert sorted(scores) == sorted(ids)
    assert len(summaries) == len(set(summaries))
    assert len(scores) == len(set(scores))


def test_every_article_is_committed_before_the_next_call_starts(
    session_factory, serial_config, run_id
) -> None:
    """Committed *as it completes*, not batched at stage end: a separate
    connection can see article N's summary while article N+1 is still in
    flight."""
    add_articles(session_factory, run_id, *fetched_articles(3))
    visible: list[int] = []

    def responder(request: LlmRequest) -> Any:
        with session_factory() as observer:
            visible.append(len(list(observer.scalars(select(ArticleSummaryRow)).all())))
        return deterministic_responder(request)

    run_stage(
        session_factory,
        config=serial_config,
        client=a_client(FakeLlm(responder=responder)),
        run_id=run_id,
    )
    assert visible == [0, 1, 2]


def test_each_llm_call_row_is_stamped_when_that_call_finished(
    session_factory, serial_config, run_id
) -> None:
    """The 2026-07-27 run's four classification rows shared a byte-identical
    `created_at` because every row took the stage-start anchor. Each row is now
    stamped from the clock at the moment it is persisted."""
    add_articles(session_factory, run_id, *fetched_articles(3))
    ticks = iter(
        [NOW + timedelta(seconds=20), NOW + timedelta(seconds=41), NOW + timedelta(seconds=63)]
    )

    run_stage(
        session_factory,
        config=serial_config,
        client=a_client(),
        run_id=run_id,
        clock=lambda: next(ticks),
    )

    with session_factory() as session:
        stamps = sorted(row.created_at for row in session.scalars(select(LLMCallRow)).all())
    assert stamps == [
        (NOW + timedelta(seconds=20)).replace(tzinfo=None),
        (NOW + timedelta(seconds=41)).replace(tzinfo=None),
        (NOW + timedelta(seconds=63)).replace(tzinfo=None),
    ]
    assert len(set(stamps)) == 3


def test_the_clock_defaults_to_real_time_so_rows_are_not_all_identical(
    session_factory, serial_config, run_id
) -> None:
    """No `clock` injected: the rows must still not share one timestamp by
    construction, which is what `now=` alone used to guarantee."""
    add_articles(session_factory, run_id, *fetched_articles(2))
    run_stage(session_factory, config=serial_config, client=a_client(), run_id=run_id)

    with session_factory() as session:
        rows = list(session.scalars(select(LLMCallRow)).all())
    assert all(row.created_at != NOW.replace(tzinfo=None) for row in rows)
