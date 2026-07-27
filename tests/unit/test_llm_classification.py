"""Unit tests for `llm.classification` -- spec 11.8, end to end minus the ADK.

Uses a real migrated SQLite database under `tmp_path` and a `FakeLlm`, so every
rule spec 11.8 states is exercised against real rows and real batching.
"""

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
from blogbrief.db.models import LLMCall as LLMCallRow
from blogbrief.llm.classification import ClassificationOutcome, classify_previews
from blogbrief.llm.client import StructuredLlmClient
from blogbrief.llm.fake import FakeLlm, article_ids_in, deterministic_responder
from blogbrief.prompts import classify as classify_prompt
from blogbrief.schemas import ArticleScore, ClassificationBatch
from tests.llm_helpers import NOW, add_articles, make_llm_config, seed_run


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
) -> ClassificationOutcome:
    async def go() -> ClassificationOutcome:
        with session_factory() as session:
            outcome = await classify_previews(
                session, config=config, client=client, run_id=run_id, now=NOW, **kwargs
            )
            session.commit()
            return outcome

    return asyncio.run(go())


def scores_of(session_factory: Callable[[], Session]) -> list[ArticleScoreRow]:
    with session_factory() as session:
        return list(session.scalars(select(ArticleScoreRow)).all())


def article(session_factory: Callable[[], Session], article_id: str) -> ArticleRow:
    with session_factory() as session:
        row = session.get(ArticleRow, article_id)
        assert row is not None
        return row


def fixed(**by_id: dict[str, Any]) -> Callable[[LlmRequest], ClassificationBatch]:
    """A responder that returns exactly the dimension values a test names."""

    def responder(request: LlmRequest) -> ClassificationBatch:
        payload = "\n".join(
            part.text or "" for content in request.contents for part in content.parts or ()
        )
        scores = []
        for article_id in article_ids_in(payload):
            spec = by_id.get(article_id, {})
            scores.append(
                ArticleScore(
                    article_id=article_id,
                    topics=spec.get("topics", ["rag"]),
                    relevance=spec.get("relevance", 0.9),
                    technical_depth=spec.get("technical_depth", 0.8),
                    commentary_value=spec.get("commentary_value", 0.2),
                    practical_value=spec.get("practical_value", 0.6),
                    novelty=spec.get("novelty", 0.4),
                    fetch_full_text=spec.get("fetch_full_text", False),
                    reason=spec.get("reason", "fixed"),
                )
            )
        return ClassificationBatch(scores=scores)

    return responder


# ---------------------------------------------------------------------------
# Nothing to do
# ---------------------------------------------------------------------------


def test_no_eligible_articles_makes_no_call(session_factory, config, run_id) -> None:
    fake = FakeLlm()
    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert outcome == ClassificationOutcome()
    assert fake.call_count == 0


def test_an_already_classified_article_is_left_alone(session_factory, config, run_id) -> None:
    ids = add_articles(
        session_factory, run_id, {"status": constants.ARTICLE_STATE_PREFILTERED}
    )
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert fake.call_count == 0
    assert article(session_factory, ids[0]).status == constants.ARTICLE_STATE_PREFILTERED


# ---------------------------------------------------------------------------
# Spec 13.5: batching
# ---------------------------------------------------------------------------


def test_articles_are_batched_at_the_configured_size(session_factory, config, run_id) -> None:
    """`classification_batch_size` is 2 in the test config, so five articles
    are three calls -- not one giant request (spec 18)."""
    add_articles(session_factory, run_id, *({"slug": f"p{i}"} for i in range(5)))
    fake = FakeLlm()

    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    assert fake.call_count == 3
    assert outcome.batches == 3
    assert [len(article_ids_in(payload)) for payload in fake.payloads] == [2, 2, 1]
    assert len(outcome.scored_ids) == 5


def test_every_article_appears_in_exactly_one_batch(session_factory, config, run_id) -> None:
    ids = add_articles(session_factory, run_id, *({"slug": f"p{i}"} for i in range(5)))
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    seen = [article_id for payload in fake.payloads for article_id in article_ids_in(payload)]
    assert sorted(seen) == sorted(ids)


def test_a_batch_size_of_zero_is_treated_as_one(session_factory, tmp_path, run_id) -> None:
    """Configuration validation rejects it, but the orchestrator must not
    divide by it either."""
    config = make_llm_config(tmp_path, llm={"classification_batch_size": 0})
    add_articles(session_factory, run_id, {"slug": "a"}, {"slug": "b"})
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert fake.call_count == 2


# ---------------------------------------------------------------------------
# Spec 11.8: the fetch rule
# ---------------------------------------------------------------------------


def test_high_relevance_becomes_prefiltered(session_factory, config, run_id) -> None:
    ids = add_articles(session_factory, run_id, {"slug": "good"})
    client = a_client(FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.9}})))

    outcome = run_stage(session_factory, config=config, client=client, run_id=run_id)

    assert outcome.to_fetch_ids == (ids[0],)
    assert article(session_factory, ids[0]).status == constants.ARTICLE_STATE_PREFILTERED


def test_low_relevance_becomes_irrelevant(session_factory, config, run_id) -> None:
    """Spec 11.8: "Articles below both conditions transition to `irrelevant`
    and are not fetched"; the default threshold is 0.40."""
    ids = add_articles(session_factory, run_id, {"slug": "meh"})
    client = a_client(
        FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.1, "fetch_full_text": False}}))
    )

    outcome = run_stage(session_factory, config=config, client=client, run_id=run_id)

    assert outcome.irrelevant_ids == (ids[0],)
    assert outcome.to_fetch_ids == ()
    assert article(session_factory, ids[0]).status == constants.ARTICLE_STATE_IRRELEVANT


def test_fetch_full_text_overrides_a_low_relevance_score(session_factory, config, run_id) -> None:
    """Spec 11.8's first condition: "`fetch_full_text` is true"."""
    ids = add_articles(session_factory, run_id, {"slug": "terse"})
    client = a_client(
        FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.05, "fetch_full_text": True}}))
    )

    outcome = run_stage(session_factory, config=config, client=client, run_id=run_id)
    assert outcome.to_fetch_ids == (ids[0],)


def test_relevance_exactly_at_the_threshold_is_fetched(session_factory, tmp_path, run_id) -> None:
    """Spec 11.8's second condition is `>=`, not `>`."""
    config = make_llm_config(tmp_path, editorial={"fetch_full_text_threshold": 0.4})
    ids = add_articles(session_factory, run_id, {"slug": "edge"})
    client = a_client(FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.4}})))

    outcome = run_stage(session_factory, config=config, client=client, run_id=run_id)
    assert outcome.to_fetch_ids == (ids[0],)


def test_the_threshold_is_read_from_configuration(session_factory, tmp_path, run_id) -> None:
    config = make_llm_config(tmp_path, editorial={"fetch_full_text_threshold": 0.95})
    ids = add_articles(session_factory, run_id, {"slug": "strict"})
    client = a_client(FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.9}})))

    outcome = run_stage(session_factory, config=config, client=client, run_id=run_id)
    assert outcome.irrelevant_ids == (ids[0],)


# ---------------------------------------------------------------------------
# Spec 11.8's opening sentence: complete feed content short-circuits
# ---------------------------------------------------------------------------


def test_complete_feed_content_skips_the_classifier(session_factory, config, run_id) -> None:
    """Spec 11.8: "Articles with complete feed content MAY skip directly to
    full-content scoring and summarization"."""
    ids = add_articles(
        session_factory,
        run_id,
        {"slug": "complete", "feed_content_complete": True},
        {"slug": "partial", "feed_content_complete": False},
    )
    fake = FakeLlm()

    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    assert outcome.feed_complete_ids == (ids[0],)
    assert article(session_factory, ids[0]).status == constants.ARTICLE_STATE_PREFILTERED
    # Only the incomplete one was sent to the model.
    assert article_ids_in(fake.payloads[0]) == [ids[1]]


# ---------------------------------------------------------------------------
# Persistence (spec 9.2, 11.12)
# ---------------------------------------------------------------------------


def test_a_score_row_is_written_with_the_computed_final_score(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, {"slug": "scored"})
    client = a_client(
        FakeLlm(
            responder=fixed(
                **{
                    ids[0]: {
                        "relevance": 0.8,
                        "technical_depth": 0.6,
                        "commentary_value": 0.4,
                        "practical_value": 0.5,
                        "novelty": 0.2,
                        "topics": ["rag", "databases"],
                    }
                }
            )
        )
    )
    run_stage(session_factory, config=config, client=client, run_id=run_id)

    rows = scores_of(session_factory)
    assert len(rows) == 1
    row = rows[0]
    assert row.stage == constants.SCORE_STAGE_PREVIEW
    assert row.provider == constants.LLM_PROVIDER_GOOGLE
    assert row.prompt_version == classify_prompt.VERSION
    assert json.loads(row.topics_json) == ["rag", "databases"]
    expected = 0.50 * 0.8 + 0.25 * (0.70 * 0.6 + 0.30 * 0.4) + 0.15 * 0.5 + 0.10 * 0.2
    assert row.final_score == pytest.approx(expected)


def test_rescoring_under_the_same_prompt_version_updates_in_place(
    session_factory, config, run_id
) -> None:
    """`uq_article_scores_identity` is the natural key; a resumed run must not
    accumulate duplicate rows."""
    ids = add_articles(session_factory, run_id, {"slug": "twice"})
    client = a_client(FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.9}})))
    run_stage(session_factory, config=config, client=client, run_id=run_id)

    # Put it back to `discovered` and classify again.
    with session_factory() as session:
        row = session.get(ArticleRow, ids[0])
        assert row is not None
        row.status = constants.ARTICLE_STATE_DISCOVERED
        session.commit()

    client = a_client(FakeLlm(responder=fixed(**{ids[0]: {"relevance": 0.5}})))
    run_stage(session_factory, config=config, client=client, run_id=run_id)

    rows = scores_of(session_factory)
    assert len(rows) == 1
    assert rows[0].relevance == 0.5


def test_one_llm_calls_row_is_written_per_batch(session_factory, config, run_id) -> None:
    """Spec 9.2 and plan §5: `llm_calls` is the queryable local complement to
    Cloud Trace."""
    add_articles(session_factory, run_id, *({"slug": f"p{i}"} for i in range(3)))
    run_stage(session_factory, config=config, client=a_client(), run_id=run_id)

    with session_factory() as session:
        calls = list(session.scalars(select(LLMCallRow)).all())

    assert len(calls) == 2
    assert {call.operation for call in calls} == {constants.LLM_OPERATION_CLASSIFICATION}
    assert [call.article_count for call in calls] == [2, 1]
    assert all(call.status == constants.LLM_CALL_STATUS_SUCCEEDED for call in calls)
    assert all(call.prompt_version == classify_prompt.VERSION for call in calls)
    assert all(call.run_id == run_id for call in calls)
    assert all(call.input_tokens and call.output_tokens for call in calls)


# ---------------------------------------------------------------------------
# Spec 13.5: identity is by stable application ID
# ---------------------------------------------------------------------------


def test_a_score_for_an_article_we_never_sent_is_ignored(
    session_factory, config, run_id
) -> None:
    add_articles(session_factory, run_id, {"slug": "real"})

    def responder(request: LlmRequest) -> ClassificationBatch:
        return ClassificationBatch(
            scores=[
                ArticleScore(
                    article_id="00000000-0000-0000-0000-000000000000",
                    topics=["x"],
                    relevance=0.9,
                    technical_depth=0.9,
                    commentary_value=0.9,
                    practical_value=0.9,
                    novelty=0.9,
                    reason="hallucinated",
                )
            ]
        )

    outcome = run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=responder)),
        run_id=run_id,
    )
    assert outcome.scored_ids == ()
    assert scores_of(session_factory) == []


def test_an_article_the_model_omitted_stays_discovered(session_factory, config, run_id) -> None:
    """A silently dropped article must be retried, not quietly lost."""
    ids = add_articles(session_factory, run_id, {"slug": "a"}, {"slug": "b"})

    def responder(request: LlmRequest) -> ClassificationBatch:
        payload = "\n".join(
            part.text or "" for content in request.contents for part in content.parts or ()
        )
        first = article_ids_in(payload)[0]
        return fixed()(request).model_copy(
            update={"scores": [s for s in fixed()(request).scores if s.article_id == first]}
        )

    outcome = run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=responder)),
        run_id=run_id,
    )

    assert len(outcome.scored_ids) == 1
    assert len(outcome.unscored_ids) == 1
    omitted = outcome.unscored_ids[0]
    assert omitted in ids
    assert article(session_factory, omitted).status == constants.ARTICLE_STATE_DISCOVERED


# ---------------------------------------------------------------------------
# Spec 15.2/15.4: failure isolation and resumption
# ---------------------------------------------------------------------------


def test_a_failed_batch_leaves_its_articles_discovered_and_the_others_scored(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *({"slug": f"p{i}"} for i in range(4)))
    calls: list[int] = []

    def responder(request: LlmRequest) -> Any:
        calls.append(1)
        if len(calls) == 1:
            return genai_errors.APIError(503, {"error": {"message": "down"}})
        return fixed()(request)

    outcome = run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=responder)),
        run_id=run_id,
    )

    assert outcome.batches == 2
    assert outcome.failed_batches == 1
    assert outcome.errors == {"LLM_TRANSIENT_PROVIDER_ERROR": 1}
    assert len(outcome.scored_ids) == 2
    assert len(outcome.unscored_ids) == 2

    statuses = [article(session_factory, article_id).status for article_id in ids]
    assert statuses.count(constants.ARTICLE_STATE_DISCOVERED) == 2


def test_a_failed_batch_still_records_its_llm_calls_row(session_factory, config, run_id) -> None:
    add_articles(session_factory, run_id, {"slug": "a"})
    fake = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    with session_factory() as session:
        calls = list(session.scalars(select(LLMCallRow)).all())
    assert len(calls) == 1
    assert calls[0].status == constants.LLM_CALL_STATUS_FAILED
    assert calls[0].error_code == "LLM_TRANSIENT_PROVIDER_ERROR"


def test_all_batches_failed_is_reported_to_the_caller(session_factory, config, run_id) -> None:
    add_articles(session_factory, run_id, {"slug": "a"}, {"slug": "b"}, {"slug": "c"})
    fake = FakeLlm(responder=lambda request: genai_errors.APIError(500, {}))
    outcome = run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)
    assert outcome.all_batches_failed


def test_a_leftover_discovered_article_resumes_on_a_later_run(
    session_factory, config, run_id
) -> None:
    """Spec 15.4 lists `discovered` as resumable, so an article this run's
    discovery stage did not list is still classified."""
    ids = add_articles(session_factory, run_id, {"slug": "leftover"})

    outcome = run_stage(
        session_factory,
        config=config,
        client=a_client(),
        run_id=run_id,
        article_ids=[],  # this run discovered nothing new
    )
    assert outcome.scored_ids == (ids[0],)


# ---------------------------------------------------------------------------
# Prompt inputs come from the database, not from state
# ---------------------------------------------------------------------------


def test_the_prompt_carries_the_source_name_tags_and_excerpt_from_sqlite(
    session_factory, config, run_id
) -> None:
    add_articles(
        session_factory,
        run_id,
        {
            "slug": "rich",
            "title": "Chunking is the whole game",
            "feed_excerpt": "A short teaser about chunking.",
        },
    )
    fake = FakeLlm()
    run_stage(session_factory, config=config, client=a_client(fake), run_id=run_id)

    payload = fake.payloads[0]
    assert "Chunking is the whole game" in payload
    assert "Example Engineering [backend, ml]" in payload
    assert "A short teaser about chunking." in payload


# ---------------------------------------------------------------------------
# Durable progress (incident 2026-07-27)
#
# Sequential batches, so there is no concurrency question here -- only
# durability. A real run classifies ~25 batches back to back, and losing
# batches 1-19 because batch 20 died is the same bug the summarization stage
# actually hit.
# ---------------------------------------------------------------------------


class ProcessKilled(BaseException):
    """Stands in for the SIGINT that ended the 2026-07-27 run.

    A `BaseException`: anything deriving from `Exception` is absorbed by the
    client into an ordinary failed `CallOutcome`, which is a *handled* batch
    failure and therefore not what is being tested here.
    """


def crash_after_batches(count: int) -> Callable[[LlmRequest], Any]:
    """Answer `count` batches, then die on every batch after."""
    answered = 0

    def responder(request: LlmRequest) -> Any:
        nonlocal answered
        if answered >= count:
            return ProcessKilled("killed mid-stage")
        answered += 1
        payload = "\n".join(
            part.text or "" for content in request.contents for part in content.parts or ()
        )
        return ClassificationBatch(
            scores=[
                ArticleScore(
                    article_id=article_id,
                    topics=["rag"],
                    relevance=0.9,
                    technical_depth=0.8,
                    commentary_value=0.4,
                    practical_value=0.7,
                    novelty=0.5,
                    fetch_full_text=True,
                    reason="committed before the kill",
                )
                for article_id in article_ids_in(payload)
            ]
        )

    return responder


def run_stage_until_killed(
    session_factory: Callable[[], Session],
    *,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    **kwargs: Any,
) -> None:
    """Drive the stage through a session scoped exactly like the real one."""

    async def go() -> None:
        session = session_factory()
        try:
            await classify_previews(
                session, config=config, client=client, run_id=run_id, now=NOW, **kwargs
            )
            session.commit()
        except BaseException:
            session.rollback()
            raise
        finally:
            session.close()

    asyncio.run(go())


def test_batches_completed_before_a_kill_survive_the_rollback(
    session_factory, config, run_id
) -> None:
    # `classification_batch_size` is 2 in the test config, so six articles are
    # three batches; the third one dies.
    ids = add_articles(session_factory, run_id, *({"slug": f"a{i}"} for i in range(6)))

    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=config,
            client=a_client(FakeLlm(responder=crash_after_batches(2))),
            run_id=run_id,
        )

    scored = {row.article_id for row in scores_of(session_factory)}
    assert len(scored) == 4
    assert all(
        article(session_factory, i).status == constants.ARTICLE_STATE_PREFILTERED for i in ids[:4]
    )
    assert all(
        article(session_factory, i).status == constants.ARTICLE_STATE_DISCOVERED for i in ids[4:]
    )


def test_the_telemetry_of_completed_batches_survives_a_kill(
    session_factory, config, run_id
) -> None:
    add_articles(session_factory, run_id, *({"slug": f"a{i}"} for i in range(6)))

    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=config,
            client=a_client(FakeLlm(responder=crash_after_batches(2))),
            run_id=run_id,
        )

    with session_factory() as session:
        calls = list(session.scalars(select(LLMCallRow)).all())
    assert len(calls) == 2
    assert {row.article_count for row in calls} == {2}


def test_a_re_run_after_a_kill_classifies_only_what_is_left(
    session_factory, config, run_id
) -> None:
    """Spec 15.4: a classified article is no longer `discovered`, so the state
    filter alone makes the re-run do exactly the remaining work."""
    ids = add_articles(session_factory, run_id, *({"slug": f"a{i}"} for i in range(6)))
    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=config,
            client=a_client(FakeLlm(responder=crash_after_batches(2))),
            run_id=run_id,
        )

    resumed = FakeLlm()
    outcome = run_stage(session_factory, config=config, client=a_client(resumed), run_id=run_id)

    assert outcome.considered == 2
    assert resumed.call_count == 1, "one batch of the two survivors, not four batches"
    assert set(article_ids_in("\n".join(resumed.payloads))) == set(ids[4:])


def test_a_kill_then_a_re_run_leaves_no_duplicate_preview_scores(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *({"slug": f"a{i}"} for i in range(6)))
    with pytest.raises(ProcessKilled):
        run_stage_until_killed(
            session_factory,
            config=config,
            client=a_client(FakeLlm(responder=crash_after_batches(2))),
            run_id=run_id,
        )
    run_stage(session_factory, config=config, client=a_client(), run_id=run_id)

    scored = [row.article_id for row in scores_of(session_factory)]
    assert sorted(scored) == sorted(ids)
    assert len(scored) == len(set(scored))


def test_each_batch_is_committed_before_the_next_one_starts(
    session_factory, config, run_id
) -> None:
    add_articles(session_factory, run_id, *({"slug": f"a{i}"} for i in range(6)))
    visible: list[int] = []

    def responder(request: LlmRequest) -> Any:
        with session_factory() as observer:
            visible.append(len(list(observer.scalars(select(ArticleScoreRow)).all())))
        return deterministic_responder(request)

    run_stage(
        session_factory,
        config=config,
        client=a_client(FakeLlm(responder=responder)),
        run_id=run_id,
    )
    assert visible == [0, 2, 4], f"batches must land as they go, saw {visible}"


def test_each_batch_row_is_stamped_when_that_batch_finished(
    session_factory, config, run_id
) -> None:
    """The reported anomaly: the real run's four classification rows all shared
    `16:54:29.526608` even though each call took ~20s."""
    add_articles(session_factory, run_id, *({"slug": f"a{i}"} for i in range(6)))
    ticks = iter(
        [NOW + timedelta(seconds=21), NOW + timedelta(seconds=44), NOW + timedelta(seconds=66)]
    )

    run_stage(
        session_factory,
        config=config,
        client=a_client(),
        run_id=run_id,
        clock=lambda: next(ticks),
    )

    with session_factory() as session:
        stamps = sorted(row.created_at for row in session.scalars(select(LLMCallRow)).all())
    assert len(set(stamps)) == 3
    assert stamps[0] == (NOW + timedelta(seconds=21)).replace(tzinfo=None)
    assert stamps[-1] == (NOW + timedelta(seconds=66)).replace(tzinfo=None)
