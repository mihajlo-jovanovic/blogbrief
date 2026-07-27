#!/usr/bin/env python
"""Verify M5's three LLM stages against **real Gemini**. Run this by hand.

Nothing in the test suite may make a network call, so this script is the only
place a real model is exercised. It makes three live calls -- one classify
batch, one article summary, one synthesis -- against an in-memory-only SQLite
database in a temporary directory, prints what came back, and exits nonzero if
any stage failed.

    # Vertex AI (the deployed path: ADC, no API key)
    gcloud auth application-default login          # once
    export GOOGLE_GENAI_USE_VERTEXAI=true
    export GOOGLE_CLOUD_PROJECT=<your-project>
    export GOOGLE_CLOUD_LOCATION=us-central1
    uv run python deployment/verify_llm_stages.py

    # or the Gemini API instead
    export GOOGLE_API_KEY=<key>
    uv run python deployment/verify_llm_stages.py

Options:

    --model gemini-2.5-flash    use one model for all three stages
    --classification-model / --summarization-model / --synthesis-model
    --verbose                   show the prompts and full JSON responses

Cost: three calls, roughly a cent on gemini-2.5-pro (M0 measured ~$0.003 for a
single trivial call).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.orm import sessionmaker

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.engine import create_application_engine
from blogbrief.db.migrations import upgrade_to_head
from blogbrief.db.models import Article, Run, Source
from blogbrief.llm import synthesis
from blogbrief.llm.classification import classify_previews
from blogbrief.llm.client import StructuredLlmClient
from blogbrief.llm.summarization import summarize_articles
from blogbrief.logging_config import configure_logging
from blogbrief.prompts import synthesize as synthesize_prompt
from blogbrief.schemas import DailyBrief

NOW = datetime.now(UTC).replace(tzinfo=None)

ARTICLE = {
    "title": "What we learned putting a vector index behind a 40k-document corpus",
    "body": """\
We spent the last quarter replacing a keyword index with a vector one, and the
result was not what the benchmarks promised. Chunking dominated everything.

Fixed-size 512-token splits, the default in every tutorial, cut sentences in
half and produced embeddings that matched nothing in particular. Recall@10 sat
at 61%. Moving to a sentence-window strategy -- embed one sentence, retrieve
with two sentences of context on either side -- took recall to 72% at the same
token budget. The tradeoff is index size: the window index was 2.3x larger and
took 4x longer to build.

Reranking mattered less than we expected. A cross-encoder rerank of the top 50
added 3 points of recall and 180ms of p95 latency. We shipped it behind a flag
and turned it off for the interactive path.

The uncomfortable finding: for 18% of queries the keyword index still won
outright, and those were the queries with exact identifiers in them -- error
codes, config keys, function names. We now run both and merge. Anyone telling
you to replace lexical search with embeddings has not measured their own
traffic.
""",
}

SECOND_TITLE = "Why our incident review template has one question fewer"


def build_config(args: argparse.Namespace, tmp: Path) -> Config:
    return Config.model_validate(
        {
            "version": 1,
            "interests": [
                "retrieval-augmented generation",
                "search and ranking",
                "production engineering practice",
            ],
            "sources": [
                {
                    "id": "example",
                    "name": "Example Engineering",
                    "url": "https://blog.example.test/",
                    "tags": ["backend", "ml"],
                }
            ],
            "llm": {
                "provider": constants.LLM_PROVIDER_GOOGLE,
                "classification_model": args.classification_model or args.model,
                "summarization_model": args.summarization_model or args.model,
                "synthesis_model": args.synthesis_model or args.model,
                "classification_batch_size": 10,
            },
            "paths": {
                "blogwatcher_database": str(tmp / "blogwatcher.db"),
                "application_database": str(tmp / "blogbrief.db"),
                "reports_directory": str(tmp / "reports"),
                "lock_file": str(tmp / "lock"),
            },
        }
    )


def seed(session_factory: Any) -> tuple[str, list[str]]:
    """One source, one run, two articles with real bodies."""
    with session_factory() as session:
        session.add(
            Source(
                id="example",
                name="Example Engineering",
                url="https://blog.example.test/",
                canonical_url="https://blog.example.test/",
                enabled=True,
                config_hash="verify",
                created_at=NOW,
                updated_at=NOW,
            )
        )
        run = Run(
            started_at=NOW,
            status=constants.RUN_STATUS_RUNNING,
            trigger=constants.RUN_TRIGGER_MANUAL,
            config_hash="verify",
            first_successful_run=True,
        )
        session.add(run)
        session.flush()

        ids = []
        for index, (title, body) in enumerate(
            [
                (ARTICLE["title"], ARTICLE["body"]),
                (SECOND_TITLE, ARTICLE["body"]),
            ]
        ):
            article = Article(
                source_id="example",
                title=title,
                original_url=f"https://blog.example.test/post-{index}",
                canonical_url=f"https://blog.example.test/post-{index}",
                discovered_at=NOW,
                first_seen_run_id=run.id,
                status=constants.ARTICLE_STATE_DISCOVERED,
                extracted_content=body,
                created_at=NOW,
                updated_at=NOW,
            )
            session.add(article)
            session.flush()
            ids.append(article.id)
        session.commit()
        return run.id, ids


async def main(args: argparse.Namespace) -> int:
    configure_logging(verbose=args.verbose)
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="blogbrief-verify-") as raw_tmp:
        tmp = Path(raw_tmp)
        config = build_config(args, tmp)
        upgrade_to_head(tmp / "blogbrief.db")
        engine = create_application_engine(tmp / "blogbrief.db")
        session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        run_id, article_ids = seed(session_factory)

        # -- 1. classification (spec 11.8) --------------------------------
        print("\n=== 1/3 classify ===")
        client = StructuredLlmClient.from_config(
            config, constants.LLM_OPERATION_CLASSIFICATION
        )
        print(f"model: {client.model_name}")
        with session_factory() as session:
            outcome = await classify_previews(
                session, config=config, client=client, run_id=run_id
            )
            session.commit()
        print(
            f"scored={len(outcome.scored_ids)} to_fetch={len(outcome.to_fetch_ids)} "
            f"irrelevant={len(outcome.irrelevant_ids)} "
            f"tokens={outcome.input_tokens}/{outcome.output_tokens} "
            f"latency={[r.latency_ms for r in outcome.records]}ms"
        )
        if outcome.failed_batches:
            failures.append(f"classification: {outcome.errors}")

        # Pretend the fetch stage ran: the bodies are already stored.
        with session_factory() as session:
            for article_id in article_ids:
                article = session.get(Article, article_id)
                if article is not None and article.status != constants.ARTICLE_STATE_IRRELEVANT:
                    article.status = constants.ARTICLE_STATE_FETCHED
            session.commit()

        # -- 2. summarization (spec 11.11) --------------------------------
        print("\n=== 2/3 summarize ===")
        client = StructuredLlmClient.from_config(config, constants.LLM_OPERATION_SUMMARY)
        print(f"model: {client.model_name}")
        with session_factory() as session:
            summarized = await summarize_articles(
                session, config=config, client=client, run_id=run_id
            )
            session.commit()
        print(
            f"summarized={len(summarized.summary_ids)} failed={len(summarized.failed_ids)} "
            f"tokens={summarized.input_tokens}/{summarized.output_tokens} "
            f"latency={[r.latency_ms for r in summarized.records]}ms"
        )
        if summarized.errors:
            failures.append(f"summarization: {summarized.errors}")

        with session_factory() as session:
            for item in synthesis.load_selected_articles(session, summarized.summary_ids):
                print(f"\n  [{item.primary_topic}] {item.title}")
                print(f"    takeaway: {item.key_takeaway}")
                print(f"    summary:  {item.summary}")
                print(f"    matters:  {item.why_it_matters}")
                print(f"    details:  {list(item.technical_details)}")
                print(f"    scores:   relevance={item.relevance} final={item.final_score}")

        # -- 3. synthesis (spec 11.14) ------------------------------------
        print("\n=== 3/3 synthesize ===")
        client = StructuredLlmClient.from_config(config, constants.LLM_OPERATION_SYNTHESIS)
        print(f"model: {client.model_name}")
        with session_factory() as session:
            prompt = synthesis.build_prompt_for(
                session, summarized.summary_ids, config=config
            )
        if args.verbose:
            print(f"\n--- system ---\n{synthesize_prompt.SYSTEM_INSTRUCTION}")
            print(f"\n--- payload ---\n{prompt.payload}")

        result = await client.call(
            system_instruction=prompt.system_instruction,
            payload=prompt.payload,
            output_schema=DailyBrief,
            operation=constants.LLM_OPERATION_SYNTHESIS,
            prompt_version=prompt.version,
            article_count=len(prompt.article_ids),
        )
        print(
            f"status={result.record.status} tokens={result.record.input_tokens}/"
            f"{result.record.output_tokens} latency={result.record.latency_ms}ms"
        )
        if not result.ok:
            failures.append(f"synthesis: {result.error}")
        else:
            brief = result.parsed
            assert isinstance(brief, DailyBrief)
            print(json.dumps(brief.model_dump(), indent=2))
            findings = synthesis.validate_brief(brief, prompt.article_ids)
            print(f"id validation: {findings}")
            if findings.fatal:
                failures.append(f"synthesis ids: {findings}")

        engine.dispose()

    print("\n=== verdict ===")
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print("all three stages produced valid structured output")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-2.5-pro")
    parser.add_argument("--classification-model")
    parser.add_argument("--summarization-model")
    parser.add_argument("--synthesis-model")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parse_args())))
