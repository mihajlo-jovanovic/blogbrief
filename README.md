# BlogBrief

A daily Markdown briefing agent over a personally curated list of technical blogs, built on
**Google ADK** and deployed to **Vertex AI Agent Engine**.

The pipeline is a deterministic `SequentialAgent`: it reconciles sources, scans them via the
BlogWatcher ingestion tool, classifies and summarizes new articles with bounded LLM calls
(OpenAI via ADK's `LiteLlm`), ranks and selects with a fixed scoring formula, synthesizes a daily
brief, and renders Markdown. The LLM never decides control flow.

## Status

Planning baseline. See **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** for the architecture,
the spec→ADK mapping, and the milestone plan.

- Domain spec (orchestration model superseded by ADK): [`docs/blogbrief-technical-spec.md`](docs/blogbrief-technical-spec.md)
- Existing scaffold reused as-is: config validation, typed errors, logging, SQLAlchemy models.

## Local development (target UX)

```bash
uv sync
cp config/sources.example.yaml config/sources.yaml
export OPENAI_API_KEY='...'
uv run blogbrief validate
uv run blogbrief run
```
