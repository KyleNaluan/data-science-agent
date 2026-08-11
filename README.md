# Data Science Agent

A CLI agent that autonomously runs exploratory data analysis (EDA) over a CSV file and produces a narrative Markdown report with embedded charts.

## Overview

Point the agent at a CSV (or several joinable CSVs) and it runs a two-phase analysis (ADR-0003): a deterministic sweep -- schema inference, missing-value analysis, distribution analysis, outlier detection, correlation analysis, categorical profiling, temporal profiling, group comparison with effect sizes, model-readiness assessment, and feature-engineering suggestions -- with zero LLM calls, followed by a bounded LLM investigation phase that follows up on what the sweep found: stating a hypothesis, calling one of the same tools with arguments of its own choosing, and recording the resulting evidence and verdict. The report opens with a ranked Key Findings section (severity x confidence) drawn from both phases, each entry linked to its evidence.

The agent never generates or executes arbitrary code.
It calls a fixed set of predefined Python tools, and every tool is restricted to returning column-level aggregates: schema, summary statistics, counts, never raw rows.
This keeps sensitive data out of the LLM's context and closes off a prompt-injection surface where attacker-controlled cell values could otherwise reach the model.

When the agent hits a genuinely ambiguous decision (an unclear column type, a high missing-value rate, a suspiciously small dataset, a low-confidence join key), it pauses and asks in an interactive session, or proceeds with a documented default and records the assumption in the report when running unattended (e.g. in a pipeline).

## Why it exists

This project started as a concept doc (`ds_agent_concept.md`) exploring what an agentic, reasoning-driven EDA tool could look like, distinct from a fixed analysis pipeline.
It was scoped into a V1 PRD (`docs/prd/v1-eda-and-report.md`) covering EDA and reporting, with a V2 PRD (`docs/prd/v2-supervised-ml.md`) drafted for a future supervised-ML layer.
Architecture decisions are recorded as ADRs in `docs/adr/`, and each shipped feature traces back to a numbered issue under `docs/issues/`.

## How to run

Requires Python 3.11+.

```bash
pip install -e .
```

Set an API key in a `.env` file at the repo root (the agent auto-selects the provider):

```
ANTHROPIC_API_KEY=sk-...
# or
GROQ_API_KEY=...
```

Run an analysis:

```bash
ds-agent path/to/data.csv
```

This writes `report.md`, a `charts/` directory of PNGs, and a `trace.jsonl` reasoning log to a timestamped output directory next to the CSV.

Useful flags:

```bash
ds-agent data.csv --output-dir ./out --provider anthropic
ds-agent data.csv --schema-file schema.json
ds-agent data.csv --extra-csv other.csv    # multi-CSV join with inferred join keys
ds-agent data.csv --missing-threshold 0.3  # override uncertainty threshold for this run
ds-agent data.csv --investigation-budget 3 # cap Phase B's follow-up tool calls (default 5)
ds-agent data.csv --provider groq --narrator-provider anthropic  # cheap investigator, better narrator
```

`--provider` also accepts `ollama`, a free local dev/test harness against a self-hosted [Ollama](https://ollama.com) server -- never auto-selected and not the production provider (which model drives production is a separate, still-open decision). It needs the optional `ollama` package and a reachable server:

```bash
pip install -e ".[ollama]"
ds-agent data.csv --provider ollama   # reads OLLAMA_HOST, defaults to http://localhost:11434
```

The Anthropic provider (`llm/anthropic.py`) applies prompt caching to its investigation and narration calls -- see that module's docstring for which requests get cached and why.

### Running tests

```bash
pip install -e ".[dev]"
pytest
```

Integration tests use a fake LLM client (`src/ds_agent/llm/fake.py`) so they run deterministically with no API calls; tool-level tests run directly against fixture CSVs in `tests/fixtures/`.

### Web UI

A thin FastAPI + HTMX layer (`src/ds_agent_web/`) wraps the same engine: upload a CSV, trigger a run, watch live progress over SSE, read the sectioned report with inline charts, and answer an uncertainty checkpoint through a web form instead of a terminal prompt.

```bash
pip install -e ".[web]"
uvicorn ds_agent_web.app:create_app --factory --host 127.0.0.1 --port 8000
```

See `docs/web-deployment.md` for provider wiring, the tailnet deployment shape, and known limitations.

## What this demonstrates technically

- A LangGraph state machine (`ingest -> sweep -> investigate -> report_assembly -> deliver`) separating a deterministic tool sweep from a bounded LLM investigation loop (ADR-0003), so the model's turn is scoped to deciding what's worth a follow-up rather than sequencing a fixed checklist.
- An injectable LLM client boundary (`llm/base.py` Protocol) with real (Anthropic, Groq, plus a local-Ollama dev/test harness) and fake implementations, used as the primary test seam for deterministic integration tests, plus a per-role client map (`llm/roles.py`) so investigation and narrative synthesis can run on different models.
- A tool-calling architecture where the LLM only selects from and invokes predefined functions, never generates or executes code, with tool outputs held to a strict aggregate-only contract enforced by convention and documented in an ADR.
- A generic, reusable uncertainty-handling mechanism (trigger to human checkpoint or flagged default) applied consistently across five different trigger types (ambiguous column type, high missing rate, tiny dataset, conflicting schema hints, ambiguous join key) instead of bespoke per-feature logic.
- Chart generation with matplotlib (histograms, boxplots with outlier overlays, grouped boxplots comparing a numeric column across categories, correlation heatmaps) referenced via relative paths from a self-contained, portable report directory.
- A test suite (~6,200 lines) covering tool-level unit tests against hand-verified fixtures, byte-stable golden report tests, and full pipeline integration tests, all run against fixture CSVs with no external API dependency.
- Spec-driven development practice: concept doc to PRD to ADRs to per-issue tickets to implementation, with each commit corresponding to one tracked issue.
- A web layer (`src/ds_agent_web/`) that wraps the engine instead of forking it: the same `ReportModel` and `build_graph` the CLI uses, `compiled.stream()` for live SSE progress, and a `WebHandler` implementing the same `CheckpointHandler` Protocol the CLI's terminal prompt does, so a checkpoint pauses a background thread and resumes on a web form's POST rather than blocking on `input()`.
