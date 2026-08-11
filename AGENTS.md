## Architecture rules (follow exactly)

- ADR-0001: Agent calls predefined Tool functions only — never generates or executes code
- ADR-0002: Tool output is aggregate-only (column stats, counts, schema) — no raw rows ever
- ADR-0003 (adopted, implemented in Phase 3, issues D1/D2): analysis runs as a deterministic sweep (`sweep` node, zero LLM calls) followed by a budgeted LLM investigation phase (`investigate` node: hypothesis → tool → evidence → verdict, capped by `ThresholdConfig.investigation_call_budget`) — not as one tool-calling loop. The graph is linear: `ingest → sweep → investigate → report_assembly → deliver`
- LLM client is always injected (never constructed inside the graph) — this is the test seam
- Integration tests use FakeLLMClient only, no real API calls
- Internal message format is Anthropic-style (tool_use / tool_result blocks)
- All 10 report sections (Key Findings, Executive Summary, Data Quality Scorecard, Distributions, Categorical Profile, Temporal Profile, Correlations, Group Comparisons, Feature Engineering Recommendations, Model Readiness) must always be present in output, in that order. Section order is defined once, in `build_report_model` (`report/builder.py`). Key Findings (issue D3) is derived from the other nine plus Phase B's investigations — ranked severity × `Finding.confidence`, never a tenth independent data source
- Phase B's system prompt (`_INVESTIGATION_SYSTEM_PROMPT` in `agent/graph.py`) does not enumerate tools by name — `tool_defs` (built from the `tools` list passed to `build_graph`) carries each tool's name/description/schema to the model instead. Registering a new Tool in `_DEFAULT_TOOLS` in `cli.py` is what makes it available to both the sweep and Phase B; no prompt edit needed.
- New tools go in `src/ds_agent/tools/` following the Tool ABC in `tools/base.py`
- New graph nodes get wired into `agent/graph.py` via `build_graph()`
- The report is a `ReportModel` (`report/model.py`); markdown is one view of it. Section population goes in `report/builder.py`, which is the only place that knows tool-output dict shapes. `report/renderer.py` is a pure function of the model — never give it a tool dict, pandas, or the filesystem
- The uncertainty mechanism (`uncertainty.py`) is generic, keyed by trigger type + documented default — new uncertainty triggers plug into it rather than inventing their own pause/flag logic. How a trigger gets answered is a `CheckpointHandler`; new answering modes are new handlers, never new branches inside `handle_uncertainty`
- Chart files go in a `charts/` subdirectory of output_dir; reference them in the report via relative markdown image links
- Datetime-looking string columns are parsed into real `datetime64` values at CSV ingest (`schema_inference.parse_datetime_columns`, called from `agent/graph.py`'s `ingest()`), not just labeled by a heuristic downstream — `temporal_profile` relies on native dtype rather than re-parsing strings
- Effect-size statistics (Cliff's delta, eta squared) live in `tools/effect_size.py`, shared by `group_comparison` and `model_readiness` — new effect-size needs go there, not hand-derived inline in a tool
- Every narratable `SectionBody` (issue D4: Distributions, Categorical Profile, Temporal Profile, Correlations, Group Comparisons, Feature Engineering, Model Readiness) always gets a deterministic `lead`, computed purely from its own tool output in `report/builder.py` — no LLM involved, always present. `agent/graph.py`'s `report_assembly` may replace it with an LLM-authored narrative via the narrator role (below); the resolved narrator defaults to `None` (narration off, zero extra LLM calls) rather than reusing the investigation client automatically unless a per-role map says otherwise
- Per-role LLM client selection (issue D5) is `llm/roles.py`'s `LLMClientMap` — `investigator` (Phase B) and `narrator` (issue D4), `narrator` defaulting to `investigator` when not given. `build_graph`/`run_agent`'s `llm_client` param accepts a bare `LLMClient`, an `LLMClientMap`, or `None`; an explicit `narrator_client` argument always wins over whatever the map would have resolved. The CLI's `--narrator-provider` (default: same as `--provider`) is the production-facing knob for a cheap investigator / better narrator split — see `cli._build_llm_clients`
- `llm/ollama.py`'s `OllamaClient` (Phase 5 issue F1) is a free dev/test harness against a local Ollama server only — selectable via `--provider ollama`, never auto-detected, and not the production provider (which model drives production is a separate, still-open decision). The `ollama` package is an optional dependency (`pip install -e ".[ollama]"`); constructing the client without it, or without a reachable endpoint, raises a clear `RuntimeError` rather than hanging — tests mock `ds_agent.llm.ollama._ollama` rather than requiring the package or a running server
- `llm/anthropic.py`'s `AnthropicClient` applies prompt caching (Phase 5 issue F2) via `cache_control` breakpoints on the last tool definition, the system prompt, and (only for multi-turn calls, i.e. `len(messages) > 1`) the last message block — see that module's docstring for the per-breakpoint cost rationale. `agent/graph.py`'s `_INVESTIGATION_SYSTEM_PROMPT` is deliberately static (no per-turn interpolation) so it stays cache-eligible across Phase B's loop; the remaining-call-budget count that used to be interpolated into it is now appended per turn onto the `messages` list by `_append_budget_reminder` instead. `AnthropicClient.complete()`'s returned dict carries a `usage` key (`cache_creation_input_tokens`, `cache_read_input_tokens`, …) passed through from the SDK response unchanged

## Web layer (Phase 4)

- `src/ds_agent_web/` wraps the engine — it never re-derives analysis logic. It calls `build_graph`/`compiled.stream()` (`runner.py`), renders the same `ReportModel` the CLI's markdown renderer consumes (`routes/reports.py`), and implements `CheckpointHandler` as `WebHandler` (`checkpoints.py`) rather than inventing a new pause mechanism. `create_app` is a factory (uvicorn `--factory`), not a module-level `app` — see `docs/web-deployment.md` for running/deploying it and wiring in a real LLM provider.
- `sweep()`'s uncertainty dedup (`agent/graph.py`) tracks every trigger key it evaluates, not just ones that produced a `FlaggedAssumption` — a trigger a human explicitly answers (`CliHandler`, `WebHandler`) never flags one, and `_evaluate_uncertainty` runs twice per sweep (after `schema_inference`, after `missing_value_analysis`), so tracking only flagged keys re-asks the same question twice within one run. Keep tracking every evaluated key if you touch this dedup.
- Web tests (`tests/web/`) never interleave a `client.post()` inside an open `client.stream()` iteration — FastAPI's `TestClient` runs a streamed response to completion before your code can iterate it, so a nested call issued from inside that iteration never gets a chance to run and the test hangs. `conftest.py`'s `drain_run` polls the store instead of reading SSE to answer checkpoints; a test that also wants the SSE event log opens the stream only after the run is already finished, which reads back the full event backlog exactly once (nothing has consumed it yet).

## Issue implementation workflow

When implementing issues, proceed autonomously all the way to completion — do not pause to ask permission or confirm next steps unless something genuinely requires manual approval (e.g. a destructive action or an ambiguous external dependency). Use default recommendations for any design decisions not specified in the issue. Check in only at the end with a summary of what was done.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues (`KyleNaluan/data-science-agent`) via the `gh` CLI. External PRs are not treated as a triage surface. See `docs/agents/issue-tracker.md`.

### Triage labels

Default label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) with no remapping. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout — one `CONTEXT.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Maintaining this file

Keep this file for knowledge useful to almost every future agent session in this project.
Do not repeat what the codebase already shows; point to the authoritative file or command instead.
Prefer rewriting or pruning existing entries over appending new ones.
When updating this file, preserve this bar for all agents and keep entries concise.
