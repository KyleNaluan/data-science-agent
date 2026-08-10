## Architecture rules (follow exactly)

- ADR-0001: Agent calls predefined Tool functions only — never generates or executes code
- ADR-0002: Tool output is aggregate-only (column stats, counts, schema) — no raw rows ever
- ADR-0003 (adopted, implementation deferred to Phase 3): analysis runs as a deterministic sweep followed by a budgeted LLM investigation phase — not as one tool-calling loop
- LLM client is always injected (never constructed inside the graph) — this is the test seam
- Integration tests use FakeLLMClient only, no real API calls
- Internal message format is Anthropic-style (tool_use / tool_result blocks)
- All 9 report sections (Executive Summary, Data Quality Scorecard, Distributions, Categorical Profile, Temporal Profile, Correlations, Group Comparisons, Feature Engineering Recommendations, Model Readiness) must always be present in output, in that order. Section order is defined once, in `build_report_model` (`report/builder.py`)
- The LLM system prompt in `agent/graph.py` is **auto-generated** from the `tools` list passed to `build_graph` via `_build_system_prompt(tools)`. Do not hard-code tool names in the prompt string. When adding a new Tool, register it in `_DEFAULT_TOOLS` in `cli.py` — the prompt sequence updates automatically.
- New tools go in `src/ds_agent/tools/` following the Tool ABC in `tools/base.py`
- New graph nodes get wired into `agent/graph.py` via `build_graph()`
- The report is a `ReportModel` (`report/model.py`); markdown is one view of it. Section population goes in `report/builder.py`, which is the only place that knows tool-output dict shapes. `report/renderer.py` is a pure function of the model — never give it a tool dict, pandas, or the filesystem
- The uncertainty mechanism (`uncertainty.py`) is generic, keyed by trigger type + documented default — new uncertainty triggers plug into it rather than inventing their own pause/flag logic. How a trigger gets answered is a `CheckpointHandler`; new answering modes are new handlers, never new branches inside `handle_uncertainty`
- Chart files go in a `charts/` subdirectory of output_dir; reference them in the report via relative markdown image links
- Datetime-looking string columns are parsed into real `datetime64` values at CSV ingest (`schema_inference.parse_datetime_columns`, called from `agent/graph.py`'s `ingest()`), not just labeled by a heuristic downstream — `temporal_profile` relies on native dtype rather than re-parsing strings
- Effect-size statistics (Cliff's delta, eta squared) live in `tools/effect_size.py`, shared by `group_comparison` and `model_readiness` — new effect-size needs go there, not hand-derived inline in a tool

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
