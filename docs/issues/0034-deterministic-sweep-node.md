## What was built

Phase A of ADR-0003: the sweep. `agent/graph.py`'s `sweep` node runs every tool in `_DEFAULT_TOOLS` (`cli.py`) in order, in plain Python — no LLM call anywhere in the node. It threads corrected column types between tools exactly as the old per-turn LLM-dispatched loop did (recomputing `column_types` from whatever `schema_inference` result exists so far before each tool runs), and fires the uncertainty checks (`_evaluate_uncertainty`) incrementally: once after `schema_inference` (tiny dataset, ambiguous types, schema-hint conflicts) and once after `missing_value_analysis` (high missing rate), deduping against everything already flagged.

The graph collapses from the old `ingest → llm_call ⇄ tool_dispatch → uncertainty_check → report_assembly → deliver` loop (with conditional routing) to a linear `ingest → sweep → investigate → report_assembly → deliver`. `investigate` is Phase B, landing in this commit as a minimal stand-in (a single bounded, tool-less LLM call producing the executive summary) — the full hypothesis → tool → evidence → verdict loop is #35.

## Why

ADR-0003 already decided this; the old loop cost ~83K input tokens per run on a 5,000×15 CSV running six tools that never needed a model at all — a `for` loop pretending to be a conversation. Moving the sequencing to Python makes the sweep's cost proportional to the dataset's tool count rather than the LLM's token budget, and removes the sweep from the LLM's rate-limit exposure entirely.

## Acceptance

The sweep makes zero LLM calls and produces the same section data as before, verified against the report goldens (`tests/report/golden/`) and the full integration suite.

Closes #34.
