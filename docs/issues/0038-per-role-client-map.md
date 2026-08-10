## What was built

`LLMClientMap` (`llm/roles.py`): `investigator` (Phase B, #35) and `narrator` (per-section prose, #37) as two resolvable roles. `narrator` defaults to `investigator` when not given explicitly.

`build_graph`/`run_agent`'s `llm_client` parameter now accepts a bare `LLMClient`, an `LLMClientMap`, or `None`. Resolution order: an explicit `narrator_client` argument always wins; otherwise an `LLMClientMap`'s `.narrator` is used; otherwise narration stays off. A bare `llm_client` — the shape every pre-#38 test and caller uses — keeps narration off by default, unchanged from #37.

The CLI gets `--narrator-provider` (default: the same client instance as `--provider`, via a new `cli._build_llm_clients`) — the production-facing "cheap investigator, better narrator" split.

## Why

The spec's cost analysis named the split explicitly: "cheap model for the sweep-and-follow-up orchestration, better model for the narrative and findings synthesis... it needs a per-role client map rather than one injected client." The `LLMClient` Protocol already supported swapping either independently; what was missing was a way to configure both together instead of a second bespoke parameter at every call site.

## Acceptance

Role-based client selection is configuration-driven with sensible defaults — a single injected client continues to work for both roles unchanged (`tests/llm/test_roles.py`, `tests/integration/test_client_map_pipeline.py`).

Closes #38.
