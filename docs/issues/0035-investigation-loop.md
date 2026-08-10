## What was built

Phase B of ADR-0003: the investigation loop. `agent/graph.py`'s `investigate` node gives the LLM a budget of `ThresholdConfig.investigation_call_budget` (default 5, configurable via `ds_agent.toml` / `--investigation-budget` / `run_agent(investigation_budget=...)`) follow-up tool calls over the sweep's projected results. Each cycle: the model states a hypothesis (the reasoning text preceding a `tool_use` block), the graph executes exactly one tool call per turn with arguments the model chose, and the model's next turn opens with a verdict on the evidence — which also doubles as the next hypothesis, or as the closing executive summary once the model stops calling tools.

The system prompt requires each verdict to open with a literal `CONFIRMED:`/`REFUTED:`/`INCONCLUSIVE:` marker, which `_classify_verdict` reads into `investigation["verdict_status"]` (never inferred from the free-text sentiment). An unmarked or unrecognised verdict defaults to `inconclusive`, so a missing marker is never read as a confirmation. This classification is what lets Key Findings (#36) keep a refuted or inconclusive hypothesis — a non-finding — at INFO instead of promoting it to a WARNING.

The budget is enforced by the graph, not requested politely of the model: when it's exhausted, a proposed tool call is recorded as `executed: False` with no evidence or verdict, and the loop stops there rather than spending a further call. A provider exception during the loop breaks it gracefully — whatever investigations completed stand, and the report still assembles.

Investigations are recorded in `AgentState["investigations"]` and appended to `trace.jsonl` tagged `"phase": "investigation"`, alongside the sweep's entries.

## Why

ADR-0003 named this the leverage point the old loop never had: deciding which of the sweep's results is worth a second look. The budget is a correctness boundary as much as a cost control — an unbounded investigation loop has no defined end, and a run whose length depends on the model's appetite can't be scheduled or priced.

## Acceptance

The investigation loop respects its call budget and records hypothesis/evidence/verdict per investigation (`tests/integration/test_investigation_pipeline.py`: happy path, budget exhaustion, zero budget, provider outage, no client, unknown-tool proposal).

Closes #35.
