# Two-phase analysis loop: deterministic sweep, then LLM-driven investigation

Analysis runs in two phases rather than as a single LLM tool-calling loop.
Phase A is a deterministic sweep: the fixed tools run in dependency order in plain Python, with no LLM involved.
Phase B is investigation: the LLM receives the projected sweep results and spends a bounded budget of follow-up tool calls on questions the sweep raised, stating a hypothesis before each call so that the answer, whichever way it lands, is recorded as `hypothesis → tool → evidence → verdict` in the report model.

The sweep never needed a model.
Six tools, fixed order, no arguments is a `for` loop, and running it as a tool-calling conversation cost roughly 83K input tokens per run with a peak single call of 22.4K on a 5,000-row, 15-column CSV — enough to exceed a free-tier per-minute ceiling outright and to consume most of a daily budget in one run.
What the model is actually good at is the part the loop never asked it to do: deciding which of the sweep's results is worth a second look.
Moving the sequencing to Python and spending the model's turn on investigation makes the agent more agentic, not less, and it makes the loop's cost proportional to how much there is to investigate rather than to how many columns the file happens to have.

Phase B is bounded by a call budget, and the budget is a correctness boundary rather than only a cost control.
An investigation phase with no ceiling has no defined end: the model can always find one more thing to check, and a run whose length depends on the model's appetite cannot be scheduled, priced, or given a progress bar.
When the budget is exhausted the run proceeds to report assembly with the investigations it completed; an exhausted budget is a normal outcome, recorded in the report, not an error.
Investigations that were proposed but not executed are recorded too, since "the agent wanted to check this and ran out of budget" is information the reader can act on.

Phase B may only call the same predefined tools Phase A calls, with arguments it chooses.
It may not add tools, generate or execute code, request rows, re-run the sweep, or write report prose outside the findings its investigations produce.
Phase A's output is the input to Phase B and is not revised by it: an investigation adds findings, it does not overwrite the sweep's.
Uncertainty triggers stay where they are — they fire during the sweep, and their checkpoints and flagged assumptions are unchanged by this decision.

ADR-0001 still holds in full.
Tools remain fixed and predefined, the agent still calls them with structured arguments rather than generating code, and there is still no sandbox and nothing to sandbox.
What changes is where the agency sits: ADR-0001 was written when the model's decision was which tool to call next, and this decision moves that to which question to ask next.
ADR-0002 is untouched and is load-bearing here for a second reason — Phase B chooses its follow-up calls by reading aggregates, so the investigation loop never needs, and never gets, row-level data.

A useful consequence: Phase A alone produces a complete report.
With no LLM configured, or with the provider down, the sweep still runs and every fixed section is populated; the report simply carries no investigation findings and no executive summary.
The model becomes an enhancement to a working pipeline rather than a dependency of one.

Implementation is deferred to Phase 3 of the roadmap (the sweep node, then the investigation node).
This ADR records the decision and its boundaries so that work has something to conform to.
