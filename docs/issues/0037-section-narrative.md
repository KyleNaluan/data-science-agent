## What was built

Every narratable section (Distributions, Categorical Profile, Temporal Profile, Correlations, Group Comparisons, Feature Engineering, Model Readiness) gets a `lead` paragraph. `report/builder.py` always computes a deterministic one first — a count-based synthesis (e.g. "3 numeric column(s) profiled; 1 with detected outliers.") in the same spirit as Model Readiness's pre-existing `summary` field, generalized to the other six sections. This alone is a pure function of tool output; no LLM is involved, and it's what every caller sees by default.

`report_assembly` (`agent/graph.py`) may replace a section's deterministic lead with an LLM-authored one via a bounded structured-output call: the narrator is forced to answer through a `write_section_narrative` tool (`{"narrative": str}`) rather than free text, so the result is parseable rather than hoped-for. Any failure — no narrator configured, a provider exception, a narrator that answers with plain text instead of calling the tool, an empty narrative — falls back to the deterministic lead already in the model.

Narration is off by default (`narrator_client=None`): reusing the investigation client automatically would have silently multiplied every existing caller's LLM call count. #38 makes "same client, both roles" a deliberate one-line default via a per-role client map instead of an implicit one here.

## Why

The spec's audit found the LLM wrote six lines out of a 233-line report — everything else was Python f-string ladders. This is the bounded, structured-output narrative pass the spec proposed to close that gap, without discarding the deterministic text a provider outage should fall back to.

## Acceptance

Section narratives come from structured LLM output when enabled and fall back cleanly to the deterministic text (`tests/integration/test_narration_pipeline.py`).

Closes #37.
