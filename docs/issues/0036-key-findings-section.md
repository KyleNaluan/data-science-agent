## What was built

A new "Key Findings" report section, first in the report (`report/model.py`'s `SECTION_KEY_FINDINGS`, `report/builder.py`'s `_key_findings_section`). It aggregates every warning/critical `Finding` from the other nine sections plus Phase B's investigation verdicts (#35), ranks them by severity then by a new `Finding.confidence` field (default 1.0 for a deterministic aggregate statistic; 0.75 for a completed investigation's verdict; 0.2 for a budget-exhausted, unexecuted proposal), and caps the list to the ten strongest.

Each entry keeps its evidence: sweep-derived findings carry the same chart/detail they show in their home section (a Key Finding about an outlier links to the same histogram the Distributions section shows); investigation-derived findings carry the hypothesis and the tool that produced the verdict. Routine info-level sweep findings are excluded — the point is a skim, not a duplicate of every section — but budget-exhausted investigation proposals are always included, since "the agent wanted to check this and ran out of budget" is itself information worth surfacing.

Only a **confirmed** investigation becomes a WARNING; a refuted or inconclusive hypothesis is a non-finding and stays INFO, so it never outranks a real sweep finding in the skim. The severity comes from the explicit `verdict_status` classification threaded from Phase B (#35) — not from the free-text verdict — and defaults to INFO when absent, since a false WARNING is the exact failure this guards against.

Report sections are now 10 (was 9); the invariant and order live in `AGENTS.md`/`CLAUDE.md`.

## Why

The spec's audit named "no ranking anywhere" as a real (if partial) cause of the "hard to track as Markdown" complaint — 233 lines and no "what matters here" surface. Key Findings is that surface.

## Acceptance

Key Findings renders ranked findings with working evidence links (`tests/report/test_report_model.py::TestKeyFindingsSection`; golden files regenerated deliberately and reviewed).

Closes #36.
