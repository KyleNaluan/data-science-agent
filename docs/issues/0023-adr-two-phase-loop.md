## What to build

`docs/adr/0003-two-phase-analysis-loop.md`, recording the adopted decision to split analysis into a deterministic sweep (Phase A) and a budgeted LLM investigation phase (Phase B).

The ADR states the decision, the two phases, what the call budget is for and what happens when it runs out, what Phase B may not do, and what ADR-0001 and ADR-0002 still guarantee under it.
`CONTEXT.md` gains **Sweep** and **Investigation** as domain terms; `CLAUDE.md` lists ADR-0003 alongside the other architecture rules, marked as adopted with implementation deferred.

No implementation.
The sweep node and the investigation node are Phase 3 of the roadmap (D1/D2); this issue is the decision they conform to.

## Why

Today the LLM's only decision is what order to call six no-argument tools in.
That is a `for` loop conducted as a conversation, and it cost roughly 83K input tokens per run with a peak single call of 22.4K on a 5,000-row, 15-column CSV — over a free-tier per-minute ceiling outright, and most of a daily budget in one run.

The change is not a retreat from agency.
Sequencing a fixed checklist is the least interesting decision available, and deciding what in the results deserves a second look is the most interesting one.
Phase B is where reactive reasoning actually earns its keep, and its cost scales with how much there is to investigate rather than with how many columns the file happens to have.

A separate ADR rather than an edit to ADR-0001 because ADR-0001's substance is unchanged — tools stay fixed and predefined, no code is generated or executed — while its context is not.
It was written when the model's decision was which tool to call next; this moves that to which question to ask next.
That is exactly the kind of reinterpretation an ADR should record rather than absorb silently.

## Acceptance criteria

- [x] ADR-0003 exists in `docs/adr/` in the repo's convention
- [x] States the decision, both phases, the call budget, and the boundaries on Phase B
- [x] States explicitly what ADR-0001 and ADR-0002 still guarantee
- [x] Records that Phase A alone yields a complete report, so the model is an enhancement rather than a dependency
- [x] No implementation

## Source

Scout spec `dsa-webapp-scout`, section 2.5, issue A3. Captain's adopted decision, 2026-08-10. Closes #23.
