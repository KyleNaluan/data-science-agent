## What to build

`handle_uncertainty` hardcoded `print()` and `input()`, so the only way to answer a checkpoint was from a terminal.
Every other kind of run — a web request, a queue worker, a replay of stored answers — had exactly one option available to it: the non-interactive path, which does not ask at all.

Extract the interaction behind a `CheckpointHandler` Protocol with a single `resolve(trigger) -> (resolved_value, flagged_assumption_or_None)` method, and ship the two behaviours that already existed:

- `CliHandler` — prints the question and the default, reads a line, treats an empty line as acceptance
- `AutoDefaultHandler` — takes the documented default and records the `FlaggedAssumption` that discloses it

`default_handler(interactive)` makes the choice a run was already making implicitly, and `handle_uncertainty` gains an optional `handler=` that overrides both.
Its signature, its return contract, and the five trigger types are unchanged, and no caller had to change.

`CliHandler` resolves `input` and `print` at call time rather than binding them at construction, so its I/O stays substitutable and its tests need no patching.

## Why

The V1 PRD already anticipated this: "replacing the interactive-prompt checkpoint with a pause/resume state without touching the graph itself" (`docs/prd/v1-eda-and-report.md:136`).
It just needed the seam.
The web layer's checkpoint UI (Phase 4, E4) is a third handler that persists the question, pauses the run, and resumes on POST — it is out of scope here and needs nothing from the graph once this exists.

The split also names something the code was conflating.
Whether a trigger fires is a property of the data; how it gets answered is a property of the run.
Those were interleaved in one function with a boolean, which is why there was no room for a third answer.

## Acceptance criteria

- [x] `CheckpointHandler` Protocol, with `CliHandler` and `AutoDefaultHandler` implementing it
- [x] `handle_uncertainty` delegates and keeps its `(resolved, flagged_assumption_or_None)` contract
- [x] A caller can supply its own handler and bypass both
- [x] The five trigger types are untouched
- [x] The graph is untouched
- [x] Existing tests stay green

## Source

Scout spec `dsa-webapp-scout`, section 3.1, issue A4. Closes #24.
