## What to build

A structured report model that the graph populates, with markdown rendering demoted to one view over it.

`render_report` used to read `tool_results` — the raw output dicts of six tools — and build markdown from them directly.
That made the markdown the only representation of a report: anything else that wanted one (a web template, a ranked findings list, a run-to-run diff) had to re-parse markdown or re-derive the same structures from the tool dicts a second time.

The model lives in `report/model.py`, is frozen, and mentions neither pandas nor tool-output vocabulary:

- `ReportModel` — source path, dataset shape, and the fixed sections
- `SectionBody` — one section's content plus the `empty_text` that tells a reader which kind of nothing they are looking at: the analysis never ran, or it ran and found nothing
- `ColumnProfile` — everything the report knows about one column, merged across the tools that contributed it (type and cardinality from schema inference, missingness from missing-value analysis, findings from distribution and outlier analysis)
- `Finding` — one statement the report makes, with its supporting numbers, severity, columns and evidence chart
- `FindingGroup` — findings a section presents together, keyed semantically (`high`, `flagged_columns`) so the heading text stays with the view
- `ChartRef` — a chart file referenced report-relative

`report/builder.py` is now the single place that knows the shape of a tool's `run()` dict; a tool renaming a key is a one-file change there.
`report/renderer.py` is a pure function of the model.
The graph's `report_assembly` node builds the model, keeps it in `AgentState.report_model`, and renders markdown from it; `run_agent` returns the final state so a caller can read the model rather than parsing `report.md`.

The five-section invariant moved with the content: the builder always emits five sections, so it holds for every view rather than for the markdown renderer alone.

Chart naming also became shared. `chart_filename` and `chart_path` in `report/model.py` are called both by the chart writer in `agent/graph.py` and by the builder that links to it, so a column named `order date (utc)` can no longer be written under one name and linked under another.

## Why

Section 2.1 of the scout spec calls this "the enabling refactor", and it is priced into everything after it.
Without it the web layer (Phase 4) re-parses markdown, and every report-depth feature in Phase 2 is implemented twice — once for `report.md` and once for the templates.

It also pays immediately in what a test can say.
Assertions that used to reach for a substring of rendered markdown now name the thing they mean: that outlier findings attach to the column they describe, that missingness merges into a profile by name rather than by position, that an unrecognised uncertainty trigger still reaches the report.

## No behaviour change

The report is the product's only user-facing artifact, so its exact bytes are the contract.
`tests/report/test_renderer_golden.py` renders five reports from committed fixtures — a full run, a run with missing data, a run with ambiguous columns, a run where nothing executed, and one exercising the degenerate branches — and compares them against golden files generated before the refactor.
All five are byte-identical.

One deliberate exception, in a branch no golden covers: the `ambiguous_join_key` assumption line no longer ends in a trailing space when the candidate list is empty.

The golden files are regenerated with `--regen-golden`, and a diff there should be read as a change to the report rather than as test maintenance.

## Acceptance criteria

- [x] Model dataclasses exist, are frozen, and are free of pandas and of tool-output vocabulary
- [x] `render_report(model)` takes the model and nothing else
- [x] The graph populates the model and keeps it in state; `run_agent` returns it
- [x] The five-section invariant is a property of the model, not of any one view
- [x] Rendered markdown is byte-identical on committed fixtures
- [x] Existing tests stay green

## Known limitation, unchanged

When outlier detection runs but distribution analysis does not, the Distributions section renders as "not yet analyzed" and the outlier findings are dropped.
Outlier findings hang off distribution columns, and the pre-model renderer reached the same dead end.
Preserved deliberately here, since this issue is a refactor; fixing it belongs with the Phase 1 analysis-correctness work.

## Source

Scout spec `dsa-webapp-scout`, section 2.1, issue A1. Closes #22.
