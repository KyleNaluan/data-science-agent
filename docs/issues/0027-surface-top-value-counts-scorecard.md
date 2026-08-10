## What to build

Show the per-category value counts the tools already compute in the Data Quality Scorecard.

`schema_inference` computes `top_value_counts` for every categorical/boolean column and sends it to the LLM, but `render_report` discarded it, so the distributions were in hand and never shown to the report reader.
The value threads through the model rather than being re-derived at render time:

- `report/model.py`: `ColumnProfile` gains a `top_value_counts` field, empty for every non-categorical type.
- `report/builder.py`: `_column_profile` populates it from the schema-inference dict - the one place allowed to know a tool's dict shape.
- `report/renderer.py`: a `### Top Values` subsection in the scorecard lists each column's values as `value (count)`, most-frequent first.

The order and top-N are whatever `schema_inference` already produced.
The renderer is a pure view over the model and does no re-ranking or re-truncation.

## Why

Section 1.3 "Related waste": the category distributions are computed and paid for, and a reader assessing whether a dataset is trustworthy could not see them.

## Acceptance criteria

- [x] `ColumnProfile.top_value_counts` is populated from schema for categorical/boolean columns and empty otherwise
- [x] The scorecard renders a `### Top Values` block when any column has counts, and omits it entirely when none do
- [x] Values render most-frequent first, with no re-ranking or re-truncation in the renderer
- [x] Model-level and renderer-level coverage added
- [x] Existing tests stay green

## Deliberate golden change

The report's exact bytes are the contract, so `tests/report/golden/*.md` is regenerated with `--regen-golden` and each diff read as a change to the report.
Exactly three of five goldens change - `full_report.md`, `ambiguous_report.md`, `missing_data_report.md` - each gaining one `### Top Values` block for its categorical column(s).
`empty_report.md` and `sparse_report.md` are byte-identical, since neither fixture has a categorical column with counts.

## Source

Scout spec `dsa-webapp-scout`, Phase 1 table item B4, section 1.3, and `decisions-2026-08-10.md`. Closes #27.
