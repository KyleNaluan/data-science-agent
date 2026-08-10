## What to build

Add `categorical_profile`, a new Tool covering the analysis class that had zero coverage before: categorical columns got a row in the Data Quality Scorecard and nothing else.

Per categorical column (`column_types[col] == "categorical"`, via `select_categorical_columns` in `tools/base.py`):

- full value counts (aggregate - level → count, not raw rows; ADR-0002)
- unique/level count
- imbalance ratio (majority level count ÷ minority level count)
- rare-level count (levels below a documented rare-share threshold)
- normalized entropy (0 = single dominant level, 1 = uniform)
- the column's own missing count/rate
- a narrative sentence, same pattern as `_describe_distribution` / `_describe_correlation`

New report section "Categorical Profile", built in `report/builder.py` (`_categorical_profile_section`) from the tool's output and rendered by `_render_categorical_profile` in `report/renderer.py`.
Follows the `ReportModel` path - no direct prose writing outside the builder.

`to_llm_dict()` truncates value counts to the same top-N convention `schema_inference` already uses, matching A2's "keep it lean" precedent.

Registered in `_DEFAULT_TOOLS` (`cli.py`) - the system prompt sequence updates automatically per `_build_system_prompt`.

## Why

Categorical columns were computed and paid for at ingest but never profiled beyond a scorecard row, leaving the report unable to say anything about level distribution, imbalance, or rarity - the univariate gap for non-numeric data (spec section 2.4).

## Acceptance criteria

- [x] `CategoricalProfileTool` in `src/ds_agent/tools/categorical_profile.py`, following the `Tool` ABC
- [x] Threads `column_types`; only `categorical`-typed columns are profiled (booleans, identifiers, datetimes excluded)
- [x] Unit tests for value counts, imbalance ratio, rare-level count, entropy - including known hand-computed values
- [x] New "Categorical Profile" section always present in `ReportModel`/rendered report (placeholder when no categoricals)
- [x] Integration test (FakeLLMClient): section populated for a fixture with categorical columns
- [x] Registered in `_DEFAULT_TOOLS`
- [x] Report goldens updated deliberately (`--regen-golden`, reviewed diff)

## Source

Scout spec `dsa-webapp-scout`, Phase 2 table item C1, section 2.4, and `decisions-2026-08-10.md`. Closes #29.
