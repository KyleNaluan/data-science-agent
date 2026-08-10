## What to build

Add a Model Readiness assessment tool + report section (spec section 2.7): a rubric surfacing signals a reader - human or a later ML pipeline stage - needs before treating this dataset as model-ready.
This is a diagnostic/EDA-time tool; it does not train anything (that stays scoped to #11/#13).

Explicitly feeds the open ML issues, which is why it is sequenced ahead of them:

- **#13** (explicit `--target` path + task-type detection): target-candidate surfacing here - classification candidates (low-cardinality categorical/boolean) and regression candidates (high-variance numeric) - is the same signal #13's task-type detection reads from `schema_inference` output, made visible in the report instead of only inferred at ML-run time.
- **#14** (target inference + class-imbalance / small-dataset uncertainty triggers): the class-balance check here uses the same 80%-majority-share convention #14 plans as its `class_imbalance` trigger default, and effective-sample-size-after-listwise-deletion is exactly the "small dataset for split" signal #14 needs - surfaced at EDA time rather than only discovered when a split is attempted.
- **#15** (Modeling section + full ML report integration): this ships a *different*, always-present "Model Readiness" section, distinct from #15's ML-mode-only "Modeling" section (actual training results). Model Readiness assesses whether the data is usable for modeling at all; Modeling reports what a trained model did.

Per-run assessment (self-contained from `df` + `column_types`, matching the existing pattern of independently-computed tools - `feature_suggestion` already recomputes its own correlation matrix):

- **target candidates**: classification (low-cardinality categorical/boolean) and regression (high coefficient-of-variation numeric) columns, ranked, with rationale
- **leakage suspects**: near-perfect relationship (Pearson |r| for numeric-numeric, eta² via `tools/effect_size.py` for categorical-target-vs-numeric) between a target candidate and another column, above a documented threshold
- **multicollinearity clusters**: connected components of numeric columns pairwise correlated above a stricter threshold than `correlation_analysis`'s notability cutoff
- **cardinality blow-up risk**: categorical columns whose one-hot expansion would be large
- **class balance**: majority-share check for classification-candidate columns
- **effective sample size**: row count surviving listwise deletion (complete-case rows / total rows)

New report section "Model Readiness", built in `report/builder.py` (`_model_readiness_section`), rendered by `_render_model_readiness` in `report/renderer.py`, with findings grouped by category (leakage/severe imbalance → critical, multicollinearity/cardinality/low retention → warning, target candidates → info).

Registered in `_DEFAULT_TOOLS` (`cli.py`).

## Why

Nothing in the report told a reader whether the dataset was usable for modeling at all - target candidates, leakage, multicollinearity, cardinality blow-up, class balance, and post-deletion sample size were all invisible until a modeling attempt hit them. Surfacing them at EDA time is the groundwork the open ML issues (#13/#14/#15) build on.

## Deliberate correctness guards

- **Unique-rate guard on target-candidate selection**: a categorical column whose cardinality is high relative to row count (e.g. 20 unique values in a 20-row dataset) is a de-facto row identifier and must not clear the classification-candidate level cap on a small dataset.
- **Minimum-group-size guard on the leakage check's grouping**: singleton per-level groups make the eta-squared leakage check read 1.0 for any numeric column regardless of any real relationship, so groups below the minimum are excluded.

Both are covered by regression tests.

## Acceptance criteria

- [x] `ModelReadinessTool` in `src/ds_agent/tools/model_readiness.py`, following the `Tool` ABC, reusing `tools/effect_size.py` (C3) for the categorical-target leakage check
- [x] Target candidates, leakage suspects, multicollinearity clusters, cardinality risk, class balance, and effective sample size all computed and unit-tested (including at least one fixture that actually trips each check)
- [x] New "Model Readiness" section always present in `ReportModel`/rendered report (placeholder when nothing to report)
- [x] Integration test (FakeLLMClient): section populated for a fixture engineered to trip at least leakage + imbalance + multicollinearity
- [x] Registered in `_DEFAULT_TOOLS`
- [x] Report goldens updated deliberately (`--regen-golden`, reviewed diff)
- [x] `AGENTS.md`'s report-section invariant updated to list all Phase 2 sections

## Source

Scout spec `dsa-webapp-scout`, Phase 2 table item C4, sections 2.4/2.7, and `decisions-2026-08-10.md`. Feeds #13, #14, #15. Closes #32.
