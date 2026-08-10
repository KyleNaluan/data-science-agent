## What to build

Add `group_comparison`, the highest-leverage item in the Phase 2 spec (section 2.4: "the single biggest quality jump available").
It fills the bivariate gap: before this, the report could say a numeric column is skewed and that two numeric columns correlate, but it could never relate a numeric column to a categorical grouping - "order value is 2.3x higher for enterprise than consumer" was not a sentence the report could produce.

`group_comparison(numeric, by=categorical)`, called across numeric x groupable-column pairs (categorical or boolean, via a new `select_groupable_columns` helper in `tools/base.py`):

- per-group n / mean / median / q1 / q3 / iqr
- effect size:
  - exactly 2 groups → **Cliff's delta** (nonparametric, robust to non-normal group distributions)
  - 3+ groups → **eta squared** (ANOVA effect size)
- a plain-language overlap verdict derived from standard magnitude thresholds (Cohen 1988 for eta²; Romano et al. 2006 / Vargha-Delaney for Cliff's delta)
- a narrative sentence naming the higher/lower group and the ratio between them

Effect-size math lives in a new `tools/effect_size.py` (`cliffs_delta`, `eta_squared`, and the `cliffs_delta_magnitude`/`eta_squared_magnitude` classifiers - pure functions) so `model_readiness` (C4) can reuse it for its leakage check.
Ships with tests asserting exact values against hand-computed and scipy-cross-checked cases - this is the item where "standard formulas, tested against known values, not hand-derived" matters most.

Bounded scope to keep the report readable: skip groupable columns above a max-level cap, require a minimum group size, cap the number of ranked comparisons kept (highest |effect size| first).

New report section "Group Comparisons", built in `report/builder.py` (`_group_comparisons_section`), rendered by `_render_group_comparisons` in `report/renderer.py`.
Generates a grouped boxplot chart per retained comparison via `_generate_group_comparison_boxplots` in `agent/graph.py`'s deliver node (following the existing histogram/outlier-boxplot/heatmap pattern, redrawn from `state['df']`), referenced via a relative markdown image link.

Registered in `_DEFAULT_TOOLS` (`cli.py`).

## Why

The report had no way to relate a measurement to a grouping, so the most decision-relevant class of finding - how a numeric outcome differs across segments - was absent entirely.

## Acceptance criteria

- [x] `tools/effect_size.py`: `cliffs_delta`, `eta_squared`, and magnitude classifiers, with tests against known/hand-computed values (e.g. two fully-separated samples → |delta| = 1) and a scipy cross-check
- [x] `GroupComparisonTool` in `src/ds_agent/tools/group_comparison.py`, following the `Tool` ABC
- [x] `select_groupable_columns` added to `tools/base.py`
- [x] Correct effect-size type chosen by group count (2 → Cliff's delta, 3+ → eta squared)
- [x] Grouped boxplot chart generated per retained comparison, referenced from the report
- [x] New "Group Comparisons" section always present in `ReportModel`/rendered report (placeholder when no valid pairs)
- [x] Integration test (FakeLLMClient): section populated, chart file(s) exist, referenced in report.md
- [x] Registered in `_DEFAULT_TOOLS`
- [x] Report goldens updated deliberately (`--regen-golden`, reviewed diff)

## Source

Scout spec `dsa-webapp-scout`, Phase 2 table item C3, section 2.4, and `decisions-2026-08-10.md`. Closes #31.
