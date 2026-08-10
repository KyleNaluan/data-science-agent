## What to build

Route numeric analyses by the inferred column type instead of by pandas dtype.

`schema_inference` already classifies every column, and `uncertainty_check` already applies human or default type corrections on top of that. Every downstream tool then threw that away and re-derived its own column set with `df.select_dtypes(include="number")`.

- `tool_dispatch` builds a `column_types` mapping from the schema results in state — which carry any checkpoint correction, because `uncertainty_check` runs before the next tool call — and passes it to every tool. Tools that do not route on types absorb it via `**kwargs`.
- `select_numeric_columns()` and `select_categorical_columns()` in `tools/base.py` hold the selection rule once instead of four times.
- With `column_types`, only columns typed `numeric` are analysed. Without it, selection falls back to dtype, so every tool stays directly callable against a bare DataFrame with no LLM and no schema in play.
- The type filter applies to an explicitly requested `columns` list too, so asking for an identifier by name still does not get one analysed.
- `feature_suggestion` selects categoricals as `inferred_type == "categorical"`, so a datetime column stops being handed encoding advice.
- `schema_inference` classifies a numeric column whose non-null values are exactly `{0, 1}` as `boolean`. Both values must be present: an all-zero column is degenerate rather than an indicator, and `{5, 10}` is a real two-valued measurement.

## Why

From a real run over a 5,000-row retail CSV, unedited report output:

- `returned` is a 0/1 flag. It was described as "strongly right-skewed with heavy tails", credited with 358 outliers by both methods, given two charts, and given a high-priority recommendation to apply a log1p transform.
- `order_id` was correctly typed `identifier` by schema inference and then given a histogram and a boxplot anyway.
- `order_date` was typed `datetime` in the Data Quality Scorecard and then told, two sections later, to use target encoding or embeddings.

All three are the same defect: analysis results never fed the next analysis.

## Acceptance criteria

- [x] Columns typed `identifier` get no histogram, no outlier analysis, no correlation entry, and no transform advice
- [x] A numeric column whose values are exactly `{0, 1}` is inferred as `boolean` and excluded from the same analyses
- [x] A column typed `datetime` is not offered categorical encoding advice
- [x] Checkpoint-corrected types are the ones used, not the raw inferred types
- [x] With no `column_types` supplied, every tool behaves exactly as before
- [x] Coverage for the 0/1-flag case and the identifier case
- [x] Existing tests stay green

## Measured result

Re-running the audited 5,000 x 15 retail CSV end to end:

| | before | after |
|---|---:|---:|
| charts generated | 21 | 17 |
| report lines | 233 | 205 |
| `returned` log-transform advice | present | gone |
| `order_date` encoding advice | present | gone |
| `order_id` distribution + boxplot | present | gone |
| `returned` scorecard type | `numeric` | `boolean` |

## Known limitation

`customer_id` in that dataset has a unique rate of 0.34 and is not detected as an identifier by the existing heuristic, so it is still analysed as a measurement. Loosening the heuristic — or falling back to column-name matching — risks misclassifying real measurements, and was deliberately not attempted here.

## Source

Scout spec `dsa-webapp-scout`, sections 1.3 and 2.3 and section 5.3. Closes #17.
