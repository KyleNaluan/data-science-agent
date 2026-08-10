## What to build

Parse datetime-looking string columns into real `datetime64` values at CSV ingest, so a column is never labeled `datetime` in the report without also being one in the DataFrame.

`schema_inference` already types a column like `order_date` as `datetime` via a string-pattern heuristic, but `ingest()` left `pd.read_csv`'s object dtype untouched, so the values stayed strings.
B1 (issue #17) threaded `column_types` so routing keys off the inferred type, which fixed routing wherever that mapping is supplied.
This closes the rest of the gap at the source.

- The detection heuristic in `schema_inference.py` is promoted from private (`_looks_like_datetime_strings`) to public (`looks_like_datetime_series`), so ingest-time parsing and the `_infer_column` label share one rule and cannot drift apart.
- A new `parse_datetime_columns(df)` converts every qualifying object-dtype column via `pd.to_datetime(errors="coerce")`.
- `agent/graph.py`'s `ingest` node calls it on the primary CSV and on any `--extra-csv` join input, before the DataFrame reaches any tool or the schema-hint check.

## Why

From the audited 5,000-row retail CSV, `order_date` was typed `datetime` in the Data Quality Scorecard and, because its values stayed strings, still profiled as a high-cardinality categorical in Feature Engineering - the report contradicting itself, section 1.3 Defect 3.

Two further consequences of the unparsed column, beyond B1's routing:

- `missing_value.py`'s `dtype_kind == "M"` branch ("Datetime - forward-fill or interpolation recommended") was dead code, since no column ever reached datetime dtype.
- Any tool called without `column_types` threaded (a unit test, a future analysis surface) fell back to dtype selection and still saw the column as text; `select_numeric_columns` / `select_categorical_columns` in `tools/base.py` already excluded real `datetime64`, so only the parsing step was missing.

## Acceptance criteria

- [x] Date-like object columns arrive at every tool as `datetime64`, on the primary CSV and on `--extra-csv` joins
- [x] Ingest and the schema label share one detection heuristic (`looks_like_datetime_series`)
- [x] `parse_datetime_columns` leaves non-date object columns and numeric columns untouched
- [x] A high-cardinality ISO-date column (the `order_date` case) types as `datetime`, is excluded from Distributions, and gets no encoding suggestion
- [x] Existing tests stay green

## Deliberate behaviour change

Individual values that fail to parse become `NaT`, so they count as missing.
A datetime column of partly malformed strings previously reported 0% missing; it now reports the real rate.
This is the same `isna()`-based accounting every other column type already uses, and stays within ADR-0002 (aggregate-only, no raw rows added).

## Source

Scout spec `dsa-webapp-scout`, Phase 1 table item B2, sections 1.3 and 2.3, and `decisions-2026-08-10.md`. Closes #26.
