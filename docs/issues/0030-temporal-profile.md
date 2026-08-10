## What to build

Add `temporal_profile`, a new Tool covering datetime columns, which got zero analysis before beyond a scorecard row.
Datetime columns are first-class at ingest as of B2/issue #26 (`schema_inference.parse_datetime_columns`, real `datetime64` values) - this tool is why that groundwork existed.

Per datetime column (`column_types[col] == "datetime"`, via a new `select_datetime_columns` helper in `tools/base.py`, mirroring `select_numeric_columns`/`select_categorical_columns`):

- date range (min, max) and span in days
- inferred granularity (daily/weekly/monthly/irregular) from the modal gap between sorted unique timestamps
- gap detection: count of missing periods at the inferred granularity, largest gap
- records-per-period summary stats (mean/median/min/max) at the inferred granularity
- weekday distribution (7 counts) and monthly/seasonal distribution (12 counts) - small aggregate arrays, not raw rows
- trend direction (increasing/decreasing/flat) from first-half vs second-half period volume
- a narrative sentence, same pattern as the other analysis tools

New report section "Temporal Profile", built in `report/builder.py` (`_temporal_profile_section`) and rendered by `_render_temporal_profile` in `report/renderer.py`.
No chart required for this tool (only C3 needs one).

Registered in `_DEFAULT_TOOLS` (`cli.py`).

## Why

Datetime columns were parsed to native `datetime64` at ingest but never analysed, so the report could not describe date range, cadence, gaps, or trend - the univariate gap for time columns (spec section 2.4).

## Acceptance criteria

- [x] `TemporalProfileTool` in `src/ds_agent/tools/temporal_profile.py`, following the `Tool` ABC
- [x] `select_datetime_columns` added to `tools/base.py`; threads `column_types`, only `datetime`-typed columns are profiled
- [x] Unit tests for range, granularity inference, gap detection, weekday/seasonal distribution, trend direction - including hand-computed known values
- [x] New "Temporal Profile" section always present in `ReportModel`/rendered report (placeholder when no datetime columns)
- [x] Integration test (FakeLLMClient): section populated for a fixture with a real datetime column
- [x] Registered in `_DEFAULT_TOOLS`
- [x] Report goldens updated deliberately (`--regen-golden`, reviewed diff)

## Source

Scout spec `dsa-webapp-scout`, Phase 2 table item C2, section 2.4, and `decisions-2026-08-10.md`. Closes #30.
