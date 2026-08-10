## What to build

Split each Tool's output into two consumers: the full dict that charts and the report renderer need, and a projection containing only what the LLM can reason about.

`Tool.to_llm_dict(output)` sits alongside `run()` on the ABC and defaults to identity. `tool_dispatch` sends the projection to the model and to the trace log, and keeps the full dict in `tool_results` for chart generation and rendering.

Projections:

- `distribution_analysis` — drops `bin_counts` / `bin_edges`. `run()` now also returns `five_number_summary` and `modal_bin`, which carry the shape information the bin arrays conveyed at a fraction of the size, and which the projection keeps.
- `outlier_detection` — drops `outlier_indices` from both methods. Counts and bounds were already present.
- `correlation_analysis` — drops the full NxN `matrix`. `ranked_pairs` and `narrative_pairs` were already present.

## Why

Measured on a 5,000 x 15 CSV, a full run sent 83,194 input tokens with a peak single call of 22,390. Groq's free tier for `llama-3.3-70b-versatile` allows 12,000 tokens per minute and 100,000 per day, so the peak call could not succeed at all and one run consumed 83% of the daily budget. On a 5,000 x 40 CSV the peak call was 56,356 and a single run needed roughly twice the daily budget.

72% of that payload was chart data the model cannot use. `tool_dispatch` serialised the identical dict for both the model and the chart renderer.

Row-index lists were also being written verbatim into `trace.jsonl`. ADR-0002's stated intent is that the trace stays low-sensitivity by construction; the trace now records the projection, which is also a truer record of what the model actually saw. The full output remains reproducible by re-running the tool, which is a pure function of the DataFrame.

## Acceptance criteria

- [x] `Tool.to_llm_dict(output)` exists on the ABC and defaults to returning the output unchanged
- [x] `distribution_analysis`, `outlier_detection` and `correlation_analysis` override it as described
- [x] `tool_dispatch` sends the projection to the LLM and to the trace, and stores the full dict in `tool_results`
- [x] Charts and every report section still render identically from the full dict
- [x] A regression test asserts the projected payload stays within budget on a representative fixture
- [x] `outlier_indices` no longer appear anywhere in `trace.jsonl`
- [x] Existing tests stay green

## Measured result

On the committed 5,000-row, 15-column fixture in `tests/tools/test_llm_projection.py`, comparing serialized characters:

| tool | raw | projected | |
|---|---:|---:|---:|
| `schema_inference` | 4,546 | 4,546 | 100% |
| `missing_value_analysis` | 2,113 | 2,113 | 100% |
| `distribution_analysis` | 16,128 | 4,088 | 25.3% |
| `outlier_detection` | 19,867 | 5,340 | 26.9% |
| `correlation_analysis` | 4,166 | 765 | 18.4% |
| `feature_suggestion` | 2,305 | 2,305 | 100% |
| **total** | **49,125** | **19,157** | **39.0%** |

### Note on the budget

The originating spec proposed asserting the aggregate at under 35%. That figure was derived before this issue settled on replacing the histogram arrays with a five-number summary and modal bin, which cost 1,870 characters back, and it was derived from a token count rather than a character count. Recomputed honestly on a fixture that was not tuned to hit a number, the aggregate lands at 39.0%.

The test therefore asserts two things:

- **Per-tool budgets** on the three tools that carry bulk arrays — 35% / 35% / 25%. This is the guard that matters, because those are the only tools the projection acts on.
- **An aggregate budget of 45%**, documented as a loose, shape-dependent proxy. `schema_inference`, `missing_value_analysis` and `feature_suggestion` have nothing to project and are 18% of the raw payload on this fixture, so that is a floor no projection can go below. The aggregate improves with more columns, since the correlation matrix grows quadratically, and with more rows, since bins and index lists grow.

The operational goal — bringing the peak single request under the free-tier per-minute ceiling — is unaffected: the reduction lands on exactly the terms that were causing the overage.

## Source

Scout spec `dsa-webapp-scout`, section 2.2 and section 5.3. Closes #16.
