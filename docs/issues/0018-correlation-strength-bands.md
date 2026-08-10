## What to build

Make `_describe_correlation`'s strength bands consistent with the ranked-pairs inclusion cutoff, so a pair that qualified as notable is never described as weak.

`_describe_correlation` labelled any `|r|` below 0.5 "weak", while `min_abs_correlation` defaults to 0.3. Every pair between 0.3 and 0.5 therefore appeared under the heading "Notable Relationships" and was then described as weakly correlated.

The cutoff is now passed into the description function and anchors the lowest band: at or above the cutoff but below 0.5 reads "notably". "weakly" stays reachable for a direct call below the cutoff. `DEFAULT_MIN_ABS_CORRELATION` is shared by `run()` and the narrative so the inclusion rule and the wording cannot drift apart again.

The bands are also stored as adverbs rather than adjectives, because the previous `f"{strength}ly"` template turns "notable" into "notablely".

## Why

Verbatim from a real generated report, before:

```
### Notable Relationships

- **unit_price** and **order_value** are strongly positively correlated (r=0.837).
- **unit_price** and **margin** are weakly positively correlated (r=0.345).
- **order_value** and **margin** are weakly positively correlated (r=0.339).
```

After:

```
### Notable Relationships

- **unit_price** and **order_value** are strongly positively correlated (r=0.837).
- **unit_price** and **margin** are notably positively correlated (r=0.345).
- **order_value** and **margin** are notably positively correlated (r=0.339).
```

The section contradicted itself, in the part of the report a non-technical reader is most likely to read.

## Acceptance criteria

- [x] No narrative produced for a ranked pair describes it as weak
- [x] Raising `min_abs_correlation` above 0.5 still yields moderate / strong / very strong wording as appropriate
- [x] `_describe_correlation` called below the cutoff still yields "weak"
- [x] Existing correlation tests updated and green

The invariant is enforced directly: `TestNotableNeverReadsWeak` runs the tool across five random seeds and five cutoffs from 0.1 to 0.8 and asserts no ranked narrative contains "weakly", plus a check that `ranked_pairs` and `narrative_pairs` stay aligned.

## Source

Scout spec `dsa-webapp-scout`, section 1.3 defect 4 and section 5.3. Closes #18.
