"""Standard effect-size statistics, shared by group_comparison (C3) and
model_readiness (C4).

Pure functions over arrays — no pandas DataFrame, no Tool ABC — so they can
be unit-tested against hand-computed and literature values independently of
any tool's I/O shape, per the "tested against known values, not hand-derived"
requirement for this item (issue #31).

- **Cliff's delta** (Cliff 1993): a nonparametric effect size for two groups,
  in [-1, 1]. Computed via the Mann-Whitney U statistic on combined ranks —
  the standard identity `delta = 2*U1/(n1*n2) - 1` — rather than an O(n^2)
  pairwise comparison, so it stays cheap on report-sized groups. `pandas.rank
  (method="average")` gives the same tie handling scipy's `rankdata` would.
- **Eta squared** (ANOVA effect size, Cohen 1988): for 2+ groups, in [0, 1].
  `SS_between / SS_total`, the textbook one-way-ANOVA decomposition.

Magnitude bands are literature conventions, not invented here:
- Cliff's delta: Romano, Kromrey, Coraggio & Skowronek (2006) — negligible
  < 0.147, small < 0.33, medium < 0.474, else large. Same bands the R
  `effsize` package's `cliff.delta()` uses.
- Eta squared: Cohen (1988) — negligible < 0.01, small < 0.06, medium < 0.14,
  else large.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta for two independent samples.

    delta = (#(x_i > y_j) - #(x_i < y_j)) / (n1 * n2), computed via combined
    ranks so ties are handled the same way Mann-Whitney U handles them
    (average rank, contributing 0.5 to U1 per tied pair). Positive means x
    tends to exceed y; negative means the reverse; 0 means no tendency
    either way. Bounded to [-1, 1] by construction.
    """
    x = pd.Series(x, dtype=float).dropna()
    y = pd.Series(y, dtype=float).dropna()
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0

    combined = pd.concat([x, y], ignore_index=True)
    ranks = combined.rank(method="average")
    rank_x_sum = ranks.iloc[:n1].sum()

    u1 = rank_x_sum - n1 * (n1 + 1) / 2
    delta = 2 * u1 / (n1 * n2) - 1
    return float(delta)


def cliffs_delta_magnitude(delta: float) -> str:
    """Romano et al. (2006) magnitude band for |delta|."""
    d = abs(delta)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def eta_squared(groups: Sequence[Sequence[float]]) -> float:
    """Eta squared (ANOVA effect size) across 2+ independent groups.

    SS_between / SS_total — the fraction of total variance explained by
    group membership. 0 means group means are identical to the grand mean
    (no relationship); 1 means all within-group variance is zero (groups
    perfectly separated). Groups with fewer than 1 value, and NaNs, are
    dropped before computing.
    """
    cleaned = [pd.Series(g, dtype=float).dropna() for g in groups]
    cleaned = [g for g in cleaned if len(g) > 0]
    if len(cleaned) < 2:
        return 0.0

    all_values = pd.concat(cleaned, ignore_index=True)
    grand_mean = all_values.mean()

    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in cleaned)
    ss_total = sum(((g - grand_mean) ** 2).sum() for g in cleaned)

    if ss_total == 0:
        return 0.0
    return float(ss_between / ss_total)


def eta_squared_magnitude(eta_sq: float) -> str:
    """Cohen (1988) magnitude band for eta squared."""
    e = abs(eta_sq)
    if e < 0.01:
        return "negligible"
    if e < 0.06:
        return "small"
    if e < 0.14:
        return "medium"
    return "large"


_OVERLAP_VERDICTS = {
    "negligible": "the groups largely overlap",
    "small": "the groups mostly overlap",
    "medium": "the groups show a moderate separation",
    "large": "the groups are clearly separated",
}


def overlap_verdict(magnitude: str) -> str:
    """Plain-language reading of an effect-size magnitude band."""
    return _OVERLAP_VERDICTS.get(magnitude, "the groups show an unclassified separation")
