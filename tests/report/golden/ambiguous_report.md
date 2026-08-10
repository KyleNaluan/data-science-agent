# EDA Report

**Source:** `tests/fixtures/ambiguous_id.csv`


## Key Findings

1. **[WARNING]** high-cardinality integer column — may be a numeric ID rather than a measurement

2. **[WARNING]** high-cardinality integer column — may be a numeric ID rather than a measurement


## Executive Summary

_Not yet analyzed in this run._

## Data Quality Scorecard

**Dataset:** 500 rows × 4 columns

| Column | Type | Nullity | Cardinality | Notes |
|--------|------|---------|-------------|-------|
| customer_id | identifier | 0.0% | 500 | [!] high-cardinality integer column — may be a numeric ID rather than a measurement |
| product_id | identifier | 0.0% | 500 | [!] high-cardinality integer column — may be a numeric ID rather than a measurement |
| revenue | numeric | 0.0% | 499 |  |
| region | categorical | 0.0% | 4 |  |

**Flagged columns** (require review before downstream analysis):


- **customer_id**: high-cardinality integer column — may be a numeric ID rather than a measurement
- **product_id**: high-cardinality integer column — may be a numeric ID rather than a measurement

### Top Values

- **region**: South (144), North (126), East (125), West (105)


## Distributions

1 numeric column(s) profiled.

### revenue

**revenue** (n=500) is approximately symmetric with light tails (platykurtic).
- Skew: 0.0496 | Excess kurtosis: -1.2227 | n=500

![revenue histogram](charts/revenue.png)

**revenue** (n=500): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![revenue outliers](charts/revenue_outliers.png)


## Categorical Profile

1 categorical column(s) profiled.

### region

**region** (n=500) has 4 level(s); **South** dominates at 28.8% (imbalance ratio 1.4x); 0 rare level(s) (<1% share); distribution is well-balanced (entropy=1.00).
- Unique levels: 4 | Imbalance ratio: 1.37x | Rare levels: 0 | Entropy: 1.00

**Value counts:** South (144), North (126), East (125), West (105)


## Temporal Profile

_No datetime columns found for temporal analysis._


## Correlations

_Not enough numeric columns for correlation analysis._


## Group Comparisons

1 group comparison(s) found.

### revenue by region

**revenue** varies by **region** (η²=0.012, small effect; the groups mostly overlap): highest in **East** (mean=2619.46, n=125), lowest in **North** (mean=2197.24, n=126).
- η²=0.012 (small effect) | Groups: 4

![revenue by region](charts/revenue_by_region.png)


## Feature Engineering Recommendations

1 suggestion(s) (1 low priority).

### Low Priority

- **Encoding** — **region**: 'region' is a low-cardinality categorical (4 unique values); one-hot encoding is appropriate


## Model Readiness

2 target candidate(s), 0 leakage suspect(s), 0 multicollinearity cluster(s), 0 cardinality risk(s), 0 class imbalance flag(s). Complete-case retention: 100.0% (500/500 rows survive listwise deletion).

### Target Candidates

- **region** — possible classification target (4 levels)
  - Unique levels: 4
- **revenue** — possible regression target (high variance, CV=0.59)
  - Coefficient of variation: 0.59

