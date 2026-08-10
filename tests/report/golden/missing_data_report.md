# EDA Report

**Source:** `tests/fixtures/missing_data.csv`


## Key Findings

_No high-severity findings surfaced by this run._


## Executive Summary

_Not yet analyzed in this run._

## Data Quality Scorecard

**Dataset:** 20 rows × 5 columns

| Column | Type | Nullity | Cardinality | Notes |
|--------|------|---------|-------------|-------|
| id | numeric | 0.0% | 20 |  |
| name | categorical | 0.0% | 20 |  |
| age | numeric | 25.0% | 11 |  |
| salary | numeric | 10.0% | 12 |  |
| notes | categorical | 95.0% | 1 |  |

### Missing Value Breakdown

| Column | Missing Count | Missing Rate | Imputation Recommendation |
|--------|--------------|--------------|--------------------------|
| id | 0 | 0.0% | No missing values |
| name | 0 | 0.0% | No missing values |
| age | 5 | 25.0% | Numeric — mean or median imputation recommended |
| salary | 2 | 10.0% | Numeric — mean or median imputation recommended |
| notes | 19 | 95.0% | Critically high missingness (>90%) — consider dropping this column |

### Top Values

- **name**: Alice (1), Bob (1), Carol (1), Dave (1), Eve (1), Frank (1), Grace (1), Hank (1), Iris (1), Jack (1)
- **notes**: A note (1)


## Distributions

3 numeric column(s) profiled.

### id

**id** (n=20) is approximately symmetric with light tails (platykurtic).
- Skew: 0.0000 | Excess kurtosis: -1.2000 | n=20

![id histogram](charts/id.png)

**id** (n=20): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![id outliers](charts/id_outliers.png)

### age

**age** (n=15) is approximately symmetric with near-normal tail behavior.
- Skew: -0.0374 | Excess kurtosis: -0.4496 | n=15

![age histogram](charts/age.png)

**age** (n=15): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![age outliers](charts/age_outliers.png)

### salary

**salary** (n=18) is approximately symmetric with near-normal tail behavior.
- Skew: 0.0535 | Excess kurtosis: -0.7115 | n=18

![salary histogram](charts/salary.png)

**salary** (n=18): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![salary outliers](charts/salary_outliers.png)


## Categorical Profile

2 categorical column(s) profiled.

### name

**name** (n=20) has 20 level(s); **Alice** dominates at 5.0% (imbalance ratio 1.0x); 0 rare level(s) (<1% share); distribution is well-balanced (entropy=1.00).
- Unique levels: 20 | Imbalance ratio: 1.00x | Rare levels: 0 | Entropy: 1.00

**Value counts:** Alice (1), Bob (1), Carol (1), Dave (1), Eve (1), Frank (1), Grace (1), Hank (1), Iris (1), Jack (1), Karen (1), Leo (1), Mary (1), Nick (1), Olivia (1), Pete (1), Quinn (1), Rose (1), Sam (1), Tina (1)

### notes

**notes** (n=1) has 1 level(s); **A note** dominates at 100.0% (imbalance ratio 1.0x); 0 rare level(s) (<1% share); distribution is highly imbalanced (entropy=0.00).
- Unique levels: 1 | Imbalance ratio: 1.00x | Rare levels: 0 | Entropy: 0.00

**Value counts:** A note (1)


## Temporal Profile

_No datetime columns found for temporal analysis._


## Correlations

1 notable correlation(s) found (|r| ≥ 0.3).

### Notable Relationships

- **id** and **age** are notably positively correlated (r=0.333).

![Correlation Heatmap](charts/correlation_heatmap.png)

### Full Correlation Matrix

| | id | age | salary |
|---|---|---|---|
| **id** |1.000|0.333|0.058|
| **age** |0.333|1.000|-0.288|
| **salary** |0.058|-0.288|1.000|

## Group Comparisons

_No valid numeric/categorical pairs found for group comparison._


## Feature Engineering Recommendations

1 suggestion(s) (1 high priority).

### High Priority

- **Encoding** — **name**: 'name' has high cardinality (20 unique values); one-hot encoding would produce many sparse columns — consider target encoding, ordinal encoding, or embeddings


## Model Readiness

3 target candidate(s), 0 leakage suspect(s), 0 multicollinearity cluster(s), 0 cardinality risk(s), 0 class imbalance flag(s). Complete-case retention: 5.0% (1/20 rows survive listwise deletion).

### Target Candidates

- **id** — possible regression target (high variance, CV=0.56)
  - Coefficient of variation: 0.56
- **age** — possible regression target (high variance, CV=0.11)
  - Coefficient of variation: 0.11
- **salary** — possible regression target (high variance, CV=0.06)
  - Coefficient of variation: 0.06

