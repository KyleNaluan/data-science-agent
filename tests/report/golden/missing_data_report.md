# EDA Report

**Source:** `tests/fixtures/missing_data.csv`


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


## Correlations

### Notable Relationships

- **id** and **age** are notably positively correlated (r=0.333).

![Correlation Heatmap](charts/correlation_heatmap.png)

### Full Correlation Matrix

| | id | age | salary |
|---|---|---|---|
| **id** |1.000|0.333|0.058|
| **age** |0.333|1.000|-0.288|
| **salary** |0.058|-0.288|1.000|

## Feature Engineering Recommendations

### High Priority

- **Encoding** — **name**: 'name' has high cardinality (20 unique values); one-hot encoding would produce many sparse columns — consider target encoding, ordinal encoding, or embeddings

