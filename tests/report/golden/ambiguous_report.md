# EDA Report

**Source:** `tests/fixtures/ambiguous_id.csv`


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

### revenue

**revenue** (n=500) is approximately symmetric with light tails (platykurtic).
- Skew: 0.0496 | Excess kurtosis: -1.2227 | n=500

![revenue histogram](charts/revenue.png)

**revenue** (n=500): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![revenue outliers](charts/revenue_outliers.png)


## Correlations

_Not enough numeric columns for correlation analysis._


## Feature Engineering Recommendations

### Low Priority

- **Encoding** — **region**: 'region' is a low-cardinality categorical (4 unique values); one-hot encoding is appropriate

