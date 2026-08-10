# EDA Report

**Source:** `tests/fixtures/feature_suggestion_data.csv`


## Key Findings

1. **[CRITICAL]** **b** is nearly identical to candidate target **a** (r=1.000) — check for label leakage before training

2. **[CRITICAL]** **a** is nearly identical to candidate target **b** (r=1.000) — check for label leakage before training

3. **[WARNING]** **user_id**: type assumed to be `identifier` (high-cardinality integer)

4. **[WARNING]** **tiny_dataset**: dataset has only 40 rows; analysis proceeded with defaults

5. **[WARNING]** **score**: 34.0% missing values — median imputation recommended

6. **[WARNING]** **signup**: schema file specifies `datetime`, inference suggested `categorical` — used schema file hint

7. **[WARNING]** **ambiguous_join_key**: proceeded with best join candidate (id↔user_id)

8. **[WARNING]** **some_future_trigger**: assumed `default_value`

9. **[WARNING]** **price** (n=20): Severe outlier presence detected — IQR method: 3 outlier(s), z-score method: 1 outlier(s) (methods disagree on count — both are reported).
   - IQR outliers: 3 | Z-score outliers: 1
   ![price outliers](charts/price_outliers.png)

10. **[WARNING]** **a**, **b** are highly intercorrelated (max |r|=1.000) — consider dropping or combining before modeling


## Executive Summary

The dataset is small but usable; two columns carry heavy skew.

## Data Quality Scorecard

**Dataset:** 20 rows × 4 columns

| Column | Type | Nullity | Cardinality | Notes |
|--------|------|---------|-------------|-------|
| price | numeric | 0.0% | 19 |  |
| category | categorical | 0.0% | 20 |  |
| a | numeric | 0.0% | 20 |  |
| b | numeric | 0.0% | 20 |  |

**Flagged assumptions** (agent proceeded using documented defaults):

- **user_id**: type assumed to be `identifier` (high-cardinality integer)
- **tiny_dataset**: dataset has only 40 rows; analysis proceeded with defaults
- **score**: 34.0% missing values — median imputation recommended
- **signup**: schema file specifies `datetime`, inference suggested `categorical` — used schema file hint
- **ambiguous_join_key**: proceeded with best join candidate (id↔user_id)
- **some_future_trigger**: assumed `default_value`

### Top Values

- **category**: cat_01 (1), cat_02 (1), cat_03 (1), cat_04 (1), cat_05 (1), cat_06 (1), cat_07 (1), cat_08 (1), cat_09 (1), cat_10 (1)


## Distributions

3 numeric column(s) profiled; 1 with detected outliers.

### price

**price** (n=20) is strongly right-skewed with heavy tails (leptokurtic).
- Skew: 2.5669 | Excess kurtosis: 6.6283 | n=20

![price histogram](charts/price.png)

**price** (n=20): Severe outlier presence detected — IQR method: 3 outlier(s), z-score method: 1 outlier(s) (methods disagree on count — both are reported).
- IQR outliers: 3 | Z-score outliers: 1

![price outliers](charts/price_outliers.png)

### a

**a** (n=20) is approximately symmetric with light tails (platykurtic).
- Skew: 0.0000 | Excess kurtosis: -1.2000 | n=20

![a histogram](charts/a.png)

**a** (n=20): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![a outliers](charts/a_outliers.png)

### b

**b** (n=20) is approximately symmetric with light tails (platykurtic).
- Skew: 0.0000 | Excess kurtosis: -1.2000 | n=20

![b histogram](charts/b.png)

**b** (n=20): No outliers detected by either IQR or z-score method.
- IQR outliers: 0 | Z-score outliers: 0

![b outliers](charts/b_outliers.png)


## Categorical Profile

1 categorical column(s) profiled.

### category

**category** (n=20) has 20 level(s); **cat_01** dominates at 5.0% (imbalance ratio 1.0x); 0 rare level(s) (<1% share); distribution is well-balanced (entropy=1.00).
- Unique levels: 20 | Imbalance ratio: 1.00x | Rare levels: 0 | Entropy: 1.00

**Value counts:** cat_01 (1), cat_02 (1), cat_03 (1), cat_04 (1), cat_05 (1), cat_06 (1), cat_07 (1), cat_08 (1), cat_09 (1), cat_10 (1), cat_11 (1), cat_12 (1), cat_13 (1), cat_14 (1), cat_15 (1), cat_16 (1), cat_17 (1), cat_18 (1), cat_19 (1), cat_20 (1)


## Temporal Profile

_No datetime columns found for temporal analysis._


## Correlations

3 notable correlation(s) found (|r| ≥ 0.3).

### Notable Relationships

- **a** and **b** are very strongly positively correlated (r=1.000).
- **price** and **a** are strongly positively correlated (r=0.709).
- **price** and **b** are strongly positively correlated (r=0.709).

![Correlation Heatmap](charts/correlation_heatmap.png)

### Full Correlation Matrix

| | price | a | b |
|---|---|---|---|
| **price** |1.000|0.709|0.709|
| **a** |0.709|1.000|1.000|
| **b** |0.709|1.000|1.000|

## Group Comparisons

_No valid numeric/categorical pairs found for group comparison._


## Feature Engineering Recommendations

5 suggestion(s) (2 high, 3 medium priority).

### High Priority

- **Log Transform** — **price**: 'price' is highly skewed (skew=2.57); consider a log1p transform to normalize the distribution before modeling
- **Encoding** — **category**: 'category' has high cardinality (20 unique values); one-hot encoding would produce many sparse columns — consider target encoding, ordinal encoding, or embeddings

### Medium Priority

- **Interaction Term** — **price** × **a**: 'price' and 'a' are strongly positively correlated (r=0.709); consider an interaction term or investigate multicollinearity before including both in a model
- **Interaction Term** — **price** × **b**: 'price' and 'b' are strongly positively correlated (r=0.709); consider an interaction term or investigate multicollinearity before including both in a model
- **Interaction Term** — **a** × **b**: 'a' and 'b' are strongly positively correlated (r=1.000); consider an interaction term or investigate multicollinearity before including both in a model


## Model Readiness

3 target candidate(s), 2 leakage suspect(s), 1 multicollinearity cluster(s), 0 cardinality risk(s), 0 class imbalance flag(s). Complete-case retention: 100.0% (20/20 rows survive listwise deletion).

### Target Candidates

- **price** — possible regression target (high variance, CV=1.98)
  - Coefficient of variation: 1.98
- **a** — possible regression target (high variance, CV=0.56)
  - Coefficient of variation: 0.56
- **b** — possible regression target (high variance, CV=0.54)
  - Coefficient of variation: 0.54

### Leakage Suspects

- **b** is nearly identical to candidate target **a** (r=1.000) — check for label leakage before training
- **a** is nearly identical to candidate target **b** (r=1.000) — check for label leakage before training

### Multicollinearity Clusters

- **a**, **b** are highly intercorrelated (max |r|=1.000) — consider dropping or combining before modeling

