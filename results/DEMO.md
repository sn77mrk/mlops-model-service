# MLOps demo run

## 1. First model

- v1 validation AUC 0.8273, Brier 0.0903
- promotion: first model, no champion yet (champion = v1)

## 2. Normal traffic (1,500 requests over HTTP)

# Drift report (1500 requests): **ok**

| feature | PSI | KS | status |
|---|---|---|---|
| dti | 0.0134 | 0.0703 | ok |
| credit_history_years | 0.0133 | 0.0523 | ok |
| age | 0.011 | 0.027 | ok |
| income | 0.0093 | 0.0393 | ok |
| score | 0.0064 | 0.0493 | ok |
| employment_type | 0.0039 | - | ok |
| loan_amount | 0.0018 | 0.045 | ok |
| term_months | 0.0017 | 0.0287 | ok |
| num_delinquencies | 0.0002 | 0.017 | ok |

## 3. Population shifts (next 1,500 requests: lower income, higher DTI, more delinquencies)

# Drift report (1500 requests): **alert**

| feature | PSI | KS | status |
|---|---|---|---|
| score | 2.4501 | 0.629 | alert |
| dti | 1.3827 | 0.486 | alert |
| num_delinquencies | 0.9974 | 0.4823 | alert |
| income | 0.8978 | 0.3673 | alert |
| employment_type | 0.4047 | - | alert |
| loan_amount | 0.1948 | 0.1953 | warn |
| credit_history_years | 0.0088 | 0.03 | ok |
| age | 0.0067 | 0.0323 | ok |
| term_months | 0.0006 | 0.028 | ok |

Service metrics after the run: `scoring_requests_total{status="200"} 3000.0`

## 4. Retrain and decide

- challenger v2: AUC 0.8261, Brier 0.0891
- champion v1: AUC 0.8257, Brier 0.0896
- AUC gain +0.0004, Brier change -0.0004 -> **not promoted** (AUC gain +0.0004 < required 0.002)

