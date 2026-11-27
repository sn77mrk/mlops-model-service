"""Synthetic loan applications with a known data-generating process, so drift can be injected and measured exactly."""
from __future__ import annotations
import numpy as np
import pandas as pd

NUM = ["age", "income", "loan_amount", "term_months", "dti", "credit_history_years", "num_delinquencies"]
CAT = ["employment_type"]
FEATURES = NUM + CAT
TARGET = "default"
EMPLOYMENT = ["employed", "self_employed", "retired", "unemployed"]


def make_loans(n: int, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    """drift in [0, 1]: 0 = training-time population; 1 = a clearly worse population
    (lower income, bigger loans, higher debt-to-income, more past delinquencies, more unemployed)."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(40, 11, n), 21, 75).round().astype(int)
    income = rng.lognormal(8.5, 0.45, n) * (1 - 0.35 * drift)
    loan_amount = rng.lognormal(9.3, 0.6, n) * (1 + 0.3 * drift)
    term = rng.choice([12, 24, 36, 48, 60], n)
    dti = np.clip(rng.normal(0.28 + 0.12 * drift, 0.1, n), 0.02, 0.9)
    history = np.clip(rng.exponential(8, n), 0, age - 18)
    delinq = rng.poisson(0.4 + 1.2 * drift, n)
    p_emp = np.array([0.62, 0.18, 0.12, 0.08]) + drift * np.array([-0.2, 0.0, 0.0, 0.2])
    emp = rng.choice(EMPLOYMENT, n, p=p_emp / p_emp.sum())

    payment_ratio = loan_amount / term / income
    logit = (-5.2 + 6.0 * dti + 0.8 * delinq + 10.0 * payment_ratio - 0.05 * history
             + np.select([emp == "unemployed", emp == "self_employed"], [1.0, 0.3], 0.0))
    default = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"age": age, "income": income.round(2), "loan_amount": loan_amount.round(2),
                         "term_months": term, "dti": dti.round(4), "credit_history_years": history.round(1),
                         "num_delinquencies": delinq, "employment_type": emp, TARGET: default})
