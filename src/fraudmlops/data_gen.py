"""Synthetic benefit-application generator with scripted drift.

Why synthetic: the task sheet allows "your own fictional sample data", and step 6
needs twelve months of *controlled, explainable* change, which a static Kaggle
file cannot give. The feature set is modelled on the public Bank Account Fraud
(BAF) suite (Jesus et al., 2022, NeurIPS Datasets & Benchmarks), which describes
online application fraud with similar signals (account age, device reuse,
contact verification, session behaviour).

Time: week -26..-1 = history used for the first model; week 0..47 = the simulated
year (12 months x 4 weeks). month(week) = week // 4 + 1.

Scripted world events (what the monitoring should catch):
  month 3  (week  8): inflation shock - requested amounts up, real incomes down,
                      more emergency applications
  month 6  (week 20): a new region (R6) joins the programme
  month 8  (week 28): a fraud ring appears - shared devices at night with
                      otherwise clean-looking forms (a pattern the old model never saw)
  month 11 (week 40): policy change raises the income cap - more employed,
                      higher-income applicants
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES, ID_COL, TARGET, WEEK_COL

APPS_PER_WEEK = 1000
REGIONS = ["R1", "R2", "R3", "R4", "R5"]
PROGRAMMES = ["housing", "childcare", "emergency", "business_startup"]
EMPLOYMENT = ["employed", "unemployed", "self_employed", "retired", "student"]

EVENTS = {
    8: "Inflation shock: higher requested amounts, lower real incomes",
    20: "New region R6 joins the programme",
    28: "Fraud ring: shared devices at night, clean-looking forms",
    40: "Policy change: income cap raised",
}


def month_of(week: int) -> int:
    return week // 4 + 1


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_week(week: int, n: int = APPS_PER_WEEK, seed: int = 42) -> pd.DataFrame:
    """Return one week of applications, deterministic for (week, seed)."""
    rng = np.random.default_rng([seed, week + 1000])
    inflation = week >= 8
    new_region = week >= 20
    fraud_ring = week >= 28
    cap_raised = week >= 40

    # --- applicant profile ---
    emp_p = np.array([0.38, 0.30, 0.12, 0.12, 0.08])
    if cap_raised:
        emp_p = np.array([0.50, 0.22, 0.12, 0.10, 0.06])
    employment = rng.choice(EMPLOYMENT, n, p=emp_p)

    regions = REGIONS + (["R6"] if new_region else [])
    reg_p = np.array([0.26, 0.22, 0.20, 0.17, 0.15])
    if new_region:
        reg_p = np.append(reg_p * 0.8, 0.2)
    region = rng.choice(regions, n, p=reg_p)

    prog_p = np.array([0.40, 0.25, 0.20, 0.15])
    if inflation:
        prog_p = np.array([0.36, 0.20, 0.32, 0.12])
    programme = rng.choice(PROGRAMMES, n, p=prog_p)

    age = np.clip(rng.normal(41, 13, n), 18, 90).round().astype(int)
    age[employment == "student"] = rng.integers(18, 30, (employment == "student").sum())
    age[employment == "retired"] = rng.integers(62, 90, (employment == "retired").sum())
    household = np.clip(rng.poisson(1.6, n) + 1, 1, 8)

    income = rng.lognormal(mean=7.2, sigma=0.45, size=n)          # ~ EUR 1,350 median
    income[employment == "unemployed"] *= 0.45
    income[employment == "student"] *= 0.5
    if inflation:
        income *= 0.9
    if cap_raised:
        income *= np.where(rng.random(n) < 0.35, 1.6, 1.0)
    income = income.round(0)

    base_req = {"housing": 650, "childcare": 400, "emergency": 900, "business_startup": 2500}
    requested = np.array([base_req[p] for p in programme]) * rng.lognormal(0, 0.35, n)
    requested *= 1 + 0.08 * (household - 1)
    if inflation:
        requested *= 1.3
    requested = requested.round(0)

    prior = rng.poisson(0.6, n)
    bank_age = np.clip(rng.gamma(2.0, 40, n), 0, 600).round().astype(int)
    tenure = np.clip(rng.gamma(1.8, 30, n), 0, 500).round().astype(int)
    email_free = rng.random(n) < 0.55
    phone_ok = rng.random(n) < 0.85
    docs = np.clip(rng.poisson(3.5, n), 0, 6)
    hour = np.clip(rng.normal(14, 4, n), 0, 23).round().astype(int)
    device_shared = rng.poisson(0.25, n)
    form_secs = np.clip(rng.lognormal(6.5, 0.55, n), 60, 7200).round().astype(int)  # ~12 min

    # --- classic fraud signal (latent risk) ---
    ratio = requested / np.maximum(income, 100)
    logit = (
        -6.6
        + 2.2 * (bank_age < 12)
        + 1.6 * (tenure < 6)
        + 1.6 * (~phone_ok)
        + 1.0 * (docs <= 1)
        + 1.2 * np.clip(ratio - 0.8, 0, 3)
        + 0.6 * np.clip(prior - 1, 0, 4)
        + 2.0 * (form_secs < 300)
        + 0.6 * email_free
        + 0.6 * np.clip(device_shared, 0, 3)
    )
    is_fraud = rng.random(n) < _sigmoid(logit)

    df = pd.DataFrame(
        {
            "applicant_age": age,
            "household_size": household,
            "monthly_income": income,
            "requested_amount": requested,
            "prior_applications_12m": prior,
            "bank_account_age_months": bank_age,
            "address_tenure_months": tenure,
            "documents_uploaded": docs,
            "submission_hour": hour,
            "device_shared_count": device_shared,
            "form_completion_seconds": form_secs,
            "email_free_provider": email_free,
            "phone_verified": phone_ok,
            "employment_status": employment,
            "region": region,
            "programme": programme,
        }
    )

    # --- fraud ring: new mechanism the month-0 model has never seen ---
    if fraud_ring:
        k = int(0.025 * n)
        idx = rng.choice(n, k, replace=False)
        df.loc[idx, "device_shared_count"] = rng.integers(4, 15, k)
        df.loc[idx, "submission_hour"] = rng.integers(0, 5, k)
        df.loc[idx, "phone_verified"] = True
        df.loc[idx, "documents_uploaded"] = rng.integers(3, 6, k)
        df.loc[idx, "bank_account_age_months"] = rng.integers(12, 120, k)
        df.loc[idx, "address_tenure_months"] = rng.integers(12, 120, k)
        df.loc[idx, "form_completion_seconds"] = rng.integers(500, 1200, k)
        df.loc[idx, "programme"] = "emergency"
        is_fraud[idx] = rng.random(k) < 0.9

    df.insert(0, WEEK_COL, week)
    df.insert(0, ID_COL, [f"APP-{week + 26:03d}-{i:05d}" for i in range(n)])
    df[TARGET] = is_fraud.astype(int)
    return df[[ID_COL, WEEK_COL, *FEATURES, TARGET]]


def generate_range(start: int, end: int, seed: int = 42) -> pd.DataFrame:
    """Weeks start..end-1 concatenated."""
    return pd.concat([generate_week(w, seed=seed) for w in range(start, end)], ignore_index=True)


if __name__ == "__main__":
    d = generate_range(-26, 48)
    print(d.groupby(d[WEEK_COL] // 4)[TARGET].mean().round(4).to_string())
    print("overall fraud rate", d[TARGET].mean().round(4))
