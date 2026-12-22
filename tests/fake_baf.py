"""A small synthetic table in the BAF Base schema, for tests only (CI has no
Kaggle access and the real data is not committed in full). Fraud depends on a
few features so that models have something to learn."""
import numpy as np
import pandas as pd

from fraudmlops.contract import KNOWN_CATEGORIES


def fake_baf(n_per_month: int = 3000, months: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_per_month * months
    cat = {c: rng.choice(v[:4] if len(v) > 4 else v, n) for c, v in KNOWN_CATEGORIES.items()}
    age = rng.choice(np.arange(10, 100, 10), n, p=[.02, .25, .3, .2, .12, .06, .03, .015, .005])
    df = pd.DataFrame({
        "income": rng.choice(np.round(np.arange(0.1, 1.0, 0.1), 1), n),
        "name_email_similarity": rng.random(n),
        "prev_address_months_count": np.where(rng.random(n) < 0.7, -1, rng.integers(5, 300, n)),
        "current_address_months_count": rng.integers(0, 400, n),
        "customer_age": age,
        "days_since_request": rng.exponential(1.0, n),
        "intended_balcon_amount": np.where(rng.random(n) < 0.7, -rng.random(n), rng.random(n) * 100),
        "payment_type": cat["payment_type"],
        "zip_count_4w": rng.integers(1, 6000, n),
        "velocity_6h": rng.normal(5000, 2000, n).clip(0),
        "velocity_24h": rng.normal(4800, 1000, n).clip(1500),
        "velocity_4w": rng.normal(4900, 500, n),
        "bank_branch_count_8w": rng.integers(0, 2000, n),
        "date_of_birth_distinct_emails_4w": rng.integers(0, 39, n),
        "employment_status": cat["employment_status"],
        "credit_risk_score": rng.normal(130, 70, n).round().clip(-170, 389),
        "email_is_free": rng.integers(0, 2, n),
        "housing_status": cat["housing_status"],
        "phone_home_valid": rng.integers(0, 2, n),
        "phone_mobile_valid": rng.integers(0, 2, n),
        "bank_months_count": np.where(rng.random(n) < 0.25, -1, rng.integers(1, 32, n)),
        "has_other_cards": rng.integers(0, 2, n),
        "proposed_credit_limit": rng.choice([200.0, 500.0, 1000.0, 1500.0, 2000.0], n),
        "foreign_request": (rng.random(n) < 0.03).astype(int),
        "source": rng.choice(["INTERNET", "TELEAPP"], n, p=[0.99, 0.01]),
        "session_length_in_minutes": rng.exponential(7, n),
        "device_os": cat["device_os"],
        "keep_alive_session": rng.integers(0, 2, n),
        "device_distinct_emails_8w": rng.choice([0, 1, 2], n, p=[.05, .9, .05]),
        "month": np.repeat(np.arange(months), n_per_month),
    })
    logit = (-5.0 + 1.6 * (df["housing_status"] == "BA") + 1.2 * (df["device_os"] == "windows")
             + 0.03 * (df["customer_age"] - 40) + 0.006 * (df["credit_risk_score"] - 130)
             + 1.0 * (df["prev_address_months_count"] == -1) - 1.0 * df["name_email_similarity"])
    df.insert(0, "fraud_bool", (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return df
