"""Data contract for BAF application batches (pandera).

Checked at ingest (the raw Kaggle file) and as a pipeline gate on every
incoming weekly batch: a batch that breaks the contract is quarantined and is
never scored into monitoring or used for training.

Ranges are deliberately a little wider than what the EDA observed in the eight
real months (notebooks/01_eda): the contract catches broken feeds (wrong
types, impossible values, missing columns, null labels), not drift. Drift is
the monitor's job. Missing values are encoded as sentinels in BAF (-1, or any
negative value for intended_balcon_amount), so real nulls are a violation.

Categories: a category never seen before is allowed up to UNSEEN_TOLERANCE of
a batch, because a new channel or operating system is a drift event the
retraining loop should handle. A column where most values are unknown is a
broken or re-coded feed and is rejected.
"""
from __future__ import annotations

import warnings
from functools import cache

import pandas as pd

from .config import BINARY, CATEGORICAL, ID_COL, TARGET, WEEK_COL

UNSEEN_TOLERANCE = 0.30

KNOWN_CATEGORIES = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}

# (min, max) per numeric feature; observed BAF range in the comment
RANGES = {
    "income": (0.0, 1.0),                              # 0.1-0.9 (deciles)
    "name_email_similarity": (0.0, 1.0),               # 0-1
    "prev_address_months_count": (-1, 1200),           # -1 (missing) - 383
    "current_address_months_count": (-1, 1200),        # -1 (missing) - 428
    "customer_age": (10, 100),                         # 10-90 (decade bins)
    "days_since_request": (0.0, 365.0),                # 0-78.5
    "intended_balcon_amount": (-100.0, 1000.0),        # -15.5-113; negative = missing
    "zip_count_4w": (0, 20_000),                       # 1-6,700
    "velocity_6h": (-1_000.0, 50_000.0),               # -171-16,700 (a few negative values in the source)
    "velocity_24h": (0.0, 50_000.0),                   # 1,300-9,510
    "velocity_4w": (0.0, 50_000.0),                    # 2,830-6,990
    "bank_branch_count_8w": (0, 10_000),               # 0-2,380
    "date_of_birth_distinct_emails_4w": (0, 200),      # 0-39
    "credit_risk_score": (-500, 1_000),                # -170-389
    "bank_months_count": (-1, 1200),                   # -1 (missing) - 32
    "proposed_credit_limit": (0.0, 100_000.0),         # 190-2,100
    "session_length_in_minutes": (-1.0, 1440.0),       # -1 (missing) - 85.9
    "device_distinct_emails_8w": (-1, 100),            # -1 (missing) - 2
}


@cache
def _schema(labelled: bool):
    # pandera is imported lazily: the API container only needs RANGES, not the validator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pandera.pandas as pa

    cols: dict = {
        ID_COL: pa.Column(str, unique=True, nullable=False),
    }
    for c, (lo, hi) in RANGES.items():
        cols[c] = pa.Column(float, pa.Check.in_range(lo, hi), nullable=False, coerce=True)
    for c in BINARY:
        cols[c] = pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True)
    for c in CATEGORICAL:
        cols[c] = pa.Column(str, pa.Check.str_length(1, 32), nullable=False)
    if labelled:
        cols[TARGET] = pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True)
    return pa.DataFrameSchema(cols, strict=False, coerce=False)


def unseen_shares(df: pd.DataFrame) -> dict[str, float]:
    return {c: float((~df[c].astype(str).isin(KNOWN_CATEGORIES[c])).mean()) for c in CATEGORICAL if c in df}


def validate(df: pd.DataFrame, labelled: bool = False) -> list[str]:
    """Return the list of contract violations (empty list = batch accepted)."""
    errors: list[str] = []
    if len(df) == 0:
        return ["empty batch"]
    from pandera.errors import SchemaErrors

    try:
        _schema(labelled).validate(df, lazy=True)
    except SchemaErrors as e:
        fc = e.failure_cases
        for (col, check), g in fc.groupby(["column", "check"], dropna=False, sort=False):
            errors.append(f"{col}: {check} ({len(g)} rows, e.g. {g['failure_case'].iloc[0]!r})")
    for c, share in unseen_shares(df).items():
        if share > UNSEEN_TOLERANCE:
            errors.append(f"{c}: {share:.0%} unseen categories (tolerance {UNSEEN_TOLERANCE:.0%})")
    if WEEK_COL in df and df[WEEK_COL].nunique() > 1:
        errors.append(f"{WEEK_COL}: batch mixes several weeks")
    return errors


def validate_outcomes(df: pd.DataFrame) -> list[str]:
    """Outcome files carry only id, week and the label."""
    errors = []
    for c in (ID_COL, TARGET):
        if c not in df:
            errors.append(f"{c}: column missing")
    if not errors:
        if df[TARGET].isna().any():
            errors.append(f"{TARGET}: {int(df[TARGET].isna().sum())} null labels")
        elif not set(pd.unique(df[TARGET])) <= {0, 1}:
            errors.append(f"{TARGET}: values outside {{0, 1}}")
    return errors
