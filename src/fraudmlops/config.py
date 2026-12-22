"""Central configuration. Every tunable of the MLOps policy and the data schema
lives here so they are reviewable in one place."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("DO_NOT_TRACK", "true")

ROOT = Path(os.environ.get("FRAUD_ROOT", Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT
    raw: Path = ROOT / "data" / "raw"                # Base.csv + typed parquet (never committed)
    manifest: Path = ROOT / "data" / "manifest.json"  # provenance + checksums (committed)
    incoming: Path = ROOT / "data" / "incoming"      # new weekly batches land here
    quarantine: Path = ROOT / "data" / "quarantine"  # batches that broke the data contract
    state: Path = ROOT / "state"                     # pipeline state (committed by CI)
    champion: Path = ROOT / "state" / "champion"     # model served by the API
    reports: Path = ROOT / "reports"

    @property
    def mlflow_uri(self) -> str:
        return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{self.state / 'mlflow.db'}")

    @property
    def mlflow_artifacts(self) -> str:
        return (self.state / "mlartifacts").as_uri()


@dataclass(frozen=True)
class Policy:
    # --- retraining triggers (task sheet step 6) ---
    retrain_every_weeks: int = 4          # "after a given time (one month)"
    psi_threshold: float = 0.20           # "incoming data has changed by a threshold value"
    min_drifted_features: int = 1         # feature-drift rule: >= this many features over threshold
    score_psi_threshold: float = 0.20     # prediction-drift rule
    drift_cooldown_weeks: int = 2         # avoid retraining every week while a shift settles in
    perf_drop_ratio: float = 0.75         # performance alert: live PR-AUC (2-week mean) below 75 % of the
                                          # champion's own holdout PR-AUC -> retrain (catches concept drift
                                          # that PSI on inputs cannot see)
    reference_weeks: int = 4              # drift reference = the most recent weeks the champion learned from
    # --- training data ---
    label_delay_weeks: int = 1            # fraud labels arrive after review (assumption, see README)
    train_window_weeks: int = 16          # rolling window keeps the model current
    gate_holdout_weeks: int = 2           # most recent labelled weeks used for the promotion gate
    gate_tolerance: float = 0.03          # challenger may lose at most this much PR-AUC (holdout noise)
    # --- operations ---
    review_budget: float = 0.05           # alert budget: the riskiest 5 % of applications go to review
    watch_budget: float = 0.15            # next 10 % are shown as "medium" risk
    target_fpr: float = 0.05              # BAF benchmark operating point: recall at 5 % false-positive rate
    model_name: str = "fraud-detector"


PATHS = Paths()
POLICY = Policy()

# ------------------------------------------------------------------ data schema
# Bank Account Fraud (BAF) suite, Base variant (Jesus et al., 2022). Column
# meanings: BAF datasheet (arXiv:2211.13358, appendix).
TARGET = "fraud_bool"
ID_COL = "application_id"
WEEK_COL = "week"
MONTH_COL = "month"          # BAF month; provenance only, never a feature
AGE_COL = "customer_age"     # decade bins 10..90; fairness group = age >= 50 (BAF paper)
AGE_SPLIT = 50

CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
BINARY = ["email_is_free", "phone_home_valid", "phone_mobile_valid", "has_other_cards",
          "foreign_request", "keep_alive_session"]
NUMERIC = [
    "income", "name_email_similarity", "prev_address_months_count", "current_address_months_count",
    "customer_age", "days_since_request", "intended_balcon_amount", "zip_count_4w", "velocity_6h",
    "velocity_24h", "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
    "credit_risk_score", "bank_months_count", "proposed_credit_limit", "session_length_in_minutes",
    "device_distinct_emails_8w",
]
# device_fraud_count is constant (0) in the Base variant: dropped, it carries no information.
DROPPED = ["device_fraud_count"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

# Missing values are encoded as sentinels in BAF (datasheet; confirmed in notebooks/01_eda):
SENTINEL_MINUS1 = ["prev_address_months_count", "current_address_months_count", "bank_months_count",
                   "session_length_in_minutes", "device_distinct_emails_8w"]
NEGATIVE_IS_MISSING = ["intended_balcon_amount"]


def risk_band(p: float, alert_threshold: float, watch_threshold: float) -> str:
    """Operational bands for caseworkers, set from the champion's score
    distribution: 'high' = the top 5 % (review budget), 'medium' = the next 10 %.
    The model never rejects an application on its own."""
    if p >= alert_threshold:
        return "high"
    if p >= watch_threshold:
        return "medium"
    return "low"
