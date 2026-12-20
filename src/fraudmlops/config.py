"""Central configuration. Every tunable of the MLOps policy lives here so the
policy itself is reviewable in one place (and overridable by env vars)."""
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
    incoming: Path = ROOT / "data" / "incoming"      # new weekly batches land here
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
    gate_tolerance: float = 0.03          # challenger may lose at most this much PR-AUC (holdout noise ~ +-0.03)
    # --- operations ---
    review_budget: float = 0.05           # caseworkers can review the top 5 % of applications
    model_name: str = "fraud-detector"


PATHS = Paths()
POLICY = Policy()

CATEGORICAL = ["employment_status", "region", "programme"]
NUMERIC = [
    "applicant_age",
    "household_size",
    "monthly_income",
    "requested_amount",
    "prior_applications_12m",
    "bank_account_age_months",
    "address_tenure_months",
    "documents_uploaded",
    "submission_hour",
    "device_shared_count",
    "form_completion_seconds",
]
BOOLEAN = ["email_free_provider", "phone_verified"]
FEATURES = NUMERIC + BOOLEAN + CATEGORICAL
TARGET = "is_fraud"
ID_COL = "application_id"
WEEK_COL = "week"

def risk_band(p: float) -> str:
    """Operational bands for caseworkers. Thresholds are a policy choice,
    reviewed with the fraud unit; the model never auto-rejects."""
    if p >= 0.50:
        return "high"
    if p >= 0.15:
        return "medium"
    return "low"
