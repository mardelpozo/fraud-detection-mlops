"""Data-drift detection with the Population Stability Index (PSI).

PSI = sum_i (a_i - e_i) * ln(a_i / e_i), where e_i / a_i are the shares of the
reference (training) and current batch in bin i. Rule of thumb from credit-risk
practice: < 0.1 stable, 0.1-0.25 some shift, > 0.25 significant shift
(Siddiqi, 2006, *Credit Risk Scorecards*, Wiley). This system uses 0.20, a
slightly more sensitive cut-off, because a missed shift costs more than an
extra retrain. Numeric features use the
reference deciles as bin edges; categorical features use their categories
(unseen categories get their own bin).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import BINARY, CATEGORICAL, NUMERIC, POLICY

EPS = 1e-4


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class Reference:
    """Compact, JSON-serialisable snapshot of the training distribution."""

    numeric_edges: dict[str, list[float]]
    numeric_shares: dict[str, list[float]]
    categorical_shares: dict[str, dict[str, float]]
    score_edges: list[float]
    score_shares: list[float]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "Reference":
        return cls(**json.loads(s))


def _bin_shares(values: np.ndarray, edges: list[float]) -> np.ndarray:
    idx = np.searchsorted(np.asarray(edges), values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def _edges(values: np.ndarray, bins: int = 10) -> list[float]:
    qs = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
    return sorted(set(float(q) for q in qs))


def build_reference(df: pd.DataFrame, scores: np.ndarray) -> Reference:
    num_edges, num_shares, cat_shares = {}, {}, {}
    for c in NUMERIC:
        e = _edges(df[c].to_numpy(float))
        num_edges[c] = e
        num_shares[c] = _bin_shares(df[c].to_numpy(float), e).tolist()
    for c in CATEGORICAL + BINARY:
        cat_shares[c] = df[c].astype(str).value_counts(normalize=True).to_dict()
    se = _edges(scores)
    return Reference(num_edges, num_shares, cat_shares, se, _bin_shares(scores, se).tolist())


def feature_psi(ref: Reference, batch: pd.DataFrame) -> dict[str, float]:
    out = {}
    for c in NUMERIC:
        out[c] = _psi(np.array(ref.numeric_shares[c]), _bin_shares(batch[c].to_numpy(float), ref.numeric_edges[c]))
    for c in CATEGORICAL + BINARY:
        exp = ref.categorical_shares[c]
        act = batch[c].astype(str).value_counts(normalize=True).to_dict()
        cats = sorted(set(exp) | set(act))
        out[c] = _psi(np.array([exp.get(k, 0.0) for k in cats]), np.array([act.get(k, 0.0) for k in cats]))
    return out


def score_psi(ref: Reference, scores: np.ndarray) -> float:
    return _psi(np.array(ref.score_shares), _bin_shares(scores, ref.score_edges))


@dataclass
class DriftReport:
    feature_psi: dict[str, float]
    score_psi: float
    drifted_features: list[str]
    drift_detected: bool

    def summary(self) -> str:
        top = sorted(self.feature_psi.items(), key=lambda kv: -kv[1])[:3]
        tops = ", ".join(f"{k}={v:.2f}" for k, v in top)
        return f"drift={self.drift_detected} score_psi={self.score_psi:.3f} top: {tops}"


def check_drift(ref: Reference, batch: pd.DataFrame, scores: np.ndarray) -> DriftReport:
    fp = feature_psi(ref, batch)
    sp = score_psi(ref, scores)
    drifted = [k for k, v in fp.items() if v > POLICY.psi_threshold]
    detected = len(drifted) >= POLICY.min_drifted_features or sp > POLICY.score_psi_threshold
    return DriftReport(fp, sp, drifted, detected)


def psi_between(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI of one feature between two samples (numeric: reference deciles;
    categorical: categories). Used by the EDA and the drift tests."""
    if pd.api.types.is_numeric_dtype(reference) and reference.nunique() > 10:
        e = _edges(reference.to_numpy(float), bins)
        return _psi(_bin_shares(reference.to_numpy(float), e), _bin_shares(current.to_numpy(float), e))
    exp = reference.astype(str).value_counts(normalize=True).to_dict()
    act = current.astype(str).value_counts(normalize=True).to_dict()
    cats = sorted(set(exp) | set(act))
    return _psi(np.array([exp.get(k, 0.0) for k in cats]), np.array([act.get(k, 0.0) for k in cats]))
