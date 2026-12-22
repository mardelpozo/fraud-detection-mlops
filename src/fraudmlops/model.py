"""Model families, preprocessing and evaluation metrics.

The candidates compared in model selection (select.py) are built here; the
production pipeline trains whichever family select.py chose, read from
selected_model.json, so the choice is evidence-based and versioned.

Preprocessing is part of each scikit-learn Pipeline, so training and serving
apply exactly the same transformations (no train/serve skew). BAF encodes
missing values as sentinels (-1, or negative intended_balcon_amount); they are
turned into NaN inside the pipeline: tree models learn a split direction for
missing values natively, the linear model imputes the median and adds a
missing-indicator column.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import (
    AGE_COL,
    AGE_SPLIT,
    BINARY,
    CATEGORICAL,
    FEATURES,
    NEGATIVE_IS_MISSING,
    NUMERIC,
    POLICY,
    SENTINEL_MINUS1,
    TARGET,
)

SELECTED_FILE = Path(__file__).with_name("selected_model.json")
DEFAULT_SPEC = {"family": "hgb", "params": {}}


def sentinels_to_nan(X: pd.DataFrame) -> pd.DataFrame:
    """BAF missing-value sentinels -> NaN (module-level so skops can serialise it)."""
    X = X.copy()
    for c in SENTINEL_MINUS1:
        if c in X:
            X[c] = X[c].where(X[c] != -1)
    for c in NEGATIVE_IS_MISSING:
        if c in X:
            X[c] = X[c].where(X[c] >= 0)
    return X


def _missing() -> FunctionTransformer:
    return FunctionTransformer(sentinels_to_nan, feature_names_out="one-to-one")


def _ordinal() -> OrdinalEncoder:
    # unseen categories (e.g. an emerging device_os) -> -1, which the tree models treat as missing
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)


def build_prior(**_) -> Pipeline:
    """Baseline: predicts the training fraud rate for everyone (no skill)."""
    return Pipeline([("clf", DummyClassifier(strategy="prior"))])


def build_logreg(C: float = 1.0, **_) -> Pipeline:
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CATEGORICAL),
        ("num", num, NUMERIC + BINARY),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    return Pipeline([("missing", _missing()), ("pre", pre), ("clf", clf)])


def build_rf(seed: int = 0, n_estimators: int = 300, min_samples_leaf: int = 20, **_) -> Pipeline:
    pre = ColumnTransformer([("cat", _ordinal(), CATEGORICAL), ("num", "passthrough", NUMERIC + BINARY)])
    clf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features="sqrt",
                                 class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    return Pipeline([("missing", _missing()), ("pre", pre), ("clf", clf)])


def build_hgb(seed: int = 0, learning_rate: float = 0.06, max_leaf_nodes: int = 31, min_samples_leaf: int = 20,
              l2_regularization: float = 1.0, max_iter: int = 400, **_) -> Pipeline:
    pre = ColumnTransformer([("cat", _ordinal(), CATEGORICAL), ("num", "passthrough", NUMERIC + BINARY)])
    clf = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization, max_iter=max_iter, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=20, categorical_features=list(range(len(CATEGORICAL))), random_state=seed)
    return Pipeline([("missing", _missing()), ("pre", pre), ("clf", clf)])


BUILDERS = {"prior": build_prior, "logreg": build_logreg, "rf": build_rf, "hgb": build_hgb}


def selected_spec() -> dict:
    return json.loads(SELECTED_FILE.read_text()) if SELECTED_FILE.exists() else DEFAULT_SPEC


def build(spec: dict | None = None, seed: int = 0) -> Pipeline:
    spec = spec or selected_spec()
    return BUILDERS[spec["family"]](seed=seed, **spec.get("params", {}))


def fit(model: Pipeline, df: pd.DataFrame) -> Pipeline:
    model.fit(df[FEATURES], df[TARGET].to_numpy())
    return model


def predict_proba(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[FEATURES])[:, 1]


# ------------------------------------------------------------------ metrics
def recall_at_fpr(y: np.ndarray, p: np.ndarray, fpr: float = POLICY.target_fpr) -> float:
    """True-positive rate at a fixed false-positive rate (the BAF benchmark's
    metric, Jesus et al., 2022), linearly interpolated on the ROC curve."""
    f, t, _ = roc_curve(y, p)
    return float(np.interp(fpr, f, t))


def budget_threshold(p: np.ndarray, budget: float) -> float:
    """Score above which the top `budget` share of applications lies."""
    return float(np.quantile(p, 1 - budget))


def fpr_ratio_by_age(y: np.ndarray, flagged: np.ndarray, age: np.ndarray) -> float:
    """FPR(age >= 50) / FPR(age < 50) at the operating point: the predictive-
    equality view the BAF paper uses for its fairness evaluation. 1 = parity."""
    neg = y == 0
    old, young = neg & (age >= AGE_SPLIT), neg & (age < AGE_SPLIT)
    if old.sum() == 0 or young.sum() == 0:
        return float("nan")
    f_old, f_young = flagged[old].mean(), flagged[young].mean()
    return float(f_old / f_young) if f_young > 0 else float("nan")


def evaluate(y, p, age=None, budget: float = POLICY.review_budget) -> dict[str, float]:
    """Statistical measures (task sheet step 3).

    PR-AUC (average precision) is threshold-free and robust to the ~1 %
    prevalence; ROC-AUC alone looks good even for weak models on imbalanced data
    (Saito & Rehmsmeier, 2015, PLoS ONE 10(3): e0118432). recall_at_fpr5 is the
    BAF benchmark's operating point. precision/recall at the 5 % alert budget
    answer the operational question: if caseworkers review the riskiest 5 % of
    applications, how much fraud do they catch?
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    k = max(1, int(round(budget * len(p))))
    flagged = np.zeros_like(y)
    flagged[np.argsort(-p, kind="stable")[:k]] = 1
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    has_both = 0 < y.sum() < len(y)
    out = {
        "roc_auc": float(roc_auc_score(y, p)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if has_both else float("nan"),
        "recall_at_fpr5": recall_at_fpr(y, p) if has_both else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "precision_at_budget": float(tp / max(tp + fp, 1)),
        "recall_at_budget": float(tp / max(tp + fn, 1)),
        "fraud_rate": float(y.mean()),
        "n": int(len(y)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
    if age is not None:
        out["fpr_ratio_age"] = fpr_ratio_by_age(y, flagged, np.asarray(age))
    return out


def age_of(df: pd.DataFrame) -> np.ndarray:
    return df[AGE_COL].to_numpy()
