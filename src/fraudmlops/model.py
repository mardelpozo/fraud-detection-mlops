"""The fraud model: deliberately simple (task sheet step 3), so the effort goes
into production readiness. Gradient-boosted trees are the standard strong
baseline for tabular fraud data; a logistic regression is trained alongside as a
sanity baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import BOOLEAN, CATEGORICAL, FEATURES, NUMERIC, POLICY, TARGET


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in BOOLEAN:
        X[c] = X[c].astype(int)
    return X


def build_gbm(seed: int = 0) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
            ("num", "passthrough", NUMERIC + BOOLEAN),
        ]
    )
    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        categorical_features=list(range(len(CATEGORICAL))),
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def build_logreg() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC + BOOLEAN),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def fit(model: Pipeline, df: pd.DataFrame) -> Pipeline:
    model.fit(_prep(df), df[TARGET].to_numpy())
    return model


def predict_proba(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(_prep(df))[:, 1]


def evaluate(y: np.ndarray, p: np.ndarray, budget: float = POLICY.review_budget) -> dict[str, float]:
    """Basic statistical measures (task sheet step 3).

    PR-AUC (average precision) is the headline metric because only ~3 % of
    applications are fraudulent; ROC-AUC alone looks good even for weak models
    on imbalanced data (Saito & Rehmsmeier, 2015, PLoS ONE 10(3): e0118432).
    precision/recall@budget answer the operational question: if caseworkers
    review the top 5 % riskiest applications, how much fraud do they catch?
    """
    y = np.asarray(y)
    p = np.asarray(p)
    k = max(1, int(round(budget * len(p))))
    flagged = np.zeros_like(y)
    flagged[np.argsort(-p)[:k]] = 1
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    has_both = 0 < y.sum() < len(y)
    return {
        "roc_auc": float(roc_auc_score(y, p)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if has_both else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "precision_at_budget": float(tp / max(tp + fp, 1)),
        "recall_at_budget": float(tp / max(tp + fn, 1)),
        "fraud_rate": float(y.mean()),
        "n": int(len(y)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }
