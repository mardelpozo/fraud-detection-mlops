"""Controlled dataset-shift injection for releases 7-12 of the simulated year.

BAF covers eight real months. Months 2-7 already carry real temporal drift
(rising fraud prevalence, shifting feature distributions; see notebooks/01_eda)
and are released unchanged as releases 1-6. To exercise every retraining
trigger, releases 7-12 are bootstrap samples of the last real month (7), each
adding ONE named, parameterised shift; earlier shifts persist (they are
cumulative), and a release that adds nothing new shows whether the loop
recovers. Every parameter lives in `InjectionConfig`.

Shift types follow the dataset-shift taxonomy of Moreno-Torres et al. (2012),
"A unifying view on dataset shift in classification", Pattern Recognition 45(1),
521-530, doi:10.1016/j.patcog.2011.06.019, and the concept-drift survey of
Gama et al. (2014), "A survey on concept drift adaptation", ACM Computing
Surveys 46(4), 44, doi:10.1145/2523813:

  covariate shift    P(x) changes, P(y|x) unchanged
  prior shift        P(y) changes, P(x|y) unchanged
  concept shift      P(y|x) changes, P(x) unchanged
  emerging category  a categorical value never seen in training appears
                     (a special case of covariate shift on a categorical input)

Each shift is implemented so that only the intended distribution changes:
covariate and prior shift by importance resampling of real rows (no value is
edited, so P(y|x), respectively P(x|y), is preserved exactly); concept shift by
relabelling inside a feature-defined segment (inputs untouched).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import TARGET


@dataclass(frozen=True)
class InjectionConfig:
    base_month: int = 7                                       # releases 7-12 bootstrap this BAF month
    # covariate shift: tilt sampling towards applicants with lower income and lower credit-risk score
    covariate_features: tuple[str, ...] = ("income", "credit_risk_score")
    covariate_strength: float = 0.6                           # exponential tilt, per standard deviation
    # emerging category: a new device_os value takes over a share of applications
    emerging_column: str = "device_os"
    emerging_value: str = "app"
    emerging_share: float = 0.20
    # concept shift: a segment that used to be low-risk becomes a fraud target
    concept_segment: dict[str, str] = field(default_factory=lambda: {"housing_status": "BC", "payment_type": "AA"})
    concept_fraud_rate: float = 0.08
    # prior shift: fraud prevalence multiplied, class-conditional distributions unchanged
    prior_factor: float = 1.5
    # release -> shift it introduces (shifts are cumulative)
    schedule: dict[int, str] = field(default_factory=lambda: {
        7: "covariate", 9: "emerging_category", 10: "concept", 12: "prior"})


CONFIG = InjectionConfig()

LABELS = {  # technical labels for figures and the report
    "covariate": "Covariate shift",
    "emerging_category": "Emerging category",
    "concept": "Concept shift",
    "prior": "Prior shift",
}


def covariate_shift(df: pd.DataFrame, rng: np.random.Generator, cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Covariate shift (Moreno-Torres et al., 2012, Def. 3): resample rows with
    weights w = exp(-strength * sum of standardised features), so the input
    distribution moves towards lower income and credit-risk scores while every
    row keeps its own label (P(y|x) unchanged)."""
    z = sum((df[c] - df[c].mean()) / df[c].std() for c in cfg.covariate_features)
    w = np.exp(-cfg.covariate_strength * z.to_numpy())
    idx = rng.choice(len(df), size=len(df), replace=True, p=w / w.sum())
    return df.iloc[idx].reset_index(drop=True)


def emerging_category(df: pd.DataFrame, rng: np.random.Generator, cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Emerging category: a share of applications arrives with a categorical
    value the champion has never seen (e.g. a new app channel). Labels and all
    other inputs are unchanged."""
    out = df.copy()
    hit = rng.random(len(out)) < cfg.emerging_share
    out.loc[hit, cfg.emerging_column] = cfg.emerging_value
    return out


def concept_shift(df: pd.DataFrame, rng: np.random.Generator, cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Concept shift (Gama et al., 2014: real concept drift): inside a
    feature-defined segment that used to be low-risk, legitimate applications
    are relabelled as fraud until the segment's fraud rate reaches
    `concept_fraud_rate`. Inputs are untouched, so input-drift (PSI) monitoring
    cannot see this shift; only label-based performance monitoring can."""
    out = df.copy()
    seg = np.ones(len(out), dtype=bool)
    for col, val in cfg.concept_segment.items():
        seg &= (out[col] == val).to_numpy()
    y = out[TARGET].to_numpy().copy()
    cur = y[seg].mean() if seg.any() else 0.0
    if seg.any() and cur < cfg.concept_fraud_rate:
        p_flip = (cfg.concept_fraud_rate - cur) / (1 - cur)
        flip = seg & (y == 0) & (rng.random(len(out)) < p_flip)
        y[flip] = 1
    out[TARGET] = y
    return out


def prior_shift(df: pd.DataFrame, rng: np.random.Generator, cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Prior shift (Moreno-Torres et al., 2012, Def. 2): resample so that fraud
    prevalence is multiplied by `prior_factor`; rows are drawn from the real
    fraud and non-fraud pools, so P(x|y) is unchanged."""
    y = df[TARGET].to_numpy()
    n, p = len(df), y.mean()
    n_pos = int(round(n * min(p * cfg.prior_factor, 1.0)))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    idx = np.concatenate([rng.choice(pos, n_pos, replace=True), rng.choice(neg, n - n_pos, replace=True)])
    return df.iloc[rng.permutation(idx)].reset_index(drop=True)


SHIFTS = {"covariate": covariate_shift, "emerging_category": emerging_category,
          "concept": concept_shift, "prior": prior_shift}


def active_shifts(release: int, cfg: InjectionConfig = CONFIG) -> list[str]:
    return [s for r, s in sorted(cfg.schedule.items()) if r <= release]


def inject(base: pd.DataFrame, release: int, rng: np.random.Generator, cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Bootstrap the base month, then apply every shift scheduled up to `release`."""
    df = base.iloc[rng.choice(len(base), size=len(base), replace=True)].reset_index(drop=True)
    for s in active_shifts(release, cfg):
        df = SHIFTS[s](df, rng, cfg)
    return df
