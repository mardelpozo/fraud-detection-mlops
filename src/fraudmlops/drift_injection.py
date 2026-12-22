"""Controlled dataset-shift injection for releases 7-12 of the simulated year.

BAF covers eight real months. Months 2-7 already carry real temporal drift
(rising fraud prevalence, shifting feature distributions; see notebooks/01_eda)
and are released unchanged as releases 1-6. To exercise every retraining
trigger, releases 7-12 are drawn from real rows of months 5-7 that no earlier
release contains (without replacement, one disjoint chunk per release; see
baf.injection_pool), each adding ONE named, parameterised shift; earlier shifts
persist (they are cumulative), and a release that adds nothing new shows
whether the loop recovers. Every parameter lives in `InjectionConfig`.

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

Each shift is implemented so that only the intended distribution changes.
Covariate and prior shift are weighted selection of real rows, without
replacement: no value is edited, so P(y|x) (covariate), respectively P(x|y)
(prior), is unchanged up to sampling noise. Concept shift relabels inside a
feature-defined segment and emerging category rewrites one input; both leave
everything else untouched. Sampling without replacement is what keeps every
application unique in the year: with a bootstrap, a model retrained on one
week would be scored on copies of its own training rows in the next.
The realised size of each shift is measured in docs/results/injection_check.csv.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import TARGET


@dataclass(frozen=True)
class InjectionConfig:
    pool_months: tuple[int, ...] = (5, 6, 7)                  # unreleased rows of these months feed releases 7-12
    size_month: int = 7                                       # injected releases have the size of release 6
    # covariate shift: favour applicants with lower income and lower credit-risk score
    covariate_features: tuple[str, ...] = ("income", "credit_risk_score")
    covariate_strength: float = 1.0                           # exponential tilt, per standard deviation
    # emerging category: a new device_os value takes over a share of applications
    emerging_column: str = "device_os"
    emerging_value: str = "app"
    emerging_share: float = 0.20
    # concept shift: a segment that used to be low-risk becomes a fraud target
    concept_segment: dict[str, str] = field(default_factory=lambda: {"housing_status": "BC", "payment_type": "AA"})
    concept_fraud_rate: float = 0.08
    # prior shift: fraud prevalence multiplied, class-conditional distributions unchanged
    prior_factor: float = 1.5                                 # target; realised value in injection_check.csv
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


def covariate_weights(df: pd.DataFrame, cfg: InjectionConfig = CONFIG) -> np.ndarray:
    """Covariate shift (Moreno-Torres et al., 2012, Def. 3): selection weights
    w = exp(-strength * sum of standardised features), so the input distribution
    moves towards lower income and credit-risk scores while every row keeps its
    own label (P(y|x) unchanged)."""
    z = sum((df[c] - df[c].mean()) / df[c].std() for c in cfg.covariate_features)
    return np.exp(-cfg.covariate_strength * z.to_numpy())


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


def select(df: pd.DataFrame, n: int, rng: np.random.Generator, shifts: list[str],
           cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Draw n rows without replacement. Covariate shift weights rows by their
    inputs; prior shift (Moreno-Torres et al., 2012, Def. 2) fixes the number of
    frauds at `prior_factor` times the pool's rate and draws each class
    separately, so P(x|y) is unchanged."""
    w = covariate_weights(df, cfg) if "covariate" in shifts else np.ones(len(df))
    if "prior" not in shifts:
        idx = rng.choice(len(df), n, replace=False, p=w / w.sum())
    else:
        y = df[TARGET].to_numpy()
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        n_pos = min(int(round(n * y.mean() * cfg.prior_factor)), len(pos))
        pick = lambda ix, k: rng.choice(ix, k, replace=False, p=w[ix] / w[ix].sum())  # noqa: E731
        idx = np.concatenate([pick(pos, n_pos), pick(neg, n - n_pos)])
    return df.iloc[rng.permutation(idx)].reset_index(drop=True)


EDITS = {"emerging_category": emerging_category, "concept": concept_shift}  # applied after selection


def active_shifts(release: int, cfg: InjectionConfig = CONFIG) -> list[str]:
    return [s for r, s in sorted(cfg.schedule.items()) if r <= release]


def inject(pool: pd.DataFrame, release: int, rng: np.random.Generator, n: int,
           cfg: InjectionConfig = CONFIG) -> pd.DataFrame:
    """Select n unseen rows from this release's pool chunk, then apply every
    shift scheduled up to `release`."""
    shifts = active_shifts(release, cfg)
    df = select(pool, n, rng, shifts, cfg)
    for s in shifts:
        if s in EDITS:
            df = EDITS[s](df, rng, cfg)
    return df
