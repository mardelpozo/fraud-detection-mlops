"""From the BAF table to the simulated year of weekly batches.

Timeline (4 weeks = 1 release = 1 month):
  history      weeks -8..-1   BAF months 0-1                (labelled, trains model v1)
  releases 1-6 weeks  0..23   BAF months 2-7                (real temporal drift)
  releases 7-12 weeks 24..47  unreleased rows of months 5-7 + one injected shift each (drift_injection.py)

Every application appears in the year at most once: releases 7-12 are drawn
without replacement from the rows of months 5-7 that releases 4-6 did not
use, and each release gets its own disjoint chunk of that pool. A retrained
model is therefore never scored on a copy of a row it was trained on.

BAF has no timestamp below the month, so each month is split into four weekly
batches by a seeded shuffle. To keep the committed data small (CC BY-NC-SA
redistribution of derived data, see data/LICENSE) and the yearly simulation
fast, every month is subsampled uniformly at random (seeded) to
`SAMPLE_FRACTION`; model selection uses the full months.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import drift_injection as DI
from .config import ID_COL, MONTH_COL, WEEK_COL

WEEKS_PER_MONTH = 4
HISTORY_MONTHS = (0, 1)
REAL_RELEASES = {k: k + 1 for k in range(1, 7)}  # release k -> BAF month k + 1
N_RELEASES = 12


@dataclass(frozen=True)
class DataConfig:
    sample_fraction: float = 0.25
    seed: int = 42


DATA = DataConfig()


def first_week(release: int) -> int:
    return (release - 1) * WEEKS_PER_MONTH


def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng([seed, *keys])


def _subsample_idx(n_rows: int, frac: float, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n_rows, int(round(n_rows * frac)), replace=False))


def _subsample(df: pd.DataFrame, frac: float, rng: np.random.Generator) -> pd.DataFrame:
    return df.iloc[_subsample_idx(len(df), frac, rng)].reset_index(drop=True)


def injection_pool(base: pd.DataFrame, cfg: DataConfig = DATA) -> list[pd.DataFrame]:
    """Rows of the pool months that no real release used, shuffled and cut into
    one disjoint chunk per injected release (7..12)."""
    month_to_release = {m: k for k, m in REAL_RELEASES.items()}
    parts = []
    for m in DI.CONFIG.pool_months:
        rows = base[base[MONTH_COL] == m].reset_index(drop=True)
        used = _subsample_idx(len(rows), cfg.sample_fraction, _rng(cfg.seed, month_to_release[m]))
        parts.append(rows.drop(index=used))
    pool = pd.concat(parts, ignore_index=True)
    pool = pool.iloc[_rng(cfg.seed, 99).permutation(len(pool))].reset_index(drop=True)
    injected = [k for k in range(1, N_RELEASES + 1) if k not in REAL_RELEASES]
    return [pool.iloc[c].reset_index(drop=True) for c in np.array_split(np.arange(len(pool)), len(injected))]


def _split_weeks(df: pd.DataFrame, week0: int, rng: np.random.Generator) -> pd.DataFrame:
    """Assign the rows of one month to four weeks of (almost) equal size."""
    order = rng.permutation(len(df))
    weeks = np.empty(len(df), dtype=int)
    weeks[order] = week0 + (np.arange(len(df)) * WEEKS_PER_MONTH) // len(df)
    out = df.assign(**{WEEK_COL: weeks})
    return out.sort_values(WEEK_COL, kind="stable").reset_index(drop=True)


def _compact(df: pd.DataFrame) -> pd.DataFrame:
    floats = df.select_dtypes("float64").columns
    return df.astype({c: "float32" for c in floats})


def history(base: pd.DataFrame, cfg: DataConfig = DATA) -> pd.DataFrame:
    frames = []
    for i, m in enumerate(HISTORY_MONTHS):
        rng = _rng(cfg.seed, 100 + m)
        part = _subsample(base[base[MONTH_COL] == m], cfg.sample_fraction, rng)
        part[ID_COL] = [f"M{m}-{j:06d}" for j in range(len(part))]
        week0 = (i - len(HISTORY_MONTHS)) * WEEKS_PER_MONTH
        frames.append(_split_weeks(part, week0, rng))
    return _compact(pd.concat(frames, ignore_index=True))


def release(base: pd.DataFrame, k: int, cfg: DataConfig = DATA,
            pool: list[pd.DataFrame] | None = None) -> pd.DataFrame:
    """All four labelled weeks of release k (1..12)."""
    rng = _rng(cfg.seed, k)
    if k in REAL_RELEASES:
        m = REAL_RELEASES[k]
        part = _subsample(base[base[MONTH_COL] == m], cfg.sample_fraction, rng)
        part[ID_COL] = [f"M{m}-{j:06d}" for j in range(len(part))]
    else:
        pool = pool if pool is not None else injection_pool(base, cfg)
        chunk = pool[k - 1 - len(REAL_RELEASES)]
        n = int(round((base[MONTH_COL] == DI.CONFIG.size_month).sum() * cfg.sample_fraction))
        part = DI.inject(chunk, k, rng, n)
        part[MONTH_COL] = -k  # synthetic release: no BAF month
        part[ID_COL] = [f"R{k:02d}-{j:06d}" for j in range(len(part))]
    return _compact(_split_weeks(part, first_week(k), rng))


def year(base: pd.DataFrame, cfg: DataConfig = DATA) -> pd.DataFrame:
    """History plus all 48 labelled weeks, in memory (for the policy experiment)."""
    pool = injection_pool(base, cfg)
    return pd.concat([history(base, cfg)] + [release(base, k, cfg, pool) for k in range(1, N_RELEASES + 1)],
                     ignore_index=True)


def injection_check(base: pd.DataFrame, cfg: DataConfig = DATA) -> pd.DataFrame:
    """Realised size of every shift, per release, against release 6 (the last
    real month). Written to docs/results/injection_check.csv by `python -m fraudmlops.baf`."""
    pool = injection_pool(base, cfg)
    seg = DI.CONFIG.concept_segment
    rows = []
    for k in range(1, N_RELEASES + 1):
        r = release(base, k, cfg, pool)
        in_seg = np.logical_and.reduce([(r[c] == v).to_numpy() for c, v in seg.items()])
        rows.append({"release": k, "shifts": "+".join(DI.active_shifts(k)) or "real",
                     "rows": len(r), "fraud_rate": r["fraud_bool"].mean(),
                     "income_mean": r["income"].mean(), "credit_risk_score_mean": r["credit_risk_score"].mean(),
                     "app_share": (r[DI.CONFIG.emerging_column] == DI.CONFIG.emerging_value).mean(),
                     "segment_fraud_rate": r.loc[in_seg, "fraud_bool"].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from .config import PATHS
    from .ingest import load_base
    out = injection_check(load_base())
    path = PATHS.root / "docs" / "results" / "injection_check.csv"
    out.round(4).to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
