"""From the BAF table to the simulated year of weekly batches.

Timeline (4 weeks = 1 release = 1 month):
  history      weeks -8..-1   BAF months 0-1                (labelled, trains model v1)
  releases 1-6 weeks  0..23   BAF months 2-7                (real temporal drift)
  releases 7-12 weeks 24..47  bootstrap of month 7 + one injected shift each (drift_injection.py)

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


def _subsample(df: pd.DataFrame, frac: float, rng: np.random.Generator) -> pd.DataFrame:
    n = int(round(len(df) * frac))
    return df.iloc[np.sort(rng.choice(len(df), n, replace=False))].reset_index(drop=True)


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


def release(base: pd.DataFrame, k: int, cfg: DataConfig = DATA) -> pd.DataFrame:
    """All four labelled weeks of release k (1..12)."""
    rng = _rng(cfg.seed, k)
    if k in REAL_RELEASES:
        m = REAL_RELEASES[k]
        part = _subsample(base[base[MONTH_COL] == m], cfg.sample_fraction, rng)
        part[ID_COL] = [f"M{m}-{j:06d}" for j in range(len(part))]
    else:
        src = _subsample(base[base[MONTH_COL] == DI.CONFIG.base_month], cfg.sample_fraction, _rng(cfg.seed, 99))
        part = DI.inject(src, k, rng)
        part[MONTH_COL] = -k  # synthetic release: no BAF month
        part[ID_COL] = [f"R{k:02d}-{j:06d}" for j in range(len(part))]
    return _compact(_split_weeks(part, first_week(k), rng))


def year(base: pd.DataFrame, cfg: DataConfig = DATA) -> pd.DataFrame:
    """History plus all 48 labelled weeks, in memory (for the policy experiment)."""
    return pd.concat([history(base, cfg)] + [release(base, k, cfg) for k in range(1, N_RELEASES + 1)],
                     ignore_index=True)
