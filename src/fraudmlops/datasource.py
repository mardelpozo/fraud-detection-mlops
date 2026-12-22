"""Simulates the application portal and the fraud unit's case outcomes for the
simulated year (timeline in baf.py). Applications land in
data/incoming/applications/ (no label); the outcome of each review lands in
data/incoming/outcomes/ one week later. Every file written gets a SHA-256 entry
in data/manifest.json, so a CI run on the committed files is reproducible and
tampering is detectable.

  python -m fraudmlops.datasource init-history          # weeks -8..-1 (BAF months 0-1), labelled
  python -m fraudmlops.datasource release --month 3     # weeks 8..11 (+ outcomes up to week 10)
  python -m fraudmlops.datasource release --through-week 47

Needs data/raw/base.parquet (`make data`); CI never runs this, it uses the
committed files.
"""
from __future__ import annotations

import argparse

from . import baf
from .config import ID_COL, MONTH_COL, PATHS, POLICY, TARGET, WEEK_COL
from .ingest import load_base, load_manifest, save_manifest, sha256
from .pipeline import APPS_DIR, HISTORY, OUTCOMES_DIR, week_file


def _record(paths) -> None:
    m = load_manifest()
    derived = m.setdefault("derived", {})
    for p in paths:
        derived[str(p.relative_to(PATHS.root))] = sha256(p)
    m["derived"] = dict(sorted(derived.items()))
    m["derived_config"] = {"sample_fraction": baf.DATA.sample_fraction, "seed": baf.DATA.seed,
                           "weeks_per_month": baf.WEEKS_PER_MONTH, "label_delay_weeks": POLICY.label_delay_weeks}
    save_manifest(m)


def init_history() -> None:
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    baf.history(load_base()).to_parquet(HISTORY, index=False)
    _record([HISTORY])
    print(f"history -> {HISTORY.relative_to(PATHS.root)}")


def release_through(last_week: int) -> list[int]:
    APPS_DIR.mkdir(parents=True, exist_ok=True)
    OUTCOMES_DIR.mkdir(parents=True, exist_ok=True)
    base = load_base()
    new, written = [], []
    for k in range(1, baf.N_RELEASES + 1):
        if baf.first_week(k) > last_week:
            break
        df = baf.release(base, k)
        for w, g in df.groupby(WEEK_COL):
            if w > last_week:
                continue
            app = week_file(APPS_DIR, w)
            if not app.exists():
                g.drop(columns=[TARGET, MONTH_COL]).to_parquet(app, index=False)
                new.append(int(w))
                written.append(app)
            out = week_file(OUTCOMES_DIR, w)
            # outcomes are known label_delay weeks after the application week
            if w <= last_week - POLICY.label_delay_weeks and not out.exists():
                g[[ID_COL, WEEK_COL, TARGET]].to_parquet(out, index=False)
                written.append(out)
    _record(written)
    print(f"released application weeks {new}")
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-history")
    r = sub.add_parser("release")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--through-week", type=int)
    g.add_argument("--month", type=int, help="1..12: release that month's four weeks")
    a = ap.parse_args()
    if a.cmd == "init-history":
        init_history()
    else:
        last = a.through_week if a.through_week is not None else a.month * baf.WEEKS_PER_MONTH - 1
        release_through(last)


if __name__ == "__main__":
    main()
