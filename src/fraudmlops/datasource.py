"""Simulates the agency's online application portal and the fraud unit's case
outcomes. Applications land in data/incoming/applications/ (no label); the
outcome of each investigation lands in data/incoming/outcomes/ one week later.

  python -m fraudmlops.datasource init-history          # weeks -26..-1, labelled
  python -m fraudmlops.datasource release --month 3     # weeks 8..11 (+ outcomes)
  python -m fraudmlops.datasource release --through-week 47
"""
from __future__ import annotations

import argparse

from .config import ID_COL, POLICY, TARGET, WEEK_COL
from .data_gen import generate_range, generate_week
from .pipeline import APPS_DIR, HISTORY, OUTCOMES_DIR, available_weeks, week_file


def init_history(seed: int = 42) -> None:
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    generate_range(-26, 0, seed=seed).to_parquet(HISTORY, index=False)
    print(f"history -> {HISTORY}")


def release_through(last_week: int, seed: int = 42) -> list[int]:
    APPS_DIR.mkdir(parents=True, exist_ok=True)
    OUTCOMES_DIR.mkdir(parents=True, exist_ok=True)
    done = set(available_weeks())
    new = []
    for w in range(0, last_week + 1):
        df = generate_week(w, seed=seed)
        if w not in done:
            df.drop(columns=[TARGET]).to_parquet(week_file(APPS_DIR, w), index=False)
            new.append(w)
        # outcomes are known label_delay weeks after the application week
        if w <= last_week - POLICY.label_delay_weeks and not week_file(OUTCOMES_DIR, w).exists():
            df[[ID_COL, WEEK_COL, TARGET]].to_parquet(week_file(OUTCOMES_DIR, w), index=False)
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
        last = a.through_week if a.through_week is not None else a.month * 4 - 1
        release_through(last)


if __name__ == "__main__":
    main()
