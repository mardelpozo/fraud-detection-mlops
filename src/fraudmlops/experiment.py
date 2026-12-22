"""Policy experiment: does the retraining policy matter, and is the result
robust to randomness? (Supports task sheet step 6 with evidence, not one run.)

For each random seed (new subsample of BAF, new weekly split, new bootstrap of
the injected releases, new model seed) and each policy,
the full year is replayed in memory with exactly the production decision rule
(`policy.decide`), the same promotion gate, training window, label delay and
drift reference as `pipeline.py`. Only the I/O (files, MLflow, Docker) is left
out so that 5 seeds x 5 policies run in minutes.

  python -m fraudmlops.experiment --seeds 5      # writes reports/experiment_*.{csv,json,png,html}

Needs data/raw/base.parquet (`make data`); results are copied to docs/results/.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from . import baf
from . import figures as F
from . import model as M
from .config import AGE_COL, PATHS, POLICY, TARGET, WEEK_COL
from .drift import build_reference, check_drift
from .ingest import load_base
from .policy import Triggers, decide

REAL_WEEKS = range(0, 24)       # releases 1-6: real BAF months 2-7
INJECTED_WEEKS = range(24, 48)  # releases 7-12: injected shifts

POLICIES = {
    "frozen": None,
    "time only": Triggers(True, False, False, "time only"),
    "drift only": Triggers(False, True, False, "drift only"),
    "time + drift": Triggers(True, True, False, "time + drift"),
    "time + perf.": Triggers(True, False, True, "time + perf."),
    "time + drift + perf.": Triggers(True, True, True, "time + drift + perf."),
}


def _train(data: pd.DataFrame, week: int, seed: int):
    lt = week - POLICY.label_delay_weeks
    window = data[(data[WEEK_COL] <= lt) & (data[WEEK_COL] > lt - POLICY.train_window_weeks)]
    hold_lo = lt - POLICY.gate_holdout_weeks + 1
    fit_part, holdout = window[window[WEEK_COL] < hold_lo], window[window[WEEK_COL] >= hold_lo]
    challenger = M.fit(M.build(seed=seed), fit_part)
    return window, holdout, challenger


def run_year(seed: int, triggers: Triggers | None, data: pd.DataFrame) -> dict:
    window, holdout, champ = _train(data, 0, seed)
    champ_hold = M.evaluate(holdout[TARGET], M.predict_proba(champ, holdout))["pr_auc"]
    champ = M.fit(M.build(seed=seed), window)
    recent = window[window[WEEK_COL] > -1 - POLICY.reference_weeks]
    ref = build_reference(recent, M.predict_proba(champ, recent))
    last_trained, pending, retrains, rejected = 0, None, 0, 0
    live_hist: list[tuple[int, float]] = []
    preds: dict[int, np.ndarray] = {}

    for w in range(48):
        batch = data[data[WEEK_COL] == w]
        scores = M.predict_proba(champ, batch)
        preds[w] = scores
        if triggers is None:
            continue
        rep = check_drift(ref, batch, scores)
        if w >= 1:
            prev = data[data[WEEK_COL] == w - 1]
            live_hist.append((w, M.evaluate(prev[TARGET], preds[w - 1])["pr_auc"]))
        recent_live = [v for wk, v in live_hist if wk > last_trained + POLICY.label_delay_weeks][-2:]
        perf_alert = len(recent_live) == 2 and np.mean(recent_live) < POLICY.perf_drop_ratio * champ_hold
        if rep.drift_detected and pending is None:
            pending = w
        reason = decide(w, last_trained, pending, perf_alert, triggers)
        if reason:
            window, holdout, ch = _train(data, w, seed)
            ch_m = M.evaluate(holdout[TARGET], M.predict_proba(ch, holdout))["pr_auc"]
            cur_m = M.evaluate(holdout[TARGET], M.predict_proba(champ, holdout))["pr_auc"]
            retrains += 1
            if ch_m >= cur_m - POLICY.gate_tolerance:
                champ = M.fit(M.build(seed=seed), window)
                champ_hold = ch_m
                lt = w - POLICY.label_delay_weeks
                recent = window[window[WEEK_COL] > lt - POLICY.reference_weeks]
                ref = build_reference(recent, M.predict_proba(champ, recent))
            else:
                rejected += 1
            last_trained, pending = w, None

    weekly = []
    for w in range(48):
        d = data[data[WEEK_COL] == w]
        e = M.evaluate(d[TARGET].to_numpy(), preds[w], d[AGE_COL].to_numpy())
        weekly.append((w, e["pr_auc"], e["recall_at_fpr5"], e["tp"], int(d[TARGET].sum()), e["fpr_ratio_age"]))
    wk = pd.DataFrame(weekly, columns=["week", "pr_auc", "recall_at_fpr5", "tp", "frauds", "fpr_ratio_age"])
    real, inj = wk[wk["week"].isin(REAL_WEEKS)], wk[wk["week"].isin(INJECTED_WEEKS)]
    return {
        "mean_pr_auc": wk["pr_auc"].mean(),
        "mean_pr_auc_real": real["pr_auc"].mean(),
        "mean_pr_auc_injected": inj["pr_auc"].mean(),
        "mean_recall_at_fpr5": wk["recall_at_fpr5"].mean(),
        "recall_at_budget": wk["tp"].sum() / wk["frauds"].sum(),
        "frauds_caught": int(wk["tp"].sum()),
        "mean_fpr_ratio_age": wk["fpr_ratio_age"].mean(),
        "retrains": retrains,
        "rejected_by_gate": rejected,
    }


def ci95(x: pd.Series) -> tuple[float, float]:
    """Mean and half-width of a 95 % t-interval across seeds."""
    x = x.dropna()
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


METRICS = ("mean_pr_auc", "mean_pr_auc_real", "mean_pr_auc_injected", "mean_recall_at_fpr5", "recall_at_budget",
           "mean_fpr_ratio_age", "retrains")


def summarise(df: pd.DataFrame) -> dict:
    summary = {name: {k: ci95(df[df["policy"] == name][k]) for k in METRICS} for name in POLICIES}

    # paired comparisons (same seed = same simulated world): mean difference and its 95 % CI
    def paired(a: str, b: str) -> tuple[float, float]:
        get = lambda n: df[df["policy"] == n].set_index("seed")["mean_pr_auc"]  # noqa: E731
        return ci95(get(a) - get(b))

    for name in POLICIES:
        if name != "frozen":
            summary[name]["paired_gain_vs_frozen"] = paired(name, "frozen")
    summary["time + drift"]["paired_gain_vs_time_only"] = paired("time + drift", "time only")
    summary["time + perf."]["paired_gain_vs_time_only"] = paired("time + perf.", "time only")
    summary["time + drift + perf."]["paired_gain_vs_time_perf"] = paired("time + drift + perf.", "time + perf.")
    return summary


def plot(summary: dict, seeds: int, out) -> None:
    """Mean weekly PR-AUC with 95 % CI per policy: real-drift months vs injected-shift months."""
    names = list(POLICIES)
    fig = go.Figure()
    for metric, label, color in (("mean_pr_auc_real", "Releases 1–6 (real BAF drift)", "#a9c4dc"),
                                 ("mean_pr_auc_injected", "Releases 7–12 (injected shifts)", F.BLUE)):
        fig.add_trace(go.Bar(
            x=names, y=[summary[n][metric][0] for n in names], name=label, marker_color=color,
            error_y=dict(type="data", array=[summary[n][metric][1] for n in names], thickness=2, width=6,
                         color=F.INK)))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=f"Mean weekly PR-AUC ({seeds} seeds, 95 % CI)", rangemode="tozero")
    F.style(fig, None, width=1000, height=460)
    fig.write_html(out / "experiment_policies.html", include_plotlyjs="cdn")
    F.save(fig, "experiment_policies", out)
    F.save(fig, "experiment_policies")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--from-csv", action="store_true", help="re-summarise reports/experiment_runs.csv, no reruns")
    a = ap.parse_args()
    out = PATHS.reports
    out.mkdir(exist_ok=True)
    if a.from_csv:
        df = pd.read_csv(out / "experiment_runs.csv")
    else:
        rows = []
        base = load_base()
        for seed in range(42, 42 + a.seeds):
            data = baf.year(base, baf.DataConfig(seed=seed))
            for name, trig in POLICIES.items():
                r = run_year(seed, trig, data)
                rows.append({"seed": seed, "policy": name, **r})
                print(f"seed {seed} {name:22s} PR-AUC {r['mean_pr_auc']:.3f} "
                      f"injected {r['mean_pr_auc_injected']:.3f} recall@5%FPR {r['mean_recall_at_fpr5']:.3f} "
                      f"retrains {r['retrains']}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "experiment_runs.csv", index=False)
    seeds = df["seed"].nunique()
    summary = summarise(df)
    (out / "experiment_summary.json").write_text(json.dumps(
        {"seeds": seeds, "format": "[mean, 95% CI half-width]", "summary": summary}, indent=1))
    plot(summary, seeds, out)
    res = PATHS.root / "docs" / "results"
    res.mkdir(parents=True, exist_ok=True)
    for f in ("experiment_runs.csv", "experiment_summary.json"):
        (res / f).write_bytes((out / f).read_bytes())
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
