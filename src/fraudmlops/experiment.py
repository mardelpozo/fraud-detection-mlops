"""Policy experiment: does the retraining policy matter, and is the result
robust to randomness? (Supports task sheet step 6 with evidence, not one run.)

For each random seed (new synthetic world + new model seed) and each policy,
the full year is replayed in memory with exactly the production decision rule
(`policy.decide`), the same promotion gate, training window, label delay and
drift reference as `pipeline.py`. Only the I/O (files, MLflow, Docker) is left
out so that 5 seeds x 5 policies run in minutes.

  python -m fraudmlops.experiment --seeds 5      # writes reports/experiment_*.{csv,json,png,html}
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from . import model as M
from .config import PATHS, POLICY, TARGET, WEEK_COL
from .data_gen import generate_range
from .drift import build_reference, check_drift
from .policy import Triggers, decide

POLICIES = {
    "frozen": None,
    "time only": Triggers(True, False, False, "time only"),
    "drift only": Triggers(False, True, False, "drift only"),
    "time + drift": Triggers(True, True, False, "time + drift"),
    "time + drift + perf.": Triggers(True, True, True, "time + drift + perf."),
}


def _train(data: pd.DataFrame, week: int, seed: int):
    lt = week - POLICY.label_delay_weeks
    window = data[(data[WEEK_COL] <= lt) & (data[WEEK_COL] > lt - POLICY.train_window_weeks)]
    hold_lo = lt - POLICY.gate_holdout_weeks + 1
    fit_part, holdout = window[window[WEEK_COL] < hold_lo], window[window[WEEK_COL] >= hold_lo]
    challenger = M.fit(M.build_gbm(seed - 42), fit_part)
    return window, holdout, challenger


def run_year(seed: int, triggers: Triggers | None) -> dict:
    data = generate_range(-26, 48, seed=seed)
    window, holdout, champ = _train(data, 0, seed)
    champ_hold = M.evaluate(holdout[TARGET], M.predict_proba(champ, holdout))["pr_auc"]
    champ = M.fit(M.build_gbm(seed - 42), window)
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
                champ = M.fit(M.build_gbm(seed - 42), window)
                champ_hold = ch_m
                lt = w - POLICY.label_delay_weeks
                recent = window[window[WEEK_COL] > lt - POLICY.reference_weeks]
                ref = build_reference(recent, M.predict_proba(champ, recent))
            else:
                rejected += 1
            last_trained, pending = w, None

    weekly = []
    for w in range(48):
        y = data.loc[data[WEEK_COL] == w, TARGET].to_numpy()
        e = M.evaluate(y, preds[w])
        weekly.append((w, e["pr_auc"], e["tp"], int(y.sum())))
    wk = pd.DataFrame(weekly, columns=["week", "pr_auc", "tp", "frauds"])
    return {
        "mean_pr_auc": wk["pr_auc"].mean(),
        "mean_pr_auc_after_ring": wk.loc[wk["week"] >= 28, "pr_auc"].mean(),
        "recall_at_budget": wk["tp"].sum() / wk["frauds"].sum(),
        "frauds_caught": int(wk["tp"].sum()),
        "retrains": retrains,
        "rejected_by_gate": rejected,
    }


def ci95(x: pd.Series) -> tuple[float, float]:
    """Mean and half-width of a 95 % t-interval across seeds."""
    x = x.dropna()
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


METRICS = ("mean_pr_auc", "mean_pr_auc_after_ring", "recall_at_budget", "retrains")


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
    return summary


def plot(summary: dict, seeds: int, out) -> None:
    """Mean PR-AUC with 95 % CI per policy: whole year vs after the fraud ring (week 28)."""
    names = list(POLICIES)
    fig = go.Figure()
    for metric, label, color in (("mean_pr_auc", "Whole year", "#a9b8c4"),
                                 ("mean_pr_auc_after_ring", "After fraud ring (weeks 28-47)", "#1f5f8b")):
        fig.add_trace(go.Bar(
            x=names, y=[summary[n][metric][0] for n in names], name=label, marker_color=color,
            error_y=dict(type="data", array=[summary[n][metric][1] for n in names], thickness=2, width=6,
                         color="#2b2b2b")))
    fig.update_layout(template="simple_white", barmode="group", font=dict(family="Arial", size=27, color="#2b2b2b"),
                      width=1200, height=520, margin=dict(l=110, r=20, t=60, b=80),
                      legend=dict(orientation="h", y=1.14, x=0, font=dict(size=22)))
    fig.update_yaxes(title=f"PR-AUC ({seeds} seeds)", rangemode="tozero", gridcolor="#e6e6e6", showgrid=True)
    fig.write_html(out / "experiment_policies.html", include_plotlyjs="cdn")
    fig.write_image(out / "experiment_policies.png", scale=2)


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
        for seed in range(42, 42 + a.seeds):
            for name, trig in POLICIES.items():
                r = run_year(seed, trig)
                rows.append({"seed": seed, "policy": name, **r})
                print(f"seed {seed} {name:22s} PR-AUC {r['mean_pr_auc']:.3f} "
                      f"after ring {r['mean_pr_auc_after_ring']:.3f} "
                      f"recall@5% {r['recall_at_budget']:.3f} retrains {r['retrains']}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "experiment_runs.csv", index=False)
    seeds = df["seed"].nunique()
    summary = summarise(df)
    (out / "experiment_summary.json").write_text(json.dumps(
        {"seeds": seeds, "format": "[mean, 95% CI half-width]", "summary": summary}, indent=1))
    plot(summary, seeds, out)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
