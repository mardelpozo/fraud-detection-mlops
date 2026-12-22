"""Monitoring report for the simulated year: frozen month-0 model vs the
MLOps-maintained champion, drift scores and every retrain, as Plotly figures
(interactive HTML + static PNG for slides)."""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import baf
from . import drift_injection as DI
from . import model as M
from .config import AGE_COL, ID_COL, PATHS, POLICY, TARGET
from .pipeline import APPS_DIR, BASELINE_DIR, OUTCOMES_DIR, PRED_DIR, State, week_file

# timeline markers: technical labels, not an in-world story
EVENTS = {0: "Real BAF drift (months 2–7)",
          **{baf.first_week(r): DI.LABELS[s] for r, s in DI.CONFIG.schedule.items()}}

# muted, print-safe palette (colour-blind safe pair for the two key lines)
INK, GREY, LIGHT = "#2b2b2b", "#8c8c8c", "#e6e6e6"
CHAMP, FROZEN = "#1f5f8b", "#c0703c"
TRIGGER_COL = {"schedule": "#5b8c5a", "drift": "#b5443a", "performance": "#7a5aa6"}
FONT = dict(family="Arial, Helvetica, sans-serif", size=15, color=INK)


def _layout(fig: go.Figure, title: str, h: int = 460) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=19)),
        font=FONT, template="simple_white", height=h, width=1100,
        margin=dict(l=70, r=30, t=70, b=60),
        legend=dict(orientation="h", y=-0.18, x=0.0),
    )
    fig.update_xaxes(showgrid=False, ticks="outside", linecolor=GREY)
    fig.update_yaxes(showgrid=True, gridcolor=LIGHT, ticks="outside", linecolor=GREY)
    return fig


def _slide_png(fig: go.Figure, path) -> None:
    """Large-type variant for presentation slides (title lives on the slide)."""
    f = go.Figure(fig)
    f.update_layout(title=None, font=dict(size=27), width=1200, height=520, margin=dict(l=100, r=20, t=20, b=80),
                    legend=dict(orientation="h", y=-0.3, x=0.0, font=dict(size=22)))
    f.update_annotations(font_size=21)
    f.update_traces(selector=dict(type="scatter", mode="markers"), marker_size=15)
    f.write_image(path, scale=2)


def weekly_performance() -> pd.DataFrame:
    """Live metrics per week for the deployed champion and a frozen v1."""
    frozen = mlflow.sklearn.load_model(str(BASELINE_DIR))
    rows = []
    for p in sorted(OUTCOMES_DIR.glob("week_*.parquet")):
        w = int(p.stem.split("_")[1])
        if not week_file(PRED_DIR, w).exists():
            continue
        if not week_file(APPS_DIR, w).exists():  # quarantined
            continue
        apps = pd.read_parquet(week_file(APPS_DIR, w))
        y = apps[[ID_COL]].merge(pd.read_parquet(p), on=ID_COL)[TARGET].to_numpy()
        champ = pd.read_parquet(week_file(PRED_DIR, w))
        age = apps[AGE_COL].to_numpy()
        c = M.evaluate(y, champ["score"].to_numpy(), age)
        f = M.evaluate(y, M.predict_proba(frozen, apps), age)
        rows.append({"week": w, "month": w // 4 + 1, "version": int(champ["model_version"].iloc[0]),
                     "champ_pr_auc": c["pr_auc"], "frozen_pr_auc": f["pr_auc"],
                     "champ_recall_fpr5": c["recall_at_fpr5"], "frozen_recall_fpr5": f["recall_at_fpr5"],
                     "champ_recall": c["recall_at_budget"], "frozen_recall": f["recall_at_budget"],
                     "champ_fpr_ratio_age": c["fpr_ratio_age"], "frozen_fpr_ratio_age": f["fpr_ratio_age"],
                     "champ_tp": c["tp"], "frozen_tp": f["tp"], "frauds": int(y.sum())})
    return pd.DataFrame(rows)


def build(out_dir=None) -> dict:
    out = out_dir or PATHS.reports
    out.mkdir(parents=True, exist_ok=True)
    state = State.load()
    perf = weekly_performance()
    perf.to_csv(out / "weekly_performance.csv", index=False)
    mon = pd.DataFrame([e for e in state.events if e["type"] == "monitor"])
    rt = pd.DataFrame([e for e in state.events if e["type"] == "retrain" and e["trigger"] != "bootstrap"])

    # --- Figure 1: frozen vs maintained model -------------------------------------------
    roll = perf.set_index("week")[["champ_pr_auc", "frozen_pr_auc"]].rolling(3, min_periods=1).mean()
    fig = go.Figure()
    for wk, label in EVENTS.items():
        fig.add_vline(x=wk, line=dict(color=GREY, dash="dot", width=1))
        fig.add_annotation(x=wk, y=1.0, yref="paper", text=label, showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=11, color=GREY), textangle=-90 if wk else 0, xshift=3)
    fig.add_trace(go.Scatter(x=roll.index, y=roll["frozen_pr_auc"], name="Frozen model (never retrained)",
                             line=dict(color=FROZEN, width=3, dash="dash")))
    fig.add_trace(go.Scatter(x=roll.index, y=roll["champ_pr_auc"], name="MLOps champion (retrained)",
                             line=dict(color=CHAMP, width=3.5)))
    for trig, g in rt.groupby("trigger"):
        g = g[g["promoted"]]
        yv = roll["champ_pr_auc"].reindex(g["week"]).to_numpy()
        fig.add_trace(go.Scatter(x=g["week"], y=yv, mode="markers", name=f"Retrain: {trig}",
                                 marker=dict(color=TRIGGER_COL.get(trig, INK), size=11, symbol="diamond",
                                             line=dict(color="white", width=1))))
    fig.update_yaxes(title="PR-AUC (3-week mean)", rangemode="tozero")
    fig.update_xaxes(title="Simulated week (4 weeks = 1 monthly release)", dtick=4)
    _layout(fig, "Frozen model vs MLOps-maintained champion")
    fig.write_html(out / "fig_performance.html", include_plotlyjs="cdn")
    fig.write_image(out / "fig_performance.png", scale=2)
    _slide_png(fig, out / "slide_performance.png")

    # --- Figure 2: drift monitor -------------------------------------------------------------
    fig2 = make_subplots(rows=1, cols=1)
    fig2.add_hrect(y0=POLICY.psi_threshold, y1=max(2.0, mon["max_feature_psi"].max() + 0.1),
                   fillcolor="#f3e3e1", line_width=0, layer="below")
    fig2.add_trace(go.Bar(x=mon["week"], y=mon["max_feature_psi"], name="Largest feature PSI",
                          marker_color=np.where(mon["drift"], TRIGGER_COL["drift"], "#a9b8c4")))
    fig2.add_trace(go.Scatter(x=mon["week"], y=mon["score_psi"], name="Prediction-score PSI",
                              line=dict(color=INK, width=2)))
    fig2.add_hline(y=POLICY.psi_threshold, line=dict(color=TRIGGER_COL["drift"], dash="dash"),
                   annotation_text=f"threshold {POLICY.psi_threshold}", annotation_position="top left")
    ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]
    fig2.update_yaxes(title="PSI (log scale)", type="log", range=[np.log10(0.003), np.log10(2.5)],
                      tickvals=ticks, ticktext=[str(t) for t in ticks])
    fig2.update_xaxes(title="Simulated week", dtick=4)
    _layout(fig2, "Drift monitor: weekly batches vs. the champion's reference data")
    fig2.write_html(out / "fig_drift.html", include_plotlyjs="cdn")
    fig2.write_image(out / "fig_drift.png", scale=2)
    _slide_png(fig2, out / "slide_drift.png")

    # --- Figure 3: fairness monitor -----------------------------------------------------------
    fig3 = go.Figure()
    fig3.add_hrect(y0=0.8, y1=1.25, fillcolor="#e8f1e8", line_width=0, layer="below")
    fig3.add_trace(go.Scatter(x=perf["week"], y=perf["frozen_fpr_ratio_age"], name="Frozen model",
                              line=dict(color=FROZEN, width=2, dash="dash")))
    fig3.add_trace(go.Scatter(x=perf["week"], y=perf["champ_fpr_ratio_age"], name="MLOps champion",
                              line=dict(color=CHAMP, width=3)))
    fig3.update_yaxes(title="FPR(age ≥ 50) / FPR(age < 50)", type="log", tickvals=[0.5, 0.8, 1, 1.25, 2, 3, 4, 6])
    fig3.update_xaxes(title="Simulated week", dtick=4)
    _layout(fig3, "Fairness monitor: false-positive-rate ratio by age group at the 5 % alert budget")
    fig3.write_html(out / "fig_fairness.html", include_plotlyjs="cdn")
    fig3.write_image(out / "fig_fairness.png", scale=2)
    _slide_png(fig3, out / "slide_fairness.png")

    # --- summary numbers --------------------------------------------------------------------
    late = perf[perf["week"] >= 24]
    summary = {
        "weeks_simulated": int(mon["week"].max() + 1),
        "retrains": int(len(rt)),
        "promoted": int(rt["promoted"].sum()),
        "by_trigger": rt["trigger"].value_counts().to_dict(),
        "drift_weeks": mon.loc[mon["drift"], "week"].tolist(),
        "final_version": int(state.champion_version),
        "mean_pr_auc_champion": round(perf["champ_pr_auc"].mean(), 3),
        "mean_pr_auc_frozen": round(perf["frozen_pr_auc"].mean(), 3),
        "mean_pr_auc_champion_injected": round(late["champ_pr_auc"].mean(), 3),
        "mean_pr_auc_frozen_injected": round(late["frozen_pr_auc"].mean(), 3),
        "mean_recall_fpr5_champion": round(perf["champ_recall_fpr5"].mean(), 3),
        "mean_recall_fpr5_frozen": round(perf["frozen_recall_fpr5"].mean(), 3),
        "median_fpr_ratio_age_champion": round(perf["champ_fpr_ratio_age"].median(), 2),
        "quarantined": [e for e in state.events if e["type"] == "quarantine"],
        "frauds_caught_champion": int(perf["champ_tp"].sum()),
        "frauds_caught_frozen": int(perf["frozen_tp"].sum()),
        "frauds_total": int(perf["frauds"].sum()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
