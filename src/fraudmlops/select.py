"""Model selection with temporal validation (task sheet step 3, notebook 02).

  python -m fraudmlops.select          # ~15 min on a laptop; writes docs/results/ + docs/figures/

Protocol
  * Temporal validation only: train on BAF months 0-1, validate on month 2 (the
    month the deployed model would face next). Random K-fold would leak the
    future into training and overstate performance under drift.
  * Hyper-parameters of the gradient-boosting candidate are tuned on an inner
    temporal split (train month 0, validate month 1), never on month 2, so the
    month-2 estimate stays unbiased.
  * Candidates: prior baseline, logistic regression, random forest,
    HistGradientBoosting with library defaults, HistGradientBoosting tuned
    (randomised search, 20 configurations, early stopping).
  * Primary metric: recall at 5 % false-positive rate (the BAF benchmark metric).
    Secondary: PR-AUC, ROC-AUC, Brier score (calibration), single-request
    latency, and the FPR ratio by age group (>= 50 vs < 50) at the 5 % alert budget.
  * 95 % confidence intervals from 1,000 bootstrap resamples of the validation
    month; the same resamples are used for every model (paired).
  * Selection rule: the simplest candidate whose paired bootstrap difference
    to the best candidate (primary metric) has a 95 % CI that contains 0, i.e.
    the simplest model that is not significantly worse. A paired difference is
    used rather than "do the two CIs overlap?": overlap of separate CIs is a
    conservative test that misses real differences (Schenker & Gentleman, 2001,
    The American Statistician 55(3), 182-186), and every model here is scored on
    the same resamples, which the paired difference exploits.
  * Stability check: refit on months 0-2, test on month 3.
  * H2: the selected model, frozen after months 0-1, scored on months 2-7.
Every run is logged to MLflow (experiment "model-selection").
"""
from __future__ import annotations

import json
import time
import warnings

import mlflow
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import average_precision_score

from . import figures as F
from . import model as M
from .config import FEATURES, MONTH_COL, PATHS, POLICY, TARGET
from .ingest import load_base

RESULTS = PATHS.root / "docs" / "results"
MLFLOW_URI = f"sqlite:///{PATHS.root / 'mlflow' / 'selection.db'}"
N_BOOT = 1000
SEED = 42

# simplest first: fewest learned parameters / tuned hyper-parameters, smallest artifact
CANDIDATES = [
    ("prior", "Prior baseline", {"family": "prior", "params": {}}),
    ("logreg", "Logistic regression", {"family": "logreg", "params": {"C": 1.0}}),
    ("hgb_default", "Gradient boosting (defaults)", {"family": "hgb", "params": {}}),
    ("rf", "Random forest", {"family": "rf", "params": {"n_estimators": 300, "min_samples_leaf": 20}}),
    ("hgb_tuned", "Gradient boosting (tuned)", None),  # filled by tune_hgb()
]

SEARCH_SPACE = {
    "learning_rate": [0.03, 0.05, 0.08, 0.12],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100, 200],
    "l2_regularization": [0.0, 0.5, 1.0, 3.0],
}


def _boot_idx(n: int, seed: int, b: int = N_BOOT):
    """The same `b` bootstrap resamples for a given seed (paired comparisons), generated lazily."""
    rng = np.random.default_rng(seed)
    for _ in range(b):
        yield rng.integers(0, n, size=n)


def _ci(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap(y: np.ndarray, p: np.ndarray, seed: int = SEED, b: int = N_BOOT) -> dict[str, np.ndarray]:
    rec, ap = np.empty(b), np.empty(b)
    for i, ix in enumerate(_boot_idx(len(y), seed, b)):
        yy, pp = y[ix], p[ix]
        rec[i] = M.recall_at_fpr(yy, pp)
        ap[i] = average_precision_score(yy, pp)
    return {"recall_at_fpr5": rec, "pr_auc": ap}


def latency_ms(model, df: pd.DataFrame, n: int = 200) -> float:
    rows = [df.iloc[[i]][FEATURES] for i in range(n)]
    model.predict_proba(rows[0])
    t = []
    for r in rows:
        t0 = time.perf_counter()
        model.predict_proba(r)
        t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)


def tune_hgb(m0: pd.DataFrame, m1: pd.DataFrame, n_configs: int = 20) -> tuple[dict, pd.DataFrame]:
    """Randomised search on the inner temporal split (train month 0, validate month 1)."""
    rng = np.random.default_rng(SEED)
    seen, rows = set(), []
    while len(rows) < n_configs:
        params = {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}
        key = tuple(params.values())
        if key in seen:
            continue
        seen.add(key)
        params = {k: (float(v) if isinstance(v, float) else int(v)) for k, v in params.items()}
        m = M.fit(M.build({"family": "hgb", "params": params}, seed=SEED), m0)
        p = M.predict_proba(m, m1)
        rows.append({**params, "recall_at_fpr5": M.recall_at_fpr(m1[TARGET].to_numpy(), p),
                     "pr_auc": average_precision_score(m1[TARGET], p),
                     "n_iter": int(m.named_steps["clf"].n_iter_)})
        print(f"  tune {len(rows):2d}/{n_configs} {params} recall@5%FPR={rows[-1]['recall_at_fpr5']:.3f}", flush=True)
    res = pd.DataFrame(rows).sort_values("recall_at_fpr5", ascending=False).reset_index(drop=True)
    best = {k: res.loc[0, k] for k in SEARCH_SPACE}
    best = {k: (float(v) if k in ("learning_rate", "l2_regularization") else int(v)) for k, v in best.items()}
    return best, res


def run() -> dict:
    warnings.filterwarnings("ignore")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (PATHS.root / "mlflow").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("model-selection")

    base = load_base()
    by_m = {m: base[base[MONTH_COL] == m] for m in range(8)}
    train, val = pd.concat([by_m[0], by_m[1]]), by_m[2]
    y_val, age_val = val[TARGET].to_numpy(), M.age_of(val)

    print("tuning gradient boosting on the inner split (month 0 -> month 1) ...", flush=True)
    best_params, search = tune_hgb(by_m[0], by_m[1])
    search.to_csv(RESULTS / "hgb_search.csv", index=False)
    cands = [(k, n, s if s else {"family": "hgb", "params": best_params}) for k, n, s in CANDIDATES]

    rows, boots, models = [], {}, {}
    for key, name, spec in cands:
        t0 = time.perf_counter()
        m = M.fit(M.build(spec, seed=SEED), train)
        fit_s = time.perf_counter() - t0
        p = M.predict_proba(m, val)
        ev = M.evaluate(y_val, p, age_val)
        bs = bootstrap(y_val, p)
        boots[key], models[key] = bs, m
        r = {"key": key, "model": name, "family": spec["family"], "params": json.dumps(spec["params"]),
             "recall_at_fpr5": ev["recall_at_fpr5"], "recall_ci_lo": _ci(bs["recall_at_fpr5"])[0],
             "recall_ci_hi": _ci(bs["recall_at_fpr5"])[1],
             "pr_auc": ev["pr_auc"], "pr_auc_ci_lo": _ci(bs["pr_auc"])[0], "pr_auc_ci_hi": _ci(bs["pr_auc"])[1],
             "roc_auc": ev["roc_auc"], "brier": ev["brier"],
             "recall_at_budget": ev["recall_at_budget"], "precision_at_budget": ev["precision_at_budget"],
             "fpr_ratio_age": ev["fpr_ratio_age"], "latency_ms": latency_ms(m, val), "fit_seconds": fit_s}
        rows.append(r)
        with mlflow.start_run(run_name=f"select-{key}"):
            mlflow.set_tags({"stage": "model-selection", "train_months": "0-1", "validation_month": 2})
            mlflow.log_params({"family": spec["family"], **{f"p_{k}": v for k, v in spec["params"].items()}})
            mlflow.log_metrics({k: float(v) for k, v in r.items() if isinstance(v, (int, float))})
        print(f"{name:30s} recall@5%FPR {r['recall_at_fpr5']:.3f} [{r['recall_ci_lo']:.3f}, {r['recall_ci_hi']:.3f}] "
              f"PR-AUC {r['pr_auc']:.3f} latency {r['latency_ms']:.1f} ms", flush=True)

    table = pd.DataFrame(rows)
    best = table.loc[table["recall_at_fpr5"].idxmax()]
    # paired difference to the best model, same bootstrap resamples
    for k in table["key"]:
        d = boots[k]["recall_at_fpr5"] - boots[best["key"]]["recall_at_fpr5"]
        table.loc[table["key"] == k, ["diff_vs_best", "diff_ci_lo", "diff_ci_hi"]] = [float(np.mean(d)), *_ci(d)]
    # selection rule: simplest candidate (list order) that is not significantly worse than the best
    chosen = next(r for _, r in table.iterrows() if r["diff_ci_hi"] >= 0)
    table["ci_overlaps_best"] = table["recall_ci_hi"] >= best["recall_ci_lo"]
    table.to_csv(RESULTS / "model_selection.csv", index=False)

    # stability: refit on months 0-2, test on month 3
    stab = []
    train2, test3 = pd.concat([by_m[0], by_m[1], by_m[2]]), by_m[3]
    for key, name, spec in cands:
        m = M.fit(M.build(spec, seed=SEED), train2)
        e = M.evaluate(test3[TARGET], M.predict_proba(m, test3), M.age_of(test3))
        stab.append({"key": key, "model": name, "recall_at_fpr5": e["recall_at_fpr5"], "pr_auc": e["pr_auc"]})
    stab = pd.DataFrame(stab)
    stab.to_csv(RESULTS / "model_selection_rolling.csv", index=False)

    # H2: the selected model frozen after months 0-1, months 2-7
    frozen = models[chosen["key"]]
    h2, h2_boot = [], {}
    for m in range(2, 8):
        d = by_m[m]
        y, p = d[TARGET].to_numpy(), M.predict_proba(frozen, d)
        bs = bootstrap(y, p, seed=SEED + m, b=200)
        h2_boot[m] = bs["recall_at_fpr5"]
        e = M.evaluate(y, p, M.age_of(d))
        h2.append({"month": m, "recall_at_fpr5": e["recall_at_fpr5"], "ci_lo": _ci(bs["recall_at_fpr5"])[0],
                   "ci_hi": _ci(bs["recall_at_fpr5"])[1], "pr_auc": e["pr_auc"], "fraud_rate": e["fraud_rate"],
                   "fpr_ratio_age": e["fpr_ratio_age"]})
    h2 = pd.DataFrame(h2)
    h2.to_csv(RESULTS / "h2_frozen_model_by_month.csv", index=False)

    # H3: FPR ratio by age at the operating point, with a bootstrap CI (selected model, month 2)
    p_sel = M.predict_proba(frozen, val)
    ratios = []
    for ix in _boot_idx(len(val), SEED):
        yy, pp, aa = y_val[ix], p_sel[ix], age_val[ix]
        k = int(round(POLICY.review_budget * len(pp)))
        fl = np.zeros(len(pp), dtype=int)
        fl[np.argsort(-pp, kind="stable")[:k]] = 1
        ratios.append(M.fpr_ratio_by_age(yy, fl, aa))
    h3 = {"fpr_ratio_age": float(chosen["fpr_ratio_age"]), "ci": _ci(np.array(ratios))}

    selected = {"family": chosen["family"], "params": json.loads(chosen["params"]), "key": chosen["key"],
                "why": f"simplest candidate not significantly worse than the best ({best['model']}): paired "
                       f"bootstrap difference in recall@5%FPR {chosen['diff_vs_best']:+.3f} "
                       f"[{chosen['diff_ci_lo']:+.3f}, {chosen['diff_ci_hi']:+.3f}]",
                "selected_by": "python -m fraudmlops.select"}
    M.SELECTED_FILE.write_text(json.dumps(selected, indent=1) + "\n")

    trees = table[table["family"].isin(["hgb", "rf"])]
    best_tree = trees.loc[trees["recall_at_fpr5"].idxmax(), "key"]
    d1 = boots[best_tree]["recall_at_fpr5"] - boots["logreg"]["recall_at_fpr5"]
    d2 = h2_boot[7] - h2_boot[2]  # independent resamples of two different months
    verdicts = {
        "H1": {"supported": bool(_ci(d1)[0] > 0),
               "detail": f"best tree ({best_tree}) minus logistic regression, recall@5%FPR: "
                         f"{np.mean(d1):+.3f} [{_ci(d1)[0]:+.3f}, {_ci(d1)[1]:+.3f}] (paired bootstrap)"},
        "H2": {"supported": bool(_ci(d2)[1] < 0),
               "detail": f"frozen model, recall@5%FPR month 7 minus month 2: {np.mean(d2):+.3f} "
                         f"[{_ci(d2)[0]:+.3f}, {_ci(d2)[1]:+.3f}]; month 2 {h2['recall_at_fpr5'].iloc[0]:.3f}, "
                         f"month 7 {h2['recall_at_fpr5'].iloc[-1]:.3f}"},
        "H3": {"supported": bool(h3["ci"][0] > 1 or h3["ci"][1] < 1),
               "detail": f"FPR(age>=50)/FPR(age<50) = {h3['fpr_ratio_age']:.2f} "
                         f"[{h3['ci'][0]:.2f}, {h3['ci'][1]:.2f}] at the 5 % alert budget"},
    }
    out = {"selected": selected, "best": best["key"], "verdicts": verdicts, "h3": h3,
           "validation": {"train_months": [0, 1], "validation_month": 2, "n_val": int(len(val)),
                          "frauds_val": int(y_val.sum()), "bootstrap": N_BOOT}}
    (RESULTS / "model_selection.json").write_text(json.dumps(out, indent=1, default=float))
    plot(table, chosen["key"])
    plot_h2(h2)
    return {"table": table, "stability": stab, "h2": h2, "search": search, **out}


def plot(table: pd.DataFrame, chosen: str) -> None:
    t = table.iloc[::-1]
    fig = go.Figure()
    for metric, lo, hi, name, col in (("recall_at_fpr5", "recall_ci_lo", "recall_ci_hi", "Recall at 5 % FPR", F.BLUE),
                                      ("pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi", "PR-AUC", F.ORANGE)):
        fig.add_scatter(x=t[metric], y=t["model"], mode="markers", name=name,
                        marker=dict(size=11, color=col, symbol=["diamond" if k == chosen else "circle"
                                                                for k in t["key"]]),
                        error_x=dict(type="data", symmetric=False, array=t[hi] - t[metric],
                                     arrayminus=t[metric] - t[lo], color=col, thickness=2, width=5))
    fig.update_xaxes(title="Validation month 2 (95 % bootstrap CI)", range=[0, 0.7], dtick=0.1)
    F.style(fig, "Model selection: diamond = selected (simplest model not significantly worse than the best)",
            height=420)
    F.save(fig, "model_selection")


def plot_h2(h2: pd.DataFrame) -> None:
    fig = go.Figure()
    fig.add_scatter(x=h2["month"], y=h2["recall_at_fpr5"], mode="lines+markers", name="Frozen model",
                    line=dict(color=F.VERMILION, width=3), marker=dict(size=9),
                    error_y=dict(type="data", symmetric=False, array=h2["ci_hi"] - h2["recall_at_fpr5"],
                                 arrayminus=h2["recall_at_fpr5"] - h2["ci_lo"], color=F.VERMILION))
    fig.update_xaxes(title="BAF month (model trained on months 0–1, never updated)", dtick=1)
    fig.update_yaxes(title="Recall at 5 % FPR", rangemode="tozero")
    F.style(fig, "H2: performance of a frozen model over the real months", height=420)
    F.save(fig, "h2_frozen_model")


if __name__ == "__main__":
    r = run()
    print(r["table"][["model", "recall_at_fpr5", "recall_ci_lo", "recall_ci_hi", "pr_auc", "brier", "latency_ms",
                      "fpr_ratio_age"]].round(3).to_string(index=False))
    print(json.dumps(r["verdicts"], indent=1))
    print("selected:", r["selected"])
