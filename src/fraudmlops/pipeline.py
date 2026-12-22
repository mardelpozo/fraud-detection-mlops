"""The MLOps pipeline: the code GitHub Actions runs (task sheet steps 5-6).

`bootstrap`  trains model v1 on the labelled history and makes it champion.
`run`        processes every weekly batch in data/incoming that has not been
             processed yet, in order. Per week it:
               0. gates the batch on the data contract and its manifest
                  checksum; a broken batch is quarantined, never scored or
                  trained on,
               1. scores the batch with the champion (prediction log),
               2. checks data drift (PSI) against the champion's reference,
               3. measures live performance and the fairness monitor (FPR ratio
                  by age group) on the week whose outcomes just arrived,
               4. retrains when a trigger fires:
                    - time:  >= 4 weeks (one month) since the last training, or
                    - drift: drift was flagged and labelled data from the
                             drifted period now exists (labels arrive late),
               5. gates the challenger against the champion, registers it in
                  MLflow, promotes it (alias "champion") and exports it for the
                  API container.
Everything is logged to MLflow; the state file makes reruns idempotent.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from . import contract
from . import model as M
from .config import AGE_COL, FEATURES, ID_COL, PATHS, POLICY, TARGET, WEEK_COL
from .drift import Reference, build_reference, check_drift
from .policy import decide

# Models are stored with skops (MLflow's safe default) instead of pickle, so a
# tampered model file cannot execute code on load. Only the types below, which
# the candidate scikit-learn pipelines need (skops.io.get_untrusted_types), are
# allow-listed; anything else in a model file is refused on load.
TRUSTED_TYPES = [
    "fraudmlops.model.sentinels_to_nan",
    "functools.partial",
    "numpy.dtype",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.tree._tree.Tree",
    "sklearn.utils.validation.check_array",
]

APPS_DIR = PATHS.incoming / "applications"
OUTCOMES_DIR = PATHS.incoming / "outcomes"
HISTORY = PATHS.root / "data" / "history" / "history.parquet"
STATE_FILE = PATHS.state / "pipeline_state.json"
REFERENCE_FILE = PATHS.state / "reference.json"
PRED_DIR = PATHS.state / "predictions"
BASELINE_DIR = PATHS.state / "baseline_v1"
EXP_TRAIN = "fraud-training"
EXP_MONITOR = "fraud-monitoring"


@dataclass
class State:
    processed_weeks: list[int] = field(default_factory=list)
    last_trained_week: int = -1           # week at which the champion was trained
    pending_drift_since: int | None = None
    champion_version: int | None = None
    champion_holdout_pr_auc: float | None = None
    events: list[dict] = field(default_factory=list)

    def save(self) -> None:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls) -> "State":
        if STATE_FILE.exists():
            return cls(**json.loads(STATE_FILE.read_text()))
        return cls()


# ----------------------------------------------------------------- data access
def week_file(d: Path, w: int) -> Path:
    return d / f"week_{w:03d}.parquet"


def available_weeks() -> list[int]:
    return sorted(int(p.stem.split("_")[1]) for p in APPS_DIR.glob("week_*.parquet"))


def _manifest_sha(path: Path) -> str | None:
    if not PATHS.manifest.exists():
        return None
    return json.loads(PATHS.manifest.read_text()).get("derived", {}).get(str(path.relative_to(PATHS.root)))


def gate(path: Path, outcomes: bool = False) -> list[str]:
    """Data-contract + checksum gate for one weekly file (empty list = accepted)."""
    from .ingest import sha256

    errors = []
    expected = _manifest_sha(path)
    if expected and sha256(path) != expected:
        errors.append("checksum differs from data/manifest.json")
    try:
        df = pd.read_parquet(path)
    except Exception as e:  # unreadable file
        return errors + [f"unreadable parquet: {type(e).__name__}"]
    errors += contract.validate_outcomes(df) if outcomes else contract.validate(df)
    return errors


def quarantine(path: Path, errors: list[str]) -> Path:
    """Move a broken batch out of the pipeline's way, with the reasons next to it."""
    dest = PATHS.quarantine / path.parent.name / path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), dest)
    dest.with_suffix(".reason.json").write_text(json.dumps({"file": str(path.relative_to(PATHS.root)),
                                                            "errors": errors}, indent=1))
    return dest


def labelled_data(through_week: int) -> pd.DataFrame:
    """History plus every incoming week whose outcomes have arrived."""
    frames = [pd.read_parquet(HISTORY)] if HISTORY.exists() else []
    for p in sorted(OUTCOMES_DIR.glob("week_*.parquet")):
        w = int(p.stem.split("_")[1])
        if w > through_week or not week_file(APPS_DIR, w).exists():  # quarantined weeks are skipped
            continue
        apps = pd.read_parquet(week_file(APPS_DIR, w))
        frames.append(apps.merge(pd.read_parquet(p)[[ID_COL, TARGET]], on=ID_COL))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------- mlflow
def _setup_mlflow() -> MlflowClient:
    mlflow.set_tracking_uri(PATHS.mlflow_uri)
    for name in (EXP_TRAIN, EXP_MONITOR):
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=f"{PATHS.mlflow_artifacts}/{name}")
    return MlflowClient()


def load_champion():
    return mlflow.sklearn.load_model(str(PATHS.champion))


def _export_champion(model, version: int, meta: dict) -> None:
    tmp = PATHS.champion.with_name("champion_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    mlflow.sklearn.save_model(model, str(tmp), skops_trusted_types=TRUSTED_TYPES)
    (tmp / "metadata.json").write_text(json.dumps({"version": version, **meta}, indent=1))
    shutil.rmtree(PATHS.champion, ignore_errors=True)
    tmp.rename(PATHS.champion)


# ----------------------------------------------------------------- training
def train_and_maybe_promote(state: State, week: int, reason: str, client: MlflowClient) -> dict:
    """Train a challenger on the labelled window, gate it, register, promote."""
    labelled_through = week - POLICY.label_delay_weeks
    data = labelled_data(labelled_through)
    lo = labelled_through - POLICY.train_window_weeks + 1
    window = data[data[WEEK_COL] >= lo]
    hold_lo = labelled_through - POLICY.gate_holdout_weeks + 1
    fit_part, holdout = window[window[WEEK_COL] < hold_lo], window[window[WEEK_COL] >= hold_lo]

    mlflow.set_experiment(EXP_TRAIN)
    with mlflow.start_run(run_name=f"week{week:02d}-{reason}") as run:
        spec = M.selected_spec()
        challenger = M.fit(M.build(spec), fit_part)
        ch_metrics = M.evaluate(holdout[TARGET], M.predict_proba(challenger, holdout), M.age_of(holdout))
        baseline = M.fit(M.build({"family": "logreg", "params": {}}), fit_part)
        lr_metrics = M.evaluate(holdout[TARGET], M.predict_proba(baseline, holdout))

        if PATHS.champion.exists():
            champ_metrics = M.evaluate(holdout[TARGET], M.predict_proba(load_champion(), holdout))
        else:
            champ_metrics = {"pr_auc": -1.0}
        promoted = ch_metrics["pr_auc"] >= champ_metrics["pr_auc"] - POLICY.gate_tolerance

        mlflow.set_tags({"trigger": reason, "sim_week": week, "promoted": promoted})
        mlflow.log_params(
            {
                "train_weeks": f"{lo}..{labelled_through}",
                "train_rows": len(window),
                "window_weeks": POLICY.train_window_weeks,
                "label_delay_weeks": POLICY.label_delay_weeks,
                "model_family": spec["family"],
                "model_params": json.dumps(spec.get("params", {})),
            }
        )
        mlflow.log_metrics({f"holdout_{k}": v for k, v in ch_metrics.items() if isinstance(v, float)})
        mlflow.log_metrics({f"baseline_lr_{k}": v for k, v in lr_metrics.items() if isinstance(v, float)})
        mlflow.log_metric("champion_holdout_pr_auc", champ_metrics["pr_auc"])

        event = {
            "week": week,
            "type": "retrain",
            "trigger": reason,
            "promoted": bool(promoted),
            "challenger_pr_auc": round(ch_metrics["pr_auc"], 4),
            "champion_pr_auc": round(champ_metrics["pr_auc"], 4),
            "baseline_lr_pr_auc": round(lr_metrics["pr_auc"], 4),
            "run_id": run.info.run_id,
        }
        if promoted:
            final = M.fit(M.build(spec), window)  # refit on the full window incl. holdout
            info = mlflow.sklearn.log_model(
                sk_model=final,
                name="model",
                registered_model_name=POLICY.model_name,
                skops_trusted_types=TRUSTED_TYPES,
                input_example=window.head(2)[FEATURES],
            )
            version = int(info.registered_model_version)
            client.set_registered_model_alias(POLICY.model_name, "champion", str(version))
            recent = window[window[WEEK_COL] > labelled_through - POLICY.reference_weeks]
            recent_scores = M.predict_proba(final, recent)
            ref = build_reference(recent, recent_scores)
            REFERENCE_FILE.write_text(ref.to_json())
            # operating thresholds: the riskiest 5 % / 15 % of recent applications
            thresholds = {"alert_threshold": M.budget_threshold(recent_scores, POLICY.review_budget),
                          "watch_threshold": M.budget_threshold(recent_scores, POLICY.watch_budget)}
            _export_champion(
                final,
                version,
                {"trained_at_week": week, "train_weeks": f"{lo}..{labelled_through}",
                 "trigger": reason, "model_family": spec["family"], "holdout_pr_auc": ch_metrics["pr_auc"],
                 "holdout_recall_at_fpr5": ch_metrics["recall_at_fpr5"], **thresholds,
                 "mlflow_run_id": run.info.run_id},
            )
            state.champion_version = version
            state.champion_holdout_pr_auc = ch_metrics["pr_auc"]
            event["version"] = version
        state.last_trained_week = week
        state.pending_drift_since = None
    state.events.append(event)
    return event


# ----------------------------------------------------------------- weekly loop
def process_week(state: State, w: int, client: MlflowClient) -> list[dict]:
    events: list[dict] = []
    errors = gate(week_file(APPS_DIR, w))
    if errors:
        dest = quarantine(week_file(APPS_DIR, w), errors)
        mlflow.set_experiment(EXP_MONITOR)
        with mlflow.start_run(run_name=f"week{w:02d}-quarantine"):
            mlflow.set_tags({"sim_week": w, "quarantined": True})
            mlflow.log_dict({"errors": errors}, "contract_violations.json")
        ev = {"week": w, "type": "quarantine", "file": str(dest.relative_to(PATHS.root)), "errors": errors}
        state.events.append(ev)
        state.processed_weeks.append(w)
        state.save()
        print(f"[week {w:02d}] QUARANTINED: {'; '.join(errors)}")
        return [ev]
    batch = pd.read_parquet(week_file(APPS_DIR, w))
    champ = load_champion()
    scores = M.predict_proba(champ, batch)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID_COL: batch[ID_COL], WEEK_COL: w, AGE_COL: batch[AGE_COL], "score": scores,
                  "model_version": state.champion_version}).to_parquet(week_file(PRED_DIR, w), index=False)

    ref = Reference.from_json(REFERENCE_FILE.read_text())
    rep = check_drift(ref, batch, scores)

    # live performance on the week whose labels just arrived
    lw = w - POLICY.label_delay_weeks
    live = {}
    out_file = week_file(OUTCOMES_DIR, lw)
    if out_file.exists():
        out_errors = gate(out_file, outcomes=True)
        if out_errors:
            dest = quarantine(out_file, out_errors)
            state.events.append({"week": lw, "type": "quarantine", "file": str(dest.relative_to(PATHS.root)),
                                 "errors": out_errors})
            print(f"[week {lw:02d}] outcomes QUARANTINED: {'; '.join(out_errors)}")
    if out_file.exists() and week_file(PRED_DIR, lw).exists():
        j = (pd.read_parquet(week_file(PRED_DIR, lw))
             .merge(pd.read_parquet(out_file)[[ID_COL, TARGET]], on=ID_COL))
        live = M.evaluate(j[TARGET], j["score"], j[AGE_COL])

    mlflow.set_experiment(EXP_MONITOR)
    with mlflow.start_run(run_name=f"week{w:02d}-monitor"):
        mlflow.set_tags({"sim_week": w, "drift": rep.drift_detected, "champion_version": state.champion_version})
        mlflow.log_metric("score_psi", rep.score_psi)
        mlflow.log_metric("max_feature_psi", max(rep.feature_psi.values()))
        mlflow.log_metric("n_drifted_features", len(rep.drifted_features))
        mlflow.log_metric("mean_score", float(np.mean(scores)))
        mlflow.log_metric("flag_rate_high", float(np.mean(scores >= 0.5)))
        mlflow.log_metrics({f"psi_{k}": v for k, v in rep.feature_psi.items()})
        if live:
            mlflow.log_metrics({f"live_{k}": v for k, v in live.items() if isinstance(v, float)})

    mon = {"week": w, "type": "monitor", "drift": rep.drift_detected,
           "drifted_features": rep.drifted_features, "score_psi": round(rep.score_psi, 4),
           "max_feature_psi": round(max(rep.feature_psi.values()), 4),
           "live_pr_auc": round(live["pr_auc"], 4) if live else None,
           "live_recall_at_budget": round(live["recall_at_budget"], 4) if live else None,
           "live_recall_at_fpr5": round(live["recall_at_fpr5"], 4) if live else None,
           "live_fpr_ratio_age": round(live["fpr_ratio_age"], 3) if live else None,
           "champion_version": state.champion_version}
    state.events.append(mon)
    events.append(mon)
    print(f"[week {w:02d}] {rep.summary()} live_pr_auc={mon['live_pr_auc']}")

    if rep.drift_detected and state.pending_drift_since is None:
        state.pending_drift_since = w

    # performance alert: needs labels, so it sees concept drift (new fraud patterns) late but surely
    perf_alert = False
    recent = [e["live_pr_auc"] for e in state.events
              if e["type"] == "monitor" and e["live_pr_auc"] is not None
              and e["week"] > state.last_trained_week + POLICY.label_delay_weeks][-2:]
    if len(recent) == 2 and state.champion_holdout_pr_auc:
        perf_alert = float(np.mean(recent)) < POLICY.perf_drop_ratio * state.champion_holdout_pr_auc
    mon["perf_alert"] = perf_alert

    reason = decide(w, state.last_trained_week, state.pending_drift_since, perf_alert)
    if reason:
        ev = train_and_maybe_promote(state, w, reason, client)
        print(f"[week {w:02d}] RETRAIN ({reason}) promoted={ev['promoted']} "
              f"challenger={ev['challenger_pr_auc']} champion={ev['champion_pr_auc']}")
        events.append(ev)
    state.processed_weeks.append(w)
    state.save()
    return events


def bootstrap() -> dict:
    """Model v1: trained at the start of week 0 on the labelled history (weeks -8..-1, BAF months 0-1)."""
    client = _setup_mlflow()
    state = State()
    ev = train_and_maybe_promote(state, 0, "bootstrap", client)
    # keep an untouched copy of v1: the "frozen model" baseline in the monitoring report
    shutil.rmtree(BASELINE_DIR, ignore_errors=True)
    shutil.copytree(PATHS.champion, BASELINE_DIR)
    state.save()
    return ev


def run(max_weeks: int | None = None) -> dict:
    client = _setup_mlflow()
    state = State.load()
    before = state.champion_version
    if not PATHS.champion.exists():
        print("No champion yet: bootstrapping model v1 from the labelled history")
        print(json.dumps(bootstrap()))
        state = State.load()
        before = None
    todo = [w for w in available_weeks() if w not in state.processed_weeks]
    if max_weeks:
        todo = todo[:max_weeks]
    new_events = []
    for w in todo:
        new_events += process_week(state, w, client)
    changed = state.champion_version != before
    summary = {"processed": todo, "model_changed": changed, "champion_version": state.champion_version,
               "retrains": [e for e in new_events if e["type"] == "retrain"],
               "quarantined": [e for e in new_events if e["type"] == "quarantine"]}
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"model_changed={'true' if changed else 'false'}\n")
            f.write(f"champion_version={state.champion_version}\n")
            f.write(f"processed={len(todo)}\n")
    (PATHS.reports).mkdir(exist_ok=True)
    (PATHS.reports / "last_run.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Fraud MLOps pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bootstrap")
    r = sub.add_parser("run")
    r.add_argument("--max-weeks", type=int, default=None)
    sub.add_parser("retrain", help="force a retrain now (manual trigger)")
    a = ap.parse_args()
    if a.cmd == "bootstrap":
        print(json.dumps(bootstrap(), indent=1))
    elif a.cmd == "run":
        print(json.dumps(run(a.max_weeks), indent=1))
    elif a.cmd == "retrain":
        client = _setup_mlflow()
        state = State.load()
        w = max(state.processed_weeks) if state.processed_weeks else 0
        print(json.dumps(train_and_maybe_promote(state, w, "manual", client), indent=1))
        state.save()


if __name__ == "__main__":
    main()
