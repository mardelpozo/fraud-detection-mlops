"""End-to-end: ingest-free fake BAF data, bootstrap, six weeks of data; the
monthly trigger must fire, a broken batch must be quarantined."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from fake_baf import fake_baf

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(root, *args):
    env = {**os.environ, "FRAUD_ROOT": str(root), "PYTHONPATH": SRC}
    subprocess.run([sys.executable, "-m", *args], env=env, check=True, capture_output=True)


def _setup(root):
    (root / "data" / "raw").mkdir(parents=True)
    fake_baf(3000).to_parquet(root / "data" / "raw" / "base.parquet", index=False)
    _run(root, "fraudmlops.datasource", "init-history")
    _run(root, "fraudmlops.datasource", "release", "--through-week", "5")


def _state(root):
    return json.loads((root / "state" / "pipeline_state.json").read_text())


def test_pipeline_end_to_end(tmp_path):
    _setup(tmp_path)
    manifest = json.loads((tmp_path / "data" / "manifest.json").read_text())
    assert "data/incoming/applications/week_005.parquet" in manifest["derived"]
    _run(tmp_path, "fraudmlops.pipeline", "run")
    state = _state(tmp_path)
    assert state["processed_weeks"] == [0, 1, 2, 3, 4, 5]
    retrains = [e for e in state["events"] if e["type"] == "retrain"]
    assert retrains[0]["trigger"] == "bootstrap"
    # the loop retrains within the first month: the time trigger guarantees it by week 4 (on tiny,
    # noisy fake batches the drift or performance trigger may legitimately fire first)
    assert any(e["week"] <= 4 for e in retrains[1:])
    meta = json.loads((tmp_path / "state" / "champion" / "metadata.json").read_text())
    assert meta["alert_threshold"] >= meta["watch_threshold"]
    mon = [e for e in state["events"] if e["type"] == "monitor" and e["live_pr_auc"] is not None]
    assert mon and all("live_fpr_ratio_age" in e for e in mon)
    # idempotent: a second run processes nothing new
    _run(tmp_path, "fraudmlops.pipeline", "run")
    assert _state(tmp_path)["processed_weeks"] == state["processed_weeks"]


def test_broken_batch_is_quarantined(tmp_path):
    _setup(tmp_path)
    week3 = tmp_path / "data" / "incoming" / "applications" / "week_003.parquet"
    df = pd.read_parquet(week3)
    df["device_os"] = "XYZ"                      # re-coded feed: every value unseen
    df["income"] = df["income"].astype(str)      # wrong dtype
    df.to_parquet(week3, index=False)
    _run(tmp_path, "fraudmlops.pipeline", "run")
    state = _state(tmp_path)
    q = [e for e in state["events"] if e["type"] == "quarantine"]
    assert [e["week"] for e in q] == [3]
    assert any("checksum" in err for err in q[0]["errors"])
    assert any("device_os" in err for err in q[0]["errors"])
    assert not week3.exists()
    assert (tmp_path / "data" / "quarantine" / "applications" / "week_003.parquet").exists()
    assert not (tmp_path / "state" / "predictions" / "week_003.parquet").exists()   # never scored
    assert 4 in state["processed_weeks"] and 5 in state["processed_weeks"]          # the loop carries on
