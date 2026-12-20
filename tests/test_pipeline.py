"""End-to-end: bootstrap, six weeks of data, the monthly trigger must fire."""
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(root, *args):
    env = {**os.environ, "FRAUD_ROOT": str(root), "PYTHONPATH": SRC}
    subprocess.run([sys.executable, "-m", *args], env=env, check=True, capture_output=True)


def test_pipeline_end_to_end(tmp_path):
    _run(tmp_path, "fraudmlops.datasource", "init-history")
    _run(tmp_path, "fraudmlops.datasource", "release", "--through-week", "5")
    _run(tmp_path, "fraudmlops.pipeline", "run")
    state = json.loads((tmp_path / "state" / "pipeline_state.json").read_text())
    assert state["processed_weeks"] == [0, 1, 2, 3, 4, 5]
    retrains = [e for e in state["events"] if e["type"] == "retrain"]
    assert retrains[0]["trigger"] == "bootstrap"
    assert any(e["trigger"] == "schedule" and e["week"] == 4 for e in retrains)
    assert (tmp_path / "state" / "champion" / "metadata.json").exists()
    # idempotent: a second run processes nothing new
    _run(tmp_path, "fraudmlops.pipeline", "run")
    again = json.loads((tmp_path / "state" / "pipeline_state.json").read_text())
    assert again["processed_weeks"] == state["processed_weeks"]
