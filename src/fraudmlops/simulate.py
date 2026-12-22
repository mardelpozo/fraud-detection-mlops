"""One-command simulation of a full year of operation (task sheet step 6:
"simulate one year of new data and monthly re-training").

Runs the same pipeline code GitHub Actions runs, month by month, against a
live API server: after every promotion it hot-reloads the server and proves
the new model answers over REST.

  python -m fraudmlops.simulate            # fresh run from month 0 to 12 (needs `make data`)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import httpx

from . import datasource, pipeline, report
from .config import PATHS
from .security import new_key

SMOKE = [sys.executable, str(PATHS.root / "scripts" / "smoke_test.py")]


def main() -> None:
    for d in (PATHS.state, PATHS.incoming, PATHS.quarantine, PATHS.root / "data" / "history", PATHS.reports,
              PATHS.root / "logs"):
        shutil.rmtree(d, ignore_errors=True)
    datasource.init_history()
    pipeline.bootstrap()

    cw, cw_h = new_key()
    ad, ad_h = new_key()
    env = {**os.environ, "FRAUD_API_KEYS": f"caseworker:{cw_h},admin:{ad_h}", "PYTHONPATH": str(PATHS.root / "src")}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "fraudmlops.api:app", "--port", "8765"],
                              env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = "http://127.0.0.1:8765"
    log = []
    try:
        subprocess.run([*SMOKE, "--url", url, f"--key={cw}", "--expect-version", "1"], check=True)
        for month in range(1, 13):
            datasource.release_through(month * 4 - 1)
            summ = pipeline.run()
            if summ["model_changed"]:
                httpx.post(f"{url}/admin/reload", headers={"X-API-Key": ad}, timeout=30).raise_for_status()
            t0 = time.perf_counter()
            ok = subprocess.run([*SMOKE, "--url", url, f"--key={cw}", "--expect-version",
                                 str(summ["champion_version"])]).returncode == 0
            retrains = [(r["week"], r["trigger"], r["promoted"]) for r in summ["retrains"]]
            log.append({"month": month, "retrains": retrains,
                        "serving_version": summ["champion_version"], "rest_check": ok,
                        "check_ms": round((time.perf_counter() - t0) * 1000)})
            print(f"== month {month:2d}: version {summ['champion_version']} REST ok={ok}")
            if not ok:
                raise SystemExit("REST check failed after redeploy")
    finally:
        server.terminate()
    PATHS.reports.mkdir(exist_ok=True)
    (PATHS.reports / "simulation_months.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(report.build(), indent=1))


if __name__ == "__main__":
    main()
