"""Post-deployment smoke test: is the (re)deployed model still reachable over
REST and does it answer correctly? Used by GitHub Actions after every redeploy.

  python scripts/smoke_test.py --url http://localhost:8000 --key $CASEWORKER_KEY [--expect-version 5]
"""
import argparse
import sys
import time

import httpx

SAMPLE = {
    "application_id": "SMOKE-TEST-1", "applicant_age": 34, "household_size": 3,
    "monthly_income": 1200, "requested_amount": 900, "prior_applications_12m": 0,
    "bank_account_age_months": 48, "address_tenure_months": 30, "documents_uploaded": 4,
    "submission_hour": 11, "device_shared_count": 0, "form_completion_seconds": 800,
    "email_free_provider": False, "phone_verified": True, "employment_status": "employed",
    "region": "R2", "programme": "housing",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--expect-version", type=int)
    ap.add_argument("--wait", type=float, default=60)
    a = ap.parse_args()

    deadline = time.time() + a.wait
    while True:
        try:
            h = httpx.get(f"{a.url}/health", timeout=30).json()  # 30 s covers a Lambda cold start
            if h.get("status") == "ok":
                break
        except httpx.HTTPError:
            pass
        if time.time() > deadline:
            print("FAIL: service did not become healthy")
            return 1
        time.sleep(1)

    checks = []
    r = httpx.post(f"{a.url}/v1/predict", json=SAMPLE, headers={"X-API-Key": a.key}, timeout=30)
    body = r.json() if r.status_code == 200 else {}
    checks.append(("predict returns 200", r.status_code == 200))
    checks.append(("probability in [0,1]", 0 <= body.get("fraud_probability", -1) <= 1))
    if a.expect_version is not None:
        checks.append((f"serves model v{a.expect_version}", body.get("model_version") == a.expect_version))
    r2 = httpx.post(f"{a.url}/v1/predict", json=SAMPLE, timeout=30)
    checks.append(("rejects request without key (401)", r2.status_code == 401))
    for name, ok in checks:
        print(f"{'PASS' if ok else 'FAIL'}: {name}")
    print("response:", body)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
