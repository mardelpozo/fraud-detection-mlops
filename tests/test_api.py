import shutil

import pytest
from fastapi.testclient import TestClient

from fraudmlops.security import hash_key

KEYS = {"caseworker": "cw-test-key", "auditor": "au-test-key", "admin": "ad-test-key"}

SAMPLE = {
    "application_id": "APP-TEST-1", "applicant_age": 34, "household_size": 3,
    "monthly_income": 1200, "requested_amount": 900, "prior_applications_12m": 0,
    "bank_account_age_months": 48, "address_tenure_months": 30, "documents_uploaded": 4,
    "submission_hour": 11, "device_shared_count": 0, "form_completion_seconds": 800,
    "email_free_provider": False, "phone_verified": True, "employment_status": "employed",
    "region": "R2", "programme": "housing",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import mlflow

    from fraudmlops import model as M
    from fraudmlops.data_gen import generate_range
    from fraudmlops.pipeline import TRUSTED_TYPES

    d = tmp_path_factory.mktemp("m")
    mdir = d / "champion"
    mlflow.sklearn.save_model(M.fit(M.build_gbm(), generate_range(-8, 0)), str(mdir),
                              skops_trusted_types=TRUSTED_TYPES)
    (mdir / "metadata.json").write_text('{"version": 7}')
    mp = pytest.MonkeyPatch()
    mp.setenv("FRAUD_MODEL_DIR", str(mdir))
    mp.setenv("FRAUD_PRED_LOG", str(d / "pred.db"))
    mp.setenv("FRAUD_API_KEYS", ",".join(f"{r}:{hash_key(k)}" for r, k in KEYS.items()))
    import fraudmlops.api as api
    with TestClient(api.app) as c:
        yield c
    mp.undo()
    shutil.rmtree(d, ignore_errors=True)


def h(role):
    return {"X-API-Key": KEYS[role]}


def test_health_open(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_version"] == 7


def test_predict_requires_key(client):
    assert client.post("/v1/predict", json=SAMPLE).status_code == 401
    assert client.post("/v1/predict", json=SAMPLE, headers={"X-API-Key": "wrong"}).status_code == 401


def test_auditor_cannot_predict(client):
    assert client.post("/v1/predict", json=SAMPLE, headers=h("auditor")).status_code == 403


def test_caseworker_gets_probability(client):
    r = client.post("/v1/predict", json=SAMPLE, headers=h("caseworker"))
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0 and body["model_version"] == 7
    assert body["risk_band"] in {"low", "medium", "high"}


def test_risky_application_scores_higher(client):
    risky = {**SAMPLE, "application_id": "APP-TEST-2", "bank_account_age_months": 1,
             "address_tenure_months": 1, "phone_verified": False, "documents_uploaded": 0,
             "form_completion_seconds": 120, "requested_amount": 3000, "monthly_income": 400}
    r = client.post("/v1/predict/batch", json={"applications": [SAMPLE, risky]}, headers=h("caseworker"))
    safe_p, risky_p = (x["fraud_probability"] for x in r.json())
    assert risky_p > safe_p


def test_validation_rejects_bad_input(client):
    bad = {**SAMPLE, "applicant_age": 7}
    assert client.post("/v1/predict", json=bad, headers=h("caseworker")).status_code == 422


def test_model_card_and_reload_roles(client):
    assert client.get("/v1/model", headers=h("auditor")).status_code == 200
    assert client.post("/admin/reload", headers=h("caseworker")).status_code == 403
    assert client.post("/admin/reload", headers=h("admin")).json()["model_version"] == 7


def test_metrics_exposed(client):
    r = client.get("/metrics/")
    assert r.status_code == 200 and "fraud_score_bucket" in r.text


def test_cloud_secrets_loaded_from_secrets_manager(monkeypatch):
    """On AWS the key hashes come from Secrets Manager, not from the environment."""
    import json
    import sys
    import types

    from fraudmlops import api

    class FakeClient:
        def get_secret_value(self, SecretId):
            assert SecretId == "arn:test"
            return {"SecretString": json.dumps({"FRAUD_API_KEYS": "admin:" + "a" * 64,
                                                "FRAUD_PSEUDONYM_KEY": "k" * 48})}

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda name: FakeClient()))
    monkeypatch.setenv("FRAUD_SECRET_ID", "arn:test")
    monkeypatch.delenv("FRAUD_API_KEYS", raising=False)
    monkeypatch.delenv("FRAUD_PSEUDONYM_KEY", raising=False)
    api.load_cloud_secrets()
    import os
    assert os.environ["FRAUD_API_KEYS"] == "admin:" + "a" * 64
    assert os.environ["FRAUD_PSEUDONYM_KEY"] == "k" * 48
