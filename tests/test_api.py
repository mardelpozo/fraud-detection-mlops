import shutil

import pytest
from fastapi.testclient import TestClient

from fraudmlops.security import hash_key

KEYS = {"caseworker": "cw-test-key", "auditor": "au-test-key", "admin": "ad-test-key"}

from fraudmlops.samples import RISKY, SAMPLE  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import mlflow
    from fake_baf import fake_baf

    from fraudmlops import model as M
    from fraudmlops.pipeline import TRUSTED_TYPES

    d = tmp_path_factory.mktemp("m")
    mdir = d / "champion"
    mlflow.sklearn.save_model(M.fit(M.build({"family": "hgb", "params": {}}), fake_baf(3000, 2)), str(mdir),
                              skops_trusted_types=TRUSTED_TYPES)
    (mdir / "metadata.json").write_text('{"version": 7, "alert_threshold": 0.2, "watch_threshold": 0.05}')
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
    r = client.post("/v1/predict/batch", json={"applications": [SAMPLE, RISKY]}, headers=h("caseworker"))
    safe_p, risky_p = (x["fraud_probability"] for x in r.json())
    assert risky_p > safe_p


def test_validation_rejects_bad_input(client):
    for bad in ({**SAMPLE, "customer_age": 7}, {**SAMPLE, "income": "high"}, {**SAMPLE, "device_os": "a b;"},
                {k: v for k, v in SAMPLE.items() if k != "velocity_4w"}):
        assert client.post("/v1/predict", json=bad, headers=h("caseworker")).status_code == 422


def test_unseen_category_is_accepted(client):
    """An emerging category is drift for the monitor, not a reason to reject an application."""
    r = client.post("/v1/predict", json={**SAMPLE, "device_os": "app"}, headers=h("caseworker"))
    assert r.status_code == 200


def test_model_card_and_reload_roles(client):
    assert client.get("/v1/model", headers=h("auditor")).status_code == 200
    assert client.post("/admin/reload", headers=h("caseworker")).status_code == 403
    assert client.post("/admin/reload", headers=h("admin")).json()["model_version"] == 7


def test_metrics_exposed(client):
    r = client.get("/metrics/")
    assert r.status_code == 200 and "fraud_score_bucket" in r.text


def _fake_ssm(value):
    import types

    class NotFound(Exception):
        pass

    class FakeClient:
        exceptions = types.SimpleNamespace(ParameterNotFound=NotFound)

        def get_parameter(self, Name, WithDecryption):
            assert Name == "/fraud-api/secrets" and WithDecryption
            if value is None:
                raise NotFound()
            return {"Parameter": {"Value": value}}

    return types.SimpleNamespace(client=lambda name: FakeClient())


def test_cloud_secrets_loaded_from_ssm_parameter(monkeypatch):
    """On AWS the key hashes come from an SSM SecureString, not from the environment."""
    import json
    import os
    import sys

    from fraudmlops import api

    value = json.dumps({"FRAUD_API_KEYS": "admin:" + "a" * 64, "FRAUD_PSEUDONYM_KEY": "k" * 48})
    monkeypatch.setitem(sys.modules, "boto3", _fake_ssm(value))
    monkeypatch.setenv("FRAUD_SECRET_PARAM", "/fraud-api/secrets")
    monkeypatch.delenv("FRAUD_API_KEYS", raising=False)
    monkeypatch.delenv("FRAUD_PSEUDONYM_KEY", raising=False)
    api.load_cloud_secrets()
    assert os.environ["FRAUD_API_KEYS"] == "admin:" + "a" * 64
    assert os.environ["FRAUD_PSEUDONYM_KEY"] == "k" * 48


def test_missing_parameter_starts_without_keys(monkeypatch):
    """Before aws_keys.py has run, the API starts (and answers 401) instead of crashing."""
    import os
    import sys

    from fraudmlops import api

    monkeypatch.setitem(sys.modules, "boto3", _fake_ssm(None))
    monkeypatch.setenv("FRAUD_SECRET_PARAM", "/fraud-api/secrets")
    monkeypatch.delenv("FRAUD_API_KEYS", raising=False)
    api.load_cloud_secrets()
    assert "FRAUD_API_KEYS" not in os.environ
