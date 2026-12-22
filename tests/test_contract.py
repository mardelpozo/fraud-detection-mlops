import pandas as pd
from fake_baf import fake_baf

from fraudmlops import contract


def _batch(n=500):
    df = fake_baf(n, 1).drop(columns=["fraud_bool", "month"])
    return df.assign(application_id=[f"A{i}" for i in range(n)], week=3)


def test_valid_batch_passes():
    assert contract.validate(_batch()) == []


def test_wrong_dtype_fails():
    b = _batch()
    b["income"] = b["income"].astype(str) + "k"
    assert any(e.startswith("income") for e in contract.validate(b))


def test_out_of_range_and_nulls_fail():
    b = _batch()
    b.loc[0, "customer_age"] = 400
    b.loc[1, "credit_risk_score"] = None
    errs = contract.validate(b)
    assert any("customer_age" in e for e in errs) and any("credit_risk_score" in e for e in errs)


def test_unseen_category_tolerated_up_to_threshold():
    b = _batch()
    b.loc[: int(0.2 * len(b)), "device_os"] = "app"   # an emerging category: drift, not breakage
    assert contract.validate(b) == []
    b["device_os"] = "XYZ"                             # whole column re-coded: broken feed
    assert any("unseen categories" in e for e in contract.validate(b))


def test_null_labels_fail():
    out = pd.DataFrame({"application_id": ["a", "b"], "week": [1, 1], "fraud_bool": [1, None]})
    assert contract.validate_outcomes(out)
