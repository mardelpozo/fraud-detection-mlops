import numpy as np
from fake_baf import fake_baf

from fraudmlops import model as M


def test_sentinels_become_nan():
    df = fake_baf(200, 1)
    X = M.sentinels_to_nan(df)
    assert X["prev_address_months_count"].isna().sum() == (df["prev_address_months_count"] == -1).sum()
    assert X["intended_balcon_amount"].isna().sum() == (df["intended_balcon_amount"] < 0).sum()


def test_every_candidate_learns_and_metrics_complete():
    df = fake_baf()
    train, test = df[df.month <= 1], df[df.month == 2]
    for spec in ({"family": "logreg", "params": {}}, {"family": "hgb", "params": {}},
                 {"family": "rf", "params": {"n_estimators": 30}}):
        m = M.fit(M.build(spec), train)
        res = M.evaluate(test["fraud_bool"], M.predict_proba(m, test), M.age_of(test))
        for k in ("roc_auc", "pr_auc", "recall_at_fpr5", "brier", "recall_at_budget", "fpr_ratio_age"):
            assert k in res
        assert res["roc_auc"] > 0.7, spec
        assert res["recall_at_fpr5"] > 0.15, spec   # chance level is 0.05


def test_recall_at_fpr_extremes():
    y = np.array([0] * 95 + [1] * 5)
    assert M.recall_at_fpr(y, y.astype(float)) == 1.0          # perfect ranking
    assert abs(M.recall_at_fpr(y, np.zeros(100)) - 0.05) < 1e-9  # no skill = the FPR itself


def test_unseen_category_is_scored():
    df = fake_baf(1000, 2)
    m = M.fit(M.build({"family": "hgb", "params": {}}), df)
    new = df.head(5).assign(device_os="app")
    p = M.predict_proba(m, new)
    assert np.all((p >= 0) & (p <= 1))
