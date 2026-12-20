from fraudmlops import model as M
from fraudmlops.data_gen import generate_range


def test_model_beats_chance_and_metrics_complete():
    train, test = generate_range(-12, -2), generate_range(-2, 0)
    m = M.fit(M.build_gbm(), train)
    res = M.evaluate(test["is_fraud"], M.predict_proba(m, test))
    for k in ("roc_auc", "pr_auc", "brier", "precision_at_budget", "recall_at_budget"):
        assert k in res
    assert res["roc_auc"] > 0.75
    assert res["pr_auc"] > 2 * res["fraud_rate"]   # much better than random ranking


def test_generator_is_deterministic():
    a, b = generate_range(0, 2), generate_range(0, 2)
    assert a.equals(b)
