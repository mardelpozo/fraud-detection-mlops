import numpy as np

from fraudmlops.data_gen import generate_range, generate_week
from fraudmlops.drift import build_reference, check_drift


def _ref(df):
    return build_reference(df, np.random.default_rng(0).random(len(df)))


def test_no_drift_on_same_regime():
    ref = _ref(generate_range(-8, -4))
    rep = check_drift(ref, generate_week(-2), np.random.default_rng(1).random(1000))
    assert not rep.drift_detected, rep.summary()


def test_inflation_shock_detected():
    ref = _ref(generate_range(4, 8))
    rep = check_drift(ref, generate_week(9), np.random.default_rng(1).random(1000))
    assert rep.drift_detected and "requested_amount" in rep.drifted_features


def test_new_region_detected():
    ref = _ref(generate_range(16, 20))
    rep = check_drift(ref, generate_week(21), np.random.default_rng(1).random(1000))
    assert "region" in rep.drifted_features
