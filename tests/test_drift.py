import numpy as np
import pandas as pd
from fake_baf import fake_baf

from fraudmlops import drift_injection as DI
from fraudmlops.drift import build_reference, check_drift, psi_between


def _ref(df):
    return build_reference(df, np.random.default_rng(0).random(len(df)))


def _scores(df):
    return np.random.default_rng(1).random(len(df))


def test_no_drift_on_same_distribution():
    df = fake_baf(4000, 2)
    rep = check_drift(_ref(df[df.month == 0]), df[df.month == 1], _scores(df[df.month == 1]))
    assert not rep.drift_detected, rep.summary()


def test_covariate_shift_detected_and_labels_kept():
    df = fake_baf(12000, 1).assign(row=lambda d: np.arange(len(d)))
    shifted = DI.select(df, 6000, np.random.default_rng(0), ["covariate"])
    rep = check_drift(_ref(df), shifted, _scores(shifted))
    assert rep.drift_detected and "credit_risk_score" in rep.drifted_features
    # selection keeps each row's label, and no row is drawn twice
    assert shifted["row"].is_unique
    pd.testing.assert_series_equal(shifted["fraud_bool"], df.set_index("row").loc[shifted["row"], "fraud_bool"]
                                   .reset_index(drop=True))


def test_emerging_category_detected():
    df = fake_baf(6000, 1)
    new = DI.emerging_category(df, np.random.default_rng(0))
    assert abs((new["device_os"] == "app").mean() - DI.CONFIG.emerging_share) < 0.02
    assert "device_os" in check_drift(_ref(df), new, _scores(new)).drifted_features


def test_concept_shift_is_invisible_to_input_psi():
    df = fake_baf(6000, 1)
    new = DI.concept_shift(df, np.random.default_rng(0))
    seg = (new["housing_status"] == "BC") & (new["payment_type"] == "AA")
    assert abs(new.loc[seg, "fraud_bool"].mean() - DI.CONFIG.concept_fraud_rate) < 0.03
    assert not check_drift(_ref(df), new, _scores(new)).drift_detected  # inputs unchanged


def test_prior_shift_scales_prevalence():
    df = fake_baf(12000, 1).assign(row=lambda d: np.arange(len(d)))
    new = DI.select(df, 6000, np.random.default_rng(0), ["prior"])
    assert abs(new["fraud_bool"].mean() / df["fraud_bool"].mean() - DI.CONFIG.prior_factor) < 0.05
    assert new["row"].is_unique


def test_shifts_are_cumulative():
    assert DI.active_shifts(6) == []
    assert DI.active_shifts(8) == ["covariate"]
    assert DI.active_shifts(12) == ["covariate", "emerging_category", "concept", "prior"]


def test_psi_between_zero_for_identical():
    df = fake_baf(2000, 1)
    assert psi_between(df["income"], df["income"]) < 1e-9
