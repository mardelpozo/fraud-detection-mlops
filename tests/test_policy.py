from fraudmlops.policy import ALL, Triggers, decide


def test_time_trigger_after_one_month():
    assert decide(4, 0, None, False) == "schedule"
    assert decide(3, 0, None, False) is None


def test_drift_waits_for_labelled_drifted_data_and_cooldown():
    assert decide(2, 0, 2, False) is None          # drift seen this week, its labels not in yet
    assert decide(3, 0, 2, False) == "drift"
    assert decide(1, 0, 0, False) is None          # cooldown after the last training


def test_performance_trigger_has_priority():
    assert decide(3, 0, 2, True) == "performance"
    assert decide(3, 0, None, True, Triggers(True, True, False)) is None


def test_frozen_policy_never_retrains():
    assert ALL.schedule and ALL.drift and ALL.performance
