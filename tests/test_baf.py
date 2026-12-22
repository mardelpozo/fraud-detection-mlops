from fake_baf import fake_baf

from fraudmlops import baf


def test_release_is_deterministic_and_split_in_four_weeks():
    base = fake_baf(4000)
    a, b = baf.release(base, 3), baf.release(base, 3)
    assert a.equals(b)
    assert sorted(a["week"].unique()) == [8, 9, 10, 11]
    sizes = a.groupby("week").size()
    assert sizes.max() - sizes.min() <= 1
    assert len(a) == round(4000 * baf.DATA.sample_fraction)


def test_history_weeks_and_unique_ids():
    base = fake_baf(4000)
    h = baf.history(base)
    assert sorted(h["week"].unique()) == list(range(-8, 0))
    y = baf.year(base)
    assert y["application_id"].is_unique
    assert sorted(y["week"].unique()) == list(range(-8, 48))


def test_injected_release_has_the_scheduled_shift():
    base = fake_baf(4000)
    assert (baf.release(base, 9)["device_os"] == "app").mean() > 0.1
    assert (baf.release(base, 8)["device_os"] == "app").mean() == 0


def test_every_application_appears_once_in_the_year():
    """Injected releases must not reuse rows: a retrained model would be scored
    on copies of its own training data."""
    base = fake_baf(4000)
    y = baf.year(base)
    # rows are identified by their inputs; labels and device_os may be edited by a shift
    cols = [c for c in base.columns if c not in ("application_id", "month", "fraud_bool", "device_os")]
    assert not y[cols].round(4).duplicated().any()
