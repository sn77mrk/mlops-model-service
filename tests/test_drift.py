import numpy as np
import pandas as pd
import pytest
from credit_mlops.data import FEATURES, make_loans
from credit_mlops.monitoring.drift import build_profile, check, psi, to_markdown


@pytest.fixture(scope="module")
def profile():
    ref = make_loans(20000, seed=0)
    return build_profile(ref[FEATURES], np.random.default_rng(0).beta(2, 12, len(ref)))


def test_psi_basics():
    a = np.array([100, 200, 300, 400])
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, a * 7) == pytest.approx(0, abs=1e-9)              # only proportions matter
    assert psi(a, np.array([400, 300, 200, 100])) > 0.2


def test_no_drift_no_alarm_over_many_samples(profile):
    """Same population, 30 different samples of 1,000 requests: PSI must stay below the warning level every time."""
    worst = 0.0
    for seed in range(1, 31):
        rep = check(profile, make_loans(1000, seed=seed)[FEATURES])
        worst = max(worst, max(f["psi"] for f in rep["features"].values()))
        assert rep["status"] == "ok", (seed, rep)
    assert worst < 0.1


def test_strong_drift_is_flagged_on_the_shifted_features(profile):
    rep = check(profile, make_loans(2000, seed=5, drift=1.0)[FEATURES])
    assert rep["status"] == "alert"
    for f in ("income", "dti", "num_delinquencies", "employment_type"):
        assert rep["features"][f]["status"] == "alert", (f, rep["features"][f])
    assert rep["features"]["age"]["status"] == "ok"                  # age did not drift


def test_mild_drift_is_detected_before_it_becomes_an_alert(profile):
    rep = check(profile, make_loans(3000, seed=6, drift=0.35)[FEATURES])
    assert rep["status"] in ("warn", "alert")
    assert rep["features"]["income"]["psi"] > rep["features"]["age"]["psi"]


def test_score_drift_is_reported(profile):
    cur = make_loans(2000, seed=7)[FEATURES]
    rep = check(profile, cur, scores=np.random.default_rng(1).beta(6, 6, len(cur)))   # very different score distribution
    assert rep["features"]["score"]["status"] == "alert"


def test_small_windows_are_not_judged(profile):
    rep = check(profile, make_loans(50, seed=8, drift=1.0)[FEATURES])
    assert rep["status"] == "insufficient_data" and "need at least" in rep["message"]


def test_unseen_category_is_an_alert(profile):
    cur = make_loans(1000, seed=9)[FEATURES].copy()
    cur.loc[cur.index[:300], "employment_type"] = "gig_worker"
    assert check(profile, cur)["features"]["employment_type"]["status"] == "alert"


def test_markdown_report_lists_worst_feature_first(profile):
    md = to_markdown(check(profile, make_loans(2000, seed=5, drift=1.0)[FEATURES]))
    assert "**alert**" in md and md.index("| income") < md.index("| age")
