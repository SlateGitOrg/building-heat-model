import numpy as np
import pytest
import torch

from building_heat_model.data import DTYPE, STEPS_PER_DAY, STEPS_PER_WEEK, WINDOW
from building_heat_model.evaluate import (
    analytic_heating_slope,
    evaluate,
    format_report,
    gain_recovery,
    heating_sign_check,
    rmse_outage_day,
    rmse_week,
)


def test_greybox_never_violates_the_heating_sign_over_1000_random_states(models):
    sign = heating_sign_check(models["greybox"], n=1000, seed=0)
    assert sign.total == 1000 and sign.violations == 0
    assert sign.min_derivative > 0.0


def test_rc_only_also_satisfies_the_heating_sign(models):
    assert heating_sign_check(models["rc"], n=1000, seed=1).violations == 0


def test_greybox_slope_equals_the_closed_form_in_every_sample(models):
    m = models["greybox"]
    sign = heating_sign_check(m, n=50, seed=2)
    expected = analytic_heating_slope(float(m.r.detach()), float(m.c.detach()))
    assert abs(sign.min_derivative - expected) < 1e-12


def test_gru_violation_share_is_recorded_and_nonzero(models):
    sign = heating_sign_check(models["gru"], n=1000, seed=0)
    assert sign.total == 1000
    assert 0.0 < sign.share < 0.5  # a black box breaks the sign in some states, not most
    assert sign.min_derivative < 0.0


def test_sign_check_is_reproducible(models):
    a = heating_sign_check(models["gru"], n=200, seed=5)
    b = heating_sign_check(models["gru"], n=200, seed=5)
    assert a == b


def test_outage_day_greybox_rmse_is_within_half_a_degree_and_gru_is_twice_as_bad(models, data):
    gb = rmse_outage_day(models["greybox"], data)
    gru = rmse_outage_day(models["gru"], data)
    assert gb <= 0.5
    assert gru >= 2.0 * gb


def test_outage_day_is_the_day_that_contains_the_trip(data):
    start = data.outage_day_start
    assert start % 96 == 0
    assert data.outage[start : start + 96].sum() == 40


def test_greybox_holds_its_accuracy_in_the_out_of_range_cold_week(models, data):
    gb = [rmse_week(models["greybox"], data, w) for w in (8, 9)]
    assert gb[1] < 2.0 * gb[0] + 0.05


def test_week_rmse_is_the_root_mean_square_over_seven_daily_rollouts(models, data):
    model = models["rc"]
    base = 9 * STEPS_PER_WEEK
    squared = []
    for day in range(7):  # one 24 h rollout per day, from the measured 00:00 temperature
        start = base + day * STEPS_PER_DAY
        t0 = torch.tensor([data.t_meas[start]], dtype=DTYPE)
        exo = torch.tensor(data.exo(start, WINDOW)[None], dtype=DTYPE)
        with torch.no_grad():
            pred = model(t0, exo)[0, 1:].numpy()
        truth = data.t_true[start + 1 : start + WINDOW + 1]
        squared.append((pred - truth) ** 2)
    expected = float(np.sqrt(np.concatenate(squared).mean()))
    assert expected > 0.0
    assert rmse_week(model, data, 9) == pytest.approx(expected, rel=1e-12)


def test_gain_profile_tracks_the_midday_peak(models, data):
    rec = gain_recovery(models["greybox"], data)
    assert abs(int(rec.learned_by_hour.argmax()) - int(rec.true_by_hour.argmax())) <= 2
    assert rec.learned_by_hour[3] < 0.3 and rec.true_by_hour[3] == 0.0


def test_report_collects_every_model_and_week(models, data):
    report = evaluate(models, data)
    assert set(report.models) == {"greybox", "rc", "gru"}
    assert all(len(m.week_rmse) == 10 for m in report.models.values())
    assert report.models["greybox"].r is not None and report.models["gru"].r is None


def test_report_text_lists_recovered_and_true_parameters(models, data):
    text = format_report(evaluate(models, data))
    assert "Parameter recovery" in text and "truth" in text
    assert "2.500" in text and "12.000" in text
    assert "black-box GRU" in text and "outage day" in text
