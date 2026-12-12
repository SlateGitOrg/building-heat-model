import numpy as np

from building_heat_model.data import STEPS_PER_DAY, STEPS_PER_WEEK, week_slice
from building_heat_model.sim import SimConfig, occupancy, setpoint_schedule, simulate


def test_unforced_zone_closes_63_percent_of_the_gap_after_one_tau():
    cfg = SimConfig(
        n_weeks=1,
        heater_enabled=False,
        solar_peak_kw=0.0,
        occupancy_kw=0.0,
        constant_outdoor=0.0,
        noise_sd=0.0,
        t_init=20.0,
        cold_snap=False,
    )
    d = simulate(cfg)
    tau_steps = int(round(cfg.r_true * cfg.c_true / 0.25))
    closed = (d.t_true[0] - d.t_true[tau_steps]) / (d.t_true[0] - 0.0)
    assert abs(closed - 0.632) < 0.01 * 0.632
    assert np.all(d.q == 0.0)


def test_same_seed_gives_identical_series_and_other_seeds_differ():
    a, b, c = simulate(SimConfig(seed=3)), simulate(SimConfig(seed=3)), simulate(SimConfig(seed=4))
    assert np.array_equal(a.t_meas, b.t_meas) and np.array_equal(a.t_out, b.t_out)
    assert not np.array_equal(a.t_out, c.t_out)


def test_dataset_has_ten_weeks_of_quarter_hour_steps(data):
    assert data.n_steps == 6720 == 10 * STEPS_PER_WEEK
    assert len(data.t_true) == len(data.t_meas) == 6721


def test_controller_holds_occupied_hours_within_half_a_degree_outside_the_outage(data):
    keep = data.occ > 0
    # leave out the outage and the recovery, until the zone is back within 0.5 C of 21 C
    start = int(np.flatnonzero(data.outage)[0])
    end = int(np.flatnonzero(data.outage)[-1])
    recovered = end + int(np.flatnonzero(data.t_true[end:] >= 20.5)[0])
    keep[start : recovered + 1] = False
    assert keep.sum() > 1800
    err = np.abs(data.t_true[:-1][keep] - data.setpoint[keep])
    assert err.max() <= 0.5


def test_heater_power_is_bounded_and_saturates_at_the_maximum(data):
    assert data.q.min() >= 0.0
    assert data.q.max() == data.q_max == 12.0


def test_boiler_trip_lasts_ten_hours_in_the_cold_week_and_forces_zero_heat(data):
    idx = np.flatnonzero(data.outage)
    assert len(idx) == 40
    assert np.all(np.diff(idx) == 1)
    assert idx[0] >= 9 * STEPS_PER_WEEK
    assert np.all(data.q[idx] == 0.0)
    # the zone free-floats below every temperature seen in the training and validation weeks
    assert data.t_true[idx[-1] + 1] < data.t_true[: 9 * STEPS_PER_WEEK].min() - 0.3


def test_cold_snap_minimum_is_eight_degrees_below_every_earlier_reading(data):
    earlier = data.t_out[: 9 * STEPS_PER_WEEK].min()
    cold = data.t_out[week_slice(9)].min()
    assert abs((earlier - cold) - 8.0) < 1e-6


def test_noise_has_the_stated_standard_deviation(data):
    resid = data.t_meas - data.t_true
    assert abs(resid.std() - 0.1) < 0.005
    assert abs(resid.mean()) < 0.005


def test_gain_is_solar_plus_weekday_occupancy(data):
    expected = 3.0 * data.irr + 1.5 * data.occ
    assert np.allclose(data.gain_true, expected)
    assert 2.4 < data.irr.max() * 3.0 <= 3.0  # solar peaks near 3 kW on clear days


def test_occupancy_is_08_to_18_on_weekdays_only():
    occ = occupancy(7 * STEPS_PER_DAY)
    per_day = occ.reshape(7, STEPS_PER_DAY)
    assert np.all(per_day[:5].sum(axis=1) == 40)  # 10 h of 15-min steps
    assert np.all(per_day[5:] == 0)
    assert per_day[0, 8 * 4] == 1 and per_day[0, 8 * 4 - 1] == 0 and per_day[0, 18 * 4] == 0


def test_setpoint_program_uses_both_levels_with_a_weekend_setback():
    sp = setpoint_schedule(7 * STEPS_PER_DAY, 21.0, 16.0)
    assert set(np.unique(sp)) == {16.0, 21.0}
    assert sp[5 * STEPS_PER_DAY + 40] == 16.0  # Saturday noon
    assert sp[2 * STEPS_PER_DAY + 40] == 21.0  # Wednesday morning
    assert sp[6 * STEPS_PER_DAY + 20 * 4] == 21.0  # Sunday 20:00 pre-heat


def test_irradiance_is_zero_at_night_and_bounded(data):
    night = (data.hour < 7.0) | (data.hour > 17.0)
    assert np.all(data.irr[night] == 0.0)
    assert 0.0 <= data.irr.min() and data.irr.max() <= 1.0
