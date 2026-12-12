import numpy as np
import pytest

from building_heat_model.data import STEPS_PER_WEEK
from building_heat_model.whatif import (
    compare_schedules,
    constant_schedule,
    format_whatif,
    run_whatif,
    setback_schedule,
)


def test_setback_uses_less_heating_energy_than_a_constant_21(models, data):
    constant, setback = compare_schedules(models["greybox"], data)
    assert setback.heating_kwh < constant.heating_kwh
    assert constant.violation_hours == 0.0


def test_reported_energy_is_the_sum_of_power_times_the_step(models, data):
    # Re-derive the heater power from the reported temperatures with a plain loop, then
    # accumulate energy one step at a time; none of this reuses heating_kw or heating_kwh.
    sp = setback_schedule(STEPS_PER_WEEK)
    result = run_whatif(models["greybox"], data, sp, "setback")
    energy = 0.0
    for k in range(STEPS_PER_WEEK):
        q = min(max(data.kp * (sp[k] - result.temperature[k]), 0.0), data.q_max)
        energy += q * 0.25
    assert abs(result.heating_kwh - energy) < 1e-9


def test_constant_full_power_gives_a_hand_computed_energy(models, data):
    # A setpoint far above the zone saturates the heater: 12 kW for 168 h = 2016 kWh exactly.
    result = run_whatif(models["greybox"], data, constant_schedule(STEPS_PER_WEEK, 1000.0), "max")
    assert data.q_max == 12.0
    assert np.all(result.heating_kw == data.q_max)
    assert result.heating_kwh == pytest.approx(12.0 * 168.0, abs=1e-9)


def test_heater_power_respects_the_limits_and_the_series_lengths(models, data):
    result = run_whatif(models["rc"], data, constant_schedule(STEPS_PER_WEEK), "c")
    assert result.heating_kw.min() >= 0.0 and result.heating_kw.max() <= data.q_max
    assert (
        len(result.heating_kw) == STEPS_PER_WEEK and len(result.temperature) == STEPS_PER_WEEK + 1
    )


def test_setback_schedule_levels_and_hours():
    sp = setback_schedule(STEPS_PER_WEEK)
    assert set(np.unique(sp)) == {16.0, 21.0}
    assert sp[3 * 4] == 21.0 and sp[3 * 4 - 1] == 16.0  # pre-heat starts at 03:00 Monday
    assert sp[18 * 4] == 16.0 and sp[5 * 96] == 16.0


def test_comfort_violations_are_counted_in_occupied_hours_only(models, data):
    cold = run_whatif(models["greybox"], data, constant_schedule(STEPS_PER_WEEK, 12.0), "cold")
    # 12 C everywhere: every occupied step (5 days x 10 h) is below the 20 C comfort floor
    assert cold.violation_hours == pytest.approx(50.0)


def test_wrong_length_schedule_is_rejected(models, data):
    with pytest.raises(ValueError):
        run_whatif(models["greybox"], data, np.ones(10), "bad")


def test_format_lists_both_schedules_and_the_saving(models, data):
    text = format_whatif(compare_schedules(models["greybox"], data))
    assert "constant 21 C" in text and "setback 16 C" in text and "saved" in text
