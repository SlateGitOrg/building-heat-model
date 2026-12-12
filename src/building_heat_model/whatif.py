"""What-if rollouts: how a model-predictive controller would use a fitted zone model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import COL_Q, DT_H, DTYPE, STEPS_PER_WEEK, VAL_WEEK, Dataset, week_slice
from .models import GreyBox

COMFORT_FLOOR_C = 20.0  # occupied hours below this count as a comfort violation


@dataclass(frozen=True)
class WhatIfResult:
    name: str
    temperature: np.ndarray  # predicted zone temperature, one value per step plus the start
    heating_kw: np.ndarray
    heating_kwh: float
    violation_hours: float


def constant_schedule(n: int, setpoint: float = 21.0) -> np.ndarray:
    return np.full(n, setpoint)


def setback_schedule(
    n: int, occupied: float = 21.0, setback: float = 16.0, preheat_hour: float = 3.0
) -> np.ndarray:
    """21 C on weekdays from ``preheat_hour`` to 18:00 and 16 C every other hour."""
    k = np.arange(n)
    hour = (k * DT_H) % 24.0
    weekday = ((k // 96) % 7) < 5
    return np.where(weekday & (hour >= preheat_hour) & (hour < 18.0), occupied, setback)


def controller_power(setpoint: torch.Tensor, temp: torch.Tensor, kp: float, q_max: float):
    return (kp * (setpoint - temp)).clamp(0.0, q_max)


def run_whatif(
    model: GreyBox,
    data: Dataset,
    setpoints: np.ndarray,
    name: str,
    week: int = VAL_WEEK,
    comfort_floor: float = COMFORT_FLOOR_C,
) -> WhatIfResult:
    """Roll the model through one week of recorded weather with the heater controller in the loop.

    The week's outdoor temperature, irradiance and occupancy are replayed; the heater power is
    recomputed each step from the model's own predicted temperature and ``setpoints``.
    """
    if len(setpoints) != STEPS_PER_WEEK:
        raise ValueError(f"expected {STEPS_PER_WEEK} setpoints, got {len(setpoints)}")
    sl = week_slice(week)
    exo = torch.tensor(data.exo(sl.start, STEPS_PER_WEEK), dtype=DTYPE)
    sp = torch.tensor(setpoints, dtype=DTYPE)
    temp = torch.tensor([data.t_meas[sl.start]], dtype=DTYPE)
    temps, powers = [float(temp[0])], []
    with torch.no_grad():
        for k in range(STEPS_PER_WEEK):
            q = controller_power(sp[k], temp, data.kp, data.q_max)
            step_exo = exo[k : k + 1].clone()
            step_exo[:, COL_Q] = q
            temp = model.step(temp, step_exo)
            powers.append(float(q[0]))
            temps.append(float(temp[0]))
    temperature = np.array(temps)
    heating = np.array(powers)
    occupied = data.occ[sl] > 0
    violations = occupied & (temperature[1:] < comfort_floor)
    return WhatIfResult(
        name=name,
        temperature=temperature,
        heating_kw=heating,
        heating_kwh=float((heating * DT_H).sum()),
        violation_hours=float(violations.sum() * DT_H),
    )


def compare_schedules(model: GreyBox, data: Dataset, week: int = VAL_WEEK) -> list[WhatIfResult]:
    n = STEPS_PER_WEEK
    return [
        run_whatif(model, data, constant_schedule(n), "constant 21 C", week),
        run_whatif(model, data, setback_schedule(n), "setback 16 C", week),
    ]


def format_whatif(results: list[WhatIfResult]) -> str:
    lines = ["What-if over the validation week (model rollout, controller in the loop)"]
    lines.append(f"  {'schedule':<16}{'heating kWh':>13}{'comfort violation h':>22}")
    for r in results:
        lines.append(f"  {r.name:<16}{r.heating_kwh:>13.1f}{r.violation_hours:>22.2f}")
    if len(results) == 2:
        a, b = results
        lines.append(f"  energy saved by {b.name}: {a.heating_kwh - b.heating_kwh:.1f} kWh")
    return "\n".join(lines)
