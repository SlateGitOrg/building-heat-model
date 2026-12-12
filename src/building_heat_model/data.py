"""Dataset container and the window helpers shared by training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

DT_H = 0.25  # step length in hours
STEPS_PER_DAY = 96
STEPS_PER_WEEK = 672
N_WEEKS = 10
TRAIN_WEEKS = tuple(range(8))
VAL_WEEK = 8
COLD_WEEK = 9
WINDOW = STEPS_PER_DAY  # 24-hour multiple-shooting window
DTYPE = torch.float64

# Columns of the exogenous input tensor handed to every model.
COL_TOUT, COL_Q, COL_SIN, COL_COS, COL_IRR, COL_OCC = range(6)
N_EXO = 6
IRRADIANCE_PEAK_W = 800.0


@dataclass(frozen=True)
class Dataset:
    """One simulated run. Arrays of length n are per step; temperatures have n + 1 points."""

    t_out: np.ndarray  # outdoor temperature, C
    irr: np.ndarray  # irradiance as a fraction of the 800 W/m2 clear-sky peak
    occ: np.ndarray  # 1.0 while the weekday occupancy gain is on
    setpoint: np.ndarray  # controller setpoint, C
    q: np.ndarray  # heating power applied over each step, kW
    gain_true: np.ndarray  # true unmetered gain (solar + occupancy), kW
    outage: np.ndarray  # True while the boiler is tripped
    t_true: np.ndarray  # noise-free zone temperature, C
    t_meas: np.ndarray  # sensor reading, C
    r_true: float
    c_true: float
    q_max: float
    kp: float

    @property
    def n_steps(self) -> int:
        return len(self.t_out)

    @property
    def hour(self) -> np.ndarray:
        return (np.arange(self.n_steps) * DT_H) % 24.0

    @property
    def outage_day_start(self) -> int:
        """First step of the day that contains the first outage step."""
        first = int(np.flatnonzero(self.outage)[0])
        return (first // STEPS_PER_DAY) * STEPS_PER_DAY

    def exo(self, start: int, length: int) -> np.ndarray:
        """Exogenous inputs for steps [start, start + length): shape (length, N_EXO)."""
        sl = slice(start, start + length)
        ang = 2.0 * np.pi * self.hour[sl] / 24.0
        return np.stack(
            [self.t_out[sl], self.q[sl], np.sin(ang), np.cos(ang), self.irr[sl], self.occ[sl]],
            axis=-1,
        )


def make_windows(
    data: Dataset, starts: list[int] | np.ndarray, length: int = WINDOW, truth: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initial temperature (B,), exogenous inputs (B, L, 6) and target temperatures (B, L + 1).

    The initial temperature is always the sensor reading; targets are the readings unless
    ``truth`` asks for the noise-free state.
    """
    series = data.t_true if truth else data.t_meas
    t0 = torch.tensor([data.t_meas[s] for s in starts], dtype=DTYPE)
    exo = torch.tensor(np.stack([data.exo(s, length) for s in starts]), dtype=DTYPE)
    target = torch.tensor(np.stack([series[s : s + length + 1] for s in starts]), dtype=DTYPE)
    return t0, exo, target


def week_slice(week: int) -> slice:
    return slice(week * STEPS_PER_WEEK, (week + 1) * STEPS_PER_WEEK)


def window_starts(first_week: int, last_week: int, stride: int, length: int = WINDOW) -> list[int]:
    """Window starts covering weeks first_week..last_week (inclusive), each fully inside them."""
    lo = first_week * STEPS_PER_WEEK
    hi = (last_week + 1) * STEPS_PER_WEEK - length
    return list(range(lo, hi + 1, stride))
