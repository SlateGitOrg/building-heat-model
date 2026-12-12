"""Seeded single-zone building simulator at 15-minute steps."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .data import (
    DT_H,
    IRRADIANCE_PEAK_W,
    N_WEEKS,
    STEPS_PER_DAY,
    STEPS_PER_WEEK,
    Dataset,
)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 0
    n_weeks: int = N_WEEKS
    r_true: float = 2.5  # K/kW
    c_true: float = 12.0  # kWh/K
    q_max: float = 12.0  # kW
    kp: float = 40.0  # kW per K of control error
    t_occupied: float = 21.0
    t_setback: float = 16.0
    solar_peak_kw: float = 3.0
    occupancy_kw: float = 1.5
    noise_sd: float = 0.1
    t_init: float = 20.0
    heater_enabled: bool = True
    constant_outdoor: float | None = None
    outdoor_mean_start: float = 8.0
    outdoor_mean_end: float = 6.0
    diurnal_amp: float = 2.5
    ar_phi: float = 0.99
    ar_sd: float = 1.2
    cold_snap: bool = True  # last week is colder than all earlier weeks, with a boiler trip
    cold_snap_drop: float = 8.0  # its minimum sits this far below every earlier reading
    cold_snap_onset_h: float = 42.0  # hours into the week where the cold front starts
    cold_snap_ramp_h: float = 12.0
    outage_start_h: float | None = None  # None: 03:00 on the coldest of Tuesday-Thursday
    outage_hours: float = 10.0


def is_weekday(day_index: np.ndarray) -> np.ndarray:
    return (day_index % 7) < 5  # day 0 is a Monday


def occupancy(n: int) -> np.ndarray:
    k = np.arange(n)
    hour = (k * DT_H) % 24.0
    weekday = is_weekday(k // STEPS_PER_DAY)
    return (weekday & (hour >= 8.0) & (hour < 18.0)).astype(float)


def setpoint_schedule(n: int, t_occ: float, t_set: float) -> np.ndarray:
    """Occupied setpoint from Sunday 20:00 (12 h of pre-heat) to Friday 18:00, setback otherwise."""
    k = np.arange(n)
    hour = (k * DT_H) % 24.0
    day = k // STEPS_PER_DAY
    work_hours = is_weekday(day) & (hour < 18.0)
    evening_before = is_weekday(day + 1) & (hour >= 20.0)
    return np.where(work_hours | evening_before, t_occ, t_set)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    eps = rng.standard_normal(n) * sd * np.sqrt(1.0 - phi**2)
    out = np.empty(n)
    out[0] = rng.standard_normal() * sd
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _cold_front(cfg: SimConfig, week_weather: np.ndarray, floor: float) -> np.ndarray:
    """Offset (>= 0) for the last week so its minimum is exactly ``floor`` (bisection)."""
    t = np.arange(len(week_weather)) * DT_H
    ramp = _smoothstep((t - cfg.cold_snap_onset_h) / cfg.cold_snap_ramp_h)
    lo, hi = 0.0, 60.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if (week_weather - mid * ramp).min() > floor:
            lo = mid
        else:
            hi = mid
    return hi * ramp


def _weather(cfg: SimConfig, rng: np.random.Generator, n: int) -> np.ndarray:
    if cfg.constant_outdoor is not None:
        return np.full(n, float(cfg.constant_outdoor))
    k = np.arange(n)
    t_h = k * DT_H
    hour = t_h % 24.0
    seasonal = np.interp(t_h, [0.0, 9 * 168.0], [cfg.outdoor_mean_start, cfg.outdoor_mean_end])
    diurnal = cfg.diurnal_amp * np.cos(2.0 * np.pi * (hour - 15.0) / 24.0)
    out = seasonal + diurnal + _ar1(rng, n, cfg.ar_phi, cfg.ar_sd)
    if cfg.cold_snap and cfg.n_weeks > 1:
        last = slice((cfg.n_weeks - 1) * STEPS_PER_WEEK, n)
        floor = out[: last.start].min() - cfg.cold_snap_drop
        out[last] = out[last] - _cold_front(cfg, out[last], floor)
    return out


def _irradiance(cfg: SimConfig, rng: np.random.Generator, n: int) -> np.ndarray:
    """Clear-sky winter irradiance times a slowly varying cloud factor, as a fraction of peak."""
    hour = (np.arange(n) * DT_H) % 24.0
    clear = np.clip(np.sin(np.pi * (hour - 7.5) / 9.0), 0.0, None)
    clear = np.where((hour >= 7.5) & (hour <= 16.5), clear, 0.0)
    z = _ar1(rng, n, 0.98, 1.0)
    cloud = 1.0 / (1.0 + np.exp(-(1.2 * z + 0.3)))
    return clear * cloud


def simulate(cfg: SimConfig | None = None) -> Dataset:
    cfg = cfg or SimConfig()
    n = cfg.n_weeks * STEPS_PER_WEEK
    rng = np.random.default_rng(cfg.seed)
    t_out = _weather(cfg, rng, n)
    irr = _irradiance(cfg, rng, n)
    occ = occupancy(n)
    setpoint = setpoint_schedule(n, cfg.t_occupied, cfg.t_setback)
    gain = cfg.solar_peak_kw * irr + cfg.occupancy_kw * occ

    outage = np.zeros(n, dtype=bool)
    if cfg.cold_snap and cfg.n_weeks > 1:
        week0 = (cfg.n_weeks - 1) * STEPS_PER_WEEK
        length = int(round(cfg.outage_hours / DT_H))
        if cfg.outage_start_h is None:
            starts = [week0 + d * STEPS_PER_DAY + int(3.0 / DT_H) for d in (1, 2, 3)]
            start = min(starts, key=lambda s: (t_out[s : s + length].mean(), s))
        else:
            start = week0 + int(round(cfg.outage_start_h / DT_H))
        outage[start : start + length] = True

    decay = np.exp(-DT_H / (cfg.r_true * cfg.c_true))
    t_true = np.empty(n + 1)
    q = np.zeros(n)
    t_true[0] = cfg.t_init
    for k in range(n):
        if cfg.heater_enabled and not outage[k]:
            q[k] = min(max(cfg.kp * (setpoint[k] - t_true[k]), 0.0), cfg.q_max)
        forced = t_out[k] + cfg.r_true * (q[k] + gain[k])
        t_true[k + 1] = decay * t_true[k] + (1.0 - decay) * forced
    t_meas = t_true + rng.standard_normal(n + 1) * cfg.noise_sd
    return Dataset(
        t_out=t_out,
        irr=irr,
        occ=occ,
        setpoint=setpoint,
        q=q,
        gain_true=gain,
        outage=outage,
        t_true=t_true,
        t_meas=t_meas,
        r_true=cfg.r_true,
        c_true=cfg.c_true,
        q_max=cfg.q_max,
        kp=cfg.kp,
    )


def with_config(cfg: SimConfig, **changes) -> SimConfig:
    return replace(cfg, **changes)


__all__ = ["IRRADIANCE_PEAK_W", "SimConfig", "occupancy", "setpoint_schedule", "simulate"]
