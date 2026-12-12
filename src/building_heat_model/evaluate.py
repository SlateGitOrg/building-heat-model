"""Out-of-range evaluation: rollout RMSE, parameter recovery and the heating-sign check."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from .data import (
    COL_Q,
    COLD_WEEK,
    DT_H,
    DTYPE,
    N_EXO,
    N_WEEKS,
    STEPS_PER_DAY,
    STEPS_PER_WEEK,
    TRAIN_WEEKS,
    VAL_WEEK,
    WINDOW,
    Dataset,
    make_windows,
    week_slice,
)
from .models import GreyBox
from .ode import rk4_linear_coefficients


def _rmse_over(model: nn.Module, data: Dataset, starts: list[int]) -> float:
    """24-hour-ahead rollout RMSE against the noise-free state, from the measured start."""
    t0, exo, target = make_windows(data, starts, WINDOW, truth=True)
    with torch.no_grad():
        pred = model(t0, exo)
    return float(((pred[:, 1:] - target[:, 1:]) ** 2).mean().sqrt())


def rmse_week(model: nn.Module, data: Dataset, week: int) -> float:
    """RMSE over the seven daily 24-hour rollouts (00:00 starts) of one week."""
    base = week * STEPS_PER_WEEK
    return _rmse_over(model, data, [base + d * STEPS_PER_DAY for d in range(7)])


def rmse_outage_day(model: nn.Module, data: Dataset) -> float:
    return _rmse_over(model, data, [data.outage_day_start])


@dataclass(frozen=True)
class GainRecovery:
    correlation: float
    mean_abs_error_kw: float
    hours: np.ndarray  # 0..23
    learned_by_hour: np.ndarray  # mean learned gain per hour of day on the validation week, kW
    true_by_hour: np.ndarray


def learned_gain(model: GreyBox, data: Dataset, week: int = VAL_WEEK) -> np.ndarray:
    sl = week_slice(week)
    exo = torch.tensor(data.exo(sl.start, STEPS_PER_WEEK), dtype=DTYPE)
    with torch.no_grad():
        return model.gain(exo).numpy()


def gain_recovery(model: GreyBox, data: Dataset, week: int = VAL_WEEK) -> GainRecovery:
    learned = learned_gain(model, data, week)
    true = data.gain_true[week_slice(week)]
    hour = data.hour[week_slice(week)].astype(int)
    hours = np.arange(24)
    return GainRecovery(
        correlation=float(np.corrcoef(learned, true)[0, 1]),
        mean_abs_error_kw=float(np.abs(learned - true).mean()),
        hours=hours,
        learned_by_hour=np.array([learned[hour == h].mean() for h in hours]),
        true_by_hour=np.array([true[hour == h].mean() for h in hours]),
    )


@dataclass(frozen=True)
class HeatingSign:
    total: int
    violations: int
    min_derivative: float

    @property
    def share(self) -> float:
        return self.violations / self.total


def heating_sign_check(model: nn.Module, n: int = 1000, seed: int = 0) -> HeatingSign:
    """dT(t+dt)/dQ(t) by autograd over random states and inputs; a violation is a value <= 0.

    Each sample is a short window with its own initial temperature, weather, time of day and
    heater power, drawn over (and beyond) the ranges seen in the data.
    """
    rng = np.random.default_rng(seed)
    length = 4
    t0 = torch.tensor(rng.uniform(8.0, 28.0, n), dtype=DTYPE)
    ang = rng.uniform(0.0, 2.0 * np.pi, (n, length))
    exo = np.empty((n, length, N_EXO))
    exo[..., 0] = rng.uniform(-15.0, 18.0, (n, length))
    exo[..., COL_Q] = rng.uniform(0.0, 12.0, (n, length))
    exo[..., 2], exo[..., 3] = np.sin(ang), np.cos(ang)
    exo[..., 4] = rng.uniform(0.0, 1.0, (n, length))
    exo[..., 5] = rng.integers(0, 2, (n, length))
    exo_t = torch.tensor(exo, dtype=DTYPE, requires_grad=True)
    pred = model(t0, exo_t)
    (grad,) = torch.autograd.grad(pred[:, 1].sum(), exo_t)
    slope = grad[:, 0, COL_Q].detach().numpy()
    return HeatingSign(
        total=n, violations=int((slope <= 0).sum()), min_derivative=float(slope.min())
    )


def analytic_heating_slope(r: float, c: float) -> float:
    """dT(t+dt)/dQ(t) = (dt/C)(1 - h/2 + h^2/6 - h^3/24) with h = dt/(R C)."""
    _, s = rk4_linear_coefficients(torch.tensor(DT_H / (r * c), dtype=DTYPE))
    return float(DT_H / c * s)


@dataclass
class ModelReport:
    name: str
    week_rmse: list[float]
    outage_rmse: float
    sign: HeatingSign
    r: float | None = None
    c: float | None = None
    gain: GainRecovery | None = None

    @property
    def train_rmse(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.week_rmse[: len(TRAIN_WEEKS)]))))

    @property
    def val_rmse(self) -> float:
        return self.week_rmse[VAL_WEEK]

    @property
    def cold_rmse(self) -> float:
        return self.week_rmse[COLD_WEEK]


@dataclass
class Report:
    r_true: float
    c_true: float
    models: dict[str, ModelReport] = field(default_factory=dict)


def evaluate(models: dict[str, nn.Module], data: Dataset) -> Report:
    report = Report(r_true=data.r_true, c_true=data.c_true)
    for name, model in models.items():
        model.eval()
        entry = ModelReport(
            name=name,
            week_rmse=[rmse_week(model, data, w) for w in range(N_WEEKS)],
            outage_rmse=rmse_outage_day(model, data),
            sign=heating_sign_check(model),
        )
        if isinstance(model, GreyBox):
            entry.r, entry.c = float(model.r.detach()), float(model.c.detach())
            if model.gain_net is not None:
                entry.gain = gain_recovery(model, data)
        report.models[name] = entry
    return report


_LABELS = {"greybox": "grey-box", "rc": "RC only", "gru": "black-box GRU"}


def format_report(report: Report) -> str:
    lines: list[str] = []
    lines.append("Parameter recovery (truth vs fitted)")
    lines.append(f"  {'model':<14}{'R (K/kW)':>12}{'C (kWh/K)':>12}{'gain corr':>12}")
    lines.append(f"  {'truth':<14}{report.r_true:>12.3f}{report.c_true:>12.3f}{'1.000':>12}")
    for name, m in report.models.items():
        if m.r is None:
            continue
        corr = f"{m.gain.correlation:.3f}" if m.gain else "n/a"
        lines.append(f"  {_LABELS.get(name, name):<14}{m.r:>12.3f}{m.c:>12.3f}{corr:>12}")
    lines.append("")
    lines.append("24-hour-ahead rollout RMSE (C)")
    header = f"  {'model':<14}{'train wk1-8':>12}{'val wk9':>10}{'cold wk10':>11}{'outage day':>12}"
    lines.append(header)
    for name, m in report.models.items():
        lines.append(
            f"  {_LABELS.get(name, name):<14}{m.train_rmse:>12.3f}{m.val_rmse:>10.3f}"
            f"{m.cold_rmse:>11.3f}{m.outage_rmse:>12.3f}"
        )
    lines.append("")
    lines.append("Heating-sign check: share of random states with dT(t+dt)/dQ(t) <= 0")
    for name, m in report.models.items():
        lines.append(
            f"  {_LABELS.get(name, name):<14}{m.sign.violations:>5} / {m.sign.total}"
            f"  ({100 * m.sign.share:.1f} %)  min slope {m.sign.min_derivative:+.5f} K/kW"
        )
    return "\n".join(lines)
