"""Zone thermal models: grey-box (RC + learned gain), RC-only and a black-box GRU."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import COL_Q, COL_TOUT, DT_H, DTYPE, N_EXO
from .ode import integrate_linear, rk4_step

# Lower bounds that keep h = dt / (R C) <= 0.25, deep inside RK4's stability region.
R_MIN = 0.5  # K/kW
C_MIN = 2.0  # kWh/K
FEATURE_SLICE = slice(2, N_EXO)  # sin, cos, irradiance, occupancy


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class GainNet(nn.Module):
    """g(features) in kW: hour-of-day sin/cos, irradiance and the occupancy flag -> gain >= 0."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        with torch.no_grad():
            self.net[-1].bias.fill_(-2.0)
            self.net[-1].weight.mul_(0.1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(features)).squeeze(-1)


class GreyBox(nn.Module):
    """dT/dt = (T_out - T)/(R C) + Q/C + g(features)/C, integrated with RK4."""

    name = "greybox"
    has_gain = True

    def __init__(self, r0: float = 1.2, c0: float = 6.0, hidden: int = 16) -> None:
        super().__init__()
        self.raw_r = nn.Parameter(torch.tensor(_inv_softplus(r0 - R_MIN), dtype=DTYPE))
        self.raw_c = nn.Parameter(torch.tensor(_inv_softplus(c0 - C_MIN), dtype=DTYPE))
        self.gain_net = GainNet(hidden) if self.has_gain else None
        self.to(DTYPE)

    @property
    def r(self) -> torch.Tensor:
        return R_MIN + F.softplus(self.raw_r)

    @property
    def c(self) -> torch.Tensor:
        return C_MIN + F.softplus(self.raw_c)

    def gain(self, exo: torch.Tensor) -> torch.Tensor:
        """Learned unmeasured gain in kW for each step of exo (..., L, 6)."""
        if self.gain_net is None:
            return torch.zeros(exo.shape[:-1], dtype=exo.dtype)
        return self.gain_net(exo[..., FEATURE_SLICE])

    def _derivative(self, temp: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        # u = (T_out, Q, g), held constant over the step (zero-order hold)
        return (u[..., 0] - temp) / (self.r * self.c) + (u[..., 1] + u[..., 2]) / self.c

    def _inputs(self, exo: torch.Tensor) -> torch.Tensor:
        return torch.stack([exo[..., COL_TOUT], exo[..., COL_Q], self.gain(exo)], dim=-1)

    def forward(self, t0: torch.Tensor, exo: torch.Tensor) -> torch.Tensor:
        """Temperature trajectory (B, L + 1) from the initial temperature (B,) and exo (B, L, 6)."""
        u = self._inputs(exo)
        forcing = u[..., 0] / (self.r * self.c) + (u[..., 1] + u[..., 2]) / self.c
        return integrate_linear(t0, 1.0 / (self.r * self.c), forcing, DT_H)

    def step(self, temp: torch.Tensor, exo_k: torch.Tensor) -> torch.Tensor:
        """One RK4 step from temp (B,) under the inputs of a single step, exo_k (B, 6)."""
        return rk4_step(self._derivative, temp, self._inputs(exo_k), DT_H)


class RCOnly(GreyBox):
    """The same energy balance with g = 0: no learned gain."""

    name = "rc"
    has_gain = False


class BlackBoxGRU(nn.Module):
    """exogenous inputs + initial temperature -> temperature trajectory, with no physics."""

    name = "gru"
    has_gain = False

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.hidden = hidden
        self.h0 = nn.Linear(1, hidden)
        self.gru = nn.GRU(N_EXO, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.register_buffer("in_mean", torch.zeros(N_EXO))
        self.register_buffer("in_std", torch.ones(N_EXO))
        self.register_buffer("t_stats", torch.tensor([20.0, 3.0]))
        self.to(DTYPE)

    def set_normalisation(self, exo: torch.Tensor, temps: torch.Tensor) -> None:
        flat = exo.reshape(-1, N_EXO)
        self.in_mean.copy_(flat.mean(0))
        self.in_std.copy_(flat.std(0).clamp_min(1e-6))
        self.t_stats.copy_(torch.stack([temps.mean(), temps.std().clamp_min(1e-6)]))

    def forward(self, t0: torch.Tensor, exo: torch.Tensor) -> torch.Tensor:
        mean, std = self.t_stats[0], self.t_stats[1]
        h0 = torch.tanh(self.h0(((t0 - mean) / std).unsqueeze(-1))).unsqueeze(0)
        out, _ = self.gru((exo - self.in_mean) / self.in_std, h0.contiguous())
        temps = mean + std * self.head(out).squeeze(-1)
        return torch.cat([t0.unsqueeze(-1), temps], dim=-1)


def build_model(kind: str) -> nn.Module:
    models = {"greybox": GreyBox, "rc": RCOnly, "gru": BlackBoxGRU}
    if kind not in models:
        raise ValueError(f"unknown model {kind!r}; choose from {sorted(models)}")
    return models[kind]()
