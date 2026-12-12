"""Fixed-step RK4 in PyTorch with zero-order-hold inputs. Differentiable end to end."""

from __future__ import annotations

from collections.abc import Callable

import torch

Derivative = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def rk4_step(f: Derivative, y: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
    """One classical Runge-Kutta step with the input u held constant over the step."""
    k1 = f(y, u)
    k2 = f(y + 0.5 * dt * k1, u)
    k3 = f(y + 0.5 * dt * k2, u)
    k4 = f(y + dt * k3, u)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate(f: Derivative, y0: torch.Tensor, u: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate dy/dt = f(y, u_k) over L steps.

    y0 has shape (B,), u has shape (B, L, K) (K may be 0). Returns (B, L + 1), starting at y0.
    """
    ys = [y0]
    y = y0
    for k in range(u.shape[-2]):
        y = rk4_step(f, y, u[..., k, :], dt)
        ys.append(y)
    return torch.stack(ys, dim=-1)


def rk4_heating_slope(h: float) -> float:
    """d y_{k+1} / d (forcing) for dy/dt = -a y + forcing, as a multiple of dt: h = a dt.

    Equals 1 - h/2 + h^2/6 - h^3/24, positive for every h inside RK4's stability region.
    """
    return 1.0 - h / 2.0 + h**2 / 6.0 - h**3 / 24.0


def rk4_linear_coefficients(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """RK4 applied to dy/dt = -a y + F with F held constant: y' = p y + dt s F, h = a dt.

    p = 1 - h + h^2/2 - h^3/6 + h^4/24 and s = 1 - h/2 + h^2/6 - h^3/24 (the polynomial above).
    """
    p = 1.0 - h + h**2 / 2.0 - h**3 / 6.0 + h**4 / 24.0
    s = 1.0 - h / 2.0 + h**2 / 6.0 - h**3 / 24.0
    return p, s


def integrate_linear(y0: torch.Tensor, a: torch.Tensor, forcing: torch.Tensor, dt: float):
    """Closed form of ``integrate`` for dy/dt = -a y + F_k: the same RK4 numbers, one matmul.

    y0 (B,), a scalar tensor, forcing (B, L). Returns (B, L + 1). The recurrence
    y_{k+1} = p y_k + dt s F_k unrolls to y_k = p^k y_0 + dt s sum_{j<k} p^(k-1-j) F_j.
    """
    p, s = rk4_linear_coefficients(a * dt)
    n = forcing.shape[-1]
    k = torch.arange(n + 1, dtype=y0.dtype)
    lag = k.unsqueeze(1) - 1.0 - k[:n].unsqueeze(0)  # (n + 1, n): k - 1 - j
    weights = torch.where(lag >= 0, p ** lag.clamp_min(0.0), torch.zeros_like(lag))
    free = y0.unsqueeze(-1) * p**k
    return free + dt * s * (forcing @ weights.T)
