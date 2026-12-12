import math

import torch

from building_heat_model.ode import (
    integrate,
    integrate_linear,
    rk4_heating_slope,
    rk4_linear_coefficients,
    rk4_step,
)

TAU = 30.0


def _decay(y, u):
    return -y / TAU


def _final_error(dt: float, hours: float = 48.0) -> float:
    n = round(hours / dt)
    y0 = torch.tensor([1.0], dtype=torch.float64)
    traj = integrate(_decay, y0, torch.zeros(1, n, 0, dtype=torch.float64), dt)
    return abs(float(traj[0, -1]) - math.exp(-hours / TAU))


def test_rk4_matches_exponential_decay_over_48_hours():
    assert _final_error(0.25) < 1e-8


def test_halving_the_step_cuts_error_by_about_sixteen():
    ratio = _final_error(0.5) / _final_error(0.25)
    assert 14.0 < ratio < 18.0


def test_integrate_returns_initial_value_and_correct_shape():
    y0 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    traj = integrate(_decay, y0, torch.zeros(2, 5, 0, dtype=torch.float64), 0.25)
    assert traj.shape == (2, 6)
    assert torch.equal(traj[:, 0], y0)


def test_input_is_held_constant_within_a_step():
    # dy/dt = u: with the input held over each step the result is the exact running sum of u * dt
    u = torch.tensor([[[1.0], [3.0], [-2.0]]], dtype=torch.float64)
    traj = integrate(lambda y, uk: uk[..., 0], torch.zeros(1, dtype=torch.float64), u, 0.5)
    assert torch.allclose(traj[0], torch.tensor([0.0, 0.5, 2.0, 1.0], dtype=torch.float64))


def test_integration_is_differentiable_in_a_parameter():
    a = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    y0 = torch.tensor([1.0], dtype=torch.float64)
    traj = integrate(lambda y, u: -a * y, y0, torch.zeros(1, 40, 0, dtype=torch.float64), 0.25)
    traj[0, -1].backward()
    # y(T) = exp(-a T), so dy/da = -T exp(-a T)
    expected = -10.0 * math.exp(-0.05 * 10.0)
    assert abs(float(a.grad) - expected) < 1e-7


def test_linear_closed_form_equals_generic_rk4():
    gen = torch.Generator().manual_seed(1)
    a = torch.tensor(0.03, dtype=torch.float64)
    forcing = torch.randn(3, 96, generator=gen, dtype=torch.float64)
    y0 = torch.tensor([20.0, 15.0, 25.0], dtype=torch.float64)
    generic = integrate(lambda y, u: -a * y + u[..., 0], y0, forcing.unsqueeze(-1), 0.25)
    closed = integrate_linear(y0, a, forcing, 0.25)
    assert torch.allclose(generic, closed, atol=1e-12)


def test_rk4_step_float64():
    y = rk4_step(_decay, torch.tensor([1.0], dtype=torch.float64), torch.zeros(0), 0.25)
    assert y.dtype == torch.float64


def test_heating_slope_polynomial_is_positive_in_the_stability_region():
    for h in (0.0, 0.1, 0.25, 1.0, 2.0, 2.5):
        assert rk4_heating_slope(h) > 0.0
    p, s = rk4_linear_coefficients(torch.tensor(0.25, dtype=torch.float64))
    assert abs(float(s) - rk4_heating_slope(0.25)) < 1e-15
    assert 0.0 < float(p) < 1.0
