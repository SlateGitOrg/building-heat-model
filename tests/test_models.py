import numpy as np
import torch

from building_heat_model.data import DT_H, make_windows
from building_heat_model.evaluate import analytic_heating_slope
from building_heat_model.models import (
    C_MIN,
    R_MIN,
    BlackBoxGRU,
    GreyBox,
    RCOnly,
    build_model,
)
from building_heat_model.ode import integrate


def test_r_and_c_stay_positive_and_above_their_floors_for_any_raw_value():
    m = GreyBox()
    for raw in (-50.0, 0.0, 50.0):
        with torch.no_grad():
            m.raw_r.fill_(raw)
            m.raw_c.fill_(raw)
        assert float(m.r.detach()) >= R_MIN and float(m.c.detach()) >= C_MIN


def test_initial_guess_is_far_from_the_truth():
    m = GreyBox()
    assert abs(float(m.r.detach()) - 1.2) < 1e-9 and abs(float(m.c.detach()) - 6.0) < 1e-9


def test_gain_is_nonnegative_for_random_features():
    m = GreyBox()
    exo = torch.randn(4, 10, 6, dtype=torch.float64) * 5
    assert float(m.gain(exo).detach().min()) >= 0.0
    assert m.gain(exo).shape == (4, 10)


def test_rc_only_has_no_gain_parameters_and_zero_gain():
    m = RCOnly()
    assert m.gain_net is None
    assert sorted(n for n, _ in m.named_parameters()) == ["raw_c", "raw_r"]
    assert float(m.gain(torch.ones(2, 3, 6, dtype=torch.float64)).abs().sum()) == 0.0


def test_greybox_trajectory_equals_generic_rk4_of_the_energy_balance(data):
    m = GreyBox()
    t0, exo, _ = make_windows(data, [10, 500, 3000])
    u = torch.stack([exo[..., 0], exo[..., 1], m.gain(exo)], dim=-1)
    generic = integrate(m._derivative, t0, u, DT_H)
    assert torch.allclose(m(t0, exo), generic, atol=1e-10)


def test_rc_only_with_constant_inputs_relaxes_to_the_steady_state():
    m = RCOnly()
    r, c = float(m.r.detach()), float(m.c.detach())
    exo = torch.zeros(1, 4000, 6, dtype=torch.float64)
    exo[..., 0], exo[..., 1] = 5.0, 3.0
    final = float(m(torch.tensor([10.0], dtype=torch.float64), exo)[0, -1].detach())
    assert abs(final - (5.0 + r * 3.0)) < 1e-6
    assert c > 0


def test_step_matches_a_one_step_forward(data):
    m = GreyBox()
    t0, exo, _ = make_windows(data, [700, 1400], length=4)
    one = m.step(t0, exo[:, 0])
    assert torch.allclose(one, m(t0, exo)[:, 1], atol=1e-12)


def test_autograd_heating_slope_matches_the_closed_form():
    m = GreyBox()
    exo = torch.zeros(1, 2, 6, dtype=torch.float64, requires_grad=True)
    out = m(torch.tensor([20.0], dtype=torch.float64), exo)
    (grad,) = torch.autograd.grad(out[0, 1], exo)
    assert (
        abs(float(grad[0, 0, 1]) - analytic_heating_slope(float(m.r.detach()), float(m.c.detach())))
        < 1e-12
    )
    # the later input cannot change the first step
    assert float(grad[0, 1, 1]) == 0.0


def test_gru_shapes_dtype_and_initial_value(data):
    m = BlackBoxGRU()
    t0, exo, target = make_windows(data, [0, 96, 192])
    m.set_normalisation(exo, target)
    out = m(t0, exo)
    assert out.shape == (3, 97) and out.dtype == torch.float64
    assert torch.equal(out[:, 0], t0)


def test_build_model_rejects_unknown_names():
    assert isinstance(build_model("rc"), RCOnly)
    try:
        build_model("lstm")
    except ValueError as err:
        assert "lstm" in str(err)
    else:
        raise AssertionError("expected ValueError")


def test_models_are_float64():
    for kind in ("greybox", "rc", "gru"):
        assert all(p.dtype == torch.float64 for p in build_model(kind).parameters())
    assert np.dtype("float64") == np.float64
