import numpy as np
import torch

from building_heat_model.data import make_windows, window_starts
from building_heat_model.evaluate import gain_recovery, rmse_week
from building_heat_model.fit import FitConfig, fit


def test_greybox_recovers_r_and_c_within_15_percent(fits, data):
    m = fits["greybox"].model
    assert abs(float(m.r.detach()) / data.r_true - 1.0) < 0.15
    assert abs(float(m.c.detach()) / data.c_true - 1.0) < 0.15


def test_learned_gain_correlates_with_the_true_solar_plus_occupancy_gain(fits, data):
    rec = gain_recovery(fits["greybox"].model, data)
    assert rec.correlation >= 0.9
    assert rec.mean_abs_error_kw < 0.3
    assert len(rec.hours) == 24


def test_rc_only_validation_rmse_is_at_least_30_percent_worse(models, data):
    gb = rmse_week(models["greybox"], data, 8)
    rc = rmse_week(models["rc"], data, 8)
    assert rc >= 1.3 * gb


def test_two_fits_with_the_same_seed_give_identical_parameters(data):
    cfg = FitConfig(seed=0, epochs=12, patience=12)
    a = fit("greybox", data, cfg).model.state_dict()
    b = fit("greybox", data, cfg).model.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_different_seeds_change_the_network_initialisation(data):
    a = fit("greybox", data, FitConfig(seed=0, epochs=3)).model.gain_net.state_dict()
    b = fit("greybox", data, FitConfig(seed=1, epochs=3)).model.gain_net.state_dict()
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_early_stopping_keeps_the_best_validation_epoch(fits):
    for result in fits.values():
        assert result.best_val_mse == min(result.val_history)
        assert result.val_history[result.best_epoch - 1] == result.best_val_mse


def test_patience_stops_training_when_validation_stalls(data):
    result = fit("rc", data, FitConfig(epochs=400, patience=5, lr_physics=0.0))
    assert len(result.val_history) == 6  # one improvement, then five stale epochs


def test_training_loss_goes_down(fits):
    for result in fits.values():
        assert result.train_history[-1] < 0.1 * result.train_history[0]


def test_windows_start_from_the_measured_temperature_and_span_24_hours(data):
    starts = window_starts(0, 7, 48)
    t0, exo, target = make_windows(data, starts)
    assert exo.shape == (len(starts), 96, 6) and target.shape == (len(starts), 97)
    assert np.allclose(t0.numpy(), data.t_meas[starts])
    assert max(starts) + 96 <= 8 * 672  # training windows never touch the validation week


def test_l2_penalty_shrinks_the_learned_gain(data):
    loose = fit("greybox", data, FitConfig(epochs=25, patience=25, l2_gain=0.0)).model
    tight = fit("greybox", data, FitConfig(epochs=25, patience=25, l2_gain=1.0)).model
    t0, exo, _ = make_windows(data, window_starts(0, 7, 96))
    assert float(tight.gain(exo).detach().mean()) < float(loose.gain(exo).detach().mean())
