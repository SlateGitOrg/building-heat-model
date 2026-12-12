"""Multiple-shooting training: 24-hour windows that start from the measured temperature."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
from torch import nn

from .data import TRAIN_WEEKS, VAL_WEEK, WINDOW, Dataset, make_windows, window_starts
from .models import BlackBoxGRU, GreyBox, build_model


@dataclass(frozen=True)
class FitConfig:
    seed: int = 0
    epochs: int = 400
    epochs_gru: int = 250
    patience: int = 60
    lr_physics: float = 0.15
    lr_network: float = 0.02
    lr_gru: float = 0.01
    l2_gain: float = 1e-3  # penalty on the mean squared learned gain, kW^2
    train_stride: int = 48
    val_stride: int = 24
    window: int = WINDOW
    grad_clip: float = 1.0


@dataclass
class FitResult:
    kind: str
    model: nn.Module
    best_epoch: int
    best_val_mse: float
    train_history: list[float] = field(default_factory=list)
    val_history: list[float] = field(default_factory=list)


def _window_loss(model: nn.Module, t0, exo, target) -> torch.Tensor:
    pred = model(t0, exo)
    return ((pred[:, 1:] - target[:, 1:]) ** 2).mean()


def fit(kind: str, data: Dataset, cfg: FitConfig | None = None) -> FitResult:
    cfg = cfg or FitConfig()
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    model = build_model(kind)

    train_starts = window_starts(TRAIN_WEEKS[0], TRAIN_WEEKS[-1], cfg.train_stride, cfg.window)
    val_starts = window_starts(VAL_WEEK, VAL_WEEK, cfg.val_stride, cfg.window)
    t0, exo, target = make_windows(data, train_starts, cfg.window)
    v_t0, v_exo, v_target = make_windows(data, val_starts, cfg.window)

    if isinstance(model, BlackBoxGRU):
        model.set_normalisation(exo, target)
        optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr_gru)
    else:
        groups = [{"params": [model.raw_r, model.raw_c], "lr": cfg.lr_physics}]
        if model.gain_net is not None:
            groups.append({"params": model.gain_net.parameters(), "lr": cfg.lr_network})
        optimiser = torch.optim.Adam(groups)

    best_state = copy.deepcopy(model.state_dict())
    best_val, best_epoch, stale = float("inf"), 0, 0
    result = FitResult(kind=kind, model=model, best_epoch=0, best_val_mse=float("inf"))
    epochs = cfg.epochs_gru if isinstance(model, BlackBoxGRU) else cfg.epochs
    for epoch in range(1, epochs + 1):
        model.train()
        optimiser.zero_grad()
        loss = _window_loss(model, t0, exo, target)
        penalised = loss
        if isinstance(model, GreyBox) and model.gain_net is not None:
            penalised = loss + cfg.l2_gain * (model.gain(exo) ** 2).mean()
        penalised.backward()
        if isinstance(model, BlackBoxGRU):
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimiser.step()

        model.eval()
        with torch.no_grad():
            val = float(_window_loss(model, v_t0, v_exo, v_target))
        result.train_history.append(loss.item())
        result.val_history.append(val)
        if val < best_val - 1e-9:
            best_val, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    result.best_epoch, result.best_val_mse = best_epoch, best_val
    return result
