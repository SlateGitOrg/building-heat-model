"""Command line: simulate, fit, report and whatif."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from .data import N_WEEKS, STEPS_PER_WEEK, Dataset, week_slice
from .evaluate import evaluate, format_report
from .fit import FitConfig, FitResult, fit
from .models import GreyBox, build_model
from .sim import SimConfig, simulate
from .whatif import compare_schedules, format_whatif

MODELS = ("greybox", "rc", "gru")


def save_checkpoint(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(kind: str, path: Path) -> torch.nn.Module:
    model = build_model(kind)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


def obtain_model(kind: str, data: Dataset, seed: int, checkpoints: Path | None):
    """Load ``<checkpoints>/<kind>.pt`` when it exists, otherwise fit (and save there)."""
    path = checkpoints / f"{kind}.pt" if checkpoints else None
    if path is not None and path.exists():
        return load_checkpoint(kind, path)
    model = fit(kind, data, FitConfig(seed=seed)).model
    if path is not None:
        save_checkpoint(model, path)
    return model


def describe_data(data: Dataset) -> str:
    lines = [f"{data.n_steps} steps at 15 min = {data.n_steps // STEPS_PER_WEEK} weeks"]
    lines.append(
        f"  {'week':<6}{'T_out min':>10}{'T_out mean':>11}{'heating kWh':>13}{'outage h':>10}"
    )
    for w in range(data.n_steps // STEPS_PER_WEEK):
        sl = week_slice(w)
        kwh = float(data.q[sl].sum() * 0.25)
        outage_h = float(data.outage[sl].sum() * 0.25)
        lines.append(
            f"  {w + 1:<6}{data.t_out[sl].min():>10.1f}{data.t_out[sl].mean():>11.1f}"
            f"{kwh:>13.1f}{outage_h:>10.1f}"
        )
    return "\n".join(lines)


def _cmd_simulate(args: argparse.Namespace) -> int:
    data = simulate(SimConfig(seed=args.seed, n_weeks=args.weeks))
    print(describe_data(data))
    if args.out:
        np.savez_compressed(
            args.out,
            t_out=data.t_out,
            irr=data.irr,
            occ=data.occ,
            setpoint=data.setpoint,
            q=data.q,
            gain_true=data.gain_true,
            outage=data.outage,
            t_true=data.t_true,
            t_meas=data.t_meas,
        )
        print(f"wrote {args.out}")
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    data = simulate(SimConfig(seed=args.seed))
    result: FitResult = fit(args.model, data, FitConfig(seed=args.seed))
    print(
        f"{args.model}: best epoch {result.best_epoch} of {len(result.val_history)}, "
        f"validation RMSE {result.best_val_mse**0.5:.4f} C"
    )
    if isinstance(result.model, GreyBox):
        r, c = float(result.model.r.detach()), float(result.model.c.detach())
        print(f"  R = {r:.3f} K/kW (truth {data.r_true}), C = {c:.3f} kWh/K (truth {data.c_true})")
    if args.out:
        save_checkpoint(result.model, Path(args.out))
        print(f"wrote {args.out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    data = simulate(SimConfig(seed=args.seed))
    ckpt = Path(args.checkpoints) if args.checkpoints else None
    models = {kind: obtain_model(kind, data, args.seed, ckpt) for kind in MODELS}
    print(format_report(evaluate(models, data)))
    return 0


def _cmd_whatif(args: argparse.Namespace) -> int:
    data = simulate(SimConfig(seed=args.seed))
    ckpt = Path(args.checkpoints) if args.checkpoints else None
    model = obtain_model(args.model, data, args.seed, ckpt)
    print(format_whatif(compare_schedules(model, data)))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="building-heat-model", description="Grey-box HVAC zone model on synthetic data."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("simulate", help="generate the synthetic building data and summarise it")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weeks", type=int, default=N_WEEKS)
    p.add_argument("--out", help="write the series to a compressed .npz file")
    p.set_defaults(func=_cmd_simulate)

    p = sub.add_parser("fit", help="fit one model by multiple shooting")
    p.add_argument("--model", choices=MODELS, default="greybox")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="save the fitted weights to this .pt file")
    p.set_defaults(func=_cmd_fit)

    p = sub.add_parser("report", help="fit all three models and print the evaluation tables")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoints", help="directory to load fitted weights from, or save them to")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("whatif", help="compare a constant and a setback schedule on a fitted model")
    p.add_argument("--model", choices=("greybox", "rc"), default="greybox")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoints", help="directory to load fitted weights from, or save them to")
    p.set_defaults(func=_cmd_whatif)
    return parser


def main(argv: list[str] | None = None) -> int:
    torch.set_num_threads(1)
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
