"""Fit all three models on the default synthetic building and print the README tables."""

from __future__ import annotations

import torch

from building_heat_model.cli import describe_data
from building_heat_model.evaluate import evaluate, format_report
from building_heat_model.fit import FitConfig, fit
from building_heat_model.sim import SimConfig, simulate
from building_heat_model.whatif import compare_schedules, format_whatif


def main() -> None:
    torch.set_num_threads(1)
    data = simulate(SimConfig(seed=0))
    print(describe_data(data))
    print()
    fits = {kind: fit(kind, data, FitConfig(seed=0)) for kind in ("greybox", "rc", "gru")}
    models = {kind: result.model for kind, result in fits.items()}
    print(format_report(evaluate(models, data)))
    print()
    print(format_whatif(compare_schedules(models["greybox"], data)))


if __name__ == "__main__":
    main()
