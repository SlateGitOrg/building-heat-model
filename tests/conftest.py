import numpy as np
import pytest
import torch

from building_heat_model.fit import FitConfig, fit
from building_heat_model.sim import SimConfig, simulate

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def _seeds():
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def data():
    return simulate(SimConfig(seed=0))


@pytest.fixture(scope="session")
def fits(data):
    """Each model is fitted once per session (seed 0)."""
    return {kind: fit(kind, data, FitConfig(seed=0)) for kind in ("greybox", "rc", "gru")}


@pytest.fixture(scope="session")
def models(fits):
    return {kind: result.model for kind, result in fits.items()}
