import pytest
import torch

from icl_dynamics.config import load_config
from icl_dynamics.data.omniglot import Dataset


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    torch.set_num_threads(1)


@pytest.fixture(scope="session")
def data():
    return Dataset(load_config("configs/experiments/verification.yaml")["dataset"])


@pytest.fixture
def config():
    return load_config("configs/experiments/verification.yaml")
