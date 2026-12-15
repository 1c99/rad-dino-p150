from pathlib import Path

import pytest
import torch

from tt_rad_dino.reference.rad_dino import load_reference

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


@pytest.fixture(scope="session")
def reference():
    torch.manual_seed(0)
    return load_reference()


@pytest.fixture(scope="session")
def sample_paths():
    paths = sorted(SAMPLES.glob("*.jpeg"))
    assert paths, f"no samples in {SAMPLES}; run code/scripts/make_samples.py"
    return paths
