import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volsurface.config import Config           # noqa: E402
from volsurface.data.synthetic import load_chain as synthetic_chain  # noqa: E402
from volsurface.preprocess import build_slices  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = Config()
    c.filters.max_vol_spread = 0.6     # synthetic spreads are wide in the wings
    return c


@pytest.fixture(scope="session")
def clean_chain():
    return synthetic_chain(noise_bp=1.0, seed=11)


@pytest.fixture(scope="session")
def slices(clean_chain, cfg):
    return build_slices(clean_chain, cfg, verbose=False)


@pytest.fixture(scope="session")
def noisy_slices(cfg):
    return build_slices(synthetic_chain(noise_bp=40.0, seed=3), cfg, verbose=False)
