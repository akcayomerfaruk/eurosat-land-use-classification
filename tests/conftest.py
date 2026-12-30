from pathlib import Path

import pytest

from eurosat_land_use.model import load_model

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def trained():
    return load_model(ROOT / "models")
