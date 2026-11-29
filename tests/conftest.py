from __future__ import annotations

import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def rng() -> random.Random:
    """A seeded random generator, so that every test run sees the same instances."""
    return random.Random(580)


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return ROOT / "data"


@pytest.fixture(scope="session")
def results_dir() -> Path:
    return ROOT / "results"
