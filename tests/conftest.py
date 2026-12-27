"""A small set of invented banks for the tests: none of them needs the downloaded data."""

import numpy as np
import pandas as pd
import pytest

from bank_clustering import config


@pytest.fixture
def banks() -> pd.DataFrame:
    """Three ordinary banks, each with total assets of 1,000."""
    numbers = {name: [0.0] * 3 for name in config.FIELDS.values()}
    table = pd.DataFrame(numbers, index=pd.Index([11, 12, 13], name="certificate")).drop(columns="certificate")
    return table.assign(assets=1000, equity=100, deposits=800, net_loans=600, interest_margin=4.0, leverage_ratio=9.0,
                        construction_loans=[300, 20, 0], home_loans=[100, 500, 50])


@pytest.fixture
def separate_points() -> tuple[np.ndarray, np.ndarray]:
    """Four groups far from each other in five dimensions, and the group of every point."""
    generator = np.random.default_rng(0)
    truth = np.repeat(range(4), 60)
    centers = 12 * np.eye(4, 5)
    return centers[truth] + generator.normal(size=(len(truth), 5)), truth
