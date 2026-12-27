"""Principal components against their definition."""

import numpy as np
import pandas as pd
import pytest

from bank_clustering.characteristics import standardize
from bank_clustering.components import kept_components, principal_components


@pytest.fixture
def scores() -> pd.DataFrame:
    """Five characteristics, of which the first two almost repeat each other."""
    values = np.random.default_rng(1).normal(size=(500, 5))
    values[:, 1] = values[:, 0] + 0.2 * values[:, 1]
    return standardize(pd.DataFrame(values, columns=list("abcde")))


def test_components_agree_with_the_singular_values(scores):
    weights, positions, shares = principal_components(scores)
    singular = np.linalg.svd(scores.to_numpy(), compute_uv=False)
    assert shares.to_numpy() == pytest.approx(singular ** 2 / (singular ** 2).sum())
    assert (weights.T @ weights).to_numpy() == pytest.approx(np.eye(5), abs=1e-12)
    assert np.corrcoef(positions, rowvar=False) == pytest.approx(np.eye(5), abs=1e-9)


def test_largest_weight_is_positive(scores):
    weights, _, _ = principal_components(scores)
    assert all(weights[number][weights[number].abs().idxmax()] > 0 for number in weights)


def test_only_the_repeated_characteristic_is_more_than_chance(scores):
    _, _, shares = principal_components(scores)
    assert kept_components(shares, scores) == 1
