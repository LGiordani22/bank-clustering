"""Principal components: the directions in which the banks differ most."""

import numpy as np
import pandas as pd

from bank_clustering import config


def principal_components(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Weights of the characteristics, position of every bank and share of variance of each component.

    The sign of a component is arbitrary: here its largest weight is positive.
    """
    values, vectors = np.linalg.eigh(np.cov(scores.to_numpy(), rowvar=False, ddof=0))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    largest = np.abs(vectors).argmax(axis=0)
    vectors = vectors * np.sign(vectors[largest, np.arange(len(values))])
    names = pd.RangeIndex(1, len(values) + 1, name="component")
    weights = pd.DataFrame(vectors, index=scores.columns, columns=names)
    return weights, scores @ weights, pd.Series(values / values.sum(), index=names, name="share")


def random_shares(scores: pd.DataFrame, quantile: float = 0.95) -> np.ndarray:
    """Shares of variance reached by chance: every characteristic is shuffled on its own, which breaks every link."""
    generator = np.random.default_rng(config.SEED)
    table = scores.to_numpy()
    shares = [np.linalg.eigvalsh(np.corrcoef(generator.permuted(table, axis=0), rowvar=False))[::-1] / table.shape[1]
              for _ in range(config.PARALLEL_SAMPLES)]
    return np.quantile(shares, quantile, axis=0)


def kept_components(shares: pd.Series, scores: pd.DataFrame) -> int:
    """How many components, from the first, explain more than they would by chance."""
    return int((shares.to_numpy() > random_shares(scores)).cumprod().sum())
