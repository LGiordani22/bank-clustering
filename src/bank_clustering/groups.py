"""Groups of banks with k-means, and the measures that help to choose how many."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from bank_clustering import config


@dataclass(frozen=True)
class Step:
    """One step of k-means: every bank goes to its nearest center."""
    centers: np.ndarray
    labels: np.ndarray
    loss: float  # share of all the differences that remains inside the groups


def fit(points: np.ndarray, count: int, seed: int = config.SEED, starts: int = config.STARTS) -> KMeans:
    """The best of many k-means, each from different random centers."""
    return KMeans(count, n_init=starts, random_state=seed, max_iter=1000, tol=0).fit(points)


def steps(points: np.ndarray, centers: np.ndarray) -> list[Step]:
    """K-means one step at a time from the given centers, until no bank changes group."""
    found = []
    while True:
        distances = ((points[:, None] - centers) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        found.append(Step(centers, labels, distances.min(axis=1).mean() / points.shape[1]))
        if len(found) > 1 and (labels == found[-2].labels).all():
            return found
        centers = np.array([points[labels == group].mean(axis=0) for group in range(len(centers))])


def named_groups(scores: pd.DataFrame) -> pd.Series:
    """The group of every bank, by name."""
    model = fit(scores.to_numpy(), config.GROUPS)
    centers = pd.DataFrame(model.cluster_centers_, columns=scores.columns)
    names = {centers[highest].idxmax(): name for name, highest in config.GROUP_NAMES.items()}
    return pd.Series(pd.Categorical([names[label] for label in model.labels_], list(config.GROUP_NAMES)),
                     index=scores.index, name="group")


def without_groups(points: np.ndarray, generator: np.random.Generator) -> np.ndarray:
    """One single cloud: the characteristics have the same values and nearly the same links as the data, but no groups.

    A normal cloud with the correlations of the ranks lends its order to the real values of every characteristic.
    """
    ranks = norm.ppf(rankdata(points, axis=0) / (len(points) + 1))
    cloud = generator.multivariate_normal(np.zeros(points.shape[1]), np.corrcoef(ranks, rowvar=False), len(points))
    order = cloud.argsort(axis=0).argsort(axis=0)
    return np.take_along_axis(np.sort(points, axis=0), order, axis=0)


def uniform_box(points: np.ndarray, generator: np.random.Generator) -> np.ndarray:
    """Data without groups in the usual way: any value between the lowest and the highest, without links."""
    return generator.uniform(points.min(axis=0), points.max(axis=0), points.shape)


def log_losses(samples: list[np.ndarray], count: int) -> np.ndarray:
    return np.log([fit(sample, count, starts=5).inertia_ for sample in samples])


def stability(points: np.ndarray, count: int, generator: np.random.Generator,
              resamples: int = config.RESAMPLES) -> float:
    """Agreement between the groups found in two random halves of the banks, both extended to all of them."""
    agreements = []
    for _ in range(resamples):
        order = generator.permutation(len(points))
        halves = np.array_split(order, 2)
        labels = [fit(points[half], count, starts=10).predict(points) for half in halves]
        agreements.append(adjusted_rand_score(*labels))
    return float(np.mean(agreements))


def compare_counts(points: np.ndarray) -> pd.DataFrame:
    """Loss, silhouette, gap statistic and stability for each number of groups, on the banks and without groups."""
    generator = np.random.default_rng(config.SEED)
    clouds = [without_groups(points, generator) for _ in range(config.REFERENCE_SAMPLES)]
    boxes = [uniform_box(points, np.random.default_rng(seed)) for seed in range(config.FEWER_SAMPLES)]
    fewer = clouds[:config.FEWER_SAMPLES]
    rows = {}
    for count in config.GROUP_COUNTS:
        model = fit(points, count)
        losses = log_losses(clouds, count)
        rows[count] = {
            "loss": model.inertia_ / points.size,
            "silhouette": silhouette_score(points, model.labels_),
            "silhouette of a cloud": np.mean([silhouette_score(cloud, fit(cloud, count, starts=10).labels_)
                                              for cloud in fewer]),
            "gap": losses.mean() - np.log(model.inertia_),
            "gap error": losses.std() * np.sqrt(1 + 1 / len(clouds)),
            "gap from a box": log_losses(boxes, count).mean() - np.log(model.inertia_),
            "stability": stability(points, count, generator),
            "stability of a cloud": np.mean([stability(cloud, count, generator, config.RESAMPLES // len(fewer))
                                             for cloud in fewer]),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("groups")
