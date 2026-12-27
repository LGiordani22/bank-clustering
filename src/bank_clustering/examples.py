"""The methods on one and two characteristics, where they can be drawn."""

import pandas as pd

from bank_clustering import plotting
from bank_clustering.components import principal_components
from bank_clustering.groups import fit
from bank_clustering.study import load_study

ONE, TWO = ["construction"], ["construction", "homes"]
GROUPS = 3
LINKED = ["construction", "commercial property"]  # two characteristics that move together


def small_groups(names: list[str]) -> pd.DataFrame:
    """The banks divided by a few characteristics only, with the groups in order of construction loans."""
    study = load_study()
    labels = pd.Series(fit(study.scores[names].to_numpy(), GROUPS).labels_, study.scores.index)
    order = study.table["construction"].groupby(labels).mean().rank().astype(int) - 1
    return study.table[names].assign(group=labels.map(order))


def main() -> None:
    plotting.save_figure(plotting.one_and_two(small_groups(ONE), small_groups(TWO)), "one_and_two")
    points = load_study().scores[LINKED]
    weights, _, shares = principal_components(points)
    plotting.save_figure(plotting.two_components(points, weights, shares), "two_components")
