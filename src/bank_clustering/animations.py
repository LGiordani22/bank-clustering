"""Two pages that move.

groups:     k-means with more and more groups, the measures that lead to four, k-means step by step, then the failures
components: correlations, eigenvalues and eigenvectors, which become the axes; then the years pass and some banks fail
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from bank_clustering import config
from bank_clustering.components import random_shares
from bank_clustering.groups import Step, fit, steps
from bank_clustering.study import Study, load_study
from bank_clustering.tables import read_table


def whole(values: np.ndarray, scale: float = 100) -> list:
    """Whole numbers take less room in the page."""
    return np.round(np.asarray(values) * scale).astype(int).tolist()


def shown_steps(study: Study) -> list[Step]:
    """K-means from random banks as centers, with the groups in the order of their names."""
    points = study.scores.to_numpy()
    start = np.random.default_rng(config.ANIMATION_START).choice(len(points), config.GROUPS, replace=False)
    found = steps(points, points[start])
    names = pd.crosstab(found[-1].labels, study.groups.cat.codes).idxmax(axis=1).to_numpy()
    order = np.argsort(names)
    return [Step(step.centers[order], names[step.labels], step.loss) for step in found]


def matched(labels: np.ndarray, others: np.ndarray, colors: list[int], spare: int) -> list[int]:
    """Color of every group, taken from the most similar one of another division; a group without a match is new."""
    shared = np.zeros((labels.max() + 1, others.max() + 1))
    np.add.at(shared, (labels, others), 1)
    found = [spare] * len(shared)
    for group, other in zip(*linear_sum_assignment(-shared)):
        found[group] = colors[other]
    return found


def divisions(study: Study) -> dict[int, tuple[np.ndarray, dict[int, np.ndarray]]]:
    """Groups and centers for every number of groups; a group keeps its color when the number changes."""
    points = study.scores.to_numpy()
    labels = {count: fit(points, count).labels_ for count in config.GROUP_COUNTS} | {1: np.zeros(len(points), int)}
    labels[config.GROUPS] = study.groups.cat.codes.to_numpy()
    colors = {config.GROUPS: list(range(config.GROUPS))}
    for count in range(config.GROUPS - 1, 0, -1):
        colors[count] = matched(labels[count], labels[count + 1], colors[count + 1], 0)
    for count in range(config.GROUPS + 1, max(labels) + 1):
        colors[count] = matched(labels[count], labels[count - 1], colors[count - 1], count - 1)
    return {count: (np.array(colors[count])[labels[count]],
                    {color: points[labels[count] == group].mean(axis=0) for group, color in enumerate(colors[count])})
            for count in sorted(labels)}


def counts_data(study: Study, axes: np.ndarray) -> dict:
    """What the page shows for every number of groups, from one: groups, centers and the three measures."""
    table = read_table("number_of_groups", "groups")
    found = divisions(study)
    return {"labels": ["".join(map(str, labels)) for labels, _ in found.values()],
            "centers": [{color: whole(center @ axes) for color, center in centers.items()}
                        for _, centers in found.values()],
            "loss": [1, *table["loss"].round(4)], "gap": [None, *table["gap"].round(4)],
            "stability": [None, *table["stability"].round(4)]}


def failure_days(study: Study) -> list[int]:
    """Days from the start of the period to the failure of every bank, -1 if it did not fail."""
    first = pd.Timestamp(config.OUTCOME_YEARS[0], 1, 1)
    return (study.fates["date"] - first).dt.days.where(study.failed, -1).astype(int).tolist()


def groups_data(study: Study) -> dict:
    """Positions on the first three components, the numbers of groups tried, k-means step by step, and the failures."""
    axes = study.weights.iloc[:, :3].to_numpy()
    found = shown_steps(study)
    return {"names": list(config.GROUP_NAMES), "seen": round(study.shares.iloc[:3].sum(), 4),
            "counts": counts_data(study, axes),
            "points": whole(study.positions.iloc[:, :3]),
            "centers": [whole(step.centers @ axes) for step in found],
            "labels": ["".join(map(str, step.labels)) for step in found],
            "loss": [round(float(step.loss), 5) for step in found], "failed": failure_days(study),
            "assets": whole(study.banks["assets"] / 1e6)}


def components_data(study: Study) -> dict:
    """What the second page shows, from three characteristics at a time to the day on which every bank failed."""
    first = pd.Timestamp(config.OUTCOME_YEARS[0], 1, 1)
    last = pd.Timestamp(config.OUTCOME_YEARS[1] + 1, 1, 1)
    size = study.scores.shape[1]
    return {"names": list(config.GROUP_NAMES), "features": list(study.scores),
            "views": [{"names": view, "points": whole(study.scores[list(view)])} for view in config.VIEWS],
            "meanings": config.COMPONENT_MEANINGS, "points": whole(study.positions.iloc[:, :3]),
            "correlation": np.corrcoef(study.scores, rowvar=False).round(3).tolist(),
            "eigenvalues": (size * study.shares).round(4).tolist(),
            "chance": (size * random_shares(study.scores)).round(4).tolist(),
            "groups": "".join(map(str, study.groups.cat.codes)), "failed": failure_days(study),
            "assets": whole(study.banks["assets"] / 1e6, 1000), "years": list(config.OUTCOME_YEARS),
            "days": (last - first).days}


def save_page(name: str, data: dict) -> None:
    """A page that opens in any browser without a connection: the template with code and data written inside."""
    config.ANIMATIONS_DIR.mkdir(parents=True, exist_ok=True)
    page, cloud = (Path(__file__).with_name(file).read_text(encoding="utf-8") for file in (f"{name}.html", "cloud.js"))
    data = f"window.DATA = {json.dumps(data, separators=(',', ':'))};"
    page = page.replace("/*CLOUD*/", cloud).replace("/*DATA*/", data)
    (config.ANIMATIONS_DIR / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")


def main() -> None:
    study = load_study()
    save_page("groups", groups_data(study))
    save_page("components", components_data(study))
