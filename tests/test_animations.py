"""The pages show the same results as the tables. They need the downloaded data."""

import numpy as np
import pytest

from bank_clustering import config
from bank_clustering.animations import components_data, groups_data
from bank_clustering.study import load_study

pytestmark = pytest.mark.skipif(not config.BALANCE_SHEETS_FILE.exists(), reason="data not downloaded")


def test_shown_groups_end_in_the_reported_ones():
    data = groups_data(load_study())
    assert data["labels"][-1] == "".join(map(str, load_study().groups.cat.codes))
    assert data["loss"] == sorted(data["loss"], reverse=True)


def test_groups_page_shows_every_failure():
    assert sum(day >= 0 for day in groups_data(load_study())["failed"]) == load_study().failed.sum()


def test_every_number_of_groups_shows_as_many_groups():
    data = groups_data(load_study())["counts"]
    for count, (labels, centers) in enumerate(zip(data["labels"], data["centers"]), 1):
        assert len(set(labels)) == len(centers) == count
        assert {int(label) for label in labels} == set(centers)
    assert data["labels"][config.GROUPS - 1] == "".join(map(str, load_study().groups.cat.codes))


def test_every_characteristic_is_drawn_at_least_once():
    assert {name for view in config.VIEWS for name in view} == set(load_study().scores)


def test_components_page_shows_every_failure_and_every_eigenvalue():
    study, data = load_study(), components_data(load_study())
    assert sum(day >= 0 for day in data["failed"]) == study.failed.sum()
    assert max(data["failed"]) < data["days"]
    assert np.linalg.eigvalsh(data["correlation"])[::-1] == pytest.approx(data["eigenvalues"], abs=0.005)
