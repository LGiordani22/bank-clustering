"""K-means and the measures that choose the number of groups."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from bank_clustering import config
from bank_clustering.groups import fit, stability, steps, without_groups


def test_known_groups_are_found(separate_points):
    points, truth = separate_points
    assert adjusted_rand_score(truth, fit(points, 4).labels_) == 1


def test_steps_lower_the_loss_and_end_where_nothing_moves(separate_points):
    points, _ = separate_points
    found = steps(points, points[[0, 1, 70, 200]])
    losses = [step.loss for step in found]
    assert all(later <= earlier + 1e-12 for earlier, later in zip(losses, losses[1:]))
    last = found[-1]
    assert np.array([points[last.labels == group].mean(axis=0) for group in range(4)]) == pytest.approx(last.centers)


def test_first_step_by_hand():
    points = np.array([[0.0], [1.0], [9.0], [11.0]])
    found = steps(points, np.array([[0.0], [1.0]]))
    assert found[0].labels.tolist() == [0, 1, 1, 1]
    assert found[1].centers.ravel().tolist() == [0, 7]
    assert found[-1].labels.tolist() == [0, 0, 1, 1]


def test_cloud_without_groups_keeps_the_values_of_every_characteristic(separate_points):
    points, _ = separate_points
    cloud = without_groups(points, np.random.default_rng(0))
    assert np.sort(cloud, axis=0) == pytest.approx(np.sort(points, axis=0))


def test_real_groups_are_stable(separate_points, monkeypatch):
    monkeypatch.setattr(config, "RESAMPLES", 3)
    points, _ = separate_points
    assert stability(points, 4, np.random.default_rng(0)) == 1
