"""No bank is lost or left without a group. They need the downloaded data."""

import numpy as np
import pytest

from bank_clustering import config
from bank_clustering.characteristics import left_out
from bank_clustering.data import read_balance_sheets
from bank_clustering.study import load_study

pytestmark = pytest.mark.skipif(not config.BALANCE_SHEETS_FILE.exists(), reason="data not downloaded")


def test_every_bank_is_either_studied_or_left_out_for_a_reason():
    reasons, study = left_out(read_balance_sheets()), load_study()
    assert reasons.index.is_unique
    assert reasons.index[reasons == ""].equals(study.banks.index)


def test_balance_sheets_add_up():
    banks = load_study().banks
    difference = (banks["liabilities"] + banks["equity"] - banks["assets"]).abs() / banks["assets"]
    assert difference.max() < 0.0005
    assert (banks["net_loans"] <= banks["loans"]).all()


def test_every_studied_bank_has_all_the_numbers_and_one_group():
    study = load_study()
    for table in (study.table, study.scores, study.groups, study.fates["fate"], study.positions):
        assert table.index.equals(study.banks.index)
        assert not table.isna().to_numpy().any()


def test_every_bank_is_in_the_group_with_the_nearest_center():
    study = load_study()
    centers = study.scores.groupby(study.groups, observed=True).mean().to_numpy()
    distances = np.linalg.norm(study.scores.to_numpy()[:, None] - centers, axis=2)
    assert (distances.argmin(axis=1) == study.groups.cat.codes).all()
