"""Choice of the banks and numbers that describe them."""

import numpy as np
import pandas as pd
import pytest

from bank_clustering.characteristics import characteristics, standardize, studied


@pytest.mark.parametrize("change", [{"equity": np.nan}, {"net_loans": 50}, {"deposits": 100}, {"interest_margin": 0}])
def test_banks_that_do_not_lend_or_collect_or_lack_numbers_are_left_out(banks, change):
    for name, value in change.items():
        banks.loc[12, name] = value
    assert studied(banks).index.tolist() == [11, 13]


def test_amounts_become_shares_of_the_assets(banks):
    table = characteristics(banks)
    assert table["construction"].tolist() == [30, 2, 0]
    assert table["homes"].tolist() == [10, 50, 5]
    assert table.loc[11, "capital"] == 9


def test_missing_farm_loans_count_as_zero(banks):
    banks["farm_loans"] = [np.nan, 40, np.nan]
    banks["farmland_loans"] = [np.nan, 60, 20]
    assert characteristics(banks)["farm"].tolist() == [0, 10, 2]


def test_standardized_numbers_have_the_same_scale_and_no_extremes():
    values = pd.DataFrame({"small": np.arange(200.0), "large": 1e6 * np.arange(200.0)})
    values.iloc[-1] = 1e12
    scores = standardize(values)
    assert scores.mean().to_numpy() == pytest.approx(0)
    assert scores.std(ddof=0).to_numpy() == pytest.approx(1)
    assert scores.to_numpy().max() < 2
