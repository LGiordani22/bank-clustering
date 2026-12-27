"""Failures of every group, in banks and in dollars."""

import pandas as pd
import pytest

from bank_clustering.outcomes import outcomes


def test_failures_are_counted_in_banks_and_in_dollars():
    groups = pd.Series(["a", "a", "b", "b"])
    fates = pd.DataFrame({"fate": ["failed", "active", "failed", "merged"]})
    table = outcomes(groups, fates, pd.Series([1e6, 5e6, 3e6, 1e6]))
    assert table["failure_rate"].tolist() == [0.5, 0.5]
    assert table["assets_failed"].tolist() == [1, 3]
    assert table["share_of_assets_failed"].tolist() == pytest.approx([0.25, 0.75])
    assert table["merger_rate"].tolist() == [0, 0.5]
