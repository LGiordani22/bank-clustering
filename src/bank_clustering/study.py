"""Everything that is known about the banks studied, computed once from the stored data."""

from dataclasses import dataclass
from functools import cache

import pandas as pd

from bank_clustering import config
from bank_clustering.characteristics import characteristics, standardize, studied
from bank_clustering.components import principal_components
from bank_clustering.data import read_balance_sheets, read_fates
from bank_clustering.groups import named_groups


@dataclass(frozen=True)
class Study:
    """One row per bank in every table, in the same order."""
    banks: pd.DataFrame      # balance sheets
    table: pd.DataFrame      # characteristics, in per cent
    scores: pd.DataFrame     # characteristics, standardized
    groups: pd.Series        # name of the group
    fates: pd.DataFrame      # what happened later, never used to form the groups
    weights: pd.DataFrame    # weight of every characteristic in every component
    positions: pd.DataFrame  # position of the banks on the components
    shares: pd.Series        # share of variance of every component

    @property
    def failed(self) -> pd.Series:
        return self.fates["fate"] == "failed"

    @property
    def years_open(self) -> pd.Series:
        return (pd.Timestamp(config.BALANCE_SHEET_DATE) - self.banks["established"]).dt.days / 365.25


@cache
def load_study() -> Study:
    banks = studied(read_balance_sheets())
    table = characteristics(banks)
    scores = standardize(table)
    return Study(banks, table, scores, named_groups(scores), read_fates().loc[banks.index],
                 *principal_components(scores))
