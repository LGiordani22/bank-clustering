"""From the balance sheet of a bank to the numbers that describe it."""

import pandas as pd

from bank_clustering import config


def left_out(banks: pd.DataFrame) -> pd.Series:
    """Why a bank is not studied, empty if it is; the first reason that applies counts."""
    reasons = pd.Series("", index=banks.index, name="reason")
    for reason, applies in {
        "branch of a foreign bank": banks["equity"].isna(),  # it has no capital of its own
        "hardly lends": banks["net_loans"] <= config.SMALLEST_LOANS * banks["assets"],
        "hardly collects deposits": banks["deposits"] <= config.SMALLEST_DEPOSITS * banks["assets"],
        "income missing": banks["interest_margin"] == 0,  # written as zero
    }.items():
        reasons[applies & (reasons == "")] = reason
    return reasons


def studied(banks: pd.DataFrame) -> pd.DataFrame:
    """The banks that collect deposits and lend them."""
    return banks[left_out(banks) == ""]


def characteristics(banks: pd.DataFrame) -> pd.DataFrame:
    """The numbers compared by the algorithms, in per cent. Size is left out: only the kind of business counts."""
    share = 100 / banks["assets"]
    farm = banks["farm_loans"].fillna(0) + banks["farmland_loans"].fillna(0)  # savings banks do not report them
    return pd.DataFrame({
        "capital": banks["leverage_ratio"],
        "construction": banks["construction_loans"] * share,
        "commercial property": (banks["commercial_property_loans"] + banks["apartment_building_loans"]) * share,
        "homes": banks["home_loans"] * share,
        "business": banks["business_loans"] * share,
        "consumer": banks["consumer_loans"] * share,
        "farm": farm * share,
        "securities": banks["securities"] * share,
        "bad loans": banks["bad_loans"],
        "profit": banks["return_on_assets"],
        "margin": banks["interest_margin"],
        "core deposits": banks["core_deposits"] * share,
        "brokered deposits": banks["brokered_deposits"] * share,
    })


def standardize(table: pd.DataFrame) -> pd.DataFrame:
    """Extreme values brought back to the clipping quantiles, then every column with mean 0 and variance 1."""
    low, high = (table.quantile(quantile) for quantile in config.CLIP_QUANTILES)
    clipped = table.clip(low, high, axis=1)
    return (clipped - clipped.mean()) / clipped.std(ddof=0)
