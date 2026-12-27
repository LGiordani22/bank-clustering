"""The banks before the crisis: profile of every group, number of groups and principal components."""

import pandas as pd

from bank_clustering import plotting
from bank_clustering.characteristics import left_out
from bank_clustering.components import random_shares
from bank_clustering.data import read_balance_sheets, read_fates
from bank_clustering.groups import compare_counts
from bank_clustering.study import Study, load_study
from bank_clustering.tables import save_csv


def profiles(study: Study) -> pd.DataFrame:
    """Medians of every group; age, size and risk-weighted capital are not seen by the algorithm."""
    numbers = study.table.assign(**{"tier 1 ratio": study.banks["tier1_ratio"], "years open": study.years_open,
                                    "assets, millions": study.banks["assets"] / 1000})
    table = numbers.groupby(study.groups, observed=True).median()
    table.insert(0, "banks", study.groups.value_counts())
    return table


def separation(study: Study) -> pd.Series:
    """Share of the differences in every characteristic that lies between the groups: 0 if they are all alike in it."""
    centers = study.scores.groupby(study.groups, observed=True).transform("mean")
    return (centers.var(ddof=0) / study.scores.var(ddof=0)).sort_values(ascending=False).rename("share")


def excluded_banks() -> pd.DataFrame:
    """Banks left out for every reason, with their assets in billions and the failures among them."""
    banks = read_balance_sheets()
    reasons = left_out(banks)
    table = pd.DataFrame({"assets": banks["assets"] / 1e6, "failed": read_fates()["fate"] == "failed"})
    return table.groupby(reasons.replace("", "studied")).agg(
        banks=("assets", "size"), assets=("assets", "sum"), failed=("failed", "sum")).sort_values("banks")


def total_balance_sheet(banks: pd.DataFrame) -> pd.DataFrame:
    """The banks studied as if they were one: what they own and where the money comes from, as shares of the assets."""
    total = banks.sum(numeric_only=True)
    owned = pd.Series({
        "Home loans": total["home_loans"],
        "Commercial property": total["commercial_property_loans"] + total["apartment_building_loans"],
        "Construction loans": total["construction_loans"], "Business loans": total["business_loans"],
        "Consumer loans": total["consumer_loans"]})
    owned["Farm and other loans"] = total["net_loans"] - owned.sum()
    owned["Securities"], owned["Cash"] = total["securities"], total["cash"]
    owned["Other assets"] = total["assets"] - owned.sum()
    sources = pd.Series({"Core deposits": total["core_deposits"],
                         "Other deposits": total["deposits"] - total["core_deposits"],
                         "Other debts": total["assets"] - total["equity"] - total["deposits"],
                         "Capital": total["equity"]})
    table = pd.concat({"owned": owned, "sources": sources}, names=["side", "item"])
    return (table / total["assets"]).rename("share").reset_index()


def store_banks() -> None:
    save_csv(excluded_banks(), "left_out", 3)
    table = total_balance_sheet(load_study().banks)
    save_csv(table.set_index("side"), "balance_sheet")
    plotting.save_figure(plotting.balance_sheet(table), "balance_sheet")


def store_counts() -> None:
    counts = compare_counts(load_study().scores.to_numpy())
    save_csv(counts, "number_of_groups")
    plotting.save_figure(plotting.group_counts(counts), "number_of_groups")


def store_groups() -> None:
    study = load_study()
    save_csv(profiles(study), "profiles", 3)
    save_csv(study.table.describe(percentiles=[0.01, 0.5, 0.99]).T.rename_axis("characteristic"), "characteristics", 3)
    save_csv(separation(study).rename_axis("characteristic"), "separation", 3)
    save_csv(study.scores.corr().rename_axis("characteristic"), "correlations", 3)
    plotting.save_figure(plotting.group_profiles(study), "profiles")


def store_components() -> None:
    study = load_study()
    chance = random_shares(study.scores)
    save_csv(pd.DataFrame({"share": study.shares, "chance": chance}), "components")
    save_csv(study.weights.rename_axis("characteristic"), "weights")
    plotting.save_figure(plotting.component_shares(study.shares, chance), "components")
    plotting.save_figure(plotting.component_weights(study), "weights")
