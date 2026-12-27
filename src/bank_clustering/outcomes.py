"""What happened to the banks of every group in the years after the balance sheets."""

import pandas as pd

from bank_clustering import config, plotting
from bank_clustering.groups import fit
from bank_clustering.study import Study, load_study
from bank_clustering.tables import save_csv


def outcomes(groups: pd.Series, fates: pd.DataFrame, assets: pd.Series) -> pd.DataFrame:
    """Failures of every group, counted in banks and in dollars, and banks bought by others. Assets in billions."""
    failed, merged = (fates["fate"] == fate for fate in ("failed", "merged"))
    billions = assets / 1e6
    table = pd.DataFrame({"banks": groups.groupby(groups, observed=True).size(),
                          "failed": failed.groupby(groups, observed=True).sum(),
                          "assets": billions.groupby(groups, observed=True).sum(),
                          "assets_failed": billions.where(failed, 0).groupby(groups, observed=True).sum(),
                          "failure_rate": failed.groupby(groups, observed=True).mean(),
                          "merger_rate": merged.groupby(groups, observed=True).mean()})
    table["share_of_failed"] = table["failed"] / table["failed"].sum()
    table["share_of_assets_failed"] = table["assets_failed"] / table["assets_failed"].sum()
    return table.rename_axis("group")


def failures_by_year(study: Study) -> pd.DataFrame:
    when = study.fates.loc[study.failed, "date"].dt.year.rename("year")
    return pd.crosstab(when, study.groups[study.failed])


def inside_the_riskiest(study: Study) -> pd.DataFrame:
    """Medians of the banks of the property group that failed and of those that did not."""
    group = study.groups == "Property and construction"
    numbers = study.table.assign(**{"tier 1 ratio": study.banks["tier1_ratio"]})[group]
    names = study.failed[group].map({True: "failed", False: "others"})
    return numbers.groupby(names).median().T.rename_axis("characteristic")


def finer_groups(study: Study) -> pd.DataFrame:
    """Failures and medians with more groups, ordered from the one that failed least."""
    labels = pd.Series(fit(study.scores.to_numpy(), config.FINER_GROUPS).labels_, study.scores.index)
    table = outcomes(labels, study.fates, study.banks["assets"])[["banks", "failed", "failure_rate", "assets_failed"]]
    table = table.join(study.table.groupby(labels).median()).sort_values("failure_rate").reset_index(drop=True)
    return table.set_index(pd.RangeIndex(1, len(table) + 1, name="group"))


def main() -> None:
    study = load_study()
    table = outcomes(study.groups, study.fates, study.banks["assets"])
    save_csv(table, "outcomes")
    save_csv(outcomes(study.banks["fdic_group"].map(config.FDIC_GROUPS), study.fates, study.banks["assets"]),
             "outcomes_of_fdic_groups")
    save_csv(failures_by_year(study), "failures_by_year")
    save_csv(inside_the_riskiest(study), "inside_the_riskiest", 3)
    save_csv(finer_groups(study), "finer_groups", 3)
    plotting.save_figure(plotting.outcome_bars(table), "outcomes")
    plotting.save_figure(plotting.failure_map(study), "failures")
