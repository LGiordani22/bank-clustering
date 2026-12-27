"""Numbers quoted in the text of the guide, written as LaTeX commands."""

import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from bank_clustering import config, examples
from bank_clustering.animations import shown_steps
from bank_clustering.components import kept_components, principal_components
from bank_clustering.data import read_balance_sheets
from bank_clustering.groups import without_groups
from bank_clustering.study import Study, load_study
from bank_clustering.tables import as_text, read_table

FAILED_BANK, FARM_BANK, HOME_BANK = 35469, 958, 32633  # Integrity Bank, United Bank of Iowa, Washington Mutual
TRIED_STARTS = 100
SHORT_NAMES = {"Farms and securities": "Farm", "Home loans": "Home", "Property and construction": "Property",
               "New banks": "New"}


def number(value: float, number_format: str) -> str:
    return as_text(value, number_format).replace("%", "\\%").replace("−", "$-$")


def command(words: str) -> str:
    return "".join(word.capitalize() for word in words.replace(",", "").split())


def data_numbers(study: Study) -> dict[str, str]:
    """Rows received from the FDIC, banks left out and fate of the others."""
    failures, closures = (pd.read_csv(file) for file in (config.FAILURES_FILE, config.CLOSURES_FILE))
    failed = failures.loc[failures["kind"] == "FAILURE", "certificate"]
    table = read_table("left_out", "reason")
    excluded = table.drop("studied")
    fates = study.fates["fate"].value_counts()
    sheet = read_table("balance_sheet", "item")["share"]
    return {
        "AllBanks": f"{table['banks'].sum():,}", "Banks": f"{len(study.banks):,}",
        "Excluded": str(excluded["banks"].sum()), "ExcludedFailed": str(excluded["failed"].sum()),
        "AssetsStudied": number(table.loc["studied", "assets"] / table["assets"].sum(), ".0%"),
        "TotalAssets": number(table.loc["studied", "assets"] / 1000, ".1f"),
        **{f"Out{command(reason)}": str(count) for reason, count in excluded["banks"].items()},
        "FailureRows": str(len(failures)), "Rescues": str((failures["kind"] == "ASSISTANCE").sum()),
        "FailuresListed": str(len(failed)), "FailedElsewhere": str((~failed.isin(study.banks.index)).sum()),
        "FailedUnlisted": str((~failed.isin(read_balance_sheets().index)).sum()),
        "ClosureRows": f"{len(closures):,}",
        **{f"Fate{command(fate)}": f"{count:,}" for fate, count in fates.items()},
        "FailedShare": number(study.failed.mean(), ".1%"),
        "NoFarmLoans": str(study.banks["farm_loans"].isna().sum()),
        "NoFarmHomes": number(study.table.loc[study.banks["farm_loans"].isna(), "homes"].median(), ".0f"),
        **{f"Sheet{command(item)}": number(share, ".0%") for item, share in sheet.items()},
        "MedianAssets": f"{study.banks['assets'].median() / 1000:.0f}",
    }


def characteristic_numbers(study: Study) -> dict[str, str]:
    """Median and limits of every characteristic, and banks with at least one value brought back to the limits."""
    low, high = (study.table.quantile(quantile) for quantile in config.CLIP_QUANTILES)
    middle = study.table.median()
    values = {f"{name}{command(row)}": number(column[row], ".1f")
              for name, column in {"Low": low, "Middle": middle, "High": high}.items() for row in column.index}
    clipped = ((study.table < low) | (study.table > high)).any(axis=1)
    newest = study.table.loc[study.years_open < 1, "profit"]
    return values | {"ClippedBanks": f"{clipped.sum():,}", "WorstNewProfit": number(-newest.min(), ".0f"),
                     **{f"Integrity{command(name)}": number(study.table.loc[FAILED_BANK, name], ".1f")
                        for name in ("capital", "profit", "bad loans")}}


def distance_numbers(study: Study) -> dict[str, str]:
    """Distance between two banks, one characteristic at a time, and from the centers of the groups."""
    first, second = (study.scores.loc[bank] for bank in (FAILED_BANK, FARM_BANK))
    squares = (first - second) ** 2
    rows = [f"{name.capitalize()} & {number(study.table.loc[FAILED_BANK, name], '.1f')} & "
            f"{number(study.table.loc[FARM_BANK, name], '.1f')} & {number(first[name], '.2f')} & "
            f"{number(second[name], '.2f')} & {number(squares[name], '.2f')} \\\\" for name in study.scores]
    centers = study.scores.groupby(study.groups, observed=True).mean()
    ordered = np.sort([np.linalg.norm(study.scores - center, axis=1) for center in centers.to_numpy()], axis=0)
    values = {"DistanceRows": "".join(rows), "SquaresSum": number(squares.sum(), ".1f"),
              "Distance": number(np.sqrt(squares.sum()), ".1f"),
              "PairSquares": number(squares[examples.TWO].sum(), ".1f"),
              "PairDistance": number(np.sqrt(squares[examples.TWO].sum()), ".1f"),
              "PairFirst": number(abs(first - second)["construction"], ".2f"),
              "PairSecond": number(abs(first - second)["homes"], ".2f"),
              "Borderline": f"{(ordered[1] < 1.05 * ordered[0]).sum():,}"}
    for bank, name in {FAILED_BANK: "Failed", FARM_BANK: "Iowa", HOME_BANK: "Mutual"}.items():
        for group, short in SHORT_NAMES.items():
            values[f"{name}To{short}"] = number(np.linalg.norm(study.scores.loc[bank] - centers.loc[group]), ".1f")
    return values


def example_numbers(study: Study) -> dict[str, str]:
    """K-means and components on one and two characteristics."""
    one, two = (examples.small_groups(names).groupby("group") for names in (examples.ONE, examples.TWO))
    names = ("Low", "Middle", "High")
    _, _, shares = principal_components(study.scores[examples.LINKED])
    correlation = study.scores[examples.LINKED].corr().iloc[0, 1]
    return {**{f"One{name}": number(value, ".0f") for name, value in zip(names, one["construction"].mean())},
            **{f"One{name}Banks": f"{count:,}" for name, count in zip(names, one.size())},
            **{f"Two{name}Homes": number(value, ".0f") for name, value in zip(names, two["homes"].mean())},
            "LinkedCorrelation": number(correlation, ".2f"), "LinkedFirst": number(1 + correlation, ".2f"),
            "LinkedSecond": number(1 - correlation, ".2f"), "LinkedShare": number(shares[1], ".0%"),
            "LinkedOther": number(shares[2], ".0%")}


def start_numbers(study: Study) -> dict[str, str]:
    """How often k-means reaches the best groups from four random banks, and the steps shown in the animation."""
    points, generator = study.scores.to_numpy(), np.random.default_rng(config.SEED)
    starts = (points[generator.choice(len(points), config.GROUPS, replace=False)] for _ in range(TRIED_STARTS))
    losses = np.array([KMeans(config.GROUPS, init=start, n_init=1, tol=0, max_iter=1000).fit(points).inertia_
                       for start in starts])
    found = shown_steps(study)
    best = found[-1].loss * points.size
    return {"TriedStarts": str(TRIED_STARTS), "GoodStarts": str((losses < 1.001 * best).sum()),
            "WorstStart": number(losses.max() / points.size, ".1%"), "ShownSteps": str(len(found)),
            "FirstLoss": number(found[0].loss, ".0%"), "SecondLoss": number(found[1].loss, ".0%"),
            "FinalLoss": number(best / points.size, ".1%")}


def cloud_numbers(study: Study) -> dict[str, str]:
    """How near the correlations of the invented data are to the real ones."""
    generator, names = np.random.default_rng(config.SEED), list(study.scores)
    points = study.scores.to_numpy()
    real = np.corrcoef(points, rowvar=False)
    cloud = np.mean([np.corrcoef(without_groups(points, generator), rowvar=False)
                     for _ in range(config.REFERENCE_SAMPLES)], axis=0)
    pairs, link = np.triu_indices(len(names), 1), (names.index("capital"), names.index("profit"))
    return {"CloudSamples": str(config.REFERENCE_SAMPLES), "FewerSamples": str(config.FEWER_SAMPLES),
            "CloudDifference": number(np.median(np.abs(cloud - real)[pairs]), ".2f"),
            "RealLink": number(real[link], ".2f"), "CloudLink": number(cloud[link], ".2f")}


def count_numbers() -> dict[str, str]:
    counts = read_table("number_of_groups", "groups")
    exceeded = counts["gap"] < (counts["gap"] - counts["gap error"]).shift(-1)  # clearly, by the next number of groups
    chosen, five, seven = (counts.loc[count] for count in (config.GROUPS, 5, 7))
    return {"LossTwo": number(counts["loss"].iloc[0], ".0%"), "LossTen": number(counts["loss"].iloc[-1], ".0%"),
            "Gap": number(chosen["gap"], ".2f"), "BestGapCount": str(counts["gap"].idxmax()),
            "BestGap": number(counts["gap"].max(), ".3f"), "NineGap": number(counts.loc[9, "gap"], ".3f"),
            "RuleGapCount": str(exceeded.idxmin()),
            "BoxGapCount": str(counts["gap from a box"].idxmax()), "Silhouette": number(chosen["silhouette"], ".2f"),
            "CloudSilhouette": number(chosen["silhouette of a cloud"], ".2f"),
            "BestSilhouetteCount": str(counts["silhouette"].idxmax()),
            "BestSilhouette": number(counts["silhouette"].max(), ".2f"),
            "Stability": number(chosen["stability"], ".2f"), "FiveStability": number(five["stability"], ".2f"),
            "SevenStability": number(seven["stability"], ".2f"),
            "CloudStability": number(chosen["stability of a cloud"], ".2f")}


def group_numbers() -> dict[str, str]:
    """Size, profile and failures of every group."""
    profiles, outcomes = read_table("profiles", "group"), read_table("outcomes", "group")
    values = {}
    for group, short in SHORT_NAMES.items():
        profile, outcome = profiles.loc[group], outcomes.loc[group]
        values |= {f"{short}Banks": f"{outcome['banks']:,.0f}", f"{short}Failed": f"{outcome['failed']:.0f}",
                   f"{short}Rate": number(outcome["failure_rate"], ".1%"),
                   f"{short}FailedShare": number(outcome["share_of_failed"], ".0%"),
                   f"{short}AssetsShare": number(outcome["share_of_assets_failed"], ".1%"),
                   f"{short}Merged": number(outcome["merger_rate"], ".0%"),
                   f"{short}Capital": number(profile["capital"], ".1f"),
                   f"{short}Tier": number(profile["tier 1 ratio"], ".1f"),
                   f"{short}Years": number(profile["years open"], ".0f" if profile["years open"] > 1.5 else ".1f")}
    separation = read_table("separation", "characteristic")["share"]
    values |= {f"Separation{command(name)}": number(share, ".0%") for name, share in separation.items()}
    inside = read_table("inside_the_riskiest", "characteristic")
    return values | {f"{command(kind)}{command(name)}": number(inside.loc[name, kind], ".1f") for kind in inside
                     for name in ("construction", "brokered deposits", "capital", "profit", "bad loans")}


def pair_numbers(study: Study) -> dict[str, str]:
    """Out of 100 pairs of a failed bank and another one, those in which the failed one has more (or less)."""
    table = study.table.assign(tier=study.banks["tier1_ratio"])
    signs = {"construction": 1, "bad loans": 1, "profit": -1, "capital": -1, "tier": -1}
    return {f"Pairs{command(name)}": number(100 * roc_auc_score(study.failed, sign * table[name]), ".0f")
            for name, sign in signs.items()}


def component_numbers(study: Study) -> dict[str, str]:
    size, kept = study.scores.shape[1], kept_components(study.shares, study.scores)
    chance = read_table("components", "component")["chance"]
    values = {f"Share{name}": number(study.shares[place], ".0%")
              for place, name in enumerate(("One", "Two", "Three"), 1)}
    return values | {
        "Kept": str(kept), "KeptShare": number(study.shares.iloc[:kept].sum(), ".0%"),
        "ThreeShare": number(study.shares.iloc[:3].sum(), ".0%"), "FirstValue": number(size * study.shares[1], ".2f"),
        "LastKeptValue": number(size * study.shares[kept], ".3f"), "LastKeptChance": number(size * chance[kept], ".3f")}


def check_numbers(study: Study) -> dict[str, str]:
    checks = read_table("checks", "measure")["value"]
    official = read_table("outcomes_of_fdic_groups", "group").loc["Commercial lending"]
    failed_assets = read_table("outcomes", "group")["assets_failed"]
    finer = read_table("finer_groups", "group").iloc[-1]
    return {"Ward": number(checks["ward"], ".2f"), "OnComponents": number(checks["components_only"], ".2f"),
            "WithoutClipping": number(checks["without_clipping"], ".2f"),
            "WithoutStandardizing": number(checks["without_standardizing"], ".2f"),
            "FdicRand": number(checks["fdic_rand_index"], ".2f"),
            "CommercialBanks": f"{official['banks']:,.0f}",
            "CommercialShare": number(official["share_of_failed"], ".0%"),
            "CommercialRate": number(official["failure_rate"], ".1%"),
            "RuleFailures": f"{checks['rule_failures']:.0f}", "RuleThreshold": number(checks["rule_threshold"], ".1f"),
            "MutualShare": number(study.banks.loc[HOME_BANK, "assets"] / 1e6 / failed_assets["Home loans"], ".0%"),
            "MutualAssets": f"{study.banks.loc[HOME_BANK, 'assets'] / 1e6:.0f}",
            "FailedAssets": f"{failed_assets.sum():.0f}", "FinerBanks": f"{finer['banks']:.0f}",
            "FinerFailed": f"{finer['failed']:.0f}", "FinerRate": number(finer["failure_rate"], ".0%"),
            "RescuedStudied": str(study.fates["rescued"].sum())}


def main() -> None:
    study = load_study()
    numbers = (data_numbers(study) | characteristic_numbers(study) | distance_numbers(study) | example_numbers(study)
               | start_numbers(study) | cloud_numbers(study) | count_numbers() | group_numbers()
               | component_numbers(study) | pair_numbers(study)
               | check_numbers(study))
    text = config.GUIDE.read_text(encoding="utf-8")
    quoted = set(re.findall(r"\\([A-Za-z]+)", text))
    if missing := {name for name in quoted if name[0].isupper()} - set(numbers) - {"R", "Longrightarrow"}:
        raise ValueError(f"numbers quoted in the guide but not computed: {sorted(missing)}")
    numbers = {name: value for name, value in numbers.items() if name in quoted}
    lines = [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in numbers.items()]
    config.GUIDE_NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
