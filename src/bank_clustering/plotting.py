"""Figures: shared style and export."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from bank_clustering import config
from bank_clustering.study import Study

LINE = "#257de0"
ACCENT = "#f47230"
REFERENCE = "#8c8c8c"
FAILED = "#d3202f"
OTHERS = "#c9c9c9"
TEXT = "#191919"
TEXT_SECONDARY = "#4d4d4d"
GROUP_COLORS = dict(zip(config.GROUP_NAMES, ("#00a383", LINE, ACCENT, "#b04fc4")))
EXAMPLE_COLORS = ("#7fb8ee", "#1d4e89", "#d99a00")  # groups made only to explain the method
COMPONENT_COLORS = ("#c98a00", "#7d4fd6")
FIGURE_DPI = 200

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": "#7a7a7a",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "xtick.color": "#7a7a7a",
    "ytick.color": "#7a7a7a",
    "xtick.labelcolor": TEXT,
    "ytick.labelcolor": TEXT,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
    "lines.solid_capstyle": "round",
    "pdf.fonttype": 42,
})


def save_figure(figure: plt.Figure, name: str) -> None:
    """Write the figure as PDF and PNG, without the creation date so that equal figures give equal files."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.FIGURES_DIR / f"{name}.pdf", dpi=FIGURE_DPI, metadata={"CreationDate": None})
    figure.savefig(config.FIGURES_DIR / f"{name}.png", dpi=FIGURE_DPI)
    plt.close(figure)


def balance_sheet(table: pd.DataFrame) -> plt.Figure:
    """Two columns of the same height: what the banks own and where the money comes from."""
    figure, axis = plt.subplots(figsize=(8.6, 5.2))
    titles = {"owned": "What the banks own", "sources": "Where the money comes from"}
    for place, (side, title) in enumerate(titles.items()):
        items = table[table["side"] == side].set_index("item")["share"]
        tints = plt.get_cmap("Blues")(np.linspace(0.75, 0.2, len(items)))
        bottoms = 1 - items.cumsum()
        axis.bar(place, items, 0.42, bottom=bottoms, color=tints, edgecolor="white", lw=1.5)
        for name, share in items.items():
            axis.text(place + 0.24, bottoms[name] + share / 2, f"{name}  {share:.1%}", va="center", fontsize=9.5)
        axis.text(place, 1.03, title, ha="center", weight="bold", fontsize=12)
    axis.set_xlim(-0.3, 1.75)
    axis.set_axis_off()
    figure.tight_layout()
    return figure


def one_and_two(first: pd.DataFrame, second: pd.DataFrame) -> plt.Figure:
    """K-means on one characteristic and on two: the points, their groups and the centers."""
    figure, (line, plane) = plt.subplots(1, 2, figsize=(11, 4.4))
    colors = EXAMPLE_COLORS[:first["group"].nunique()]
    line.hist([part["construction"] for _, part in first.groupby("group")], bins=np.arange(0, 88, 1.5), stacked=True,
              color=colors)
    for center, color in zip(first.groupby("group")["construction"].mean(), colors):
        line.axvline(center, color=color, lw=1.6, ls="--")
    line.set_xlim(0, 85)
    line.set_xlabel("Construction loans, % of the assets")
    line.set_ylabel("Banks")
    line.set_title("One characteristic")
    centers = second.groupby("group").mean()
    plane.scatter(second["construction"], second["homes"], s=5, lw=0, alpha=0.6, rasterized=True,
                  c=second["group"].map(dict(enumerate(EXAMPLE_COLORS))))
    plane.scatter(centers["construction"], centers["homes"], s=110, c=EXAMPLE_COLORS[:len(centers)], ec="white", lw=2)
    plane.set_xlim(-1, 85)
    plane.set_xlabel("Construction loans, % of the assets")
    plane.set_ylabel("Home loans, % of the assets")
    plane.set_title("Two characteristics")
    figure.tight_layout()
    return figure


def two_components(points: pd.DataFrame, weights: pd.DataFrame, shares: pd.Series) -> plt.Figure:
    """Principal components of two characteristics: the new axes in the old plane, and the banks on the new axes."""
    figure, (old, new) = plt.subplots(1, 2, figsize=(11, 4.9))
    old.scatter(*points.to_numpy().T, s=5, lw=0, color=OTHERS, rasterized=True)
    positions = points @ weights
    new.scatter(*positions.to_numpy().T, s=5, lw=0, color=OTHERS, rasterized=True)
    for number, color in zip(weights, COMPONENT_COLORS):
        length = 2.5 * np.sqrt(2 * shares[number])
        for axis, arrow in ((old, weights[number].to_numpy()), (new, np.eye(2)[number - 1])):
            axis.annotate("", length * arrow, (0, 0), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.4})
            axis.annotate(f"$v_{number}$, {shares[number]:.0%}", length * arrow, (6, 6), textcoords="offset points",
                          color=color, weight="bold")
    names = [f"{name.capitalize()}, standardized" for name in points]
    for axis, labels, title in ((old, names, "The two characteristics"),
                                (new, ["Component 1", "Component 2"], "The two components")):
        axis.set_aspect("equal")
        axis.grid(False)
        axis.set_xlabel(labels[0])
        axis.set_ylabel(labels[1])
        axis.set_title(title)
    figure.tight_layout()
    return figure


def group_counts(counts: pd.DataFrame) -> plt.Figure:
    """The loss and three measures for every number of groups, on the banks and on clouds without groups."""
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    for axis, name, title in zip(axes.flat, ("loss", "gap", "silhouette", "stability"),
                                 ("Loss", "Gap statistic", "Silhouette", "Stability")):
        axis.plot(counts.index, counts[name], "o-", color=LINE, ms=4.5, label="Banks")
        if f"{name} of a cloud" in counts:
            axis.plot(counts.index, counts[f"{name} of a cloud"], "o-", color=REFERENCE, ms=3.5, lw=1.1,
                      label="Clouds without groups")
        axis.axvline(config.GROUPS, color=ACCENT, lw=1, ls="--", zorder=1)
        axis.set_title(title)
        axis.set_xlabel("Number of groups")
        axis.set_xticks(counts.index)
        axis.set_ylim(bottom=0)
    axes[1, 1].legend(loc="lower left")
    figure.tight_layout()
    return figure


def colored_table(axis: plt.Axes, values: pd.DataFrame, texts: pd.DataFrame, limit: float) -> None:
    """A table whose cells are blue below zero and red above."""
    axis.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for (row, column), text in np.ndenumerate(texts.to_numpy()):
        strong = abs(values.iat[row, column]) > 0.65 * limit
        axis.text(column, row, text, ha="center", va="center", fontsize=9.5, color="white" if strong else TEXT)
    axis.set_xticks(range(values.shape[1]), values.columns)
    axis.set_yticks(range(values.shape[0]), values.index)
    axis.tick_params(length=0)
    axis.grid(False)
    axis.spines[:].set_visible(False)


def group_profiles(study: Study) -> plt.Figure:
    """Median of every characteristic in every group, colored by the distance from the average bank."""
    centers = study.scores.groupby(study.groups, observed=True).mean().T
    medians = study.table.groupby(study.groups, observed=True).median().T
    figure, axis = plt.subplots(figsize=(8.6, 5.4))
    sizes = study.groups.value_counts()
    centers.columns = [f"{name}\n{sizes[name]:,} banks" for name in centers.columns]
    colored_table(axis, centers, medians.map(lambda value: f"{value:.1f}%".replace("-", "−")), 2)
    axis.xaxis.tick_top()
    figure.tight_layout()
    return figure


def component_shares(shares: pd.Series, chance: np.ndarray) -> plt.Figure:
    """Share of variance of every component against what chance alone would give."""
    figure, axis = plt.subplots(figsize=(7.6, 3.9))
    kept = shares.to_numpy() > chance
    axis.bar(shares.index, shares, 0.7, color=[LINE if keep else "#b9d3f3" for keep in kept])
    axis.plot(shares.index, chance, "o-", color=ACCENT, ms=4, label="By chance")
    axis.set_xticks(shares.index)
    axis.set_xlabel("Component")
    axis.set_title("Share of the differences explained")
    axis.yaxis.set_major_locator(MultipleLocator(0.05))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.legend(loc="upper right")
    figure.tight_layout()
    return figure


def component_weights(study: Study, count: int = 4) -> plt.Figure:
    """Weight of every characteristic in the first components."""
    weights = study.weights.iloc[:, :count]
    figure, axis = plt.subplots(figsize=(7, 5.2))
    titled = weights.set_axis([f"Component {number}\n{study.shares[number]:.0%}" for number in weights], axis=1)
    colored_table(axis, titled, weights.map(lambda value: f"{value:.2f}".replace("-", "−")), 0.7)
    axis.xaxis.tick_top()
    figure.tight_layout()
    return figure


def failure_map(study: Study) -> plt.Figure:
    """The banks on the first two components: on the left the groups, on the right those that failed later."""
    figure, (groups, failures) = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    order = np.random.default_rng(config.SEED).permutation(len(study.positions))  # no group always on top
    across, up = (study.positions[number] for number in (1, 2))
    groups.scatter(across.iloc[order], up.iloc[order], s=5, lw=0, alpha=0.7, rasterized=True,
                   c=study.groups.map(GROUP_COLORS).astype(str).iloc[order])
    for name, color in GROUP_COLORS.items():
        groups.scatter([], [], s=28, color=color, label=name)
    groups.legend(loc="upper right", handletextpad=0.2)
    groups.set_ylim(-7.5, 8.5)
    groups.set_title("End of 2006: the four groups")
    failed = study.failed
    failures.scatter(across[~failed], up[~failed], s=5, lw=0, color=OTHERS, alpha=0.7, rasterized=True)
    failures.scatter(across[failed], up[failed], s=13, lw=0, color=FAILED, rasterized=True)
    failures.set_title(f"{config.OUTCOME_YEARS[0]}–{config.OUTCOME_YEARS[1]}: in red, the banks that failed")
    for axis in (groups, failures):
        axis.grid(False)
        axis.set_xlabel(f"Component 1, {study.shares[1]:.0%}: property loans →")
    groups.set_ylabel(f"Component 2, {study.shares[2]:.0%}: margin and profit →")
    figure.tight_layout()
    return figure


def outcome_bars(table: pd.DataFrame) -> plt.Figure:
    """Failure rate of every group, and its share of the failures in banks and in dollars."""
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
    colors = [GROUP_COLORS[name] for name in table.index]
    for axis, name, title in zip(axes, ("failure_rate", "share_of_failed", "share_of_assets_failed"),
                                 ("Banks that failed", "Share of all the failures", "Share of the failed assets")):
        axis.barh(table.index, table[name], 0.62, color=colors)
        for row, value in enumerate(table[name]):
            axis.text(value + 0.02 * table[name].max(), row, f"{value:.1%}" if value < 0.2 else f"{value:.0%}",
                      va="center")
        axis.set_title(title)
        axis.set_xlim(0, 1.22 * table[name].max())
        axis.xaxis.set_visible(False)
        axis.spines["bottom"].set_visible(False)
        axis.grid(False)
        axis.tick_params(length=0)
    axes[0].invert_yaxis()
    figure.tight_layout()
    return figure
