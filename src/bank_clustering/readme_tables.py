"""Tables of the README, rewritten from the stored data and from the output tables."""

import pandas as pd

from bank_clustering import config
from bank_clustering.study import load_study
from bank_clustering.tables import read_table

EXAMPLES = {35469: "Integrity Bank, Georgia", 958: "United Bank of Iowa", 32633: "Washington Mutual"}


def results_table() -> pd.DataFrame:
    """Failures of every group, in banks and in dollars."""
    table = read_table("outcomes", "group")
    return pd.DataFrame({"Banks": table["banks"].map("{:,}".format), "Failed": table["failed"].astype(str),
                         "Failure rate": table["failure_rate"].map("{:.1%}".format),
                         "Share of all failures": table["share_of_failed"].map("{:.0%}".format),
                         "Share of failed assets": table["share_of_assets_failed"].map("{:.1%}".format)}
                        ).rename_axis("Group in 2006")


def example_table() -> pd.DataFrame:
    """Three real banks: some of their characteristics, their group and what happened to them."""
    study, banks = load_study(), list(EXAMPLES)
    shares = study.table.loc[banks, ["construction", "homes", "farm", "brokered deposits"]].map("{:.0f}%".format)
    dates = study.fates.loc[banks, "date"].dt.strftime("%B %Y")
    fate = ("failed in " + dates).where(study.failed[banks], "still open in 2012")
    table = shares.assign(group=study.groups[banks].astype(str), later=fate).rename(index=EXAMPLES)
    return table.set_axis([*map(str.capitalize, shares), "Group", "Later"], axis=1).rename_axis("Bank")


def markdown_table(table: pd.DataFrame) -> str:
    """The table in Markdown, its index first and its numbers aligned to the right; the cells are formatted text."""
    sides = ["---:" if table[name].str.fullmatch(r"[\d.,]+%?").all() else "---" for name in table]
    rows = [[table.index.name, *table.columns], ["---", *sides], *table.itertuples()]
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


def replace_table(text: str, name: str, table: str) -> str:
    """The text with the part between the two markers of a table replaced."""
    start, end = f"<!-- {name} table -->\n", f"<!-- end of the {name} table -->\n"
    before, rest = text.split(start)
    _, after = rest.split(end)
    return f"{before}{start}{table}{end}{after}"


def main() -> None:
    text = config.README.read_text(encoding="utf-8")
    for name, table in (("results", results_table()), ("example", example_table())):
        text = replace_table(text, name, markdown_table(table))
    config.README.write_text(text, encoding="utf-8", newline="\n")
