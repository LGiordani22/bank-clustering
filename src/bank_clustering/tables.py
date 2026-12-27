"""Output tables, stored as CSV files."""

import pandas as pd

from bank_clustering import config


def as_text(value: float, number_format: str) -> str:
    """Formatted number with a typographic minus sign, empty when missing."""
    return "" if pd.isna(value) else format(value, number_format).replace("-", "−")


def save_csv(table: pd.DataFrame | pd.Series, name: str, decimals: int = 6) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.TABLES_DIR / f"{name}.csv", float_format=f"%.{decimals}f", lineterminator="\n")


def read_table(name: str, index: str | None = None) -> pd.DataFrame:
    return pd.read_csv(config.TABLES_DIR / f"{name}.csv", index_col=index)
