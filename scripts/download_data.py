"""Download balance sheets, failures and closures of the US banks from the FDIC into data/.

The repository does not contain the data. They are public, need no registration and take a few megabytes.
"""

from bank_clustering import config
from bank_clustering.data import store_balance_sheets, store_closures, store_failures


def main() -> None:
    config.DATA_DIR.mkdir(exist_ok=True)
    print(f"balance sheets on {config.BALANCE_SHEET_DATE}: {len(store_balance_sheets()):,} banks")
    print(f"failures and rescues: {len(store_failures())}")
    print(f"banks that disappeared: {len(store_closures()):,}")


if __name__ == "__main__":
    main()
