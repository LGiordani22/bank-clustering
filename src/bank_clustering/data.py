"""Balance sheets, failures and closures of the US banks: download from the FDIC and reading of the stored files."""

import pandas as pd
import requests

from bank_clustering import config

FAILURE, RESCUE = "FAILURE", "ASSISTANCE"      # names used by the FDIC
MERGERS, VOLUNTARY_CLOSINGS = (221, 223), (240,)


def ask(table: str, filters: str, fields: str) -> pd.DataFrame:
    """The rows of a table of the FDIC that satisfy the filters."""
    answer = requests.get(config.FDIC_URL.format(table=table), timeout=config.HTTP_TIMEOUT_SECONDS,
                          params={"filters": filters, "fields": fields, "limit": config.LARGEST_ANSWER,
                                  "format": "json"})
    answer.raise_for_status()
    content = answer.json()
    rows = pd.DataFrame([row["data"] for row in content["data"]])
    if len(rows) != content["meta"]["total"]:
        raise ValueError(f"{table}: {len(rows)} rows received out of {content['meta']['total']}")
    return rows.drop(columns="ID")


def store_balance_sheets() -> pd.DataFrame:
    """The balance sheet of every insured bank on the chosen day."""
    day = config.BALANCE_SHEET_DATE.replace("-", "")
    banks = ask("financials", f"REPDTE:{day}", ",".join(config.FIELDS))[list(config.FIELDS)]
    banks = banks.rename(columns=config.FIELDS).sort_values("certificate")
    banks.to_csv(config.BALANCE_SHEETS_FILE, index=False)
    return banks


def store_failures() -> pd.DataFrame:
    """Failures and rescues of the years after the balance sheets."""
    first, last = config.OUTCOME_YEARS
    failures = ask("failures", f"FAILYR:[{first} TO {last}]", "CERT,NAME,FAILDATE,RESTYPE")
    failures = pd.DataFrame({"certificate": failures["CERT"].astype(int), "name": failures["NAME"],
                             "date": pd.to_datetime(failures["FAILDATE"]), "kind": failures["RESTYPE"]})
    failures.sort_values(["date", "certificate"]).to_csv(config.FAILURES_FILE, index=False)
    return failures


def store_closures() -> pd.DataFrame:
    """Banks that disappeared in the same years, with the reason."""
    first, last = config.OUTCOME_YEARS
    closures = ask("history", f"CHANGECODE:[200 TO 299] AND EFFDATE:[{first}-01-01 TO {last}-12-31]",
                   "CERT,OUT_CERT,CHANGECODE,CHANGECODE_DESC,EFFDATE")
    certificate = closures["CERT"].fillna(closures["OUT_CERT"])  # failures have only the second one
    closures = pd.DataFrame({"certificate": certificate.astype(int), "date": pd.to_datetime(closures["EFFDATE"]),
                             "code": closures["CHANGECODE"], "reason": closures["CHANGECODE_DESC"]})
    closures.sort_values(["date", "certificate"]).to_csv(config.CLOSURES_FILE, index=False)
    return closures


def read_balance_sheets() -> pd.DataFrame:
    return pd.read_csv(config.BALANCE_SHEETS_FILE, index_col="certificate",
                       parse_dates=["established"], date_format="%Y%m%d")


def read_fates() -> pd.DataFrame:
    """What happened to every bank until the last year: failed, merged, closed or active, with the date of the end."""
    banks = read_balance_sheets().index
    failures = pd.read_csv(config.FAILURES_FILE, parse_dates=["date"])
    closures = pd.read_csv(config.CLOSURES_FILE, parse_dates=["date"]).drop_duplicates("certificate", keep="last")
    failed = failures[failures["kind"] == FAILURE].set_index("certificate")["date"]
    rescued = failures.loc[failures["kind"] == RESCUE, "certificate"]
    closures = closures.set_index("certificate").reindex(banks)
    fates = pd.DataFrame({"fate": "active", "date": closures["date"]}, index=banks)
    fates.loc[closures["code"].isin(MERGERS), "fate"] = "merged"
    fates.loc[closures["code"].isin(VOLUNTARY_CLOSINGS), "fate"] = "closed"
    fates.loc[banks.isin(failed.index), "fate"] = "failed"
    fates["date"] = failed.reindex(banks).fillna(fates["date"])
    fates["rescued"] = banks.isin(rescued)
    return fates
