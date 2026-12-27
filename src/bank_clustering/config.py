"""Project parameters: paths, data sources, characteristics of a bank and rules for the groups."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
BALANCE_SHEETS_FILE = DATA_DIR / "balance_sheets.csv"
FAILURES_FILE = DATA_DIR / "failures.csv"
CLOSURES_FILE = DATA_DIR / "closures.csv"

# Public data of the FDIC, the US agency that insures bank deposits.
FDIC_URL = "https://api.fdic.gov/banks/{table}"
HTTP_TIMEOUT_SECONDS = 60
LARGEST_ANSWER = 10000                         # rows that the FDIC sends at most in one answer

BALANCE_SHEET_DATE = "2006-12-31"              # the only day seen by the algorithms
OUTCOME_YEARS = (2007, 2012)                   # what happened to the banks is read in these years, both included

# Items of the balance sheet, with the name that the FDIC gives them. Amounts are in thousands of dollars.
FIELDS = {
    "CERT": "certificate", "NAME": "name", "CITY": "city", "STALP": "state", "ESTYMD": "established",
    "BKCLASS": "charter", "SPECGRP": "fdic_group",
    "ASSET": "assets", "LIAB": "liabilities", "EQ": "equity", "DEP": "deposits", "COREDEP": "core_deposits",
    "BRO": "brokered_deposits", "CHBAL": "cash", "SC": "securities", "LNLSNET": "net_loans", "LNLSGR": "loans",
    "LNRECONS": "construction_loans", "LNRENRES": "commercial_property_loans", "LNREMULT": "apartment_building_loans",
    "LNRERES": "home_loans", "LNCI": "business_loans", "LNCON": "consumer_loans", "LNAG": "farm_loans",
    "LNREAG": "farmland_loans", "RBC1AAJ": "leverage_ratio", "RBC1RWAJ": "tier1_ratio", "NCLNLSR": "bad_loans",
    "ROA": "return_on_assets", "NIMY": "interest_margin",
}
# Names given by the FDIC to its own groups, in which it puts every bank by a fixed rule on its loans.
FDIC_GROUPS = {1: "International", 2: "Agricultural", 3: "Credit card", 4: "Commercial lending", 5: "Mortgage lending",
               6: "Consumer lending", 7: "Other, small", 8: "Other", 9: "Other, large"}

# A bank is studied if it does what banks do: it collects deposits and lends them.
SMALLEST_LOANS = 0.1                           # share of the assets
SMALLEST_DEPOSITS = 0.3
CLIP_QUANTILES = (0.01, 0.99)                  # more extreme values are brought back to these before standardizing

SEED = 2006
GROUP_COUNTS = tuple(range(2, 11))
# Chosen before looking at the failures: with one more, different halves of the banks no longer give the same groups.
GROUPS = 4
FINER_GROUPS = 8                               # preferred by the silhouette and by the gap statistic
# Name of each group, given after reading its profile, and the characteristic on which it is the highest of all.
GROUP_NAMES = {"Farms and securities": "farm", "Home loans": "homes", "Property and construction": "construction",
               "New banks": "capital"}
STARTS = 50                                    # random starts of every k-means
REFERENCE_SAMPLES = 20                         # samples without groups, for the gap statistic
FEWER_SAMPLES = 5                              # samples without groups, for the slower measures
RESAMPLES = 20                                 # pairs of half samples, for the stability
PARALLEL_SAMPLES = 200                         # samples without correlation, for the number of components
PERMUTATIONS = 200                             # groups given at random, to compare with those of the FDIC

OUTPUT_DIR = ROOT / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
ANIMATIONS_DIR = OUTPUT_DIR / "animations"
ANIMATION_START = 2295                         # random start of the k-means shown step by step
# Three characteristics at a time, upwards, across and in depth: the first pictures of the second page. Thirteen is not
# a multiple of three: in the last picture only the brokered deposits are new.
VIEWS = (("construction", "margin", "homes"), ("securities", "profit", "farm"),
         ("core deposits", "business", "capital"), ("commercial property", "consumer", "bad loans"),
         ("brokered deposits", "margin", "construction"))
# What a bank has more of when it is high on a component, read from the weights.
COMPONENT_MEANINGS = ("more property loans, fewer bonds", "higher margin and profit", "more home loans, less capital")
README = ROOT / "README.md"
NOTEBOOK = ROOT / "notebooks" / "results.ipynb"
GUIDE = ROOT / "guide" / "guide.tex"
GUIDE_NUMBERS = ROOT / "guide" / "numbers.tex"
