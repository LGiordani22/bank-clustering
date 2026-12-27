"""Fate of the banks from the two tables of the FDIC."""

import pandas as pd

from bank_clustering import config
from bank_clustering.data import read_fates


def test_every_bank_has_one_fate(tmp_path, monkeypatch):
    files = {"BALANCE_SHEETS_FILE": pd.DataFrame({"certificate": [1, 2, 3, 4, 5], "established": [19900101] * 5}),
             "FAILURES_FILE": pd.DataFrame({"certificate": [1, 5], "date": ["2009-03-06", "2008-11-23"],
                                            "kind": ["FAILURE", "ASSISTANCE"]}),
             "CLOSURES_FILE": pd.DataFrame({"certificate": [1, 2, 3], "code": [211, 223, 240],
                                            "date": ["2009-03-06", "2010-05-01", "2011-06-01"]})}
    for name, table in files.items():
        monkeypatch.setattr(config, name, tmp_path / f"{name}.csv")
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    fates = read_fates()
    assert fates["fate"].tolist() == ["failed", "merged", "closed", "active", "active"]
    assert fates.loc[1, "date"] == pd.Timestamp("2009-03-06")
    assert fates["rescued"].tolist() == [False, False, False, False, True]
