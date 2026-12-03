import pandas as pd

from eventflow import eda


def test_eda_writes_tables(cfg, tmp_path):
    summary = eda.describe_data(cfg, tmp_path)
    assert summary["classes"] == 14
    fields = pd.read_csv(tmp_path / "fields.csv")
    assert (fields["mi_next_event"] >= 0).all()
    assert "time_gap" in set(fields["column"])
    for name in ["classes.csv", "position.csv", "lengths.csv", "run_hazard.csv"]:
        assert (tmp_path / name).exists()


def test_next_codes_and_gaps(table):
    nxt, has_next = eda.next_codes(table)
    last = table.starts + table.lengths - 1
    assert not has_next[last].any()
    assert (nxt[table.starts] == table.event_codes[table.starts + 1]).all()
    assert pd.isna(eda.time_gaps(table)[table.starts]).all()
