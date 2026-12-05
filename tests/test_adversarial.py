"""Hostile / malformed inputs through the public CLI: never crash, isolate bad rows, exit codes."""

import json

import pytest

from bond_engine.cli import main

TERMS = """﻿Bond_ID , Face,COUPON_RATE,frequency,issue_date,maturity_date,day_count,calendar,eom
GOOD,100,0.0725,2,2024-06-15,2034-06-15,30/360,IN,true
ZERO,1000,0,1,2020-01-31,2050-01-31,ACT/ACT ICMA,WEEKENDS,true
CENT,100,0.05,12,2020-02-29,2120-02-29,ACT/365F,NONE,false

# a comment line, then garbage rows
BADFREQ,100,0.05,3,2024-01-01,2030-01-01,30/360,IN,true
PCT,100,7.25,2,2024-01-01,2030-01-01,30/360,IN,true
BADDATE,100,0.05,2,2024-02-30,2030-01-01,30/360,IN,true
BACKWARDS,100,0.05,2,2030-01-01,2024-01-01,30/360,IN,true
NODC,100,0.05,2,2024-01-01,2030-01-01,ACT/999,IN,true
NOEOM,100,0.05,2,2024-01-01,2030-01-01,30/360,IN,maybe
FAR,100,0.05,2,2024-01-01,9999-12-31,30/360,IN,true
NAN,nan,0.05,2,2024-01-01,2030-01-01,30/360,IN,true
EXTRA,100,0.05,2,2024-01-01,2030-01-01,30/360,IN,true,surprise
DUP,100,0.05,2,2024-01-01,2030-01-01,30/360,IN,true
DUP,100,0.06,2,2024-01-01,2030-01-01,30/360,IN,true
,100,0.05,2,2024-01-01,2030-01-01,30/360,IN,true
éè中,100,0.05,2,2024-01-01,2030-01-01,30/360,IN,true
"""

QUOTES = """bond_id,trade_date,settle_date,clean_price,ytm
GOOD,2026-12-04,,101.25,
GOOD,,2026-12-15,,0.069
GOOD,,2026-12-15,,-0.49
GOOD,,2026-12-15,,4.99
ZERO,,2026-12-15,35.5,
CENT,,2120-02-28,,0.05
GOOD,,2026-12-15,1e12,
GOOD,,2026-12-15,100,0.07
GOOD,,2026-12-15,-5,
GOOD,,2020-01-01,,0.05
GOOD,,2026-13-45,,0.05
GOOD,,2026-12-15,abc,
GOOD,,2026-12-15,,inf
GOST,,2026-12-15,,0.05
BADFREQ,,2026-12-15,,0.05
PCT,,2026-12-15,,0.05
FAR,,2026-12-15,,0.05
DUP,,2026-12-15,,0.05
éè中,,2026-12-15,,0.05
"""


@pytest.fixture
def files(tmp_path):
    t, q = tmp_path / "terms.csv", tmp_path / "quotes.csv"
    t.write_text(TERMS, encoding="utf-8")
    q.write_text(QUOTES, encoding="utf-8")
    return tmp_path, t, q


def run(tmp, t, q, *extra, out="r.jsonl"):
    rc = main(["price", "--terms", str(t), "--quotes", str(q), "--out", str(tmp / out),
               "--format", "jsonl" if out.endswith("jsonl") else "csv", *extra])
    return rc, tmp / out


def test_every_quote_gets_a_row_and_good_rows_price(files, capsys):
    tmp, t, q = files
    rc, out = run(tmp, t, q, "--workers", "1")
    assert rc == 1  # finished, with some ERROR rows
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == QUOTES.count("\n") - 1
    status = [(r["bond_id"], r["status"]) for r in recs]
    assert status[:6] == [("GOOD", "OK")] * 4 + [("ZERO", "OK"), ("CENT", "OK")]
    assert all(s == "ERROR" for _, s in status[6:16])
    assert status[16] == ("FAR", "OK")          # 9999-12-31 maturity still prices
    assert status[17][1] == "ERROR" and "duplicate" in recs[17]["error"]
    assert status[18] == ("éè中", "OK")
    for r in recs:
        assert (r["status"] == "OK") == (r["error"] is None)
    assert "unknown bond_id" in recs[13]["error"] and "invalid term sheet" in recs[14]["error"]
    assert "coupon_rate" in recs[15]["error"]


def test_csv_and_jsonl_agree_and_streaming_is_chunk_and_worker_invariant(files):
    tmp, t, q = files
    _, a = run(tmp, t, q, "--chunk", "1", "--workers", "1", out="a.csv")
    _, b = run(tmp, t, q, "--chunk", "1000", "--workers", "2", out="b.csv")
    assert a.read_bytes() == b.read_bytes()
    _, j = run(tmp, t, q, out="c.jsonl")
    rows = a.read_text().splitlines()[1:]
    recs = [json.loads(x) for x in j.read_text().splitlines()]
    assert [r.split(",")[0] for r in rows] == [r["bond_id"] for r in recs]


@pytest.mark.parametrize("terms_text", [
    "", "bond_id,face\nA,100\n", "bond_id,bond_id,face,coupon_rate,frequency,issue_date,maturity_date\n",
])
def test_unusable_files_exit_2(tmp_path, terms_text, capsys):
    t = tmp_path / "t.csv"
    t.write_text(terms_text)
    q = tmp_path / "q.csv"
    q.write_text("bond_id,ytm\nA,0.05\n")
    assert main(["price", "--terms", str(t), "--quotes", str(q), "--out", str(tmp_path / "r.csv")]) == 2
    assert "error:" in capsys.readouterr().err


def test_missing_file_exit_2(tmp_path, capsys):
    assert main(["price", "--terms", str(tmp_path / "nope.csv"), "--quotes", str(tmp_path / "x.csv")]) == 2


def test_bad_arguments_exit_2(tmp_path, files):
    tmp, t, q = files
    assert main(["price", "--terms", str(t), "--quotes", str(q), "--chunk", "0"]) == 2
    with pytest.raises(SystemExit) as e:
        main(["price", "--terms", str(t)])
    assert e.value.code == 2


def test_binary_garbage_does_not_crash(tmp_path):
    t = tmp_path / "t.csv"
    t.write_bytes(b"bond_id,face,coupon_rate,frequency,issue_date,maturity_date\n" + bytes(range(256)) * 4 + b"\n")
    q = tmp_path / "q.csv"
    q.write_bytes(b"bond_id,ytm\n\x00\xff\xfe,0.05\n")
    rc = main(["price", "--terms", str(t), "--quotes", str(q), "--out", str(tmp_path / "r.csv")])
    assert rc == 1
    assert "ERROR" in (tmp_path / "r.csv").read_text()
