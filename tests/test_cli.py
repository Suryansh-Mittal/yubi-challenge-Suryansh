import json

from bond_engine.cli import main


def test_run_end_to_end_is_reproducible(tmp_path, capsys):
    assert main(["run", "--n", "300", "--out", str(tmp_path / "a"), "--workers", "2"]) == 0
    assert main(["run", "--n", "300", "--out", str(tmp_path / "b"), "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "determinism" in out and "PASS" in out
    for u in ("in_sample", "out_of_sample", "stress"):
        a = (tmp_path / "a" / f"results_{u}.csv").read_bytes()
        b = (tmp_path / "b" / f"results_{u}.csv").read_bytes()
        assert a == b
    s = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert all(v["errors"] == 0 for v in s["universes"].values())


def test_price_command_on_generated_files(tmp_path, capsys):
    assert main(["gen", "--universe", "out_of_sample", "--n", "50", "--out", str(tmp_path)]) == 0
    rc = main(["price", "--terms", str(tmp_path / "out_of_sample_terms.csv"),
               "--quotes", str(tmp_path / "out_of_sample_quotes.csv"),
               "--out", str(tmp_path / "r.csv"), "--workers", "1"])
    assert rc == 0
    assert len((tmp_path / "r.csv").read_text().splitlines()) == 51


def test_quote_command(capsys):
    rc = main(["quote", "--preset", "IN_GSEC", "--coupon", "0.0718", "--issue", "2023-07-24",
               "--maturity", "2033-07-24", "--settle", "2026-12-07", "--price", "101.25"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["accrued_interest"] == "2.6526111111"     # 30/360: 133/180 of 3.59
    assert out["dirty_price"] == "103.9026111111"


def test_quote_command_reports_invalid_input(capsys):
    rc = main(["quote", "--coupon", "0.07", "--issue", "2020-01-01", "--maturity", "2025-01-01",
               "--settle", "2026-01-01", "--ytm", "0.07"])
    assert rc == 1
    assert json.loads(capsys.readouterr().out)["status"] == "ERROR"
