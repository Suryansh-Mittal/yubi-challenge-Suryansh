import random
from datetime import date
from decimal import Decimal

import pytest

from bond_engine.batch import price_batch
from bond_engine.datagen import generate
from bond_engine.io import (read_quotes, read_terms, results_rows, write_quotes,
                            write_terms)
from bond_engine.models import MarketQuote, TermSheet
from bond_engine.pricing import clean_price, yield_from_clean_price


@pytest.fixture(scope="module")
def universe():
    terms, quotes = [], []
    for u in ("in_sample", "out_of_sample", "stress"):
        t, q = generate(400, seed=7, universe=u)
        terms += t
        quotes += q
    return terms, quotes


def rows(res):
    return [tuple(r) for r in results_rows(res)]


def test_all_generated_bonds_price(universe):
    res = price_batch(*universe)
    bad = [(b, e) for b, s, e in zip(res.bond_id, res.status, res.error) if s != "OK"]
    assert not bad


def test_shuffled_input_gives_identical_sorted_output(universe):
    terms, quotes = universe
    base = sorted(rows(price_batch(terms, quotes)))
    perm = list(range(len(terms)))
    random.Random(42).shuffle(perm)
    shuffled = price_batch([terms[i] for i in perm], [quotes[i] for i in perm])
    assert sorted(rows(shuffled)) == base


@pytest.mark.parametrize("block", [1, 7, 64, 100000])
def test_block_size_does_not_change_results(universe, block):
    assert rows(price_batch(*universe, block_size=block)) == rows(price_batch(*universe))


def test_single_process_equals_multi_process(universe):
    serial = rows(price_batch(*universe, workers=1))
    multi = rows(price_batch(*universe, workers=3, block_size=50, chunk_size=97))
    assert multi == serial


def test_output_in_input_order(universe):
    terms, quotes = universe
    res = price_batch(terms, quotes, workers=2, block_size=64, chunk_size=128)
    assert res.bond_id == [t.bond_id for t in terms]


def test_batch_matches_scalar_api(universe):
    terms, quotes = universe
    res = price_batch(terms, quotes)
    for i in range(0, len(terms), 37):
        t, q, s = terms[i], quotes[i], res.settle[i]
        if q.ytm is not None:
            assert res.clean[i] == clean_price(t, s, q.ytm)
        else:
            assert res.ytm[i] == yield_from_clean_price(t, s, q.clean_price)


def test_dirty_is_clean_plus_accrued_for_every_row(universe):
    res = price_batch(*universe)
    assert all(d == c + a for d, c, a in zip(res.dirty, res.clean, res.accrued))


def test_datagen_is_deterministic():
    a = generate(200, seed=1, universe="out_of_sample")
    b = generate(200, seed=1, universe="out_of_sample")
    c = generate(200, seed=2, universe="out_of_sample")
    assert a == b
    assert a != c


def test_bad_rows_are_reported_not_fatal():
    good = TermSheet("G", Decimal(100), Decimal("0.07"), 2, date(2025, 1, 15), date(2035, 1, 15))
    matured = TermSheet("M", Decimal(100), Decimal("0.07"), 2, date(2015, 1, 15), date(2025, 1, 15))
    terms = [good, matured, good]
    quotes = [MarketQuote("G", settle_date=date(2026, 3, 2), ytm=Decimal("0.07")),
              MarketQuote("M", settle_date=date(2026, 3, 2), ytm=Decimal("0.07")),
              MarketQuote("G", settle_date=date(2026, 3, 2), clean_price=Decimal("1e9"))]
    res = price_batch(terms, quotes)
    assert res.status == ["OK", "ERROR", "ERROR"]
    assert "maturity" in res.error[1] and "no yield" in res.error[2]


def test_csv_round_trip(tmp_path, universe):
    terms, quotes = universe
    write_terms(tmp_path / "t.csv", terms)
    write_quotes(tmp_path / "q.csv", quotes)
    assert read_terms(tmp_path / "t.csv") == terms
    assert read_quotes(tmp_path / "q.csv") == quotes


def test_csv_errors_name_the_line(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("bond_id,face,coupon_rate,frequency,issue_date,maturity_date\n"
                 "A,100,0.05,2,2025-01-01,2030-01-01\nB,100,0.05,3,2025-01-01,2030-01-01\n")
    with pytest.raises(ValueError, match=":3:"):
        read_terms(p)
