from datetime import date
from fractions import Fraction as F

import pytest
from hypothesis import given, strategies as st

from bond_engine.daycount import available_day_counts, get_day_count, register

D = date


@pytest.mark.parametrize(
    "conv,start,end,expected",
    [
        # 30/360 Bond Basis (ISDA 4.16(f))
        ("30/360", D(2026, 1, 31), D(2026, 2, 28), F(28, 360)),
        ("30/360", D(2026, 1, 30), D(2026, 3, 31), F(60, 360)),
        ("30/360", D(2026, 1, 15), D(2026, 3, 31), F(76, 360)),   # D2=31 kept when D1<30
        ("30/360", D(2023, 2, 28), D(2024, 2, 29), F(361, 360)),  # no Feb EOM rule
        ("30/360", D(2025, 6, 30), D(2025, 12, 31), F(180, 360)),
        # 30/360 US (SIA) with end-of-February rules
        ("30/360 US", D(2024, 2, 29), D(2024, 8, 31), F(180, 360)),
        ("30/360 US", D(2023, 2, 28), D(2024, 2, 29), F(360, 360)),
        ("30/360 US", D(2023, 2, 28), D(2023, 8, 31), F(180, 360)),
        ("30/360 US", D(2024, 1, 15), D(2024, 2, 29), F(44, 360)),
        # 30E/360 (Eurobond)
        ("30E/360", D(2026, 1, 31), D(2026, 2, 28), F(28, 360)),
        ("30E/360", D(2026, 1, 15), D(2026, 3, 31), F(75, 360)),
        ("30E/360", D(2024, 2, 29), D(2024, 8, 31), F(181, 360)),
        # ACT/360, ACT/365F
        ("ACT/360", D(2024, 1, 1), D(2024, 3, 1), F(60, 360)),     # leap Feb
        ("ACT/360", D(2023, 1, 1), D(2023, 3, 1), F(59, 360)),
        ("ACT/365F", D(2024, 1, 1), D(2025, 1, 1), F(366, 365)),
        ("ACT/365F", D(2025, 3, 31), D(2025, 9, 30), F(183, 365)),
        # ACT/ACT ISDA splits across calendar years
        ("ACT/ACT ISDA", D(2023, 12, 15), D(2024, 1, 15), F(17, 365) + F(14, 366)),
        ("ACT/ACT ISDA", D(2024, 1, 1), D(2025, 1, 1), F(1)),
        ("ACT/ACT ISDA", D(2023, 7, 1), D(2024, 7, 1), F(184, 365) + F(182, 366)),
        ("ACT/ACT ISDA", D(2024, 2, 28), D(2024, 3, 1), F(2, 366)),
    ],
)
def test_reference_cases(conv, start, end, expected):
    assert get_day_count(conv).fraction(start, end) == expected


def test_act_act_icma_uses_reference_period():
    dc = get_day_count("ACT/ACT ICMA")
    # 182-day reference period, semi-annual
    assert dc.fraction(D(2024, 1, 1), D(2024, 3, 1), D(2024, 1, 1), D(2024, 7, 1), 2) == F(60, 364)
    # a full reference period is exactly 1/f
    assert dc.fraction(D(2024, 1, 1), D(2024, 7, 1), D(2024, 1, 1), D(2024, 7, 1), 2) == F(1, 2)
    with pytest.raises(ValueError):
        dc.fraction(D(2024, 1, 1), D(2024, 3, 1))


def test_aliases_and_unknown():
    assert get_day_count("act/365 fixed") is get_day_count("ACT/365F")
    assert get_day_count("30/360 bond basis") is get_day_count("30/360")
    with pytest.raises(ValueError, match="unknown day-count"):
        get_day_count("ACT/999")
    assert len(available_day_counts()) >= 7


def test_registry_extensible_and_rejects_duplicates():
    @register("TEST/1")
    def _one(start, end, *_):
        return F((end - start).days, 1)

    assert get_day_count("TEST/1").fraction(D(2024, 1, 1), D(2024, 1, 3)) == 2
    with pytest.raises(ValueError):
        register("TEST/1")(_one)


def test_reversed_dates_rejected():
    with pytest.raises(ValueError):
        get_day_count("ACT/360").fraction(D(2024, 1, 2), D(2024, 1, 1))


dates = st.dates(min_value=D(1990, 1, 1), max_value=D(2100, 12, 31))


@given(dates, dates, dates)
def test_actual_conventions_are_additive(a, b, c):
    a, b, c = sorted((a, b, c))
    for conv in ("ACT/360", "ACT/365F", "ACT/ACT ISDA"):
        dc = get_day_count(conv)
        assert dc.fraction(a, b) + dc.fraction(b, c) == dc.fraction(a, c)


@given(dates, dates)
def test_fractions_nonnegative_and_zero_on_same_day(a, b):
    a, b = sorted((a, b))
    for conv in ("30/360", "30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA"):
        dc = get_day_count(conv)
        assert dc.fraction(a, a) == 0
        assert dc.fraction(a, b) >= 0
