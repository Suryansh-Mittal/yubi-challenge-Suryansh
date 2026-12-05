from datetime import date

import pytest

from bond_engine.calendar import (BusinessCalendar, adjust, get_calendar,
                                  load_holidays_csv)

D = date
WE = get_calendar("WEEKENDS")
IN = get_calendar("IN")


def test_weekday_sanity():
    assert D(2026, 1, 31).weekday() == 5      # Saturday
    assert D(2026, 11, 1).weekday() == 6      # Sunday
    assert D(2026, 1, 26).weekday() == 0      # Monday (Republic Day)


@pytest.mark.parametrize("conv,expected", [
    ("UNADJUSTED", D(2026, 1, 31)),
    ("FOLLOWING", D(2026, 2, 2)),
    ("MODIFIED_FOLLOWING", D(2026, 1, 30)),   # following crosses month end -> go back
    ("PRECEDING", D(2026, 1, 30)),
    ("MODIFIED_PRECEDING", D(2026, 1, 30)),
])
def test_adjust_month_end_saturday(conv, expected):
    assert adjust(D(2026, 1, 31), conv, WE) == expected


def test_modified_preceding_crosses_month_start():
    assert adjust(D(2026, 11, 1), "MODIFIED_PRECEDING", WE) == D(2026, 11, 2)
    assert adjust(D(2026, 11, 1), "PRECEDING", WE) == D(2026, 10, 30)


def test_business_day_unchanged():
    for conv in ("FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING", "MODIFIED_PRECEDING"):
        assert adjust(D(2026, 1, 28), conv, WE) == D(2026, 1, 28)


def test_india_fixed_holidays_and_lag():
    assert not IN.is_business_day(D(2026, 1, 26))
    assert IN.is_business_day(D(2026, 1, 27))
    assert adjust(D(2026, 1, 26), "FOLLOWING", IN) == D(2026, 1, 27)
    # Friday + 1 business day skips weekend and Monday Republic Day
    assert IN.add_business_days(D(2026, 1, 23), 1) == D(2026, 1, 27)
    assert WE.add_business_days(D(2026, 1, 23), 1) == D(2026, 1, 26)
    assert WE.add_business_days(D(2026, 1, 24), 0) == D(2026, 1, 26)
    with pytest.raises(ValueError):
        WE.add_business_days(D(2026, 1, 24), -1)


def test_pluggable_holidays(tmp_path):
    p = tmp_path / "hol.csv"
    p.write_text("date,name\n2026-03-04,Holi\n# comment\n2026-11-09,Diwali\n")
    hol = load_holidays_csv(p)
    cal = IN.with_holidays(hol, "IN_2026")
    assert not cal.is_business_day(D(2026, 3, 4))
    assert IN.is_business_day(D(2026, 3, 4))
    bad = tmp_path / "bad.csv"
    bad.write_text("2026-13-01\n")
    with pytest.raises(ValueError):
        load_holidays_csv(bad)


def test_unknown_names_rejected():
    with pytest.raises(ValueError):
        get_calendar("MARS")
    with pytest.raises(ValueError):
        adjust(D(2026, 1, 31), "SIDEWAYS", WE)


def test_custom_weekend():
    gulf = BusinessCalendar("GULF", weekend=frozenset({4, 5}))  # Fri/Sat
    assert not gulf.is_business_day(D(2026, 1, 30))  # Friday
    assert gulf.is_business_day(D(2026, 2, 1))       # Sunday
