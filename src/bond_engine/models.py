"""Immutable, strictly validated input records."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Mapping, Optional

from .calendar import BusinessDayConvention, get_calendar
from .daycount import get_day_count
from .schedule import VALID_FREQUENCIES

__all__ = ["TermSheet", "MarketQuote", "PRESETS", "from_preset", "to_decimal", "to_date"]


def to_decimal(x: Any, name: str) -> Decimal:
    if isinstance(x, Decimal):
        d = x
    elif isinstance(x, float):
        # repr() round-trips, so 0.0725 becomes Decimal('0.0725') and not its binary expansion
        d = Decimal(repr(x))
    else:
        try:
            d = Decimal(str(x).strip())
        except (InvalidOperation, ValueError):
            raise ValueError(f"{name}: not a number: {x!r}") from None
    if not d.is_finite():
        raise ValueError(f"{name}: must be finite, got {x!r}")
    return d


def to_date(x: Any, name: str) -> date:
    if isinstance(x, date):
        return x
    try:
        return date.fromisoformat(str(x).strip())
    except ValueError:
        raise ValueError(f"{name}: expected ISO date YYYY-MM-DD, got {x!r}") from None


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    face: Decimal
    coupon_rate: Decimal          # annual rate as a fraction, 0.0725 = 7.25%
    frequency: int                # coupons per year: 1, 2, 4, 12
    issue_date: date
    maturity_date: date
    day_count: str = "30/360"
    first_coupon_date: Optional[date] = None
    business_day_convention: str = "FOLLOWING"
    calendar: str = "WEEKENDS"
    settlement_lag: int = 1       # business days from trade to settlement
    currency: str = "INR"
    eom: bool = True
    stub: str = "short"

    def __post_init__(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise ValueError("bond_id must be a non-empty string")
        object.__setattr__(self, "face", to_decimal(self.face, "face"))
        object.__setattr__(self, "coupon_rate", to_decimal(self.coupon_rate, "coupon_rate"))
        object.__setattr__(self, "issue_date", to_date(self.issue_date, "issue_date"))
        object.__setattr__(self, "maturity_date", to_date(self.maturity_date, "maturity_date"))
        if self.first_coupon_date is not None:
            object.__setattr__(self, "first_coupon_date", to_date(self.first_coupon_date, "first_coupon_date"))
        if self.face <= 0:
            raise ValueError(f"{self.bond_id}: face must be positive")
        if not (Decimal(0) <= self.coupon_rate < Decimal(1)):
            raise ValueError(f"{self.bond_id}: coupon_rate must be in [0, 1) (a fraction, e.g. 0.0725)")
        if isinstance(self.frequency, bool) or int(self.frequency) != self.frequency \
                or int(self.frequency) not in VALID_FREQUENCIES:
            raise ValueError(f"{self.bond_id}: frequency must be one of {VALID_FREQUENCIES}")
        object.__setattr__(self, "frequency", int(self.frequency))
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity_date must be after issue_date")
        if self.stub not in ("short", "long"):
            raise ValueError(f"{self.bond_id}: stub must be 'short' or 'long'")
        if isinstance(self.settlement_lag, bool) or int(self.settlement_lag) != self.settlement_lag \
                or not 0 <= int(self.settlement_lag) <= 30:
            raise ValueError(f"{self.bond_id}: settlement_lag must be an integer in [0, 30]")
        object.__setattr__(self, "settlement_lag", int(self.settlement_lag))
        get_day_count(self.day_count)  # raises on unknown convention
        object.__setattr__(self, "business_day_convention",
                           BusinessDayConvention.normalize(self.business_day_convention))
        get_calendar(self.calendar)
        if not isinstance(self.currency, str) or len(self.currency) != 3:
            raise ValueError(f"{self.bond_id}: currency must be a 3-letter code")
        # exact rationals cached once (not dataclass fields: excluded from eq/repr)
        object.__setattr__(self, "_face_q", Fraction(self.face))
        object.__setattr__(self, "_coupon_per_unit_q",
                           Fraction(self.face) * Fraction(self.coupon_rate) / int(self.frequency))


@dataclass(frozen=True)
class MarketQuote:
    """A quote for one bond: exactly one of ``clean_price`` (per 100 face) or ``ytm``.

    Settlement is either given explicitly or derived from ``trade_date`` plus the
    term sheet's settlement lag on its business calendar.
    """

    bond_id: str
    trade_date: Optional[date] = None
    settle_date: Optional[date] = None
    clean_price: Optional[Decimal] = None
    ytm: Optional[Decimal] = None

    def __post_init__(self) -> None:
        if self.trade_date is not None:
            object.__setattr__(self, "trade_date", to_date(self.trade_date, "trade_date"))
        if self.settle_date is not None:
            object.__setattr__(self, "settle_date", to_date(self.settle_date, "settle_date"))
        if self.trade_date is None and self.settle_date is None:
            raise ValueError(f"{self.bond_id}: quote needs trade_date or settle_date")
        if (self.clean_price is None) == (self.ytm is None):
            raise ValueError(f"{self.bond_id}: give exactly one of clean_price or ytm")
        if self.clean_price is not None:
            p = to_decimal(self.clean_price, "clean_price")
            if p <= 0:
                raise ValueError(f"{self.bond_id}: clean_price must be positive")
            object.__setattr__(self, "clean_price", p)
        if self.ytm is not None:
            y = to_decimal(self.ytm, "ytm")
            if not Decimal("-0.5") < y < Decimal("5"):
                raise ValueError(f"{self.bond_id}: ytm must be within (-50%, 500%) as a fraction")
            object.__setattr__(self, "ytm", y)


# Market-convention presets.  Indian G-Secs: semi-annual, 30/360.  Indian corporate
# bonds (SEBI circular): ACT/365 with annual coupons as the common case.
PRESETS: Mapping[str, Mapping[str, Any]] = {
    "IN_GSEC": dict(frequency=2, day_count="30/360", business_day_convention="PRECEDING",
                    calendar="IN", settlement_lag=1, currency="INR"),
    "IN_CORP": dict(frequency=1, day_count="ACT/365F", business_day_convention="FOLLOWING",
                    calendar="IN", settlement_lag=1, currency="INR"),
    "US_TSY": dict(frequency=2, day_count="ACT/ACT ICMA", business_day_convention="FOLLOWING",
                   calendar="WEEKENDS", settlement_lag=1, currency="USD"),
    "EUR_CORP": dict(frequency=1, day_count="ACT/ACT ICMA", business_day_convention="FOLLOWING",
                     calendar="WEEKENDS", settlement_lag=2, currency="EUR"),
}


def from_preset(preset: str, **fields: Any) -> TermSheet:
    try:
        base = dict(PRESETS[preset.upper()])
    except KeyError:
        raise ValueError(f"unknown preset {preset!r}; available: {sorted(PRESETS)}") from None
    base.update(fields)
    return TermSheet(**base)
