"""Price sensitivity to yield ("price elasticity"): durations, convexity, DV01.

Analytic measures come from the same column-sequential sums as the price, so
they are exact derivatives of the priced cash-flow stream (time in years = t/f):

    P      = sum CF_k v^t_k                     v = 1/(1 + y/f)
    MacD   = sum (t_k/f) CF_k v^t_k / P
    ModD   = MacD / (1 + y/f)                   = -(1/P) dP/dy
    Conv   = sum t_k (t_k+1) CF_k v^t_k / (f^2 (1+y/f)^2 P)  = (1/P) d2P/dy2
    DV01   = ModD * P * 1bp                      (per 100 face; price change for -1bp)

Effective duration/convexity re-price at y +/- h (bump-and-reprice) and serve as
an independent finite-difference cross-check of the analytic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .models import TermSheet
from .pricing import _pv_sums, compile_bond, pack

__all__ = ["risk_matrix", "RiskMeasures", "risk", "BUMP"]

BUMP = 1e-4  # 1 basis point


def risk_matrix(cf, tt, freq, y, bump: float = BUMP) -> dict:
    y = np.asarray(y, dtype=np.float64)
    base = 1.0 + y / freq
    p, s1, s2 = _pv_sums(cf, tt, base, 2)
    with np.errstate(all="ignore"):
        mac = s1 / (freq * p)
        mod = mac / base
        conv = s2 / (freq * freq * base * base * p)
        dv01 = mod * p * BUMP
        p_up = _pv_sums(cf, tt, 1.0 + (y + bump) / freq, 0)[0]
        p_dn = _pv_sums(cf, tt, 1.0 + (y - bump) / freq, 0)[0]
        eff_dur = (p_dn - p_up) / (2.0 * p * bump)
        eff_conv = (p_dn + p_up - 2.0 * p) / (p * bump * bump)
    return dict(dirty=p, macaulay=mac, modified=mod, convexity=conv, dv01=dv01,
                effective_duration=eff_dur, effective_convexity=eff_conv)


@dataclass(frozen=True)
class RiskMeasures:
    macaulay: float
    modified: float
    convexity: float
    dv01: float
    effective_duration: float
    effective_convexity: float


def risk(term: TermSheet, settle: date, ytm: float) -> RiskMeasures:
    cf, tt, f = pack([compile_bond(term, settle)])
    r = risk_matrix(cf, tt, f, np.array([float(ytm)]))
    return RiskMeasures(*(float(r[k][0]) for k in
                          ("macaulay", "modified", "convexity", "dv01",
                           "effective_duration", "effective_convexity")))
