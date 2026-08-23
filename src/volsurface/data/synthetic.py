"""Deterministic synthetic chain, generated from a known SVI surface.

Used for two things: (1) an offline demo so the pipeline runs with no network,
and (2) tests -- because here the *true* parameters are known, so calibration
can be checked for recovery rather than merely for a small residual.

Optionally injects a calendar-arbitrage violation and a butterfly violation, so
the arbitrage detector can be tested against faults with a known location.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ..black import black76
from .base import QUOTE_COLUMNS, ChainSnapshot

# A plausible index-like SSVI-ish term structure: (T, a, b, rho, m, sigma) raw SVI.
TRUE_SVI = {
    0.0192: (0.00060, 0.0420, -0.62, 0.010, 0.055),
    0.0833: (0.00190, 0.0900, -0.58, 0.014, 0.075),
    0.2500: (0.00520, 0.1600, -0.55, 0.020, 0.110),
    0.5000: (0.01020, 0.2300, -0.50, 0.028, 0.150),
    1.0000: (0.02100, 0.3200, -0.45, 0.038, 0.200),
    2.0000: (0.04300, 0.4300, -0.40, 0.050, 0.270),
}


def svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def load_chain(spot: float = 5000.0, rate: float = 0.042, div: float = 0.013,
               n_strikes: int = 41, noise_bp: float = 25.0, seed: int = 7,
               inject_butterfly_arb: bool = False,
               inject_calendar_arb: bool = False) -> ChainSnapshot:
    rng = np.random.default_rng(seed)
    asof = datetime(2026, 1, 15, 21, 0, tzinfo=timezone.utc)
    rows = []

    for i, (T, params) in enumerate(sorted(TRUE_SVI.items())):
        a, b, rho, m, sig = params
        # A calendar violation is injected below by marking this slice; scaling
        # `a` and `b` cannot produce one, because the term structure of variance
        # grows faster than those parameters shrink.
        calendar_arb_slice = inject_calendar_arb and i == 3
        df = np.exp(-rate * T)
        fwd = spot * np.exp((rate - div) * T)
        # Strike ladder spanning roughly +/- 4 standard deviations.
        atm_vol = np.sqrt(svi_w(0.0, a, b, rho, m, sig) / T)
        kmax = 4.0 * atm_vol * np.sqrt(T)
        ks = np.linspace(-kmax, kmax, n_strikes)
        strikes = np.unique(np.round(fwd * np.exp(ks) / 5.0) * 5.0)
        # Pick the exact strike to corrupt rather than a k-window: the ladder is
        # rounded to a 5-point grid, so a fixed window can miss every strike.
        arb_strike = (strikes[int(np.argmin(np.abs(np.log(strikes / fwd) + 0.05)))]
                      if inject_butterfly_arb and i == 2 else None)
        for K in strikes:
            k = np.log(K / fwd)
            w = svi_w(k, a, b, rho, m, sig)
            vol = np.sqrt(max(w, 1e-8) / T)
            if K == arb_strike:
                # A vol *spike* at one strike raises that call price above the
                # chord through its neighbours, which is what breaks convexity.
                # Depressing the vol instead only makes the curve more convex.
                vol *= 1.30
            if calendar_arb_slice:
                # Quote this whole expiry ~30% too low in vol, which drags its
                # total variance below the previous expiry's and so violates the
                # calendar condition.  This is what a stale or mis-stamped feed
                # for one expiry actually looks like.
                vol *= 0.70
            vol *= 1.0 + rng.normal(0, noise_bp / 1e4)
            for is_call in (K >= fwd, not (K >= fwd)):
                px = float(black76(fwd, K, T, vol, df, is_call))
                spread = max(0.02 * px, 0.05)
                rows.append({
                    "expiry": asof + timedelta(days=T * 365.0),
                    "T": T, "strike": float(K), "is_call": bool(is_call),
                    "bid": max(px - spread / 2, 0.0), "ask": px + spread / 2,
                    "mid": px, "mark": px,
                    "volume": float(rng.integers(10, 5000)),
                    "open_interest": float(rng.integers(100, 20000)),
                    "venue_iv": np.nan, "venue_forward": fwd,
                })

    return ChainSnapshot(
        quotes=pd.DataFrame(rows)[QUOTE_COLUMNS], spot=spot, asof=asof,
        underlying="SYNTH-IDX", source="synthetic",
        meta={"true_svi": TRUE_SVI, "rate": rate, "div": div,
              "injected_butterfly_arb": inject_butterfly_arb,
              "injected_calendar_arb": inject_calendar_arb})
