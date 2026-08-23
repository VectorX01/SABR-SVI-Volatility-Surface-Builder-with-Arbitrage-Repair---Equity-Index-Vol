"""Yahoo Finance option-chain loader (SPX, SPY and other listed names).

Included so the pipeline is exercised on a real *equity index* surface, which
behaves quite differently from crypto: a hard negative skew from index put
demand, and a discount factor that is genuinely non-unit at the long end.

Yahoo publishes no forward, so the forward and the discount factor are recovered
from put-call parity in :mod:`volsurface.preprocess` -- which is what you have
to do with any listed-equity chain anyway.

**Prefer ^SPX over SPY.**  SPY options are American-style, so put-call parity
holds only as an inequality: the early-exercise premium sits mostly in the ITM
puts and biases the parity regression.  Running this pipeline on SPY produces
implied rates around -15% with discount factors above 1, which is not a bug in
the regression -- it is the early-exercise premium being read as carry.  SPX
options are European and cash-settled, so parity is exact and every European
formula in this project applies without qualification.  SPY is still supported,
because seeing that failure mode is instructive, but the default is ^SPX.
"""
from __future__ import annotations

from datetime import datetime, time, timezone

import numpy as np
import pandas as pd

from .base import QUOTE_COLUMNS, ChainSnapshot, year_fraction

# US equity options expire at the 16:00 ET close == 20:00 UTC (21:00 during EST).
US_CLOSE_UTC = time(20, 0)


def _spot(tk) -> float:
    """Last price, tolerating index tickers where fast_info has no last_price."""
    try:
        px = tk.fast_info.get("last_price")
        if px:
            return float(px)
    except Exception:
        pass
    hist = tk.history(period="5d")
    if len(hist):
        return float(hist["Close"].iloc[-1])
    raise RuntimeError("could not determine spot")


def load_chain(ticker: str = "^SPX", max_expiries: int = 12,
               min_days: float = 5.0, max_days: float = 400.0) -> ChainSnapshot:
    import yfinance as yf

    tk = yf.Ticker(ticker)
    spot = _spot(tk)
    asof = datetime.now(timezone.utc)

    # Choose expiries spread across the term structure, not simply the nearest
    # ones.  SPX lists daily expiries for the next month, so taking the first N
    # gives twelve smiles inside three weeks -- a term structure with no term.
    # Sampling evenly in sqrt(T) matches how vol actually varies with maturity.
    candidates = []
    for date_str in tk.options:
        expiry = datetime.combine(
            pd.Timestamp(date_str).date(), US_CLOSE_UTC, tzinfo=timezone.utc)
        days = (expiry - asof).total_seconds() / 86400.0
        if min_days <= days <= max_days:
            candidates.append((date_str, expiry, days))
    if len(candidates) > max_expiries:
        roots = np.sqrt([c[2] for c in candidates])
        targets = np.linspace(roots[0], roots[-1], max_expiries)
        picked, used = [], set()
        for t in targets:
            j = int(np.argmin(np.abs(roots - t)))
            while j in used and j + 1 < len(candidates):
                j += 1
            if j not in used:
                used.add(j)
                picked.append(candidates[j])
        candidates = sorted(picked, key=lambda c: c[2])

    frames = []
    for date_str, expiry, _days in candidates:
        chain = tk.option_chain(date_str)
        for df, is_call in ((chain.calls, True), (chain.puts, False)):
            if df.empty:
                continue
            out = pd.DataFrame({
                "expiry": expiry,
                "T": year_fraction(asof, expiry),
                "strike": df["strike"].astype(float),
                "is_call": is_call,
                "bid": df["bid"].astype(float),
                "ask": df["ask"].astype(float),
                "mark": df["lastPrice"].astype(float),
                "volume": df.get("volume", pd.Series(0, index=df.index)).fillna(0).astype(float),
                "open_interest": df.get("openInterest", pd.Series(0, index=df.index)).fillna(0).astype(float),
                "venue_iv": df.get("impliedVolatility", pd.Series(np.nan, index=df.index)).astype(float),
                "venue_forward": np.nan,
            })
            out["mid"] = np.where(
                (out["bid"] > 0) & (out["ask"] > 0), (out["bid"] + out["ask"]) / 2, np.nan)
            frames.append(out)

    if not frames:
        raise RuntimeError(f"no usable Yahoo expiries for {ticker}")

    quotes = pd.concat(frames, ignore_index=True)[QUOTE_COLUMNS]
    return ChainSnapshot(quotes=quotes, spot=spot, asof=asof,
                         underlying=ticker, source="yahoo",
                         meta={"close_utc": str(US_CLOSE_UTC)})
