"""Deribit public-API option-chain loader (BTC / ETH).

Deribit is used as the primary source because it is free, needs no key, trades
24/7 (so a snapshot is never stale on a weekend), and quotes a dense strike
ladder across ~15 listed expiries -- which is what makes a *surface* fit
meaningful rather than a handful of points per smile.

Two Deribit conventions matter:

*  Option prices are quoted in units of the underlying coin.  A quote of
   0.0587 BTC on a $77k index is a $4,533 premium, so every price is scaled by
   the index.
*  ``underlying_price`` is the price of the *futures contract expiring with the
   option*, i.e. exactly the forward this smile should be struck against.  We
   keep it, but the pipeline still re-derives the forward from put-call parity
   and cross-checks the two.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import pandas as pd
import requests

from .base import QUOTE_COLUMNS, ChainSnapshot, year_fraction

API = "https://www.deribit.com/api/v2/public"
_INSTRUMENT = re.compile(r"^(?P<ccy>[A-Z]+)-(?P<exp>\d{1,2}[A-Z]{3}\d{2})-(?P<strike>[\d.]+)-(?P<cp>[CP])$")
# Deribit options settle at 08:00 UTC on the expiry date.
SETTLEMENT_HOUR = 8


def _get(session, endpoint, **params):
    r = session.get(f"{API}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    payload = r.json()
    if "error" in payload:
        raise RuntimeError(f"Deribit error on {endpoint}: {payload['error']}")
    return payload["result"]


def _parse_expiry(token: str) -> datetime:
    return datetime.strptime(token, "%d%b%y").replace(
        hour=SETTLEMENT_HOUR, tzinfo=timezone.utc)


def load_chain(currency: str = "BTC", session=None) -> ChainSnapshot:
    """Fetch the full live option chain for `currency`."""
    session = session or requests.Session()
    currency = currency.upper()

    index = _get(session, "get_index_price", index_name=f"{currency.lower()}_usd")
    spot = float(index["index_price"])
    book = _get(session, "get_book_summary_by_currency", currency=currency, kind="option")
    asof = datetime.now(timezone.utc)

    rows = []
    for b in book:
        m = _INSTRUMENT.match(b["instrument_name"])
        if not m:
            continue
        expiry = _parse_expiry(m["exp"])
        T = year_fraction(asof, expiry)
        if T <= 0:
            continue  # expires today at 08:00 UTC and we are past it

        # Coin-denominated -> USD.  Deribit converts premium at the index.
        def usd(key):
            v = b.get(key)
            return float(v) * spot if v is not None else float("nan")

        bid, ask = usd("bid_price"), usd("ask_price")
        mid = (bid + ask) / 2 if pd.notna(bid) and pd.notna(ask) else float("nan")
        iv = b.get("mark_iv")
        rows.append({
            "expiry": expiry,
            "T": T,
            "strike": float(m["strike"]),
            "is_call": m["cp"] == "C",
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "mark": usd("mark_price"),
            "volume": float(b.get("volume") or 0.0),
            "open_interest": float(b.get("open_interest") or 0.0),
            "venue_iv": float(iv) / 100.0 if iv else float("nan"),  # Deribit quotes %
            "venue_forward": float(b.get("underlying_price") or "nan"),
        })

    if not rows:
        raise RuntimeError("Deribit returned no parseable option instruments")

    return ChainSnapshot(
        quotes=pd.DataFrame(rows)[QUOTE_COLUMNS],
        spot=spot,
        asof=asof,
        underlying=f"{currency}-USD",
        source="deribit",
        meta={"api": API, "settlement_hour_utc": SETTLEMENT_HOUR},
    )
