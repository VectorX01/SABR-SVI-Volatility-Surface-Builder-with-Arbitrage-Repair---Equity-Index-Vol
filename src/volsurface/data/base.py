"""Common container for an option-chain snapshot."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

# Canonical quote schema produced by every loader.
QUOTE_COLUMNS = [
    "expiry",        # tz-aware UTC expiry timestamp
    "T",             # year fraction to expiry (ACT/365)
    "strike",
    "is_call",
    "bid", "ask", "mid", "mark",
    "volume", "open_interest",
    "venue_iv",      # venue's own IV, if published (for cross-checking ours)
    "venue_forward", # venue's own forward, if published
]


@dataclass
class ChainSnapshot:
    """One timestamped option chain plus the underlying state."""

    quotes: pd.DataFrame
    spot: float
    asof: datetime
    underlying: str
    source: str
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        missing = set(QUOTE_COLUMNS) - set(self.quotes.columns)
        if missing:
            raise ValueError(f"snapshot missing columns: {sorted(missing)}")
        self.quotes = self.quotes.sort_values(["T", "strike", "is_call"]).reset_index(drop=True)

    @property
    def expiries(self):
        return sorted(self.quotes["expiry"].unique())

    def summary(self) -> str:
        q = self.quotes
        lines = [
            f"{self.underlying} @ {self.source}   spot={self.spot:,.2f}   "
            f"asof={self.asof:%Y-%m-%d %H:%M UTC}",
            f"{len(q):,} raw quotes across {q['expiry'].nunique()} expiries",
            "",
            f"{'expiry':>12} {'T(y)':>7} {'n':>5} {'strikes':>8} {'K range':>22}",
        ]
        for exp, g in q.groupby("expiry"):
            lines.append(
                f"{pd.Timestamp(exp):%Y-%m-%d} {g['T'].iloc[0]:7.4f} {len(g):5d} "
                f"{g['strike'].nunique():8d} "
                f"{g['strike'].min():10,.0f}-{g['strike'].max():<10,.0f}")
        return "\n".join(lines)

    def to_csv(self, path):
        self.quotes.to_csv(path, index=False)
        return path


def year_fraction(asof: datetime, expiry: datetime) -> float:
    """ACT/365 year fraction.  Calendar time, not business time.

    A business-time (or trading-hour) clock fits weekend/holiday effects better,
    but it is a separate modelling choice; using ACT/365 everywhere keeps the
    calendar-arbitrage test and the quoted term structure on one consistent axis.
    """
    if asof.tzinfo is None:
        asof = asof.replace(tzinfo=timezone.utc)
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    return max((expiry - asof).total_seconds() / (365.0 * 86400.0), 0.0)
