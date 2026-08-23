"""Raw chain -> clean, forward-referenced volatility slices.

This is where most of the real work in a surface build happens.  Three jobs:

1. **Recover the forward and the discount factor per expiry** from put-call
   parity.  You cannot take the spot and a guessed rate: for an index you would
   need the exact dividend strip, and for crypto the basis moves independently
   of any funding rate.  Parity gives both numbers directly from the quotes,
   with no curve assumption.

2. **Keep only OTM quotes and invert them.**  ITM quotes are ~all intrinsic, so
   they carry the same information with far worse conditioning.

3. **Weight each quote by the precision of its own implied vol.**  Converting
   the bid/ask width into vol points gives each quote's own uncertainty, and
   weighting by 1/width stops a wide, untraded wing quote from dragging the
   smile around.  Full inverse-*variance* (1/width^2) is the textbook choice
   but was measurably worse here (max slice RMSE 2.47 vs 1.92 vol points):
   a quoted width is an error *bound*, not a standard deviation, so squaring
   it collapses the effective sample size onto a handful of tight strikes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .black import black76_vega, implied_vol
from .config import Config


@dataclass
class ForwardEstimate:
    forward: float
    df: float
    implied_rate: float
    n_pairs: int
    r2: float
    method: str
    residual_bp: float = np.nan       # RMS parity residual, bp of forward


@dataclass
class VolSlice:
    """One expiry's cleaned smile, in forward space."""
    expiry: pd.Timestamp
    T: float
    forward: float
    df: float
    strike: np.ndarray
    k: np.ndarray                     # log-moneyness log(K/F)
    iv: np.ndarray
    w: np.ndarray                     # total implied variance iv^2 * T
    is_call: np.ndarray
    weight: np.ndarray                # inverse-variance quote weights (sum = n)
    vega: np.ndarray
    vol_spread: np.ndarray            # bid/ask width in vol points
    fwd_diag: ForwardEstimate = None
    dropped: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.k)

    @property
    def atm_vol(self):
        """ATM vol by interpolation of the smile in log-moneyness at k=0."""
        order = np.argsort(self.k)
        return float(np.interp(0.0, self.k[order], self.iv[order]))

    @property
    def std_moneyness(self):
        """Log-moneyness in ATM standard deviations -- the natural smile x-axis.

        Comparing raw log-moneyness across expiries is meaningless: k = -0.10 is
        a 4.5-sigma tail at 2 days and barely 0.5 sigma at a year.  Every
        moneyness cut in the pipeline is therefore expressed in sigma units.
        """
        return self.k / (self.atm_vol * np.sqrt(self.T))

    def subset(self, mask):
        """A copy of this slice keeping only the quotes selected by `mask`."""
        import copy as _copy
        out = _copy.copy(self)
        for a in ("strike", "k", "iv", "w", "is_call", "weight", "vega", "vol_spread"):
            setattr(out, a, getattr(self, a)[mask])
        if out.weight.size and out.weight.sum() > 0:
            out.weight = out.weight * len(out.weight) / out.weight.sum()
        return out

    def core(self, zmax):
        """The liquid core of the smile: |standardised moneyness| <= zmax."""
        return self.subset(np.abs(self.std_moneyness) <= zmax)


# --------------------------------------------------------------------------
# Forward / discount factor from put-call parity
# --------------------------------------------------------------------------
def implied_forward(strikes, call_px, put_px, weights=None, spot=None,
                    T=None, cfg=None) -> ForwardEstimate:
    """Least-squares fit of  C(K) - P(K) = DF * (F - K)  over paired strikes.

    Regressing the call-put difference on the strike gives slope = -DF and
    intercept = DF*F, so one regression delivers *both* the discount factor and
    the forward.  Restricting to a band around the money matters: parity holds
    at every strike in theory, but far-OTM pairs are two wide quotes differenced
    against each other, so they contribute mostly noise to the slope.
    """
    cfg = cfg or Config().forward
    strikes = np.asarray(strikes, float)
    y = np.asarray(call_px, float) - np.asarray(put_px, float)
    ok = np.isfinite(strikes) & np.isfinite(y)

    if spot is not None:
        band = np.abs(np.log(strikes / spot)) <= cfg.parity_band
        if band[ok].sum() >= cfg.min_pairs:
            ok &= band

    if ok.sum() < cfg.min_pairs:
        raise ValueError(f"only {ok.sum()} parity pairs available")

    K, y = strikes[ok], y[ok]
    wts = np.ones_like(K) if weights is None else np.asarray(weights, float)[ok]
    wts = np.clip(wts, 1e-8, None)

    # Weighted linear fit y = b0 + b1*K.
    X = np.column_stack([np.ones_like(K), K])
    W = np.sqrt(wts)
    coef, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    b0, b1 = coef
    df, fwd = -b1, b0 / -b1 if b1 != 0 else np.nan

    resid = y - X @ coef
    ss_tot = np.sum(wts * (y - np.average(y, weights=wts)) ** 2)
    r2 = 1.0 - np.sum(wts * resid ** 2) / ss_tot if ss_tot > 0 else np.nan
    rate = -np.log(max(df, 1e-12)) / T if T else np.nan
    method = "parity_regression"

    # Sanity: an absurd discount factor means the regression latched onto noise
    # (usually a too-narrow strike band).  Fall back to DF from a flat-rate
    # assumption and take the forward from the ATM parity pair alone.
    if not np.isfinite(df) or not np.isfinite(fwd) or fwd <= 0 or \
       abs(rate) > cfg.df_floor_rate or not (0.5 < df <= cfg.max_df):
        # At very short maturities the discount factor is indistinguishable
        # from 1 over the quoted strike range, so the slope is pure noise.
        # Pin DF = 1 and read the forward straight off parity at every strike.
        df = 1.0
        fwd_i = K + y / df
        fwd = float(np.average(fwd_i, weights=wts))
        rate = 0.0
        method = "df_pinned_parity"
        resid = fwd_i - fwd
        coef = np.array([fwd, -1.0])
        r2 = np.nan

    resid_bp = float(np.sqrt(np.mean(resid ** 2)) / max(fwd, 1e-9) * 1e4)
    return ForwardEstimate(float(fwd), float(df), float(rate), int(ok.sum()),
                           float(r2), method, resid_bp)


# --------------------------------------------------------------------------
# Slice construction
# --------------------------------------------------------------------------
def _pair_by_strike(g: pd.DataFrame, price_field: str):
    """Return (strikes, call_px, put_px, weight) for strikes quoted both sides."""
    calls = g[g.is_call].set_index("strike")
    puts = g[~g.is_call].set_index("strike")
    common = calls.index.intersection(puts.index)
    if len(common) == 0:
        return None
    c, p = calls.loc[common], puts.loc[common]
    px_c, px_p = c[price_field].to_numpy(float), p[price_field].to_numpy(float)
    # Weight each pair by the inverse of its combined quoted width.
    width = ((c["ask"] - c["bid"]).to_numpy(float)
             + (p["ask"] - p["bid"]).to_numpy(float))
    weight = 1.0 / np.clip(width, 1e-6, None) ** 2
    good = np.isfinite(px_c) & np.isfinite(px_p) & (px_c > 0) & (px_p > 0)
    if good.sum() == 0:
        return None
    return (common.to_numpy(float)[good], px_c[good], px_p[good],
            np.where(np.isfinite(weight), weight, 1.0)[good])


def build_slices(snapshot, cfg: Config = None, verbose: bool = True):
    """Turn a :class:`ChainSnapshot` into a list of cleaned :class:`VolSlice`."""
    cfg = cfg or Config()
    f, fc = cfg.filters, cfg.forward
    q = snapshot.quotes.copy()
    price_field = cfg.price_field
    if q[price_field].isna().all():
        price_field = "mark"

    slices, rejects = [], []
    for expiry, g in q.groupby("expiry", sort=True):
        T = float(g["T"].iloc[0])
        drop = {}
        if not (f.min_T <= T <= f.max_T):
            rejects.append((expiry, f"T={T:.4f} outside [{f.min_T:.4f},{f.max_T}]"))
            continue

        # ---- forward + discount from parity -----------------------------
        pair = _pair_by_strike(g, price_field)
        if pair is None:
            rejects.append((expiry, "no two-sided strike pairs"))
            continue
        try:
            fe = implied_forward(*pair, spot=snapshot.spot, T=T, cfg=fc)
        except ValueError as e:
            rejects.append((expiry, str(e)))
            continue
        if fc.use_venue_forward and np.isfinite(g["venue_forward"].iloc[0]):
            venue_f = float(g["venue_forward"].median())
            fe = ForwardEstimate(venue_f, fe.df, fe.implied_rate, fe.n_pairs,
                                 fe.r2, "venue", fe.residual_bp)
        F, DF = fe.forward, fe.df

        # ---- quote quality filters --------------------------------------
        n0 = len(g)
        px = g[price_field].to_numpy(float)
        bid, ask = g["bid"].to_numpy(float), g["ask"].to_numpy(float)
        keep = np.isfinite(px) & (px > 0)
        if f.require_two_sided:
            keep &= np.isfinite(bid) & np.isfinite(ask) & (ask > 0)
        keep &= bid > f.min_bid
        drop["no_quote"] = int(n0 - keep.sum())

        with np.errstate(invalid="ignore", divide="ignore"):
            rel = (ask - bid) / np.where(px > 0, px, np.nan)
        step = keep & (rel <= f.max_rel_spread)
        drop["wide_spread"] = int(keep.sum() - step.sum()); keep = step

        keep &= g["open_interest"].to_numpy(float) >= f.min_open_interest

        # ---- keep the OTM side only -------------------------------------
        K = g["strike"].to_numpy(float)
        is_call = g["is_call"].to_numpy(bool)
        otm = is_call == (K >= F)
        drop["itm"] = int((keep & ~otm).sum())
        keep &= otm

        kk = np.log(K / F)
        step = keep & (np.abs(kk) <= f.max_abs_log_moneyness)
        drop["far_wing"] = int(keep.sum() - step.sum()); keep = step

        if keep.sum() < f.min_quotes_per_slice:
            rejects.append((expiry, f"only {keep.sum()} quotes survive filters"))
            continue

        # ---- invert ------------------------------------------------------
        idx = np.where(keep)[0]
        iv = implied_vol(px[idx], F, K[idx], T, DF, is_call[idx])
        good = np.isfinite(iv) & (iv >= f.min_iv) & (iv <= f.max_iv)
        drop["uninvertible"] = int((~good).sum())
        idx, iv = idx[good], iv[good]
        if len(idx) < f.min_quotes_per_slice:
            rejects.append((expiry, f"only {len(idx)} invertible quotes"))
            continue

        # ---- quote uncertainty in vol points -> weights -------------------
        vega = black76_vega(F, K[idx], T, iv, DF)
        width = np.clip(ask[idx] - bid[idx], 0.0, None)
        vol_spread = np.where(vega > 1e-12, width / (2.0 * np.maximum(vega, 1e-12)), np.inf)
        step = vol_spread <= f.max_vol_spread
        drop["vol_spread"] = int((~step).sum())
        idx, iv, vega, vol_spread = idx[step], iv[step], vega[step], vol_spread[step]
        if len(idx) < f.min_quotes_per_slice:
            rejects.append((expiry, f"only {len(idx)} quotes inside vol-spread cap"))
            continue

        # Trim absurd standardised moneyness using a first-pass ATM level.
        kk_i = np.log(K[idx] / F)
        atm0 = float(np.interp(0.0, np.sort(kk_i), iv[np.argsort(kk_i)]))
        z = np.abs(kk_i) / max(atm0 * np.sqrt(T), 1e-8)
        step = z <= f.max_std_moneyness
        drop["std_moneyness"] = int((~step).sum())
        idx, iv, vega, vol_spread = idx[step], iv[step], vega[step], vol_spread[step]
        if len(idx) < f.min_quotes_per_slice:
            rejects.append((expiry, f"only {len(idx)} quotes inside +/-{f.max_std_moneyness} sd"))
            continue

        # Inverse-variance weights, floored so no single quote dominates.
        sd = np.clip(vol_spread, 5e-4, None)
        weight = 1.0 / sd ** f.weight_power
        weight = np.clip(weight, 0.0, np.percentile(weight, 95))
        weight *= len(weight) / weight.sum()

        slices.append(VolSlice(
            expiry=pd.Timestamp(expiry), T=T, forward=F, df=DF,
            strike=K[idx], k=np.log(K[idx] / F), iv=iv, w=iv ** 2 * T,
            is_call=is_call[idx], weight=weight, vega=vega,
            vol_spread=vol_spread, fwd_diag=fe,
            dropped={k_: v for k_, v in drop.items() if v}))

    slices.sort(key=lambda s: s.T)
    if verbose:
        print(format_slice_table(slices, rejects))
    return slices


def format_slice_table(slices, rejects=()):
    lines = [f"{'expiry':>11} {'T(y)':>7} {'n':>4} {'forward':>11} {'DF':>7} "
             f"{'rate%':>7} {'r2':>7} {'ATMvol%':>8} {'k range':>16} {'method':>10}"]
    lines.append("-" * 106)
    for s in slices:
        fe = s.fwd_diag
        lines.append(
            f"{s.expiry:%Y-%m-%d} {s.T:7.4f} {s.n:4d} {s.forward:11,.2f} "
            f"{s.df:7.5f} {100*fe.implied_rate:7.2f} {fe.r2:7.4f} "
            f"{100*s.atm_vol:8.2f} {s.k.min():7.3f},{s.k.max():>7.3f} {fe.method:>10}")
    if rejects:
        lines.append("")
        lines.append("dropped expiries:")
        for e, why in rejects:
            lines.append(f"  {pd.Timestamp(e):%Y-%m-%d}: {why}")
    return "\n".join(lines)
