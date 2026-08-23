"""
Black-76 pricing on the forward, plus a robust implied-volatility inverter.

Everything downstream works in *forward* space:

    C = DF * [ F N(d1) - K N(d2) ]      P = DF * [ K N(-d2) - F N(-d1) ]

with d1 = (ln(F/K) + w/2)/sqrt(w), d2 = d1 - sqrt(w), and w = sigma^2 * T the
total implied variance.  Working on the forward keeps the discount factor and
the carry out of the smile: the only unknown left in a quote is w, which is the
quantity SABR and SVI actually parameterise.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

SQRT_2PI = np.sqrt(2.0 * np.pi)

# Volatility search bracket. 1000% covers even the most degenerate crypto wing.
VOL_LO, VOL_HI = 1e-6, 10.0


def _phi(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def black76(F, K, T, sigma, df=1.0, is_call=True):
    """Undiscounted-forward Black price, scaled by the discount factor `df`."""
    F, K, T, sigma = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma)))
    F, K, T, sigma = (np.asarray(a, dtype=float) for a in (F, K, T, sigma))
    is_call = np.asarray(is_call)

    sqrt_w = sigma * np.sqrt(T)
    # Guard the degenerate slice (T=0 or sigma=0) -> intrinsic value.
    live = sqrt_w > 1e-12
    sw = np.where(live, sqrt_w, 1.0)

    d1 = (np.log(F / K) + 0.5 * sw**2) / sw
    d2 = d1 - sw
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = K * norm.cdf(-d2) - F * norm.cdf(-d1)

    intrinsic_c = np.maximum(F - K, 0.0)
    intrinsic_p = np.maximum(K - F, 0.0)
    call = np.where(live, call, intrinsic_c)
    put = np.where(live, put, intrinsic_p)
    return np.asarray(df) * np.where(is_call, call, put)


def black76_vega(F, K, T, sigma, df=1.0):
    """dPrice/dsigma (same for calls and puts).  Units: price per 1.00 of vol."""
    F, K, T, sigma = (np.asarray(a, dtype=float) for a in (F, K, T, sigma))
    sqrt_T = np.sqrt(T)
    sw = np.maximum(sigma * sqrt_T, 1e-12)
    d1 = (np.log(F / K) + 0.5 * sw**2) / sw
    return np.asarray(df) * F * _phi(d1) * sqrt_T


def forward_price_to_otm(price, F, K, df, is_call):
    """Convert any quote to its out-of-the-money twin via put-call parity.

    OTM options carry the vol information: an ITM quote is mostly intrinsic, so
    its price error blows up when divided by a small vega.  Parity is exact, so
    this is a free accuracy gain.
    """
    price, F, K, df = (np.asarray(a, dtype=float) for a in (price, F, K, df))
    is_call = np.asarray(is_call, dtype=bool)
    want_call = K >= F                      # OTM call above the forward
    flip = is_call != want_call
    parity = df * (F - K)                   # C - P
    converted = np.where(is_call, price - parity, price + parity)
    return np.where(flip, converted, price), want_call


# --------------------------------------------------------------------------
# Implied volatility
# --------------------------------------------------------------------------
def _normalised_price(x, s, is_call):
    """Black price for F=1, K=e^-x, undiscounted.  x = log(F/K), s = sigma*sqrt(T)."""
    d1 = x / s + 0.5 * s
    d2 = d1 - s
    if is_call:
        return norm.cdf(d1) - np.exp(-x) * norm.cdf(d2)
    return np.exp(-x) * norm.cdf(-d2) - norm.cdf(-d1)


def _initial_guess(x, c, is_call):
    """Brenner-Subrahmanyam / Corrado-Miller style seed for the total vol s."""
    # Work with the OTM-equivalent normalised price so the seed is well scaled.
    c_otm = c if (is_call and x <= 0) or (not is_call and x >= 0) else (
        c - (1.0 - np.exp(-x)) if is_call else c - (np.exp(-x) - 1.0))
    c_otm = max(c_otm, 1e-14)
    # ATM: c ~ s/sqrt(2pi)  ->  s ~ c*sqrt(2pi)
    s0 = c_otm * SQRT_2PI
    # Deep wings need a bigger seed; blend in the asymptotic sqrt(2|x|) scale.
    if abs(x) > 1e-8:
        s0 = max(s0, np.sqrt(2.0 * abs(x)) * 0.5)
    return float(np.clip(s0, 1e-4, 8.0))


def implied_vol_scalar(price, F, K, T, df=1.0, is_call=True, tol=1e-10):
    """Invert one Black-76 quote for sigma.

    Halley (second-order Householder) on the total volatility s = sigma*sqrt(T),
    with a Brent fallback.  Halley is used because Black's price is analytic in
    s with cheap first and second derivatives, so it converges in ~3 iterations
    from a crude seed; Brent then guarantees we never return a non-converged
    root on the badly conditioned deep wings.

    Returns np.nan when the quote violates the static no-arbitrage bounds
    (below intrinsic / above the forward), which is the correct answer: such a
    quote has no implied volatility.
    """
    if not np.isfinite(price) or price <= 0 or T <= 0 or F <= 0 or K <= 0 or df <= 0:
        return np.nan

    c = price / (df * F)              # normalised: F=1
    x = np.log(F / K)
    k_norm = np.exp(-x)               # K/F

    # Always invert the OTM representation.  An ITM quote is almost all
    # intrinsic value, so its (tiny) time value carries a huge relative
    # rounding error and vega is small -- inverting it amplifies noise.
    # Put-call parity is exact, so switching sides costs nothing.
    want_call = k_norm >= 1.0
    if is_call != want_call:
        c = c - (1.0 - k_norm) if is_call else c + (1.0 - k_norm)
        is_call = want_call

    lo = max(1.0 - k_norm, 0.0) if is_call else max(k_norm - 1.0, 0.0)
    hi = 1.0 if is_call else k_norm
    if c <= lo + 1e-14 or c >= hi - 1e-14:
        return np.nan                 # no-arbitrage bound violation

    sqrt_T = np.sqrt(T)
    s = _initial_guess(x, c, is_call)

    for _ in range(24):
        d1 = x / s + 0.5 * s
        d2 = d1 - s
        diff = _normalised_price(x, s, is_call) - c
        vega = _phi(d1)                              # d(price)/ds
        if vega < 1e-14:
            break
        nu = -diff / vega                            # Newton step
        # Halley correction: d(vega)/ds / vega = -d1*d2/s
        h = -d1 * d2 / s
        denom = 1.0 + 0.5 * h * nu
        step = nu / denom if abs(denom) > 1e-12 else nu
        s_new = s + step
        if not np.isfinite(s_new) or s_new <= 0:
            break
        s = min(s_new, 20.0)
        if abs(step) < tol * max(s, 1.0):
            return s / sqrt_T

    try:
        f = lambda sig: _normalised_price(x, sig * sqrt_T, is_call) - c
        return brentq(f, VOL_LO, VOL_HI, xtol=1e-12, rtol=1e-12, maxiter=200)
    except ValueError:
        return np.nan


def implied_vol(price, F, K, T, df=1.0, is_call=True):
    """Vectorised wrapper around :func:`implied_vol_scalar`."""
    price, F, K, T, df, is_call = np.broadcast_arrays(
        *[np.asarray(a) for a in (price, F, K, T, df, is_call)])
    out = np.empty(price.shape, dtype=float)
    flat = [a.ravel() for a in (price, F, K, T, df, is_call)]
    for i in range(out.size):
        out.ravel()[i] = implied_vol_scalar(
            float(flat[0][i]), float(flat[1][i]), float(flat[2][i]),
            float(flat[3][i]), float(flat[4][i]), bool(flat[5][i]))
    return out if out.ndim else float(out)
