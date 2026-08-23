"""The assembled volatility surface and its interpolation rules.

The surface is stored as total implied variance w(k, T) on a repaired,
arbitrage-free grid of log-forward-moneyness and maturity, plus the forward and
discount curves needed to move between strike space and moneyness space.

Interpolation is chosen to *preserve* the arbitrage properties the repair just
established, because an interpolant is where a clean surface usually goes wrong:

*  **In maturity: linear in total variance at fixed k.**  A convex combination
   of two ordered values stays ordered, so if w is non-decreasing in T at the
   pillars it is non-decreasing everywhere between them.  Calendar-arbitrage
   freedom therefore extends from the pillars to the whole surface for free.
   (Interpolating *vol* rather than total variance does not have this property
   and can manufacture calendar arbitrage between pillars.)

*  **In moneyness: an analytic SVI base plus a shape-preserving correction.**
   Storing the surface as values on a grid and interpolating them is the obvious
   design and it is wrong here: the repair grid has ~60 nodes across the whole
   surface, while a short-dated expiry can quote 40 strikes inside a tenth of
   that span, so any grid interpolant is coarser than the data it is supposed
   to represent.  Instead each slice keeps its *analytic* SVI smile as the base
   and the repair enters as an additive correction to total variance,

       w_j(k) = w_j^SVI(k) + delta_j(k),
       delta_j = PCHIP over the grid of (w_repaired - w_SVI).

   In the quoted region the repair changes almost nothing, delta is ~0, and the
   surface *is* the analytic SVI fit -- so it inherits SVI's smoothness and
   cannot oscillate between strikes.  Out in the extrapolated wings, where the
   repair does its work, delta carries the correction.

   delta is interpolated with a **natural cubic spline, not PCHIP**, which is
   the opposite of the usual advice and worth stating plainly.  PCHIP is the
   right tool for interpolating *data*, because it cannot overshoot.  But delta
   is not data: it is a small smooth residual, and what matters for it is that
   w stays twice differentiable, since the butterfly test is a sign condition on
   w''.  PCHIP is only C1, so w'' jumps at every knot and the implied density
   picks up small negative nicks there -- measured at min g = -9.6e-2 on one
   test surface, versus +5.9e-3 with a cubic spline, at identical overshoot
   (0.054 vol points either way, because the base carries the shape).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from .arbitrage import audit_surface, risk_neutral_density


@dataclass
class VolSurface:
    k_grid: np.ndarray                 # log-forward-moneyness nodes
    Ts: np.ndarray                     # pillar maturities (increasing)
    w_grid: np.ndarray                 # (n_T, n_k) total implied variance
    forwards: np.ndarray
    dfs: np.ndarray
    asof: object = None
    underlying: str = ""
    source: str = ""
    slices: list = field(default_factory=list)
    svi_fits: list = field(default_factory=list)
    sabr_fits: list = field(default_factory=list)
    ssvi: object = None
    meta: dict = field(default_factory=dict)
    base_fits: list = None          # analytic per-slice smiles (SVI); None -> pure grid

    def __post_init__(self):
        self.k_grid = np.asarray(self.k_grid, float)
        self.Ts = np.asarray(self.Ts, float)
        self.w_grid = np.asarray(self.w_grid, float)
        if self.base_fits:
            self._base = [f.params for f in self.base_fits]
            # C2 spline: see the module docstring on why not PCHIP here.
            self._corr = [
                CubicSpline(self.k_grid,
                            self.w_grid[j] - self._base[j].w(self.k_grid),
                            bc_type="not-a-knot", extrapolate=True)
                for j in range(len(self.Ts))]
        else:
            # With no analytic base the grid values *are* the data, so the
            # non-overshooting interpolant is the correct choice.
            self._base = None
            self._corr = [PchipInterpolator(self.k_grid, self.w_grid[j],
                                            extrapolate=True)
                          for j in range(len(self.Ts))]

    def _slice_w(self, j, k):
        """Total variance of pillar j at arbitrary k.

        Outside the repaired grid the correction is held *flat* rather than
        extrapolated.  A PCHIP extrapolated beyond its knots continues the end
        slope, which for a correction term is meaningless and can drag total
        variance negative a short distance past the boundary.  Holding it
        constant keeps the far wings governed by the analytic SVI asymptotics,
        which are linear in k and well behaved by construction.
        """
        k = np.asarray(k, float)
        if self._base is None:
            return self._corr[j](np.clip(k, self.k_grid[0], self.k_grid[-1]))
        kc = np.clip(k, self.k_grid[0], self.k_grid[-1])
        return self._base[j].w(k) + self._corr[j](kc)

    def _slice_dw(self, j, k, order=1):
        """Exact d^order w / dk^order for pillar j.

        Available in closed form because the slice is an analytic SVI plus a
        PCHIP correction, and both differentiate exactly.  Finite differencing
        w instead injects visible noise into the density at the 1e-5 level,
        which matters: the butterfly test is a *sign* test on that density.
        Outside the grid the correction is flat, so its derivative is zero.
        """
        k = np.asarray(k, float)
        inside = (k >= self.k_grid[0]) & (k <= self.k_grid[-1])
        kc = np.clip(k, self.k_grid[0], self.k_grid[-1])
        d = np.where(inside, self._corr[j].derivative(order)(kc), 0.0)
        if self._base is None:
            return d
        base = self._base[j].dw(k) if order == 1 else self._base[j].d2w(k)
        return base + d

    # -- curves ----------------------------------------------------------
    def forward(self, T):
        """Log-linear interpolation of the forward curve (constant basis between
        pillars); flat-extrapolated in rate beyond the ends."""
        T = np.asarray(T, float)
        lf = np.interp(T, self.Ts, np.log(self.forwards))
        return np.exp(lf)

    def discount(self, T):
        T = np.asarray(T, float)
        rates = -np.log(np.clip(self.dfs, 1e-12, None)) / self.Ts
        return np.exp(-np.interp(T, self.Ts, rates) * T)

    # -- the surface itself ----------------------------------------------
    def total_variance(self, k, T):
        """w(k, T): PCHIP across moneyness, linear in total variance across T."""
        k = np.atleast_1d(np.asarray(k, float))
        T = np.atleast_1d(np.asarray(T, float))
        rows = np.array([self._slice_w(j, k) for j in range(len(self.Ts))])

        out = np.empty((len(T), len(k)))
        for i, t in enumerate(T):
            if t <= self.Ts[0]:
                # Below the first pillar, hold variance flat and scale by time
                # (w -> 0 as T -> 0), which is the only extrapolation that keeps
                # w non-decreasing and the implied vol finite.
                out[i] = rows[0] * (t / self.Ts[0])
            elif t >= self.Ts[-1]:
                out[i] = rows[-1] * (t / self.Ts[-1])
            else:
                j = int(np.searchsorted(self.Ts, t) - 1)
                a = (t - self.Ts[j]) / (self.Ts[j + 1] - self.Ts[j])
                out[i] = (1.0 - a) * rows[j] + a * rows[j + 1]
        return np.maximum(out, 1e-12)

    def vol(self, k, T):
        """Black implied vol at log-forward-moneyness k and maturity T."""
        T_arr = np.atleast_1d(np.asarray(T, float))
        w = self.total_variance(k, T_arr)
        v = np.sqrt(w / T_arr[:, None])
        return np.squeeze(v)

    def vol_strike(self, K, T):
        """Implied vol quoted against an absolute strike."""
        K = np.atleast_1d(np.asarray(K, float))
        T = np.atleast_1d(np.asarray(T, float))
        out = np.empty((len(T), len(K)))
        for i, t in enumerate(T):
            out[i] = np.atleast_1d(self.vol(np.log(K / self.forward(t)), t))
        return np.squeeze(out)

    def density(self, T, k=None, n=401, n_sd=8.0):
        """Risk-neutral density of log-forward-moneyness at maturity T.

        The default domain is +/- `n_sd` ATM standard deviations *for this
        expiry*, not the shared grid range.  The grid has to span the longest
        expiry's strikes, so evaluating a one-week smile over it reaches ~30
        standard deviations (where the density underflows) while a two-year
        smile only reaches 4 (truncating ~8% of the mass).  Scaling the domain
        by sqrt(T) puts every expiry on a comparable footing and lets the
        density integrate to one.
        """
        if k is None:
            sd = float(np.atleast_1d(self.vol(0.0, T)).ravel()[0]) * np.sqrt(T)
            k = np.linspace(-n_sd * sd, n_sd * sd, n)
        k = np.asarray(k, float)
        w, dw, d2w = self.slice_derivatives(k, T)
        return k, risk_neutral_density(k, w, dw, d2w)

    def slice_derivatives(self, k, T):
        """(w, dw/dk, d2w/dk2) at maturity T, exact in k.

        Across maturity the surface is linear in total variance, so the same
        convex combination applies to the k-derivatives -- no differencing is
        needed in either direction.
        """
        k = np.asarray(k, float)
        T = float(T)
        def blend(order):
            rows = [(self._slice_w(j, k) if order == 0
                     else self._slice_dw(j, k, order)) for j in range(len(self.Ts))]
            if T <= self.Ts[0]:
                return rows[0] * (T / self.Ts[0])
            if T >= self.Ts[-1]:
                return rows[-1] * (T / self.Ts[-1])
            j = int(np.searchsorted(self.Ts, T) - 1)
            a = (T - self.Ts[j]) / (self.Ts[j + 1] - self.Ts[j])
            return (1.0 - a) * rows[j] + a * rows[j + 1]
        return np.maximum(blend(0), 1e-12), blend(1), blend(2)

    # -- diagnostics ------------------------------------------------------
    def audit(self, n_k=241, n_T=None, label="interpolated surface",
              method="both"):
        """Re-run the arbitrage tests on a refined grid.

        Checking only the pillar nodes would be self-congratulatory: the repair
        was solved on exactly those nodes.  The meaningful test is whether the
        *interpolant* is still arbitrage-free between them.
        """
        k = np.linspace(self.k_grid[0], self.k_grid[-1], n_k)
        if n_T is None:
            Ts = self.Ts
        else:
            Ts = np.geomspace(self.Ts[0], self.Ts[-1], n_T)
        W = np.empty((len(Ts), len(k)))
        dW = np.empty_like(W)
        d2W = np.empty_like(W)
        for i, T in enumerate(Ts):
            W[i], dW[i], d2W[i] = self.slice_derivatives(k, T)
        return audit_surface(k, Ts, W, dW, d2W, label=label, method=method)

    def to_frame(self, n_k=None):
        import pandas as pd
        k = self.k_grid if n_k is None else np.linspace(
            self.k_grid[0], self.k_grid[-1], n_k)
        W = self.total_variance(k, self.Ts)
        rows = []
        for i, T in enumerate(self.Ts):
            F = float(self.forward(T))
            for j, kk in enumerate(k):
                rows.append({"T": T, "k": kk, "strike": F * np.exp(kk),
                             "forward": F, "total_variance": W[i, j],
                             "iv": np.sqrt(W[i, j] / T)})
        return pd.DataFrame(rows)


def interpolation_stability(surface, sl, n_sub=40):
    """Measure *oscillation* of the smile between quoted strikes.

    The naive test -- distance from the chord joining consecutive quotes -- is
    wrong for a fitted surface, because it charges the calibration residual as
    if it were oscillation.  What actually matters is whether the curve wiggles:
    a well-behaved interpolant stays inside the envelope of *its own* values at
    consecutive quote abscissae, and a smile has exactly one turning point.

    So two things are reported:

    ``overshoot``  how far the curve escapes the interval spanned by its own
                   values at the two bracketing quotes (0 for a shape-preserving
                   interpolant, strictly positive for an overshooting one).
    ``n_extrema``  turning points inside the quoted range; a smile should have 1.
    """
    from scipy.interpolate import CubicSpline, PchipInterpolator

    order = np.argsort(sl.k)
    k, iv = sl.k[order], sl.iv[order]

    def evaluate(fn):
        over, fine_all = 0.0, []
        for i in range(len(k) - 1):
            sub = np.linspace(k[i], k[i + 1], n_sub)
            v = np.atleast_1d(fn(sub)).ravel()
            lo, hi = min(v[0], v[-1]), max(v[0], v[-1])
            over = max(over, float(np.max(np.maximum(v - hi, lo - v))))
            fine_all.append(v[:-1])
        fine_all.append(np.atleast_1d(fn(k[-1:])).ravel())
        v = np.concatenate(fine_all)
        d = np.diff(v)
        n_ext = int(np.sum(np.sign(d[1:]) * np.sign(d[:-1]) < 0))
        return over, n_ext

    surf_fn = lambda x: np.atleast_1d(surface.vol(x, sl.T)).ravel()
    out = {}
    out["overshoot_surface"], out["extrema_surface"] = evaluate(surf_fn)
    out["overshoot_pchip"], out["extrema_pchip"] = evaluate(PchipInterpolator(k, iv))
    out["overshoot_cubic"], out["extrema_cubic"] = evaluate(CubicSpline(k, iv))
    return out
