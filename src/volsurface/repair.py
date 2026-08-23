"""Arbitrage repair as a single convex projection.

The key observation is that *every* static no-arbitrage condition is linear in
normalised call prices.  Write c(k, T) = C / (DF * F) for the call struck at
K = F e^k.  Then, with x = e^k the strike in units of the forward:

    bounds      max(1 - x, 0) <= c <= 1                (intrinsic / forward cap)
    vertical    -1 <= dc/dx <= 0                       (call spreads priced >= 0)
    butterfly   d2c/dx2 >= 0                           (convex in strike)
    calendar    c(k, T_{j+1}) >= c(k, T_j)             (at fixed forward moneyness)

All four are *linear inequalities in c*.  So the arbitrage-free set is a convex
polytope, and "repair" is the projection of the observed surface onto it:

    min_c  sum_ij omega_ij (c_ij - c_ij^obs)^2   s.t.  A c <= b

which is a convex QP with a unique solution.  That is a much stronger statement
than an iterative smoothing heuristic: the repaired surface is guaranteed
arbitrage-free, and it is the *closest* such surface to the market.

Two details make the result usable rather than merely feasible:

*  **The weights are 1/vega^2.**  A raw price-space projection would move the
   wings by huge amounts in vol terms while barely touching the ATM.  Since
   d(vol) = d(c) / (phi(d1) sqrt(T)), weighting by 1/(phi(d1)^2 T) makes the
   projection approximately a *vol-space* projection, so the repair reports and
   minimises the quantity a trader actually reads.
*  **Nodes outside the quoted strike range are down-weighted.**  The surface
   must be arbitrage-free everywhere it is evaluated, but it should only be
   pinned where there is data; otherwise extrapolated wings dictate the repair.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse import csr_matrix, lil_matrix

from .arbitrage import normalised_call
from .black import implied_vol

SQRT_2PI = np.sqrt(2.0 * np.pi)


@dataclass
class RepairResult:
    k_grid: np.ndarray
    Ts: np.ndarray
    w_before: np.ndarray
    w_after: np.ndarray
    c_before: np.ndarray
    c_after: np.ndarray
    support: np.ndarray
    success: bool
    n_vars: int
    n_constraints: int
    iterations: int
    message: str = ""
    suspect: np.ndarray = None        # per-slice flag: repair too large to trust

    @property
    def vol_before(self):
        return np.sqrt(np.maximum(self.w_before, 0.0) / self.Ts[:, None])

    @property
    def vol_after(self):
        return np.sqrt(np.maximum(self.w_after, 0.0) / self.Ts[:, None])

    def vol_change(self):
        """Repair size in vol points, restricted to data-supported nodes."""
        d = np.abs(self.vol_after - self.vol_before)
        m = self.support > 0.5
        return (float(np.max(d[m])) if m.any() else 0.0,
                float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else 0.0)

    def slice_change(self):
        """Per-expiry repair size in vol points, over data-supported nodes."""
        d = np.abs(self.vol_after - self.vol_before)
        out = np.zeros(len(self.Ts))
        for j in range(len(self.Ts)):
            m = self.support[j] > 0.5
            out[j] = float(np.max(d[j][m])) if m.any() else 0.0
        return out


def _normalised_vega(k, w):
    """d c / d(sqrt(w)) = phi(d1) for the normalised call."""
    w = np.maximum(w, 1e-12)
    sq = np.sqrt(w)
    d1 = -k / sq + 0.5 * sq
    return np.exp(-0.5 * d1 ** 2) / SQRT_2PI


def _build_constraints(k_grid, n_T, calendar=True, butterfly=True):
    """Assemble the sparse inequality system for the whole surface."""
    n_k = len(k_grid)
    x = np.exp(k_grid)                       # strike / forward
    idx = lambda i, j: j * n_k + i           # column of node (k_i, T_j)
    n_var = n_k * n_T

    rows, lb, ub = [], [], []

    for j in range(n_T):
        # vertical spreads:  -1 <= (c_{i+1}-c_i)/(x_{i+1}-x_i) <= 0
        for i in range(n_k - 1):
            r = np.zeros(n_var)
            h = x[i + 1] - x[i]
            r[idx(i + 1, j)] = 1.0 / h
            r[idx(i, j)] = -1.0 / h
            rows.append(r); lb.append(-1.0); ub.append(0.0)

        # butterfly: second divided difference >= 0
        if butterfly:
            for i in range(1, n_k - 1):
                hl, hr = x[i] - x[i - 1], x[i + 1] - x[i]
                r = np.zeros(n_var)
                r[idx(i - 1, j)] = 1.0 / hl
                r[idx(i, j)] = -(1.0 / hl + 1.0 / hr)
                r[idx(i + 1, j)] = 1.0 / hr
                rows.append(r); lb.append(0.0); ub.append(np.inf)

    # calendar: c non-decreasing in T at fixed k
    if calendar:
        for j in range(n_T - 1):
            for i in range(n_k):
                r = np.zeros(n_var)
                r[idx(i, j + 1)] = 1.0
                r[idx(i, j)] = -1.0
                rows.append(r); lb.append(0.0); ub.append(np.inf)

    A = csr_matrix(np.array(rows)) if rows else csr_matrix((0, n_var))
    return LinearConstraint(A, np.array(lb), np.array(ub)), A.shape[0]


def _second_difference_operator(n_k, n_T, row_weight=None):
    """Sparse operator returning c_{i-1} - 2c_i + c_{i+1} along k, per expiry.

    `row_weight` is an (n_T, n_k) array scaling each node's penalty.  It is used
    to switch the regulariser *off* wherever quotes pin the price and on only in
    the extrapolated wings, so smoothing never competes with the data.
    """
    rows, cols, vals = [], [], []
    r = 0
    for j in range(n_T):
        for i in range(1, n_k - 1):
            wgt = 1.0 if row_weight is None else float(row_weight[j, i])
            if wgt <= 0.0:
                continue
            base = j * n_k
            for off, v in ((i - 1, 1.0), (i, -2.0), (i + 1, 1.0)):
                rows.append(r); cols.append(base + off); vals.append(v * wgt)
            r += 1
    return csr_matrix((vals, (rows, cols)), shape=(max(r, 1), n_k * n_T))


def repair_surface(k_grid, Ts, w_matrix, support=None, cfg=None,
                   verbose=True) -> RepairResult:
    """Project a gridded total-variance surface onto the arbitrage-free set.

    `w_matrix` is (n_T, n_k) of total implied variance, rows in increasing T.
    `support` is an optional (n_T, n_k) mask/weight in [0, 1] marking where the
    surface is backed by quotes.
    """
    from .config import RepairConfig
    cfg = cfg or RepairConfig()

    k_grid = np.asarray(k_grid, float)
    Ts = np.asarray(Ts, float)
    W0 = np.asarray(w_matrix, float)
    n_T, n_k = W0.shape
    if support is None:
        support = np.ones_like(W0)
    support = np.clip(np.asarray(support, float), 0.0, 1.0)

    # Observed normalised call prices and their vol-space weights.
    C0 = np.array([normalised_call(k_grid, W0[j]) for j in range(n_T)])
    if cfg.vega_weighted:
        vega = np.array([_normalised_vega(k_grid, W0[j]) for j in range(n_T)])
        # Floor vega *relative to each slice's own maximum*.  Raw 1/vega^2
        # weights span ~1e9 across a slice, and that conditioning alone is
        # enough to stall an interior-point solver well short of the optimum
        # (it stops on gtol while still 1e-2 away in price).  Flooring at 2% of
        # the slice's peak vega caps the spread at ~2.5e3 with no material
        # change to the objective: nodes past ~3 sigma have no reliable vol to
        # preserve in the first place.
        floor = np.maximum(cfg.vega_floor_frac * vega.max(axis=1, keepdims=True), 1e-6)
        omega = 1.0 / np.maximum(vega, floor) ** 2 / Ts[:, None]
    else:
        omega = np.ones_like(C0)
    # Down-weight (but never free) unsupported extrapolated nodes.
    omega = omega * (0.02 + 0.98 * support)
    omega = omega / omega.mean()

    c0 = C0.ravel()
    om = omega.ravel()
    x = np.exp(k_grid)
    lo = np.tile(np.maximum(1.0 - x, 0.0), n_T)
    hi = np.ones_like(lo)

    con, n_con = _build_constraints(k_grid, n_T, cfg.calendar, cfg.butterfly)

    # Curvature regulariser.  The QP constrains its own nodes only; out in the
    # unquoted wings the data term is nearly weightless, so the solver is free
    # to return a feasible-but-jagged profile whose interpolant dips below the
    # butterfly bound *between* nodes.  Penalising the discrete second
    # difference of c along k removes that freedom.  It stays a convex QP (the
    # penalty Hessian is L^T L, positive semi-definite), and because the term is
    # tiny wherever quotes pin the price, it does not fight the data.
    lam = float(cfg.smooth_lambda)
    # Apply the penalty only outside the quoted range: support=1 -> no smoothing.
    L = (_second_difference_operator(n_k, n_T, row_weight=1.0 - support)
         if lam > 0 else None)
    LtL = (L.T @ L) * lam if L is not None else None

    def fun(c):
        d = c - c0
        val = 0.5 * float(np.sum(om * d * d))
        if L is not None:
            Lc = L @ c
            val += 0.5 * lam * float(Lc @ Lc)
        return val

    def grad(c):
        g = om * (c - c0)
        if L is not None:
            g = g + LtL @ c
        return g

    def hess(c, *_):
        from scipy.sparse import diags
        H = diags(om)
        return (H + LtL) if LtL is not None else H

    start = np.clip(c0, lo, hi)
    res = minimize(fun, start, jac=grad, hess=hess, method="trust-constr",
                   bounds=list(zip(lo, hi)), constraints=[con],
                   options={"maxiter": cfg.max_iter, "gtol": 1e-14,
                            "xtol": 1e-14, "barrier_tol": 1e-12,
                            "initial_constr_penalty": 1.0, "verbose": 0})

    C1 = np.clip(res.x.reshape(n_T, n_k), 0.0, 1.0)
    # Invert repaired prices back to total variance (F=1, K=e^k, T=1 -> sigma=sqrt(w)).
    W1 = np.empty_like(C1)
    for j in range(n_T):
        sq = implied_vol(C1[j], 1.0, x, 1.0, 1.0, True)
        # Nodes priced at the bound are uninvertible; fall back to the input.
        W1[j] = np.where(np.isfinite(sq), np.asarray(sq) ** 2, W0[j])

    out = RepairResult(k_grid, Ts, W0, W1, C0, C1, support,
                       bool(res.status in (1, 2)), len(c0), n_con,
                       int(res.niter), str(res.message))
    # A repair is supposed to be a nudge.  If a whole expiry has to move by more
    # than `suspect_vp` where it is actually quoted, the input is not "slightly
    # arbitrageable" -- it is bad data (a stale or mis-stamped slice), and the
    # correct response is to drop that expiry, not to project it into shape.
    # Projecting it anyway leaves the calendar constraint binding across a wide
    # strike range, which kinks the repaired smile.
    out.suspect = out.slice_change() > cfg.suspect_vp
    if verbose:
        mx, rms = out.vol_change()
        print(f"repair QP: {out.n_vars} vars, {out.n_constraints} constraints, "
              f"{out.iterations} iters -> {res.message}")
        print(f"           moved the surface by max {100*mx:.3f} / "
              f"rms {100*rms:.3f} vol points (data-supported nodes)")
        if out.suspect.any():
            bad = ", ".join(f"T={Ts[j]:.4f} ({100*out.slice_change()[j]:.2f}vp)"
                            for j in np.where(out.suspect)[0])
            print(f"           WARNING: repair exceeds {100*cfg.suspect_vp:.1f} vol "
                  f"points on {int(out.suspect.sum())} expiry(ies): {bad}")
            print(f"           -> treat these as a data-quality failure, not arbitrage")
    return out


# --------------------------------------------------------------------------
# Quote-level repair / outlier detection
# --------------------------------------------------------------------------
@dataclass
class QuoteRepair:
    slice_before: object
    slice_after: object
    dvol: np.ndarray          # signed vol-point change per quote
    n_moved: int
    outliers: np.ndarray      # boolean mask: moved more than the outlier threshold
    max_move: float
    rms_move: float


def repair_quotes(sl, outlier_vp: float = 0.005, verbose: bool = False):
    """Project one slice's *quotes* onto the convex (arbitrage-free) call curve.

    Same projection as :func:`repair_surface` restricted to a single expiry, but
    evaluated on the quoted strikes themselves rather than a grid, so the output
    is a cleaned set of market quotes that a model can then be fitted to.

    The weighting is the important part.  Each quote is weighted by

        omega_i = 1 / (sd_i^2 * vega_i^2 * T)

    where sd_i is that quote's own bid/ask width in vol points.  In vol space
    this is exactly inverse-variance weighting, so the repair is pushed into the
    wide, untrusted wing quotes and away from the tight, liquid ones -- which is
    where the non-convexity almost always originates.  Quotes forced to move
    more than `outlier_vp` are flagged: a mid that cannot be made convex without
    a large vol move is usually stale or crossed, not merely noisy.
    """
    order = np.argsort(sl.k)
    k = sl.k[order]
    w0 = sl.w[order]
    T = sl.T

    c0 = normalised_call(k, w0)
    vega = _normalised_vega(k, w0)
    floor = max(0.02 * float(vega.max()), 1e-6)
    sd = np.clip(sl.vol_spread[order], 5e-4, None)
    omega = 1.0 / (sd ** 2 * np.maximum(vega, floor) ** 2 * T)
    omega = omega / omega.mean()

    con, n_con = _build_constraints(k, 1, calendar=False, butterfly=True)
    x = np.exp(k)
    lo, hi = np.maximum(1.0 - x, 0.0), np.ones_like(x)

    fun = lambda c: 0.5 * float(np.sum(omega * (c - c0) ** 2))
    grad = lambda c: omega * (c - c0)

    def hess(c, *_):
        from scipy.sparse import diags
        return diags(omega)

    res = minimize(fun, np.clip(c0, lo, hi), jac=grad, hess=hess,
                   method="trust-constr", bounds=list(zip(lo, hi)),
                   constraints=[con],
                   options={"maxiter": 3000, "gtol": 1e-14, "xtol": 1e-14,
                            "barrier_tol": 1e-12, "verbose": 0})

    c1 = np.clip(res.x, lo, hi)
    sq = np.asarray(implied_vol(c1, 1.0, x, 1.0, 1.0, True), float)
    w1 = np.where(np.isfinite(sq), sq ** 2, w0)
    iv1 = np.sqrt(np.maximum(w1, 1e-12) / T)

    iv0 = sl.iv[order]
    dvol = iv1 - iv0
    outliers = np.abs(dvol) > outlier_vp

    after = sl.subset(order)          # reorder, then overwrite the vol fields
    after.iv = iv1
    after.w = w1

    qr = QuoteRepair(sl.subset(order), after, dvol,
                     int(np.sum(np.abs(dvol) > 1e-6)), outliers,
                     float(np.max(np.abs(dvol))),
                     float(np.sqrt(np.mean(dvol ** 2))))
    if verbose and qr.n_moved:
        print(f"  T={T:7.4f}: {qr.n_moved:3d}/{len(k)} quotes adjusted, "
              f"max {100*qr.max_move:6.3f}vp rms {100*qr.rms_move:6.3f}vp, "
              f"{int(outliers.sum())} outliers")
    return qr


def support_weights(k_grid, slices, taper_sd=0.75):
    """Smooth data-support weights on a common k grid, one row per expiry.

    A hard 0/1 mask is the obvious choice and it is what introduces
    between-node butterfly violations: the objective weight drops ~50x across a
    single grid interval at the edge of the quoted range, so the projected price
    profile kinks exactly there, and interpolating through that kink dips the
    density negative just outside the last quoted strike.

    Tapering the weight with a Gaussian over `taper_sd` ATM standard deviations
    removes the discontinuity while still saying the same thing: trust the
    quoted region, let the extrapolated wings move.
    """
    rows = []
    for s in slices:
        inside = (k_grid >= s.k.min()) & (k_grid <= s.k.max())
        if taper_sd <= 0:
            rows.append(inside.astype(float))
            continue
        sd = max(s.atm_vol * np.sqrt(s.T), 1e-8)
        outside = np.maximum(np.maximum(s.k.min() - k_grid, k_grid - s.k.max()), 0.0)
        rows.append(np.exp(-(outside / (taper_sd * sd)) ** 2))
    return np.array(rows)


def repair_until_clean(k_grid, Ts, w_matrix, support, cfg, base_fits=None,
                       audit_n_k=401, max_passes=None, verbose=True):
    """Repair, then verify on a refined grid, refining the QP grid if needed.

    The QP guarantees the constraints only at its own nodes.  Between nodes the
    interpolant can still dip below the butterfly bound, and whether it does
    depends on the node spacing relative to the curvature of the smile -- which
    is not known in advance.  Rather than guess a grid size, solve, verify on a
    much finer grid, and double the node count if the verification fails.  The
    violation magnitude falls with the square of the spacing, so this terminates
    quickly (in practice one pass is enough, two at short maturities).

    Returns (RepairResult, ArbReport, n_passes).
    """
    from .arbitrage import audit_surface
    from .surface import VolSurface

    max_passes = max_passes or getattr(cfg, 'max_passes', 4)
    k_lo, k_hi = float(k_grid[0]), float(k_grid[-1])
    n = len(k_grid)
    result = report = None

    for p in range(max_passes):
        kg = np.linspace(k_lo, k_hi, n)
        # Verify at least twice as finely as the grid being solved on, so the
        # check cannot be passed simply by being coarser than the solution.
        verify_n = max(audit_n_k, 2 * n + 1)
        if p == 0:
            W = np.asarray(w_matrix, float)
            sup = np.asarray(support, float)
        else:
            # Re-evaluate the analytic base (or re-interpolate) on the finer grid.
            W = np.array([f.params.w(kg) for f in base_fits]) if base_fits else \
                np.array([np.interp(kg, k_grid, w_matrix[j])
                          for j in range(len(Ts))])
            sup = np.array([np.interp(kg, k_grid, support[j]) > 0.5
                            for j in range(len(Ts))], dtype=float)

        result = repair_surface(kg, Ts, W, sup, cfg, verbose=verbose)
        surf = VolSurface(kg, Ts, result.w_after,
                          np.ones(len(Ts)), np.ones(len(Ts)),
                          base_fits=list(base_fits) if base_fits else None)
        report = surf.audit(n_k=verify_n, label=f"verification pass {p+1}")
        if report.clean:
            if verbose and p:
                print(f"           clean after {p+1} passes (grid refined to {n} nodes)")
            return result, report, p + 1
        if verbose:
            print(f"           {len(report.violations)} violation(s) survive between "
                  f"nodes at n_grid={n}; refining to {2*n-1}")
        n = 2 * n - 1
    return result, report, max_passes
