"""SVI: Gatheral's stochastic-volatility-inspired parameterisation.

Raw SVI models the *total implied variance* of one expiry as

    w(k) = a + b [ rho (k - m) + sqrt((k - m)^2 + sigma^2) ]

with k = log(K/F).  The five parameters map cleanly onto smile features:
``a`` the overall variance level, ``b`` the wing slope (the two wings have
asymptotic slopes b(1-rho) and b(1+rho)), ``rho`` the skew/rotation, ``m`` the
horizontal shift of the minimum, ``sigma`` the smoothing of the vertex (sigma=0
gives a kinked V).

SVI is used alongside SABR rather than instead of it because the two answer
different questions.  SABR is a *model*: its parameters are dynamics, so it
gives hedge ratios and a backbone.  SVI is a *fit*: it has no dynamics, but it
has two more degrees of freedom, is linear in three of its five parameters, and
has known closed-form no-arbitrage conditions -- which makes it the better
interpolator to actually build a surface on.

Calibration follows Zeliade's quasi-explicit method: for a fixed (m, sigma) the
problem is *linear* in (a, d, c) = (a, rho*b*sigma, b*sigma), so the inner
problem is a tiny constrained least-squares solved exactly, and only a
2-dimensional outer search remains.  That is what makes SVI calibration both
fast and far less prone to local minima than a raw 5-parameter descent.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize

RHO_CAP = 0.999


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def to_dict(self):
        return asdict(self)

    def as_tuple(self):
        return (self.a, self.b, self.rho, self.m, self.sigma)

    def __str__(self):
        return (f"a={self.a:+.5f} b={self.b:.5f} rho={self.rho:+.4f} "
                f"m={self.m:+.4f} sigma={self.sigma:.4f}")

    # -- the smile and its derivatives (needed by the arbitrage tests) -----
    def w(self, k):
        k = np.asarray(k, float)
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.sigma ** 2))

    def dw(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.sigma ** 2))

    def d2w(self, k):
        x = np.asarray(k, float) - self.m
        return self.b * self.sigma ** 2 / (x * x + self.sigma ** 2) ** 1.5

    def vol(self, k, T):
        return np.sqrt(np.maximum(self.w(k), 1e-12) / T)

    # -- analytic no-arbitrage diagnostics --------------------------------
    @property
    def min_variance(self):
        """Minimum of w over all k.  Must be >= 0 or the density is undefined."""
        return self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho ** 2)

    @property
    def wing_slopes(self):
        """(left, right) asymptotic slopes of w(k).  Lee's moment formula caps
        each at 2; a steeper wing implies infinite moments and butterfly arb."""
        return self.b * (1.0 - self.rho), self.b * (1.0 + self.rho)

    def lee_ok(self, tol=1e-9):
        return max(self.wing_slopes) <= 2.0 + tol


# --------------------------------------------------------------------------
# Quasi-explicit calibration (Zeliade, "SVI calibration made easy")
# --------------------------------------------------------------------------
def _inner_problem(y, z, w_obs, weights, sigma):
    """Constrained linear least squares for (a, d, c) at fixed (m, sigma).

    Model: w = a + d*y + c*z with y=(k-m)/sigma, z=sqrt(y^2+1); then
    b = c/sigma and rho = d/c.  The feasible set

        0 <= c <= 4 sigma,   |d| <= c,   |d| <= 4 sigma - c,   0 <= a <= max(w)

    is Zeliade's, with one deliberate relaxation: the lower bound on ``a`` is
    dropped and replaced by Gatheral's actual positivity condition

        a + b sigma sqrt(1 - rho^2) = a + sqrt(c^2 - d^2) >= 0,

    i.e. the *minimum* of w(k) is non-negative rather than its asymptote.
    Forcing a >= 0 is strictly more restrictive and was binding on every live
    slice, which costs fit quality for no arbitrage-theoretic reason.
    """
    A = np.column_stack([np.ones_like(y), y, z])
    sw = np.sqrt(weights)
    Aw, bw = A * sw[:, None], w_obs * sw

    def obj(p):
        r = Aw @ p - bw
        return 0.5 * float(r @ r)

    def jac(p):
        return Aw.T @ (Aw @ p - bw)

    a_hi = max(float(np.max(w_obs)), 1e-8)
    bounds = [(-a_hi, a_hi), (-4.0 * sigma, 4.0 * sigma), (0.0, 4.0 * sigma)]
    cons = [
        {"type": "ineq", "fun": lambda p: p[2] - abs(p[1])},                # |d| <= c
        {"type": "ineq", "fun": lambda p: 4.0 * sigma - p[2] - abs(p[1])},  # |d| <= 4s-c
        # min_k w(k) = a + sqrt(c^2 - d^2) >= 0   (Gatheral positivity)
        {"type": "ineq",
         "fun": lambda p: p[0] + np.sqrt(max(p[2] ** 2 - p[1] ** 2, 0.0))},
    ]
    # Unconstrained solution is the natural warm start; project it into the box.
    try:
        p0 = np.linalg.lstsq(Aw, bw, rcond=None)[0]
    except np.linalg.LinAlgError:
        p0 = np.array([np.mean(w_obs), 0.0, sigma])
    p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])
    if abs(p0[1]) > p0[2]:
        p0[1] = np.sign(p0[1]) * p0[2]
    if p0[0] + np.sqrt(max(p0[2] ** 2 - p0[1] ** 2, 0.0)) < 0:
        p0[0] = -np.sqrt(max(p0[2] ** 2 - p0[1] ** 2, 0.0))

    res = minimize(obj, p0, jac=jac, bounds=bounds, constraints=cons,
                   method="SLSQP", options={"maxiter": 200, "ftol": 1e-14})
    return res.x, float(res.fun)


@dataclass
class SVIFit:
    params: SVIParams
    rmse: float
    wrmse: float
    max_err: float
    n: int
    T: float
    forward: float
    success: bool
    n_starts: int = 0

    def vol(self, k):
        return self.params.vol(k, self.T)

    def __str__(self):
        return (f"T={self.T:6.4f} {self.params}  rmse={100*self.rmse:5.3f}vp n={self.n}")


def calibrate_svi(sl, n_starts: int = 8, refine: bool = True) -> SVIFit:
    """Quasi-explicit raw-SVI calibration of one :class:`VolSlice`.

    The objective is weighted least squares on *total variance*, then reported
    in vol points.  Fitting variance keeps the inner problem linear; the
    reweighting by dw/dsigma = 2*sigma*T converts the variance residual into
    the vol-space residual the user actually cares about.
    """
    k, T = sl.k, sl.T
    w_obs = sl.iv ** 2 * T
    # d(w)/d(vol) = 2*vol*T, so weighting variance residuals by 1/(2 vol T)^2
    # makes the fit equivalent to least squares in vol points.
    scale = 1.0 / (2.0 * np.maximum(sl.iv, 1e-6) * T) ** 2
    weights = sl.weight * scale

    kmin, kmax, kspan = k.min(), k.max(), max(k.max() - k.min(), 1e-6)

    def outer(p):
        m, sigma = p
        if sigma <= 1e-6:
            return 1e12
        y = (k - m) / sigma
        z = np.sqrt(y * y + 1.0)
        _, cost = _inner_problem(y, z, w_obs, weights, sigma)
        return cost

    starts = []
    for mm in np.linspace(kmin, kmax, max(n_starts // 2, 2)):
        for ss in np.geomspace(0.02 * kspan + 1e-4, 1.5 * kspan, 3):
            starts.append([mm, ss])

    best_p, best_cost = None, np.inf
    for p0 in starts:
        res = minimize(outer, p0, method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 2000})
        if res.fun < best_cost:
            best_cost, best_p = res.fun, res.x

    if refine and best_p is not None:
        res = minimize(outer, best_p, method="Nelder-Mead",
                       options={"xatol": 1e-12, "fatol": 1e-16, "maxiter": 4000})
        if res.fun < best_cost:
            best_cost, best_p = res.fun, res.x

    m, sigma = best_p
    y = (k - m) / sigma
    z = np.sqrt(y * y + 1.0)
    (a, d, c), _ = _inner_problem(y, z, w_obs, weights, sigma)
    b = c / sigma
    rho = float(np.clip(d / c, -RHO_CAP, RHO_CAP)) if c > 1e-12 else 0.0
    params = SVIParams(float(a), float(b), rho, float(m), float(sigma))

    model_vol = params.vol(k, T)
    err = model_vol - sl.iv
    wn = sl.weight / sl.weight.sum()
    return SVIFit(params=params,
                  rmse=float(np.sqrt(np.mean(err ** 2))),
                  wrmse=float(np.sqrt(np.sum(wn * err ** 2))),
                  max_err=float(np.max(np.abs(err))),
                  n=len(k), T=T, forward=sl.forward,
                  success=np.isfinite(best_cost), n_starts=len(starts))


# --------------------------------------------------------------------------
# SSVI: one global surface instead of independent slices
# --------------------------------------------------------------------------
@dataclass
class SSVIParams:
    """Surface SVI (Gatheral-Jacquier 2014).

        w(k, theta) = theta/2 * ( 1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2) )

    with theta = theta(T) the ATM total variance and phi(theta) = eta * theta^-gamma
    a power-law curvature term.  Every slice shares (rho, eta, gamma), so the
    surface has 3 global parameters plus one theta per expiry instead of 5 per
    expiry.  That is what buys calendar consistency: with theta increasing in T,
    the no-calendar-arbitrage condition becomes a check on two scalars rather
    than a check on every pair of slices.
    """
    rho: float
    eta: float
    gamma: float
    thetas: np.ndarray        # ATM total variance at each pillar
    Ts: np.ndarray

    def phi(self, theta):
        return self.eta * np.asarray(theta, float) ** (-self.gamma)

    def theta_of_T(self, T):
        """Linear interpolation of theta in T, flat-forward-variance beyond."""
        T = np.asarray(T, float)
        return np.interp(T, self.Ts, self.thetas,
                         left=self.thetas[0] * T / max(self.Ts[0], 1e-12),
                         right=self.thetas[-1] * T / self.Ts[-1])

    def w(self, k, T):
        k = np.asarray(k, float)
        th = np.asarray(self.theta_of_T(T), float)
        ph = self.phi(th)
        x = ph * k + self.rho
        return th / 2.0 * (1.0 + self.rho * ph * k + np.sqrt(x * x + 1.0 - self.rho ** 2))

    def vol(self, k, T):
        return np.sqrt(np.maximum(self.w(k, T), 1e-12) / np.asarray(T, float))

    # -- Gatheral-Jacquier no-arbitrage conditions ------------------------
    # Keep the fit a little inside the boundary.  Sitting exactly on
    # theta*phi^2*(1+|rho|) = 4 is formally admissible but numerically fragile:
    # the density touches zero in the wing, so any downstream interpolation or
    # rounding tips it negative.
    ARB_LIMIT = 4.0
    ARB_MARGIN = 0.02

    def butterfly_ok(self, tol=1e-9):
        """Gatheral-Jacquier Thm 4.3: theta*phi*(1+|rho|) < 4 and
        theta*phi^2*(1+|rho|) <= 4."""
        th = np.asarray(self.thetas, float)
        ph = self.phi(th)
        c1 = th * ph * (1.0 + abs(self.rho))
        c2 = th * ph ** 2 * (1.0 + abs(self.rho))
        ok = bool(np.all(c1 < self.ARB_LIMIT + tol)
                  and np.all(c2 <= self.ARB_LIMIT + tol))
        return ok, float(c1.max()), float(c2.max())

    def calendar_ok(self):
        """Thm 4.2 (first part): theta must be non-decreasing in T."""
        d = np.diff(self.thetas)
        return bool(np.all(d >= -1e-12)), float(d.min() if d.size else 0.0)


def calibrate_ssvi(slices, n_starts: int = 5) -> SSVIParams:
    """Fit one SSVI surface to every slice jointly.

    theta is seeded from each slice's observed ATM total variance and then made
    monotone (a cumulative maximum), because a decreasing theta *is* calendar
    arbitrage and no amount of fitting should be allowed to reintroduce it.
    """
    Ts = np.array([s.T for s in slices], float)
    theta0 = np.array([s.atm_vol ** 2 * s.T for s in slices], float)
    theta0 = np.maximum.accumulate(theta0)     # enforce monotone term structure

    ks = [s.k for s in slices]
    w_obs = [s.iv ** 2 * s.T for s in slices]
    wts = [s.weight / (2.0 * np.maximum(s.iv, 1e-6) * s.T) ** 2 for s in slices]

    n = len(slices)

    def unpack(p):
        rho = float(np.clip(p[0], -RHO_CAP, RHO_CAP))
        eta, gamma = float(p[1]), float(p[2])
        thetas = np.maximum.accumulate(np.abs(p[3:]))
        return SSVIParams(rho, eta, gamma, thetas, Ts)

    def cost(p):
        s = unpack(p)
        tot = 0.0
        for i in range(n):
            w = s.w(ks[i], Ts[i])
            r = (w - w_obs[i]) * np.sqrt(wts[i])
            tot += float(r @ r)
        # Penalise violations of the analytic butterfly conditions rather than
        # hard-constraining them: keeps the search smooth, and the surface-level
        # repair step is the real guarantee.
        _, c1, c2 = s.butterfly_ok()
        lim = SSVIParams.ARB_LIMIT - SSVIParams.ARB_MARGIN
        pen = 1e4 * (max(c1 - lim, 0.0) ** 2 + max(c2 - lim, 0.0) ** 2)
        return tot + pen

    best, best_c = None, np.inf
    for rho0 in np.linspace(-0.7, 0.1, n_starts):
        for eta0 in (0.5, 1.0, 2.0):
            p0 = np.concatenate([[rho0, eta0, 0.4], theta0])
            res = minimize(cost, p0, method="Nelder-Mead",
                           options={"maxiter": 60000, "maxfev": 60000,
                                    "xatol": 1e-10, "fatol": 1e-14})
            if res.fun < best_c:
                best_c, best = res.fun, res.x
    return unpack(best)
