"""SABR: Hagan et al. (2002) lognormal implied-vol expansion and calibration.

The SABR dynamics under the forward measure are

    dF = alpha * F^beta dW1,   d(alpha) = nu * alpha dW2,   d<W1,W2> = rho dt

and Hagan's asymptotic expansion maps (alpha, beta, rho, nu) to a Black
implied vol in closed form -- which is why SABR is the market standard for
per-expiry smiles: calibration is a 3-parameter fit against an analytic
formula, so a whole surface fits in milliseconds.

What each parameter does (this is the part that gets asked about):

* ``alpha`` (= sigma_0) is the initial vol of the forward.  It sets the
  **level** of the smile; to first order sigma_ATM ~= alpha / F^(1-beta).
* ``beta`` is the CEV exponent.  It fixes the **backbone** -- how the ATM vol
  moves when the forward moves.  beta=1 is lognormal (ATM vol unchanged as F
  moves), beta=0 is normal/Bachelier (ATM vol moves inversely with F).  It also
  contributes downward skew.
* ``rho`` is the spot/vol correlation and is the main **skew** control.
  rho<0 tilts the smile down to the right: a drop in F comes with a rise in
  vol, so downside strikes price at higher vol.  Equity indices and BTC both
  sit at rho<0.
* ``nu`` is the vol-of-vol and controls **convexity/curvature** -- how sharply
  the smile turns up in both wings.  nu -> 0 collapses SABR to flat Black.

beta and rho both generate skew, so they are close to unidentifiable from a
single smile (see :func:`beta_rho_tradeoff`).  Standard practice, followed
here, is to *fix* beta on economic grounds and fit the remaining three.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import least_squares

RHO_CAP = 0.9995
SMALL_Z = 1e-4


@dataclass
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu: float

    def as_tuple(self):
        return (self.alpha, self.beta, self.rho, self.nu)

    def to_dict(self):
        return asdict(self)

    def __str__(self):
        return (f"alpha={self.alpha:.4f} beta={self.beta:.2f} "
                f"rho={self.rho:+.4f} nu={self.nu:.4f}")


def _z_over_x(z, rho):
    """z / x(z) with a Taylor branch through z = 0 (where x(z) -> 0 as well)."""
    z = np.asarray(z, float)
    rho = float(np.clip(rho, -RHO_CAP, RHO_CAP))
    small = np.abs(z) < SMALL_Z
    zs = np.where(small, 1.0, z)              # keep the log finite where unused
    root = np.sqrt(1.0 - 2.0 * rho * zs + zs * zs)
    x = np.log(np.maximum((root + zs - rho) / (1.0 - rho), 1e-300))
    ratio = np.where(np.abs(x) > 1e-300, zs / x, 1.0)
    # z/x(z) = 1 - (rho/2) z + ((2-3rho^2)/12) z^2 + O(z^3)
    series = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho ** 2) / 12.0 * z ** 2
    return np.where(small, series, ratio)


def hagan_lognormal_vol(F, K, T, alpha, beta, rho, nu):
    """Hagan (2002) eq. (2.17a): Black implied vol for a SABR smile."""
    F, K, T = (np.asarray(a, float) for a in (F, K, T))
    alpha = max(float(alpha), 1e-12)
    nu = max(float(nu), 0.0)
    beta = float(beta)
    rho = float(np.clip(rho, -RHO_CAP, RHO_CAP))

    one_m_b = 1.0 - beta
    log_fk = np.log(F / K)
    fk_pow = (F * K) ** (one_m_b / 2.0)

    # Denominator series in log(F/K): expands (FK)^((1-b)/2) around the ATM point.
    denom = fk_pow * (1.0
                      + one_m_b ** 2 / 24.0 * log_fk ** 2
                      + one_m_b ** 4 / 1920.0 * log_fk ** 4)

    z = (nu / alpha) * fk_pow * log_fk
    ratio = _z_over_x(z, rho)

    # O(T) correction: CEV convexity + spot/vol covariance + vol-of-vol.
    term1 = one_m_b ** 2 / 24.0 * alpha ** 2 / (F * K) ** one_m_b
    term2 = 0.25 * rho * beta * nu * alpha / fk_pow
    term3 = (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2
    return alpha / denom * ratio * (1.0 + (term1 + term2 + term3) * T)


def sabr_atm_vol(F, T, alpha, beta, rho, nu):
    """Hagan ATM vol -- the K -> F limit of :func:`hagan_lognormal_vol`."""
    one_m_b = 1.0 - beta
    f_pow = F ** one_m_b
    corr = (one_m_b ** 2 / 24.0 * alpha ** 2 / F ** (2.0 * one_m_b)
            + 0.25 * rho * beta * nu * alpha / f_pow
            + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2)
    return alpha / f_pow * (1.0 + corr * T)


def alpha_from_atm(sigma_atm, F, T, beta, rho, nu):
    """Invert the ATM expansion for alpha: the smallest positive cubic root.

    Pinning alpha to the observed ATM vol removes one dimension from the fit
    *and* forces the model through the single most liquid, most trusted point
    on the smile.  The ATM relation is a cubic in alpha,

        c3 a^3 + c2 a^2 + c1 a - sigma_atm * F^(1-beta) = 0,

    and the economically meaningful root is the smallest positive real one --
    larger roots are artefacts of the asymptotic expansion, not alternative
    market states.
    """
    one_m_b = 1.0 - beta
    f_pow = F ** one_m_b
    c3 = T * one_m_b ** 2 / (24.0 * F ** (2.0 * one_m_b))
    c2 = T * rho * beta * nu / (4.0 * f_pow)
    c1 = 1.0 + T * (2.0 - 3.0 * rho ** 2) * nu ** 2 / 24.0
    c0 = -sigma_atm * f_pow

    coeffs = [c3, c2, c1, c0]
    while len(coeffs) > 2 and abs(coeffs[0]) < 1e-16:
        coeffs = coeffs[1:]                    # degenerate to quadratic/linear
    roots = np.roots(coeffs)
    real = roots[np.abs(roots.imag) < 1e-9].real
    positive = real[real > 1e-10]
    if positive.size == 0:
        return max(sigma_atm * f_pow, 1e-8)    # fall back to the leading order
    return float(positive.min())


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
@dataclass
class SABRFit:
    params: SABRParams
    rmse: float                # unweighted, vol points (0.01 = 1 vol point)
    wrmse: float               # weighted by quote precision
    max_err: float
    atm_err: float
    n: int
    n_starts: int
    success: bool
    T: float = np.nan
    forward: float = np.nan

    def vol(self, k):
        """Model vol on a log-moneyness grid."""
        K = self.forward * np.exp(np.asarray(k, float))
        return hagan_lognormal_vol(self.forward, K, self.T, *self.params.as_tuple())

    def __str__(self):
        return (f"T={self.T:6.4f} {self.params}  rmse={100*self.rmse:5.3f}vp "
                f"max={100*self.max_err:5.3f}vp n={self.n}")


def calibrate_sabr(sl, beta=1.0, pin_atm=True, fit_beta=False, n_starts=6):
    """Weighted least-squares SABR calibration of one :class:`VolSlice`.

    Residuals are in *vol points*, not prices: the surface is consumed in vol
    space, and a price-space objective would silently over-weight the ATM
    region where vega is largest.
    """
    F, T, K, iv = sl.forward, sl.T, sl.strike, sl.iv
    sw = np.sqrt(np.maximum(sl.weight, 0.0))
    atm_vol = sl.atm_vol

    def unpack(p):
        if fit_beta:
            if pin_atm:
                rho, nu, b = p
                a = alpha_from_atm(atm_vol, F, T, b, rho, nu)
            else:
                a, rho, nu, b = p
        else:
            b = beta
            if pin_atm:
                rho, nu = p
                a = alpha_from_atm(atm_vol, F, T, b, rho, nu)
            else:
                a, rho, nu = p
        return a, b, rho, nu

    def resid(p):
        a, b, rho, nu = unpack(p)
        model = hagan_lognormal_vol(F, K, T, a, b, rho, nu)
        r = (model - iv) * sw
        return np.where(np.isfinite(r), r, 1e3)

    # Multi-start: Hagan's objective is non-convex in (rho, nu) and a single
    # start from a bad seed lands in a wing-driven local minimum.
    rho0s = np.linspace(-0.85, 0.35, max(n_starts // 2, 2))
    nu0s = np.geomspace(0.20, 2.5, max(n_starts - len(rho0s), 2))
    starts, bounds = [], None
    for r0 in rho0s:
        for n0 in nu0s:
            if fit_beta and pin_atm:
                starts.append([r0, n0, beta])
            elif fit_beta:
                starts.append([atm_vol * F ** (1 - beta), r0, n0, beta])
            elif pin_atm:
                starts.append([r0, n0])
            else:
                starts.append([atm_vol * F ** (1 - beta), r0, n0])

    if fit_beta and pin_atm:
        bounds = ([-RHO_CAP, 1e-4, 0.0], [RHO_CAP, 8.0, 1.0])
    elif fit_beta:
        bounds = ([1e-8, -RHO_CAP, 1e-4, 0.0], [np.inf, RHO_CAP, 8.0, 1.0])
    elif pin_atm:
        bounds = ([-RHO_CAP, 1e-4], [RHO_CAP, 8.0])
    else:
        bounds = ([1e-8, -RHO_CAP, 1e-4], [np.inf, RHO_CAP, 8.0])

    best, best_cost, ok = None, np.inf, False
    for p0 in starts:
        try:
            res = least_squares(resid, p0, bounds=bounds, method="trf",
                                xtol=1e-12, ftol=1e-12, max_nfev=4000)
        except Exception:
            continue
        if res.cost < best_cost:
            best, best_cost, ok = res, res.cost, res.success
    if best is None:
        raise RuntimeError(f"SABR calibration failed at T={T}")

    a, b, rho, nu = unpack(best.x)
    params = SABRParams(float(a), float(b), float(rho), float(nu))
    model = hagan_lognormal_vol(F, K, T, a, b, rho, nu)
    err = model - iv
    wn = sl.weight / sl.weight.sum()
    return SABRFit(
        params=params,
        rmse=float(np.sqrt(np.mean(err ** 2))),
        wrmse=float(np.sqrt(np.sum(wn * err ** 2))),
        max_err=float(np.max(np.abs(err))),
        atm_err=float(sabr_atm_vol(F, T, a, b, rho, nu) - atm_vol),
        n=len(K), n_starts=len(starts), success=bool(ok), T=T, forward=F)


def beta_rho_tradeoff(sl, betas=(0.0, 0.25, 0.5, 0.75, 1.0), **kw):
    """Refit the same smile at several fixed betas.

    Demonstrates the classic identification problem: the fit quality is nearly
    flat in beta while rho slides to compensate, because both parameters
    produce skew.  This is the empirical justification for fixing beta.
    """
    out = []
    for b in betas:
        f = calibrate_sabr(sl, beta=b, fit_beta=False, **kw)
        out.append(f)
    return out
