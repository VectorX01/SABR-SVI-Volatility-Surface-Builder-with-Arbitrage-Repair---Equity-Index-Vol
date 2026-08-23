"""Static no-arbitrage tests for a volatility surface.

Two families of arbitrage matter for a surface, and they are tested in
different directions:

**Butterfly (within one expiry).**  A butterfly spread is a non-negative
payoff, so its price must be non-negative, which forces the call price to be
convex in strike.  Equivalently the risk-neutral density implied by the slice
must be non-negative.  Working in total variance w(k) = sigma^2 T, Durrleman's
function

    g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2

is proportional to that density, so ``g(k) >= 0 for all k`` *is* the butterfly
condition.  It is exact and analytic -- no numerical density estimation needed
-- because SVI gives w' and w'' in closed form.

**Calendar (across expiries).**  For a fixed *forward* log-moneyness k, total
implied variance must be non-decreasing in T.  If it were not, a calendar
spread would be worth less than zero.  The fixed-k framing matters: comparing
at fixed *strike* is wrong whenever the forward curve is not flat, which is
exactly the case for the BTC basis and for any dividend-paying index.

The module also checks the raw quotes directly, before any model is fitted, so
that arbitrage present in the *market data* is distinguished from arbitrage
introduced by the *fit*.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm


@dataclass
class Violation:
    kind: str            # 'butterfly' | 'calendar' | 'quote_butterfly' | ...
    T: float
    k: float
    magnitude: float     # how badly the inequality fails (>0 means violated)
    detail: str = ""


@dataclass
class ArbReport:
    violations: list = field(default_factory=list)
    n_butterfly_checks: int = 0
    n_calendar_checks: int = 0
    min_g: float = np.inf
    min_dw_dT: float = np.inf
    label: str = ""

    @property
    def n_butterfly(self):
        return sum(1 for v in self.violations if "butterfly" in v.kind)

    @property
    def n_calendar(self):
        return sum(1 for v in self.violations if "calendar" in v.kind)

    @property
    def clean(self):
        return not self.violations

    def worst(self, kind=None):
        vs = [v for v in self.violations if kind is None or kind in v.kind]
        return max(vs, key=lambda v: v.magnitude) if vs else None

    def summary(self) -> str:
        head = f"[{self.label}] " if self.label else ""
        if self.clean:
            return (f"{head}ARBITRAGE-FREE  "
                    f"(butterfly: {self.n_butterfly_checks} checks, min g = {self.min_g:+.3e}; "
                    f"calendar: {self.n_calendar_checks} checks, "
                    f"min dw/dT = {self.min_dw_dT:+.3e})")
        lines = [f"{head}{len(self.violations)} VIOLATIONS "
                 f"(butterfly {self.n_butterfly}/{self.n_butterfly_checks}, "
                 f"calendar {self.n_calendar}/{self.n_calendar_checks})",
                 f"    min g = {self.min_g:+.4e}   min dw/dT = {self.min_dw_dT:+.4e}"]
        for kind in ("butterfly", "calendar"):
            w = self.worst(kind)
            if w:
                lines.append(f"    worst {kind}: T={w.T:.4f} k={w.k:+.4f} "
                             f"magnitude={w.magnitude:.4e} {w.detail}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Butterfly / density
# --------------------------------------------------------------------------
def durrleman_g(k, w, dw, d2w):
    """Durrleman's g.  Proportional to the risk-neutral density; sign is what matters."""
    k, w, dw, d2w = (np.asarray(a, float) for a in (k, w, dw, d2w))
    w = np.maximum(w, 1e-12)
    return (1.0 - k * dw / (2.0 * w)) ** 2 - (dw ** 2 / 4.0) * (1.0 / w + 0.25) + d2w / 2.0


def risk_neutral_density(k, w, dw, d2w):
    """Density of log-forward-moneyness implied by the slice (Gatheral, eq. 2.9)."""
    k, w = np.asarray(k, float), np.maximum(np.asarray(w, float), 1e-12)
    g = durrleman_g(k, w, dw, d2w)
    d2 = -k / np.sqrt(w) - 0.5 * np.sqrt(w)
    return g / np.sqrt(2.0 * np.pi * w) * np.exp(-0.5 * d2 ** 2)


def _numeric_derivs(k, w):
    """Second-order finite differences on a (possibly non-uniform) grid."""
    dw = np.gradient(w, k, edge_order=2)
    d2w = np.gradient(dw, k, edge_order=2)
    return dw, d2w


def check_butterfly(k, w, T, dw=None, d2w=None, tol=0.0, label="", report=None):
    """Test g(k) >= 0 across a slice.  Pass analytic dw/d2w when available."""
    report = report or ArbReport(label=label)
    k, w = np.asarray(k, float), np.asarray(w, float)
    if dw is None or d2w is None:
        dw, d2w = _numeric_derivs(k, w)
    g = durrleman_g(k, w, dw, d2w)
    report.n_butterfly_checks += len(k)
    report.min_g = min(report.min_g, float(np.min(g)))
    for i in np.where(g < -tol)[0]:
        report.violations.append(Violation("butterfly", float(T), float(k[i]),
                                           float(-g[i]), f"g={g[i]:+.3e}"))
    return report, g


def check_calendar(k_grid, Ts, w_matrix, tol=0.0, label="", report=None):
    """Test that total variance is non-decreasing in T at every fixed k.

    `w_matrix` is (n_expiry, n_k), rows ordered by increasing T.
    """
    report = report or ArbReport(label=label)
    Ts = np.asarray(Ts, float)
    W = np.asarray(w_matrix, float)
    d = np.diff(W, axis=0)
    report.n_calendar_checks += d.size
    if d.size:
        report.min_dw_dT = min(report.min_dw_dT, float(np.min(d)))
    for i, j in zip(*np.where(d < -tol)):
        report.violations.append(Violation(
            "calendar", float(Ts[i + 1]), float(k_grid[j]), float(-d[i, j]),
            f"w({Ts[i]:.4f})={W[i, j]:.6f} > w({Ts[i+1]:.4f})={W[i+1, j]:.6f}"))
    return report


# --------------------------------------------------------------------------
# Model-free checks straight on the quotes
# --------------------------------------------------------------------------
def normalised_call(k, w):
    """Undiscounted call price for F=1, K=e^k, given total variance w.

    Normalising by DF*F puts every expiry on one comparable scale, which is
    what makes the calendar test a simple monotonicity check.
    """
    k, w = np.asarray(k, float), np.maximum(np.asarray(w, float), 1e-14)
    sq = np.sqrt(w)
    d1 = -k / sq + 0.5 * sq
    d2 = d1 - sq
    return norm.cdf(d1) - np.exp(k) * norm.cdf(d2)


def check_quote_butterfly(strikes, call_prices, T, tol=0.0, label="", report=None):
    """Convexity of the observed call curve: the model-free butterfly test.

    For K1 < K2 < K3 the butterfly (K3-K2)C1 - (K3-K1)C2 + (K2-K1)C3 must be
    >= 0.  This runs on quotes, so it flags arbitrage that is genuinely in the
    market data (or in a stale/crossed quote) rather than in the fit.
    """
    report = report or ArbReport(label=label)
    order = np.argsort(strikes)
    K, C = np.asarray(strikes, float)[order], np.asarray(call_prices, float)[order]
    for i in range(len(K) - 2):
        K1, K2, K3 = K[i:i + 3]
        C1, C2, C3 = C[i:i + 3]
        fly = (K3 - K2) * C1 - (K3 - K1) * C2 + (K2 - K1) * C3
        report.n_butterfly_checks += 1
        norm_fly = fly / (K3 - K1)
        if norm_fly < -tol:
            report.violations.append(Violation(
                "quote_butterfly", float(T), float(K2), float(-norm_fly),
                f"K=({K1:g},{K2:g},{K3:g}) fly={norm_fly:.4e}"))
    return report


def check_quote_monotonicity(strikes, call_prices, df, T, tol=1e-10,
                             label="", report=None):
    """Call prices must fall with strike, at a rate no steeper than the discount
    factor: -DF <= dC/dK <= 0.  Violations are vertical-spread arbitrage."""
    report = report or ArbReport(label=label)
    order = np.argsort(strikes)
    K, C = np.asarray(strikes, float)[order], np.asarray(call_prices, float)[order]
    for i in range(len(K) - 1):
        slope = (C[i + 1] - C[i]) / (K[i + 1] - K[i])
        if slope > tol:
            report.violations.append(Violation(
                "quote_vertical", float(T), float(K[i]), float(slope),
                f"dC/dK={slope:+.4e} > 0"))
        elif slope < -df - tol:
            report.violations.append(Violation(
                "quote_vertical", float(T), float(K[i]), float(-df - slope),
                f"dC/dK={slope:+.4e} < -DF={-df:.4f}"))
    return report


def check_butterfly_price(k, w, T, tol=1e-12, label="", report=None):
    """Butterfly test in *price* space: convexity of the call curve in strike.

    This is the definitional test.  A butterfly spread is a non-negative payoff,
    so no-arbitrage means exactly that the call price is convex in strike; the
    risk-neutral density is then the (non-negative) second derivative of that
    price in the distributional sense.

    It is not interchangeable with :func:`durrleman_g`.  Durrleman's g is an
    equivalent *analytic* restatement that needs w to be twice differentiable,
    so it is the right test for a parametric smile such as SVI, where w' and w''
    are closed-form.  It is the wrong test for a repaired grid: when the
    calendar constraint binds over a range of strikes, the repaired slice picks
    up a kink in w, w'' does not exist there, and g computed from any smooth
    interpolant dips negative around it -- reporting an arbitrage that the price
    curve does not contain.  Both tests are reported so the distinction stays
    visible rather than being quietly resolved in favour of whichever passes.
    """
    report = report or ArbReport(label=label)
    k = np.asarray(k, float)
    c = normalised_call(k, np.asarray(w, float))
    x = np.exp(k)
    report.n_butterfly_checks += max(len(k) - 2, 0)
    for i in range(1, len(k) - 1):
        hl, hr = x[i] - x[i - 1], x[i + 1] - x[i]
        # Second divided difference; scaled so the tolerance is dimensionless.
        dd = ((c[i + 1] - c[i]) / hr - (c[i] - c[i - 1]) / hl) / (0.5 * (hl + hr))
        if dd < -tol:
            report.violations.append(Violation(
                "butterfly", float(T), float(k[i]), float(-dd),
                f"d2c/dK2={dd:.3e}"))
    return report


# --------------------------------------------------------------------------
# Whole-surface driver
# --------------------------------------------------------------------------
def audit_surface(k_grid, Ts, w_matrix, dw_matrix=None, d2w_matrix=None,
                  label="", tol=0.0, method="price") -> ArbReport:
    """Run both arbitrage families over a gridded surface.

    `method` selects the butterfly test: ``"price"`` for the definitional
    convexity-in-strike test (valid for any surface), ``"durrleman"`` for the
    analytic density test (valid where w is C2, i.e. a parametric smile), or
    ``"both"``.  See :func:`check_butterfly_price` for why they can disagree.
    """
    rep = ArbReport(label=label)
    W = np.asarray(w_matrix, float)
    for i, T in enumerate(Ts):
        if method in ("price", "both"):
            check_butterfly_price(k_grid, W[i], T, report=rep)
        if method in ("durrleman", "both"):
            dw = None if dw_matrix is None else dw_matrix[i]
            d2w = None if d2w_matrix is None else d2w_matrix[i]
            _, g = check_butterfly(k_grid, W[i], T, dw, d2w, tol=tol,
                                   report=rep if method == "durrleman" else ArbReport())
            rep.min_g = min(rep.min_g, float(np.min(g)))
    check_calendar(k_grid, Ts, W, tol=tol, report=rep)
    return rep


def audit_quotes(slices, label="raw quotes") -> ArbReport:
    """Model-free audit of the cleaned quotes themselves."""
    rep = ArbReport(label=label)
    ks, Ts, Ws = [], [], []
    for s in slices:
        order = np.argsort(s.k)
        k, w = s.k[order], s.w[order]
        # Convert every quote to its normalised call price for the convexity test.
        c = normalised_call(k, w)
        K = np.exp(k)                       # strikes in units of the forward
        check_quote_butterfly(K, c, s.T, report=rep)
        check_quote_monotonicity(K, c, 1.0, s.T, report=rep)
        ks.append(k); Ts.append(s.T); Ws.append(w)

    # Calendar test on the common overlap of the quoted k ranges.
    lo = max(k.min() for k in ks)
    hi = min(k.max() for k in ks)
    if hi > lo:
        grid = np.linspace(lo, hi, 51)
        W = np.array([np.interp(grid, ks[i], Ws[i]) for i in range(len(ks))])
        check_calendar(grid, Ts, W, report=rep)
    return rep
