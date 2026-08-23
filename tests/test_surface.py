"""Surface assembly, interpolation, and end-to-end integration."""
import numpy as np
import pytest

from volsurface.arbitrage import risk_neutral_density
from volsurface.config import RepairConfig
from volsurface.repair import repair_until_clean
from volsurface.surface import VolSurface, interpolation_stability
from volsurface.svi import calibrate_svi


@pytest.fixture(scope="module")
def surface(noisy_slices):
    sl = noisy_slices
    fits = [calibrate_svi(s) for s in sl]
    k_lo = min(s.k.min() for s in sl)
    k_hi = max(s.k.max() for s in sl)
    kg = np.linspace(k_lo, k_hi, 41)
    Ts = np.array([s.T for s in sl])
    W = np.array([f.params.w(kg) for f in fits])
    sup = np.array([((kg >= s.k.min()) & (kg <= s.k.max())).astype(float) for s in sl])
    res, _, _ = repair_until_clean(kg, Ts, W, sup, RepairConfig(),
                                   base_fits=fits, verbose=False)
    return VolSurface(res.k_grid, Ts, res.w_after,
                      np.array([s.forward for s in sl]),
                      np.array([s.df for s in sl]),
                      underlying="TEST", slices=sl, svi_fits=fits, base_fits=fits)


def test_surface_is_arbitrage_free_between_its_nodes(surface):
    """The repair constrains 41 nodes; the audit checks 401.

    Counted with the definitional price-convexity test.  Durrleman's g is
    checked separately with a small negative tolerance: at the outermost grid
    nodes the shortest expiry is being evaluated ~30 standard deviations from
    the money, where the true density underflows and g is pure rounding noise
    (order 1e-6 against a peak density of 10).
    """
    rep = surface.audit(n_k=401, method="price")
    assert rep.clean, rep.summary()
    assert rep.min_dw_dT >= 0
    # Durrleman's g must agree: strictly positive everywhere on the grid.
    rep_g = surface.audit(n_k=401, method="durrleman")
    assert rep_g.clean and rep_g.min_g > 0, rep_g.summary()


def test_surface_is_arbitrage_free_between_its_pillars(surface):
    """Linear-in-total-variance interpolation must not create calendar arbitrage
    at maturities the QP never saw."""
    rep = surface.audit(n_k=201, n_T=60)
    assert rep.n_calendar == 0, rep.summary()


def test_total_variance_is_monotone_in_maturity(surface):
    k = np.linspace(surface.k_grid[0], surface.k_grid[-1], 101)
    T = np.geomspace(surface.Ts[0], surface.Ts[-1], 80)
    W = surface.total_variance(k, T)
    assert np.all(np.diff(W, axis=0) >= -1e-12)


def test_surface_reproduces_its_own_pillars(surface):
    for j, T in enumerate(surface.Ts):
        w = np.atleast_1d(surface.total_variance(surface.k_grid, T)).ravel()
        assert np.max(np.abs(w - surface.w_grid[j])) < 1e-10


def test_surface_fits_the_market(surface):
    """Headline benchmark: RMSE on liquid strikes below 0.5 vol points."""
    for sl in surface.slices:
        core = sl.core(2.0)
        v = np.atleast_1d(surface.vol(core.k, sl.T)).ravel()
        assert np.sqrt(np.mean((v - core.iv) ** 2)) < 0.005


def test_density_is_positive_and_normalised(surface):
    """Non-negative density is the butterfly condition restated.

    Strict positivity is required everywhere on the grid, including the far
    tails where the shortest expiry is evaluated many standard deviations out.
    """
    for T in surface.Ts:
        # Strictly positive across the surface's actual domain: the repaired grid.
        kg = np.linspace(surface.k_grid[0], surface.k_grid[-1], 1201)
        pg = surface.density(T, k=kg)[1]
        assert np.all(pg > 0), f"non-positive density at T={T}: min {pg.min():.3e}"

        # Out to +/-8 ATM standard deviations, where the surface is
        # extrapolating past the grid, require non-negativity only to numerical
        # tolerance (~1e-10 of the peak).
        k, p = surface.density(T, n=2001)
        assert np.all(p > -1e-9 * p.max())

        # The martingale condition E[e^X] = 1 is the sharp normalisation test.
        # Total mass falls short of 1 by a few percent purely through
        # truncation: SVI's wings are linear in total variance, so the density
        # has power-law tails and a fixed number of standard deviations always
        # leaves some mass outside.
        assert np.trapezoid(np.exp(k) * p, k) == pytest.approx(1.0, abs=0.005)
        assert np.trapezoid(p, k) > 0.96


def test_analytic_derivatives_match_finite_differences(surface):
    knots = surface.k_grid
    k = np.linspace(knots[0] + 0.05, knots[-1] - 0.05, 201)
    T = float(surface.Ts[len(surface.Ts) // 2])
    h = 1e-5
    w, dw, d2w = surface.slice_derivatives(k, T)
    wp, _, _ = surface.slice_derivatives(k + h, T)
    wm, _, _ = surface.slice_derivatives(k - h, T)
    assert np.max(np.abs(dw - (wp - wm) / (2 * h))) < 1e-7
    assert np.max(np.abs(d2w - (wp - 2 * w + wm) / h ** 2)) < 1e-4


def test_forward_and_discount_curves_interpolate_through_the_pillars(surface):
    for j, T in enumerate(surface.Ts):
        assert float(surface.forward(T)) == pytest.approx(surface.forwards[j], rel=1e-12)
        assert float(surface.discount(T)) == pytest.approx(surface.dfs[j], rel=1e-9)


def test_vol_strike_agrees_with_vol_in_moneyness(surface):
    T = float(surface.Ts[2])
    F = float(surface.forward(T))
    K = F * np.exp(np.array([-0.2, 0.0, 0.3]))
    a = np.atleast_1d(surface.vol_strike(K, T)).ravel()
    b = np.atleast_1d(surface.vol(np.log(K / F), T)).ravel()
    assert np.allclose(a, b)


def test_interpolant_does_not_overshoot(surface):
    """The stated benchmark: no oscillation between quoted strikes."""
    for sl in surface.slices:
        st = interpolation_stability(surface, sl)
        assert st["overshoot_surface"] < 0.0025
        assert st["extrema_surface"] <= 1
        # A natural cubic spline through the same quotes is the counterexample.
        assert st["overshoot_pchip"] < 1e-9


def test_to_frame_round_trips(surface):
    df = surface.to_frame(n_k=21)
    assert len(df) == 21 * len(surface.Ts)
    assert np.all(df["iv"] > 0)
    assert np.allclose(df["total_variance"], df["iv"] ** 2 * df["T"])
    assert np.allclose(df["strike"], df["forward"] * np.exp(df["k"]))
