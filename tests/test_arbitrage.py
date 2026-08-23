"""Arbitrage detection: Durrleman's g, the implied density, and the model-free tests."""
import numpy as np
import pytest

from volsurface.arbitrage import (audit_quotes, audit_surface, check_butterfly,
                                  check_calendar, check_quote_butterfly,
                                  check_quote_monotonicity, durrleman_g,
                                  normalised_call, risk_neutral_density)
from volsurface.svi import SVIParams


def test_flat_vol_gives_the_exact_lognormal_density():
    """Black-Scholes is the w'' = w' = 0 case; the density must be lognormal."""
    w = 0.09
    k = np.linspace(-1.5, 1.5, 4001)
    p = risk_neutral_density(k, np.full_like(k, w), np.zeros_like(k), np.zeros_like(k))
    exact = np.exp(-0.5 * (k + w / 2) ** 2 / w) / np.sqrt(2 * np.pi * w)
    assert np.max(np.abs(p - exact)) < 1e-14


def test_density_integrates_to_one_and_is_a_martingale():
    p_ = SVIParams(0.04, 0.12, -0.3, 0.0, 0.12)
    k = np.linspace(-6.0, 6.0, 60001)
    p = risk_neutral_density(k, p_.w(k), p_.dw(k), p_.d2w(k))
    assert np.trapezoid(p, k) == pytest.approx(1.0, abs=2e-4)
    assert np.trapezoid(np.exp(k) * p, k) == pytest.approx(1.0, abs=2e-3)


def test_g_and_density_share_a_sign():
    p_ = SVIParams(0.04, 0.12, -0.3, 0.0, 0.12)
    k = np.linspace(-2.0, 2.0, 1001)
    g = durrleman_g(k, p_.w(k), p_.dw(k), p_.d2w(k))
    d = risk_neutral_density(k, p_.w(k), p_.dw(k), p_.d2w(k))
    assert np.all(np.sign(g) == np.sign(d))


def test_butterfly_detects_a_steep_wing():
    """A wing steeper than Lee's bound must produce a negative density."""
    bad = SVIParams(0.01, 2.5, 0.6, 0.0, 0.05)      # slope b(1+rho) = 4 > 2
    k = np.linspace(-1.0, 1.0, 401)
    rep, g = check_butterfly(k, bad.w(k), 1.0, bad.dw(k), bad.d2w(k))
    assert not rep.clean and rep.n_butterfly > 0
    assert np.min(g) < 0


def test_butterfly_passes_a_well_behaved_smile():
    good = SVIParams(0.04, 0.12, -0.3, 0.0, 0.12)
    k = np.linspace(-1.0, 1.0, 401)
    rep, g = check_butterfly(k, good.w(k), 1.0, good.dw(k), good.d2w(k))
    assert rep.clean and np.min(g) > 0


def test_calendar_detects_decreasing_total_variance():
    k = np.linspace(-0.5, 0.5, 21)
    Ts = np.array([0.25, 0.5, 1.0])
    W = np.array([np.full_like(k, 0.04), np.full_like(k, 0.03), np.full_like(k, 0.10)])
    rep = check_calendar(k, Ts, W)
    assert rep.n_calendar == len(k)                # the whole middle slice dips
    assert rep.worst("calendar").T == pytest.approx(0.5)


def test_calendar_passes_an_increasing_term_structure():
    k = np.linspace(-0.5, 0.5, 21)
    Ts = np.array([0.25, 0.5, 1.0])
    W = np.array([np.full_like(k, 0.02), np.full_like(k, 0.05), np.full_like(k, 0.09)])
    assert check_calendar(k, Ts, W).clean


def test_quote_butterfly_detects_a_dented_strike():
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    w = np.full(5, 0.05)
    c = normalised_call(np.log(K / 100.0), w)
    # Raising the middle price breaks convexity.  Lowering it makes the curve
    # *more* convex, which is why a "dented" strike must be a vol spike.
    c[2] *= 1.15
    rep = check_quote_butterfly(K / 100.0, c, 1.0)
    assert not rep.clean


def test_quote_monotonicity_detects_an_increasing_call_curve():
    K = np.array([0.8, 0.9, 1.0, 1.1])
    c = np.array([0.25, 0.18, 0.19, 0.06])         # rises from K=1.0 to 1.1
    rep = check_quote_monotonicity(K, c, 1.0, 1.0)
    assert any(v.kind == "quote_vertical" for v in rep.violations)


def test_clean_synthetic_quotes_pass_the_model_free_audit(slices):
    rep = audit_quotes(slices)
    assert rep.n_calendar == 0
    assert rep.n_butterfly_checks > 0


def test_audit_surface_reports_both_families():
    k = np.linspace(-0.5, 0.5, 41)
    Ts = np.array([0.25, 1.0])
    good = SVIParams(0.01, 0.05, -0.3, 0.0, 0.1)
    W = np.array([good.w(k) * 0.5, good.w(k)])
    rep = audit_surface(k, Ts, W, label="x", method="price")
    assert rep.clean
    assert rep.n_butterfly_checks == 2 * (len(k) - 2)   # interior nodes only
    assert rep.n_calendar_checks == len(k)
    assert "ARBITRAGE-FREE" in rep.summary()
    # Durrleman's g must agree on a smooth analytic slice.
    rep_g = audit_surface(k, Ts, W, label="x", method="durrleman")
    assert rep_g.clean and rep_g.min_g > 0
