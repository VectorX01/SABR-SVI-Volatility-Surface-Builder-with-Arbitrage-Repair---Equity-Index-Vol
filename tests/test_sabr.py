"""Hagan SABR analytics, parameter behaviour, and calibration."""
import numpy as np
import pytest

from volsurface.black import black76, implied_vol
from volsurface.sabr import (SABRParams, _z_over_x, alpha_from_atm,
                             beta_rho_tradeoff, calibrate_sabr,
                             hagan_lognormal_vol, sabr_atm_vol)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_atm_limit_matches_closed_form(beta):
    """hagan(K -> F) must agree with the dedicated ATM expression."""
    alpha = 0.3 * 100.0 ** (1 - beta)
    v1 = float(np.asarray(hagan_lognormal_vol(100.0, 100.0 + 1e-7, 1.0,
                                              alpha, beta, -0.4, 0.8)))
    v2 = sabr_atm_vol(100.0, 1.0, alpha, beta, -0.4, 0.8)
    assert v1 == pytest.approx(v2, abs=1e-8)


def test_z_over_x_continuous_through_zero():
    """The z/x(z) ratio is 0/0 at the money; the Taylor branch must match."""
    eps = 1e-4
    for rho in (-0.9, -0.3, 0.0, 0.5):
        below = _z_over_x(np.array([eps * 0.999]), rho)[0]
        above = _z_over_x(np.array([eps * 1.001]), rho)[0]
        assert abs(below - above) < 1e-6
        assert _z_over_x(np.array([0.0]), rho)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("T", [0.05, 1.0, 3.0])
def test_alpha_from_atm_round_trip(beta, T):
    for rho in (-0.7, 0.0, 0.5):
        for nu in (0.2, 1.0, 2.0):
            a = alpha_from_atm(0.35, 100.0, T, beta, rho, nu)
            assert sabr_atm_vol(100.0, T, a, beta, rho, nu) == pytest.approx(0.35, abs=1e-10)
            assert a > 0


def test_rho_controls_skew_monotonically():
    """Negative rho must tilt the smile down to the right, and only rho does."""
    k = np.linspace(-0.2, 0.2, 41)
    K = 100.0 * np.exp(k)
    skews = []
    for rho in (-0.7, -0.35, 0.0, 0.35, 0.7):
        v = np.asarray(hagan_lognormal_vol(100.0, K, 1.0, 0.3, 1.0, rho, 0.8))
        skews.append(np.interp(-0.1, k, v) - np.interp(0.1, k, v))
    assert all(np.diff(skews) < 0)                 # skew falls as rho rises
    assert skews[0] > 0 > skews[-1]
    assert abs(skews[2]) < 1e-3                    # rho = 0 -> symmetric


def test_nu_controls_curvature_monotonically():
    k = np.linspace(-0.3, 0.3, 61)
    K = 100.0 * np.exp(k)
    curv = []
    for nu in (0.05, 0.4, 1.0, 2.0):
        v = np.asarray(hagan_lognormal_vol(100.0, K, 1.0, 0.3, 1.0, -0.3, nu))
        curv.append(np.interp(-0.2, k, v) + np.interp(0.2, k, v) - 2 * np.interp(0.0, k, v))
    assert all(np.diff(curv) > 0)
    assert curv[0] < 0.002                         # nu -> 0 collapses to flat Black


def test_alpha_controls_level():
    K = 100.0 * np.exp(np.linspace(-0.1, 0.1, 11))
    lo = np.asarray(hagan_lognormal_vol(100.0, K, 1.0, 0.20, 1.0, -0.3, 0.6))
    hi = np.asarray(hagan_lognormal_vol(100.0, K, 1.0, 0.40, 1.0, -0.3, 0.6))
    assert np.all(hi > lo)


def _sabr_slice(params, T=0.5, F=100.0, n=31, span=0.35):
    """Build a VolSlice-like object from an exact SABR smile."""
    from volsurface.preprocess import VolSlice
    k = np.linspace(-span, span, n)
    K = F * np.exp(k)
    iv = np.asarray(hagan_lognormal_vol(F, K, T, *params.as_tuple()))
    return VolSlice(expiry=None, T=T, forward=F, df=1.0, strike=K, k=k, iv=iv,
                    w=iv ** 2 * T, is_call=K >= F, weight=np.ones(n),
                    vega=np.ones(n), vol_spread=np.full(n, 0.01))


def test_calibration_recovers_known_parameters():
    """Fit an exact SABR smile: the optimiser must return the generating params."""
    true = SABRParams(0.32, 1.0, -0.45, 0.9)
    fit = calibrate_sabr(_sabr_slice(true), beta=1.0, pin_atm=False, n_starts=6)
    assert fit.rmse < 1e-6
    assert fit.params.alpha == pytest.approx(true.alpha, rel=1e-3)
    assert fit.params.rho == pytest.approx(true.rho, abs=2e-3)
    assert fit.params.nu == pytest.approx(true.nu, rel=5e-3)


def test_pinned_alpha_reproduces_atm_exactly():
    sl = _sabr_slice(SABRParams(0.30, 1.0, -0.5, 1.1))
    fit = calibrate_sabr(sl, beta=1.0, pin_atm=True)
    assert abs(fit.atm_err) < 1e-9


def test_beta_and_rho_are_not_jointly_identifiable(noisy_slices):
    """The documented reason beta is fixed rather than fitted."""
    sl = max(noisy_slices, key=lambda s: s.n).core(2.5)
    fits = beta_rho_tradeoff(sl, betas=(0.0, 0.5, 1.0))
    rhos = [f.params.rho for f in fits]
    rmses = [f.rmse for f in fits]
    # rho slides monotonically with beta ...
    assert rhos[0] > rhos[1] > rhos[2]
    # ... while fit quality barely moves, so the data cannot separate them.
    assert (max(rmses) - min(rmses)) < 0.01


def test_smile_reprices_consistently():
    """Vols from the model must invert back out of Black prices unchanged."""
    p = SABRParams(0.28, 1.0, -0.4, 0.7)
    K = 100.0 * np.exp(np.linspace(-0.3, 0.3, 13))
    v = np.asarray(hagan_lognormal_vol(100.0, K, 0.75, *p.as_tuple()))
    px = black76(100.0, K, 0.75, v, 0.98, K >= 100.0)
    back = implied_vol(px, 100.0, K, 0.75, 0.98, K >= 100.0)
    assert np.max(np.abs(back - v)) < 1e-10
