"""Raw SVI, its quasi-explicit calibration, and SSVI."""
import numpy as np
import pytest

from volsurface.data.synthetic import TRUE_SVI
from volsurface.svi import SVIParams, calibrate_ssvi, calibrate_svi

P = SVIParams(a=0.02, b=0.15, rho=-0.4, m=0.01, sigma=0.10)


def test_derivatives_match_finite_differences():
    k = np.linspace(-0.9, 0.9, 41)
    h = 1e-5
    d1 = (P.w(k + h) - P.w(k - h)) / (2 * h)
    d2 = (P.w(k + h) - 2 * P.w(k) + P.w(k - h)) / h ** 2
    assert np.max(np.abs(P.dw(k) - d1)) < 1e-8
    assert np.max(np.abs(P.d2w(k) - d2)) < 1e-5


def test_wing_slopes_are_the_asymptotes():
    left, right = P.wing_slopes
    # w grows like  right*k  as k -> +inf  and like  left*|k|  as k -> -inf.
    num_right = P.w(501.0) - P.w(500.0)
    num_left = P.w(-501.0) - P.w(-500.0)
    assert num_right == pytest.approx(right, rel=1e-6)
    assert num_left == pytest.approx(left, rel=1e-6)


def test_minimum_variance_is_the_true_minimum():
    k = np.linspace(-8, 8, 200001)
    assert P.min_variance == pytest.approx(float(np.min(P.w(k))), abs=1e-9)


def test_lee_bound_flags_steep_wings():
    assert SVIParams(0.01, 0.5, -0.2, 0.0, 0.1).lee_ok()
    assert not SVIParams(0.01, 3.0, 0.5, 0.0, 0.1).lee_ok()   # slope 4.5 > 2


def test_calibration_recovers_true_parameters(slices):
    """On near-noiseless synthetic data the fit must return the generating SVI."""
    for sl in slices:
        true = TRUE_SVI[min(TRUE_SVI, key=lambda t: abs(t - sl.T))]
        p = calibrate_svi(sl).params
        assert p.a == pytest.approx(true[0], abs=5e-4)
        assert p.b == pytest.approx(true[1], rel=0.02)
        assert p.rho == pytest.approx(true[2], abs=0.02)
        assert p.m == pytest.approx(true[3], abs=0.01)
        assert p.sigma == pytest.approx(true[4], rel=0.05)


def test_calibration_is_accurate_and_positive(noisy_slices):
    for sl in noisy_slices:
        fit = calibrate_svi(sl)
        assert fit.rmse < 0.01                     # < 1 vol point even with noise
        assert fit.params.min_variance >= -1e-12   # density well defined
        assert fit.params.b >= 0
        assert abs(fit.params.rho) < 1.0


def test_calibration_is_deterministic(noisy_slices):
    a = calibrate_svi(noisy_slices[2]).params.as_tuple()
    b = calibrate_svi(noisy_slices[2]).params.as_tuple()
    assert a == pytest.approx(b, rel=1e-9)


def test_ssvi_is_calendar_consistent_by_construction(noisy_slices):
    ssvi = calibrate_ssvi(noisy_slices, n_starts=2)
    ok, dmin = ssvi.calendar_ok()
    assert ok and dmin >= -1e-12
    bok, c1, c2 = ssvi.butterfly_ok()
    assert bok, f"SSVI butterfly conditions violated: {c1:.3f}, {c2:.3f}"
    # total variance must rise with T at every moneyness
    k = np.linspace(-0.5, 0.5, 41)
    W = np.array([ssvi.w(k, T) for T in ssvi.Ts])
    assert np.all(np.diff(W, axis=0) >= -1e-10)


def test_ssvi_theta_is_forced_monotone_even_from_bad_input(noisy_slices):
    """A decreasing ATM variance term structure IS calendar arbitrage; the
    fitter must not be able to reproduce one."""
    ssvi = calibrate_ssvi(noisy_slices, n_starts=2)
    assert np.all(np.diff(ssvi.thetas) >= 0)
