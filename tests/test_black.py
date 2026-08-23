"""Black-76 pricing and implied-volatility inversion."""
import numpy as np
import pytest

from volsurface.black import (black76, black76_vega, forward_price_to_otm,
                              implied_vol, implied_vol_scalar)

F, DF = 100.0, 0.97


def test_put_call_parity():
    for K in (60.0, 100.0, 175.0):
        c = float(black76(F, K, 1.3, 0.35, DF, True))
        p = float(black76(F, K, 1.3, 0.35, DF, False))
        assert c - p == pytest.approx(DF * (F - K), abs=1e-11)


def test_intrinsic_limits():
    assert float(black76(F, 80.0, 1.0, 1e-14, DF, True)) == pytest.approx(DF * 20.0)
    assert float(black76(F, 120.0, 0.0, 0.4, DF, False)) == pytest.approx(DF * 20.0)


def test_vega_matches_finite_difference():
    h = 1e-6
    for K in (70.0, 100.0, 140.0):
        num = (float(black76(F, K, 0.8, 0.3 + h, DF)) -
               float(black76(F, K, 0.8, 0.3 - h, DF))) / (2 * h)
        assert float(black76_vega(F, K, 0.8, 0.3, DF)) == pytest.approx(num, rel=1e-6)


@pytest.mark.parametrize("T", [0.005, 0.05, 0.5, 2.0])
@pytest.mark.parametrize("sigma", [0.05, 0.25, 0.9, 2.5])
def test_implied_vol_round_trip(T, sigma):
    """Inversion must recover sigma wherever the quote carries any vega."""
    worst = 0.0
    for K in np.geomspace(40.0, 250.0, 25):
        for is_call in (True, False):
            px = float(black76(F, K, T, sigma, DF, is_call))
            if float(black76_vega(F, K, T, sigma, DF)) < 1e-4 * F:
                continue                      # no vega -> no information
            iv = implied_vol_scalar(px, F, K, T, DF, is_call)
            assert np.isfinite(iv)
            worst = max(worst, abs(iv - sigma))
    assert worst < 1e-8


def test_arbitrage_violating_quotes_return_nan():
    """A price below intrinsic or above the forward has no implied vol."""
    assert np.isnan(implied_vol_scalar(DF * (F - 80.0) * 0.999, F, 80.0, 1.0, DF, True))
    assert np.isnan(implied_vol_scalar(DF * F * 1.001, F, 80.0, 1.0, DF, True))
    assert np.isnan(implied_vol_scalar(-1.0, F, 100.0, 1.0, DF, True))
    assert np.isnan(implied_vol_scalar(5.0, F, 100.0, 0.0, DF, True))


def test_itm_and_otm_quotes_invert_identically():
    """Parity makes the two sides equivalent; the inverter must agree."""
    for K in (55.0, 90.0, 130.0, 200.0):
        c = float(black76(F, K, 1.0, 0.42, DF, True))
        p = float(black76(F, K, 1.0, 0.42, DF, False))
        assert implied_vol_scalar(c, F, K, 1.0, DF, True) == pytest.approx(
            implied_vol_scalar(p, F, K, 1.0, DF, False), abs=1e-10)


def test_forward_price_to_otm_flips_only_itm():
    K = np.array([80.0, 120.0])
    px = np.array([float(black76(F, 80.0, 1.0, 0.3, DF, True)),
                   float(black76(F, 120.0, 1.0, 0.3, DF, True))])
    conv, want_call = forward_price_to_otm(px, F, K, DF, np.array([True, True]))
    assert not want_call[0] and want_call[1]          # K=80 -> put, K=120 stays call
    assert conv[0] == pytest.approx(float(black76(F, 80.0, 1.0, 0.3, DF, False)))
    assert conv[1] == pytest.approx(px[1])


def test_vectorised_matches_scalar():
    K = np.array([70.0, 100.0, 130.0])
    px = black76(F, K, 1.0, 0.33, DF, True)
    vec = implied_vol(px, F, K, 1.0, DF, True)
    for i in range(3):
        assert vec[i] == pytest.approx(
            implied_vol_scalar(float(px[i]), F, float(K[i]), 1.0, DF, True))
