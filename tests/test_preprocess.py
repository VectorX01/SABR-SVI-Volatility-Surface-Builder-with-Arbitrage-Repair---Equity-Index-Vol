"""Forward/discount recovery, filtering, and slice construction."""
import numpy as np
import pytest

from volsurface.black import black76
from volsurface.config import Config
from volsurface.data.synthetic import load_chain as synthetic_chain
from volsurface.preprocess import build_slices, implied_forward


def test_implied_forward_recovers_exact_inputs():
    """Parity is exact, so a noiseless chain must return F and DF to machine
    precision -- with no knowledge of the spot, rate or dividend."""
    F, DF, T, sigma = 5137.42, 0.9613, 1.0, 0.22
    K = np.linspace(4000, 6500, 40)
    c = black76(F, K, T, sigma, DF, True)
    p = black76(F, K, T, sigma, DF, False)
    est = implied_forward(K, c, p, spot=5000.0, T=T)
    assert est.forward == pytest.approx(F, rel=1e-10)
    assert est.df == pytest.approx(DF, rel=1e-10)
    assert est.implied_rate == pytest.approx(-np.log(DF) / T, rel=1e-8)
    assert est.r2 > 0.999999
    assert est.method == "parity_regression"


def test_implied_forward_is_robust_to_quote_noise():
    F, DF, T = 5137.42, 0.98, 0.5
    rng = np.random.default_rng(0)
    K = np.linspace(4400, 5900, 30)
    c = np.asarray(black76(F, K, T, 0.2, DF, True)) * (1 + rng.normal(0, 2e-4, 30))
    p = np.asarray(black76(F, K, T, 0.2, DF, False)) * (1 + rng.normal(0, 2e-4, 30))
    est = implied_forward(K, c, p, spot=5000.0, T=T)
    assert est.forward == pytest.approx(F, rel=5e-4)


def test_implied_forward_falls_back_on_an_implausible_slope():
    """The regression must not be trusted blindly.

    A short-dated, narrow strike ladder can produce a slope that is pure noise;
    if it implies an absurd discount factor the estimator has to pin DF = 1 and
    read the forward off parity instead.  Fed a call-put difference that *rises*
    with strike (implying DF < 0), the guard must engage.
    """
    F, T = 100.0, 1.0 / 365.0
    K = np.linspace(99.0, 101.0, 9)
    y = 0.5 * (K - F)                    # C - P increasing in K  ->  DF = -0.5
    c, p = np.maximum(y, 0.0) + 1.0, 1.0 - np.minimum(y, 0.0)
    est = implied_forward(K, c - p + np.maximum(y, 0), p * 0 + (c - p) * 0 + p * 0, T=T)         if False else implied_forward(K, y + 2.0, np.full_like(K, 2.0), T=T)
    assert est.method == "df_pinned_parity"
    assert est.df == 1.0
    assert est.forward == pytest.approx(float(np.mean(K + y)), rel=1e-9)


def test_implied_forward_is_stable_across_noise_seeds():
    """Whatever branch is taken, the forward must stay close to the truth."""
    F, DF, T = 100.0, 1.0, 1.0 / 365.0
    K = np.linspace(99.0, 101.0, 9)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        c = np.asarray(black76(F, K, T, 0.3, DF, True)) + rng.normal(0, 5e-3, 9)
        p = np.asarray(black76(F, K, T, 0.3, DF, False)) + rng.normal(0, 5e-3, 9)
        est = implied_forward(K, c, p, spot=100.0, T=T)
        assert est.forward == pytest.approx(F, abs=0.05)
        assert 0.5 < est.df <= 1.02


def test_implied_forward_needs_enough_pairs():
    with pytest.raises(ValueError):
        implied_forward([100.0, 101.0], [5.0, 4.5], [4.0, 4.6], T=1.0)


def test_slices_are_forward_referenced_and_otm_only(slices):
    for s in slices:
        assert np.all(s.is_call == (s.strike >= s.forward))
        assert np.allclose(s.k, np.log(s.strike / s.forward))
        assert np.allclose(s.w, s.iv ** 2 * s.T)
        assert s.n >= 8
        assert np.all(np.isfinite(s.iv))


def test_recovered_forward_matches_the_generating_forward(slices, clean_chain):
    """The synthetic chain knows its true forward; parity must find it."""
    rate, div = clean_chain.meta["rate"], clean_chain.meta["div"]
    for s in slices:
        true_f = clean_chain.spot * np.exp((rate - div) * s.T)
        assert s.forward == pytest.approx(true_f, rel=2e-3)
        if s.fwd_diag.method == "parity_regression":
            assert s.df == pytest.approx(np.exp(-rate * s.T), rel=5e-3)


def test_slices_are_ordered_and_atm_vol_is_sane(slices):
    assert [s.T for s in slices] == sorted(s.T for s in slices)
    for s in slices:
        assert 0.01 < s.atm_vol < 3.0
        assert abs(s.std_moneyness[np.argmin(np.abs(s.k))]) < 1.0


def test_weights_are_normalised_and_finite(slices):
    for s in slices:
        assert np.all(s.weight > 0) and np.all(np.isfinite(s.weight))
        assert s.weight.sum() == pytest.approx(s.n, rel=1e-9)


def test_core_subset_narrows_the_moneyness_range(slices):
    for s in slices:
        c = s.core(1.5)
        assert c.n <= s.n
        assert np.all(np.abs(c.k) <= np.max(np.abs(s.k)) + 1e-12)
        if c.n:
            assert c.weight.sum() == pytest.approx(c.n, rel=1e-9)


def test_filters_drop_zero_bid_and_wide_quotes():
    chain = synthetic_chain(noise_bp=5.0)
    q = chain.quotes
    q.loc[q.index[:40], "bid"] = 0.0            # kill the bid on 40 quotes
    cfg = Config()
    cfg.filters.max_vol_spread = 0.6
    sl = build_slices(chain, cfg, verbose=False)
    assert sum(s.dropped.get("no_quote", 0) for s in sl) >= 1
    for s in sl:
        assert np.all(np.isfinite(s.vol_spread))
        assert np.all(s.vol_spread <= cfg.filters.max_vol_spread + 1e-12)
