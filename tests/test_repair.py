"""Arbitrage repair: the convex projection and the quote-level cleaner."""
import numpy as np
import pytest

from volsurface.arbitrage import audit_quotes, audit_surface, normalised_call
from volsurface.config import Config, RepairConfig
from volsurface.data.synthetic import load_chain as synthetic_chain
from volsurface.preprocess import build_slices
from volsurface.repair import (_build_constraints, repair_quotes,
                               repair_surface, repair_until_clean)
from volsurface.svi import calibrate_svi


def _grid(slices, fits, n=41):
    k_lo = min(s.k.min() for s in slices)
    k_hi = max(s.k.max() for s in slices)
    kg = np.linspace(k_lo, k_hi, n)
    Ts = np.array([s.T for s in slices])
    W = np.array([f.params.w(kg) for f in fits])
    sup = np.array([((kg >= s.k.min()) & (kg <= s.k.max())).astype(float)
                    for s in slices])
    return kg, Ts, W, sup


def test_projection_is_a_no_op_on_an_arbitrage_free_surface(slices):
    """Projecting a point already in the feasible set must return that point.

    This is the sharpest correctness test available for the QP: any solver
    inaccuracy shows up directly as a spurious 'repair'.
    """
    fits = [calibrate_svi(s) for s in slices]
    kg, Ts, W, sup = _grid(slices, fits)
    assert audit_surface(kg, Ts, W, label="input").clean      # precondition
    res = repair_surface(kg, Ts, W, sup, RepairConfig(), verbose=False)
    mx, rms = res.vol_change()
    assert mx < 5e-4, f"moved a feasible surface by {100*mx:.4f} vol points"
    assert rms < 1e-4


def test_repair_output_satisfies_every_constraint(slices):
    fits = [calibrate_svi(s) for s in slices]
    kg, Ts, W, sup = _grid(slices, fits)
    res = repair_surface(kg, Ts, W, sup, RepairConfig(), verbose=False)
    con, _ = _build_constraints(kg, len(Ts), calendar=True, butterfly=True)
    v = con.A @ res.c_after.ravel()
    assert np.all(v >= con.lb - 1e-9)
    assert np.all(v <= con.ub + 1e-9)


def test_surface_repair_removes_injected_calendar_arbitrage(cfg):
    chain = synthetic_chain(noise_bp=5.0, inject_calendar_arb=True)
    sl = build_slices(chain, cfg, verbose=False)
    fits = [calibrate_svi(s) for s in sl]
    kg, Ts, W, sup = _grid(sl, fits)
    before = audit_surface(kg, Ts, W, label="before")
    assert before.n_calendar > 0, "the injected calendar arbitrage should be visible"
    res = repair_surface(kg, Ts, W, sup, RepairConfig(), verbose=False)
    after = audit_surface(kg, Ts, res.w_after, label="after")
    assert after.n_calendar == 0


def test_quote_repair_removes_butterfly_violations(cfg):
    chain = synthetic_chain(noise_bp=30.0, inject_butterfly_arb=True)
    sl = build_slices(chain, cfg, verbose=False)
    assert audit_quotes(sl).n_butterfly > 0
    repaired = [repair_quotes(s).slice_after for s in sl]
    assert audit_quotes(repaired).n_butterfly == 0


def test_quote_repair_does_not_claim_to_fix_calendar(cfg):
    """The per-slice cleaner has no cross-expiry constraint by construction.

    Calendar arbitrage is the surface-level repair's job; a per-slice projection
    that appeared to fix it would mean the two stages were entangled.
    """
    chain = synthetic_chain(noise_bp=5.0, inject_calendar_arb=True)
    sl = build_slices(chain, cfg, verbose=False)
    before = audit_quotes(sl).n_calendar
    after = audit_quotes([repair_quotes(s).slice_after for s in sl]).n_calendar
    assert before > 0 and after > 0


def test_quote_repair_flags_the_corrupted_strike(cfg):
    clean = build_slices(synthetic_chain(noise_bp=5.0), cfg, verbose=False)
    dirty = build_slices(synthetic_chain(noise_bp=5.0, inject_butterfly_arb=True),
                         cfg, verbose=False)
    n_clean = sum(int(repair_quotes(s).outliers.sum()) for s in clean)
    n_dirty = sum(int(repair_quotes(s).outliers.sum()) for s in dirty)
    assert n_dirty > n_clean


def test_repair_prefers_moving_unsupported_nodes(slices):
    """Weighting must protect quoted strikes and push the fix into the wings."""
    fits = [calibrate_svi(s) for s in slices]
    kg, Ts, W, sup = _grid(slices, fits)
    W_bad = W.copy()
    W_bad[2] *= 0.55                                # break the calendar ordering
    res = repair_surface(kg, Ts, W_bad, sup, RepairConfig(), verbose=False)
    d = np.abs(res.vol_after - res.vol_before)
    inside, outside = d[sup > 0.5], d[sup <= 0.5]
    if outside.size:
        assert inside.mean() <= outside.mean() + 1e-12


def test_repair_until_clean_converges(slices):
    fits = [calibrate_svi(s) for s in slices]
    kg, Ts, W, sup = _grid(slices, fits, n=31)
    res, report, n_pass = repair_until_clean(kg, Ts, W, sup, RepairConfig(),
                                             base_fits=fits, audit_n_k=301,
                                             verbose=False)
    assert report.clean, report.summary()
    assert 1 <= n_pass <= 3


def test_normalised_call_matches_black():
    from volsurface.black import black76
    k = np.linspace(-0.6, 0.6, 21)
    w = np.full_like(k, 0.09)
    c = normalised_call(k, w)
    ref = black76(1.0, np.exp(k), 1.0, np.sqrt(w), 1.0, True)
    assert np.max(np.abs(c - ref)) < 1e-12
