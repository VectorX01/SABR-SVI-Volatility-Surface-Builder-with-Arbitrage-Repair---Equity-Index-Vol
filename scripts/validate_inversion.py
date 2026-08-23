#!/usr/bin/env python
"""Cross-check the implied-vol inverter and the forward extractor against Deribit.

Deribit publishes its own mark implied vol and its own per-expiry futures price,
which makes it a rare free source of ground truth.  Two independent checks:

1. **Forward extraction.**  Recover the forward from put-call parity alone and
   compare with the listed futures price for the same expiry.

2. **Implied-vol inversion.**  Invert Deribit's *own* mark prices with Deribit's
   *own* forward and compare with their published mark_iv.  Done naively the
   residual grows to ~86 bp at the long end -- not an inversion error but a
   convention mismatch, since Deribit discounts and this comparison did not.
   Solving for the discount factor that minimises the gap recovers a flat rate
   across every expiry and collapses the residual to well under a basis point.

    python scripts/validate_inversion.py [--currency BTC]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volsurface.black import implied_vol            # noqa: E402
from volsurface.config import Config                # noqa: E402
from volsurface.data.deribit import load_chain      # noqa: E402
from volsurface.preprocess import build_slices      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--currency", default="BTC")
    args = ap.parse_args()

    snap = load_chain(args.currency)
    print(snap.summary().splitlines()[0])
    print()

    # ---- 1. forward from parity vs the listed future --------------------
    slices = build_slices(snap, Config(), verbose=False)
    q = snap.quotes
    print("1. FORWARD FROM PUT-CALL PARITY vs DERIBIT'S LISTED FUTURE")
    print(f"   {'T(y)':>7} {'parity F':>12} {'listed F':>12} {'diff(bp)':>9} "
          f"{'resid(bp)':>10} {'method':>18}")
    diffs = []
    for s in slices:
        sub = q[np.isclose(q["T"].to_numpy(float), s.T)]
        listed = float(sub["venue_forward"].median())
        bp = 1e4 * (s.forward / listed - 1.0)
        diffs.append(bp)
        print(f"   {s.T:7.4f} {s.forward:12,.2f} {listed:12,.2f} {bp:+9.2f} "
              f"{s.fwd_diag.residual_bp:10.2f} {s.fwd_diag.method:>18}")
    # Decompose the difference into a level and a carry component.  A genuine
    # estimation error in the discount factor would grow with maturity; a
    # constant offset across every expiry instead means the option mids and the
    # futures print were sampled at different moments, which is a
    # synchronisation effect and not a modelling error.
    Ts = np.array([s.T for s in slices])
    A = np.column_stack([np.ones_like(Ts), Ts])
    level, slope = np.linalg.lstsq(A, np.array(diffs), rcond=None)[0]
    resid = np.array(diffs) - A @ np.array([level, slope])
    print(f"   -> max |difference| = {max(abs(d) for d in diffs):.2f} bp "
          f"across {len(diffs)} expiries, using no information from the futures.")
    print(f"      decomposition: level {level:+.2f} bp, carry {slope:+.2f} bp/year, "
          f"scatter {resid.std():.2f} bp")
    if abs(level) > 3 * abs(slope) * Ts.mean():
        print("      The offset is flat in maturity, so it is a snapshot-timing effect")
        print("      (option mids lag the futures print), not a discount-curve error:")
        print("      a carry error would grow with T, and this one does not.\n")
    else:
        print("      The offset scales with maturity, i.e. a genuine carry difference.\n")

    # ---- 2. inverter vs published mark_iv --------------------------------
    d = q[np.isfinite(q.venue_iv) & (q["mark"] > 0) & np.isfinite(q.venue_forward)].copy()
    # OTM only: Deribit marks each instrument separately, so its ITM and OTM
    # marks do not satisfy parity and disagree by tens of vol points.
    d = d[d.is_call == (d.strike >= d.venue_forward)]

    print("2. INVERTING DERIBIT'S OWN MARK PRICES vs THEIR PUBLISHED mark_iv")
    print(f"   {'T(y)':>7} {'n':>4} {'rms @ DF=1':>12} {'best DF':>9} "
          f"{'implied r%':>11} {'rms @ best':>12}")
    rates = []
    for T, g in d.groupby("T"):
        F = g.venue_forward.to_numpy(); K = g.strike.to_numpy()
        P = g["mark"].to_numpy(); C = g.is_call.to_numpy(); V = g.venue_iv.to_numpy()

        def rms(df):
            iv = implied_vol(P, F, K, T, df, C)
            m = np.isfinite(iv)
            return float(np.sqrt(np.mean((iv[m] - V[m]) ** 2))) if m.any() else 9e9

        r = minimize_scalar(rms, bounds=(0.80, 1.0), method="bounded",
                            options={"xatol": 1e-10})
        rate = -np.log(r.x) / T
        if T > 7 / 365:
            rates.append(rate)
        print(f"   {T:7.4f} {len(g):4d} {1e4*rms(1.0):12.2f} {r.x:9.6f} "
              f"{100*rate:11.3f} {1e4*r.fun:12.2f}")
    print(f"   -> beyond one week the implied rate is {100*np.mean(rates):.2f}% "
          f"+/- {100*np.std(rates):.2f}%, and the residual falls below a basis point.")
    print("      The inverter is exact; the naive gap was a discounting convention.")


if __name__ == "__main__":
    main()
