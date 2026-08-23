"""Fit quality metrics and the text report.

All errors are reported in **vol points** (1 vp = 1% of implied vol), which is
the unit a desk quotes and the unit the project's acceptance criteria are
written in.  Every table separates the *liquid core* from the full quoted range,
because a single RMSE over all strikes hides the only thing that matters: a
model can look fine on average while being unusable where the risk sits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _err_stats(model_vol, market_vol, weight=None):
    e = np.asarray(model_vol, float) - np.asarray(market_vol, float)
    out = {"n": len(e),
           "rmse": float(np.sqrt(np.mean(e ** 2))),
           "mae": float(np.mean(np.abs(e))),
           "max": float(np.max(np.abs(e))) if e.size else np.nan,
           "bias": float(np.mean(e))}
    if weight is not None and np.sum(weight) > 0:
        wn = np.asarray(weight, float) / np.sum(weight)
        out["wrmse"] = float(np.sqrt(np.sum(wn * e ** 2)))
    return out


def fit_table(slices, fits, core_zmax=2.0, label="model") -> pd.DataFrame:
    """Per-expiry fit quality for one model family."""
    rows = []
    for sl, fit in zip(slices, fits):
        full = _err_stats(np.atleast_1d(fit.vol(sl.k)).ravel(), sl.iv, sl.weight)
        core = sl.core(core_zmax)
        c = _err_stats(np.atleast_1d(fit.vol(core.k)).ravel(), core.iv, core.weight)
        rows.append({
            "expiry": sl.expiry.date(), "T": sl.T, "n": sl.n,
            "n_core": core.n, "atm_vol": sl.atm_vol,
            "rmse_core": c["rmse"], "max_core": c["max"], "bias_core": c["bias"],
            "rmse_all": full["rmse"], "wrmse_all": full.get("wrmse", np.nan),
            "max_all": full["max"], "model": label})
    return pd.DataFrame(rows)


def format_fit_table(df: pd.DataFrame, title="") -> str:
    lines = []
    if title:
        lines += [title, "-" * len(title)]
    lines.append(f"{'expiry':>10} {'T(y)':>7} {'n':>4} {'nc':>4} {'ATM%':>7} | "
                 f"{'RMSEcore':>9} {'MAXcore':>8} {'bias':>7} | "
                 f"{'RMSEall':>8} {'wRMSE':>7} {'MAXall':>7}")
    for _, r in df.iterrows():
        lines.append(
            f"{str(r['expiry']):>10} {r['T']:7.4f} {int(r['n']):4d} {int(r['n_core']):4d} "
            f"{100*r['atm_vol']:7.2f} | {100*r['rmse_core']:9.3f} {100*r['max_core']:8.3f} "
            f"{100*r['bias_core']:+7.3f} | {100*r['rmse_all']:8.3f} "
            f"{100*r['wrmse_all']:7.3f} {100*r['max_all']:7.3f}")
    lines.append(f"{'MEAN':>10} {'':7} {'':4} {'':4} {'':7} | "
                 f"{100*df['rmse_core'].mean():9.3f} {100*df['max_core'].mean():8.3f} "
                 f"{100*df['bias_core'].mean():+7.3f} | {100*df['rmse_all'].mean():8.3f} "
                 f"{100*df['wrmse_all'].mean():7.3f} {100*df['max_all'].mean():7.3f}")
    lines.append("(all figures in vol points; 'core' = |k|/(ATM sd) <= 2)")
    return "\n".join(lines)


def sabr_param_table(fits) -> str:
    lines = ["SABR parameters (Hagan 2002 lognormal expansion)",
             "-" * 48,
             f"{'T(y)':>7} {'alpha':>9} {'beta':>6} {'rho':>9} {'nu':>8} "
             f"{'ATM fit':>9} {'skew(25d)':>10} {'curv':>8}"]
    for f in fits:
        p = f.params
        k25 = 0.25 * np.sqrt(f.T) * f.vol(0.0)          # ~1 sd wing
        v = np.atleast_1d(f.vol(np.array([-k25, 0.0, k25]))).ravel()
        lines.append(f"{f.T:7.4f} {p.alpha:9.4f} {p.beta:6.2f} {p.rho:+9.4f} "
                     f"{p.nu:8.4f} {100*f.atm_err:+9.4f} {100*(v[0]-v[2]):+10.3f} "
                     f"{100*(v[0]+v[2]-2*v[1]):+8.3f}")
    lines.append("skew = vol(-1sd) - vol(+1sd);  curv = vol(-1sd)+vol(+1sd)-2*vol(ATM), vol pts")
    return "\n".join(lines)


def svi_param_table(fits) -> str:
    lines = ["Raw SVI parameters   w(k) = a + b[rho(k-m) + sqrt((k-m)^2 + sigma^2)]",
             "-" * 78,
             f"{'T(y)':>7} {'a':>10} {'b':>9} {'rho':>9} {'m':>9} {'sigma':>8} "
             f"{'min w':>9} {'wingL':>7} {'wingR':>7} {'Lee':>5}"]
    for f in fits:
        p = f.params
        wl, wr = p.wing_slopes
        lines.append(f"{f.T:7.4f} {p.a:+10.5f} {p.b:9.5f} {p.rho:+9.4f} {p.m:+9.4f} "
                     f"{p.sigma:8.4f} {p.min_variance:9.6f} {wl:7.4f} {wr:7.4f} "
                     f"{'ok' if p.lee_ok() else 'FAIL':>5}")
    lines.append("min w > 0 required for a well-defined density; "
                 "Lee's moment bound caps each wing slope at 2")
    return "\n".join(lines)


def forward_table(slices) -> str:
    lines = ["Forward curve and discount factors implied from put-call parity",
             "-" * 62,
             f"{'expiry':>10} {'T(y)':>7} {'forward':>12} {'DF':>8} {'rate%':>7} "
             f"{'pairs':>6} {'R2':>8} {'resid(bp)':>10} {'method':>18}"]
    for s in slices:
        fe = s.fwd_diag
        r2 = f"{fe.r2:8.5f}" if np.isfinite(fe.r2) else f"{'-':>8}"
        lines.append(f"{str(s.expiry.date()):>10} {s.T:7.4f} {s.forward:12,.2f} "
                     f"{s.df:8.5f} {100*fe.implied_rate:7.3f} {fe.n_pairs:6d} {r2} "
                     f"{fe.residual_bp:10.2f} {fe.method:>18}")
    return "\n".join(lines)


def filter_table(slices, snapshot) -> str:
    lines = ["Quote filtering (per expiry, counts of quotes removed)",
             "-" * 54]
    keys = sorted({k for s in slices for k in s.dropped})
    lines.append(f"{'expiry':>10} {'kept':>5} " + " ".join(f"{k:>14}" for k in keys))
    for s in slices:
        lines.append(f"{str(s.expiry.date()):>10} {s.n:5d} " +
                     " ".join(f"{s.dropped.get(k, 0):>14d}" for k in keys))
    total_raw = len(snapshot.quotes)
    kept = sum(s.n for s in slices)
    lines.append(f"\n{kept} of {total_raw} raw quotes retained "
                 f"({100*kept/total_raw:.1f}%); roughly half the drop is the ITM "
                 f"side, which is redundant under put-call parity.")
    return "\n".join(lines)


def benchmark_check(sabr_df, svi_df, arb_pre, arb_post, stability,
                    targets=None) -> str:
    """Score the build against the project's acceptance criteria."""
    targets = targets or {"rmse_core": 0.005, "butterfly": 0, "oscillation": 0.0025}
    rows = []

    def mark(ok):
        return "PASS" if ok else "FAIL"

    s_rmse = float(svi_df["rmse_core"].mean())
    b_rmse = float(sabr_df["rmse_core"].mean())
    rows.append((f"SVI in-sample RMSE on liquid strikes < "
                 f"{100*targets['rmse_core']:.1f} vol pts",
                 f"{100*s_rmse:.3f} vp", mark(s_rmse < targets["rmse_core"])))
    rows.append((f"SABR in-sample RMSE on liquid strikes < "
                 f"{100*targets['rmse_core']:.1f} vol pts",
                 f"{100*b_rmse:.3f} vp", mark(b_rmse < targets["rmse_core"])))
    rows.append(("Zero butterfly violations after repair "
                 "(non-negative density)",
                 f"{arb_post.n_butterfly} of {arb_post.n_butterfly_checks} checks",
                 mark(arb_post.n_butterfly == 0)))
    rows.append(("Zero calendar violations after repair",
                 f"{arb_post.n_calendar} of {arb_post.n_calendar_checks} checks",
                 mark(arb_post.n_calendar == 0)))
    osc = stability.get("overshoot_surface", np.nan)
    rows.append((f"Interpolant does not overshoot between quoted strikes "
                 f"(< {100*targets['oscillation']:.2f} vp)",
                 f"{100*osc:.4f} vp", mark(osc < targets["oscillation"])))
    n_ext = stability.get("extrema_surface", 99)
    rows.append(("Smile has a single turning point (no spurious extrema)",
                 f"{n_ext} extrema", mark(n_ext <= 1)))

    width = max(len(r[0]) for r in rows) + 2
    lines = ["Acceptance criteria", "=" * (width + 28),
             f"{'criterion':<{width}} {'measured':>22} {'':>4}"]
    for c, m, s in rows:
        lines.append(f"{c:<{width}} {m:>22} {s:>4}")
    n_pass = sum(1 for r in rows if r[2] == "PASS")
    lines.append("=" * (width + 28))
    lines.append(f"{n_pass}/{len(rows)} criteria met")
    return "\n".join(lines)
