"""Diagnostic figures.

Every figure exists to answer one question a reviewer would actually ask:
does the smile fit, is the density positive, is the term structure monotone,
what did the repair change, and does the interpolant behave between quotes.
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "figure.facecolor": "white",
})

MKT = "#2b2b2b"
SVI_C = "#0b6fa4"
SABR_C = "#d1495b"
REP_C = "#00916e"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_surface_3d(surface, path, n_k=160, n_T=90, title=None, z_max=3.0):
    """The headline 3-D implied-vol surface.

    Two deliberate choices.  First, the surface is *masked* outside the strike
    range actually quoted at each maturity: a two-day option is only listed out
    to about +/-0.13 in log-moneyness, and drawing the model's extrapolation to
    +/-1.2 there produces a 400% vol spike that is arithmetically correct,
    entirely unquoted, and visually swamps the real structure.  Second, the
    right-hand panel uses *standardised* moneyness z = k / (sigma_ATM sqrt(T)),
    which is the natural axis for comparing smiles across maturities -- the same
    k is a 4-sigma tail at two days and half a sigma at a year.
    """
    T = np.geomspace(max(surface.Ts[0], 1e-4), surface.Ts[-1], n_T)

    # Data-supported envelope.  Building it from each expiry's raw k-range gives
    # a jagged boundary, because listed strike ladders differ across expiries;
    # interpolating in *standardised* moneyness and converting back traces the
    # smooth ~sqrt(T) cone the quoted range actually follows.
    sTs = np.array([sl.T for sl in surface.slices])
    sd = np.array([sl.atm_vol * np.sqrt(sl.T) for sl in surface.slices])
    zlo = np.array([sl.k.min() for sl in surface.slices]) / sd
    zhi = np.array([sl.k.max() for sl in surface.slices]) / sd
    atmT = np.atleast_1d(surface.vol(0.0, T)).ravel()
    sdT = atmT * np.sqrt(T)
    # Interpolating the envelope expiry-by-expiry leaves notches, because listed
    # ladders are not even monotone in width (one expiry reaches 6 sd, the next
    # only 3.5).  Take the median quoted half-width in sigma units instead: a
    # single smooth ~sqrt(T) cone that is representative rather than a
    # maximum-extent hull.
    lo = np.maximum(float(np.median(zlo)) * sdT, surface.k_grid[0])
    hi = np.minimum(float(np.median(zhi)) * sdT, surface.k_grid[-1])

    # A curvilinear mesh: every maturity row spans its own quoted k-range.
    # Masking a rectangular mesh instead leaves a staircase edge wherever the
    # boundary cuts across grid cells.
    K = np.array([np.linspace(lo[i], hi[i], n_k) for i in range(len(T))])
    TT = np.repeat(T[:, None], n_k, axis=1)
    IV = np.array([100.0 * np.atleast_1d(surface.vol(K[i], T[i])).ravel()
                   for i in range(len(T))])

    fig = plt.figure(figsize=(13.5, 5.6))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    s1 = ax.plot_surface(K, TT, IV, cmap=cm.viridis, linewidth=0.15,
                         antialiased=True, rstride=1, cstride=1, alpha=0.97)
    for sl in surface.slices:
        iv = 100.0 * np.atleast_1d(surface.vol(sl.k, sl.T)).ravel()
        ax.plot(sl.k, np.full_like(sl.k, sl.T), iv, color="white", lw=0.9, alpha=0.9)
    ax.view_init(elev=26, azim=-128)
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("maturity T (years)")
    ax.set_zlabel("implied vol (%)")
    ax.set_title(f"typical quoted range "
                 f"({np.median(zlo):+.1f} to {np.median(zhi):+.1f} sd)", pad=0)
    ax.grid(False)
    fig.colorbar(s1, ax=ax, shrink=0.55, pad=0.09, label="IV (%)")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    z = np.linspace(-z_max, z_max, n_k)
    atm = np.atleast_1d(surface.vol(0.0, T)).ravel()
    IVz = np.empty((len(T), len(z)))
    for i, t in enumerate(T):
        kk = z * atm[i] * np.sqrt(t)
        IVz[i] = 100.0 * np.atleast_1d(surface.vol(kk, t)).ravel()
    Z, TT2 = np.meshgrid(z, T)
    s2 = ax2.plot_surface(Z, TT2, IVz, cmap=cm.magma, linewidth=0.15,
                          antialiased=True, rstride=1, cstride=1, alpha=0.97)
    ax2.view_init(elev=26, azim=-128)
    ax2.set_xlabel("z = k / (ATM sd)")
    ax2.set_ylabel("maturity T (years)")
    ax2.set_zlabel("implied vol (%)")
    ax2.set_title(f"standardised moneyness (+/-{z_max:g} sd)", pad=0)
    ax2.grid(False)
    fig.colorbar(s2, ax=ax2, shrink=0.55, pad=0.09, label="IV (%)")

    fig.suptitle(title or f"{surface.underlying} arbitrage-free implied "
                          f"volatility surface  ({surface.source})",
                 fontweight="bold")
    return _save(fig, path)


def plot_smiles(slices, svi_fits, sabr_fits, path, core_zmax=2.0, title=None):
    """Per-expiry market vs SVI vs SABR, with a residual strip under each."""
    n = len(slices)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(3.6 * ncol, 3.9 * nrow))
    # Nested gridspec: a wide gap *between* expiry panels, a tight one between
    # each smile and its own residual strip.  A single flat gridspec cannot do
    # both, and the titles end up sitting on the row above.
    outer = fig.add_gridspec(nrow, ncol, hspace=0.42, wspace=0.34)

    for i, sl in enumerate(slices):
        r, c = divmod(i, ncol)
        inner = outer[r, c].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        axr = fig.add_subplot(inner[1], sharex=ax)
        kk = np.linspace(sl.k.min(), sl.k.max(), 300)
        core = np.abs(sl.std_moneyness) <= core_zmax

        ax.scatter(sl.k[core], 100 * sl.iv[core], s=13, color=MKT,
                   zorder=3, label="market (core)")
        ax.scatter(sl.k[~core], 100 * sl.iv[~core], s=13, facecolors="none",
                   edgecolors=MKT, lw=0.7, zorder=3, label="market (wing)")
        sv = np.atleast_1d(svi_fits[i].vol(kk)).ravel()
        sb = np.atleast_1d(sabr_fits[i].vol(kk)).ravel()
        ax.plot(kk, 100 * sv, color=SVI_C, lw=1.7, label="SVI")
        ax.plot(kk, 100 * sb, color=SABR_C, lw=1.4, ls="--", label="SABR")
        ax.axvline(0, color="grey", lw=0.6, ls=":")
        ax.set_title(f"{sl.expiry:%d%b%y}   T={sl.T:.4f}y   "
                     f"ATM {100*sl.atm_vol:.1f}%", fontsize=8.5)
        ax.tick_params(labelbottom=False)
        if i == 0:
            ax.legend(fontsize=7, loc="upper center", ncol=2)
        if c == 0:
            ax.set_ylabel("implied vol (%)")

        e_sv = 100 * (np.atleast_1d(svi_fits[i].vol(sl.k)).ravel() - sl.iv)
        e_sb = 100 * (np.atleast_1d(sabr_fits[i].vol(sl.k)).ravel() - sl.iv)
        axr.axhline(0, color="grey", lw=0.6)
        axr.scatter(sl.k, e_sv, s=9, color=SVI_C)
        axr.scatter(sl.k, e_sb, s=9, color=SABR_C, marker="x", lw=0.8)
        lim = max(0.6, float(np.percentile(np.abs(np.r_[e_sv, e_sb]), 98)) * 1.3)
        axr.set_ylim(-lim, lim)
        axr.set_xlabel("k = ln(K/F)")
        if c == 0:
            axr.set_ylabel("resid (vp)")
    fig.suptitle(title or "Per-expiry smile calibration: market vs SVI vs SABR",
                 fontweight="bold", y=0.995)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_density(surface, path, title=None):
    """Risk-neutral densities: the direct read on butterfly arbitrage."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    cmap = cm.viridis(np.linspace(0.05, 0.9, len(surface.Ts)))
    worst = np.inf
    for i, T in enumerate(surface.Ts):
        k, p = surface.density(T)
        worst = min(worst, float(np.min(p)))
        axes[0].plot(k, p, color=cmap[i], lw=1.3, label=f"T={T:.3f}")
        axes[1].plot(k, p, color=cmap[i], lw=1.3)
    axes[0].set_xlabel("k = ln(K/F)"); axes[0].set_ylabel("risk-neutral density")
    axes[0].set_title("Implied densities by expiry")
    axes[0].legend(fontsize=6.5, ncol=2)
    axes[1].set_yscale("symlog", linthresh=1e-6)
    axes[1].axhline(0, color=SABR_C, lw=1.0)
    axes[1].set_xlabel("k = ln(K/F)")
    axes[1].set_title(f"same, symlog scale — global minimum = {worst:+.2e}")
    fig.suptitle(title or "Risk-neutral density positivity (butterfly test)",
                 fontweight="bold")
    return _save(fig, path)


def plot_durrleman(k_grid, Ts, g_before, g_after, path, title=None):
    """Durrleman's g before and after repair; negative g == butterfly arbitrage."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    cmap = cm.viridis(np.linspace(0.05, 0.9, len(Ts)))
    for ax, G, name in ((axes[0], g_before, "before repair"),
                        (axes[1], g_after, "after repair")):
        for i, T in enumerate(Ts):
            ax.plot(k_grid, G[i], color=cmap[i], lw=1.2, label=f"T={T:.3f}")
        ax.axhline(0, color=SABR_C, lw=1.2)
        ax.set_xlabel("k = ln(K/F)")
        ax.set_title(f"{name}   (min g = {np.min(G):+.3e})")
    axes[0].set_ylabel("Durrleman g(k)")
    axes[0].legend(fontsize=6.5, ncol=2)
    fig.suptitle(title or "Butterfly condition: g(k) >= 0", fontweight="bold")
    return _save(fig, path)


def plot_term_structure(slices, surface, path, title=None):
    """ATM vol, total variance monotonicity, and the parity-implied forward curve."""
    Ts = np.array([s.T for s in slices])
    atm = np.array([s.atm_vol for s in slices])
    fwd = np.array([s.forward for s in slices])
    dfs = np.array([s.df for s in slices])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    tt = np.geomspace(Ts[0], Ts[-1], 200)
    axes[0].plot(tt, 100 * np.atleast_1d(surface.vol(0.0, tt)).ravel(),
                 color=SVI_C, lw=1.5, label="surface ATM")
    axes[0].scatter(Ts, 100 * atm, s=22, color=MKT, zorder=3, label="market ATM")
    axes[0].set_xscale("log"); axes[0].set_xlabel("T (years)")
    axes[0].set_ylabel("ATM implied vol (%)"); axes[0].set_title("ATM term structure")
    axes[0].legend(fontsize=7.5)

    for kk, ls in ((-0.10, "--"), (0.0, "-"), (0.10, ":")):
        w = np.atleast_1d(surface.total_variance(kk, tt)).ravel()
        axes[1].plot(tt, w, ls=ls, lw=1.4, label=f"k={kk:+.2f}")
    axes[1].set_xlabel("T (years)"); axes[1].set_ylabel("total variance w")
    axes[1].set_title("Total variance must rise with T\n(calendar arbitrage test)")
    axes[1].legend(fontsize=7.5)

    ax2 = axes[2]
    ax2.plot(Ts, fwd, "o-", color=SVI_C, lw=1.4, ms=4, label="forward (parity)")
    ax2.set_xlabel("T (years)"); ax2.set_ylabel("forward")
    ax2b = ax2.twinx()
    ax2b.plot(Ts, 100 * (-np.log(dfs) / Ts), "s--", color=SABR_C, lw=1.2,
              ms=3.5, label="implied rate")
    ax2b.set_ylabel("implied rate (%)", color=SABR_C)
    ax2b.grid(False)
    ax2.set_title("Forward & discount curve\nrecovered from put-call parity")
    ax2.legend(fontsize=7.5, loc="upper left")
    fig.suptitle(title or "Term structure diagnostics", fontweight="bold")
    return _save(fig, path)


def plot_repair(repair_result, path, quote_repairs=None, title=None):
    """What the repair actually changed, in vol points."""
    r = repair_result
    d = 100.0 * (r.vol_after - r.vol_before)
    fig, axes = plt.subplots(1, 2 if quote_repairs is None else 3,
                             figsize=(6.0 * (2 if quote_repairs is None else 3) * 0.85, 4.2))
    # Scale the colours to the *data-supported* region.  The extrapolated wings
    # can move by tens of vol points -- a short-dated smile extended far past its
    # last listed strike is not a quantity anyone quotes -- and letting that set
    # the range washes out the only part of the plot that matters.  Those nodes
    # saturate instead.
    sup_d = np.abs(d[r.support > 0.5])
    lim = float(np.percentile(sup_d, 99)) if sup_d.size else 0.0
    lim = max(lim, 1e-3)
    im = axes[0].pcolormesh(r.k_grid, r.Ts, np.clip(d, -lim, lim), cmap="RdBu_r",
                            vmin=-lim, vmax=lim, shading="nearest")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("k = ln(K/F)"); axes[0].set_ylabel("T (years)")
    axes[0].set_title("Surface repair (vol points)\n"
                      f"colour clipped to +/-{lim:.3f} vp; dashed = quoted range")
    fig.colorbar(im, ax=axes[0], label="vol pts (clipped)", extend="both")
    # Outline the data-supported region: outside it the repair is unconstrained.
    axes[0].contour(r.k_grid, r.Ts, r.support, levels=[0.5],
                    colors="k", linewidths=0.8, linestyles="--")

    mx, rms = r.vol_change()
    axes[1].hist(d[r.support > 0.5].ravel(), bins=45, color=REP_C, alpha=0.85)
    axes[1].set_xlabel("vol-point change"); axes[1].set_ylabel("nodes")
    axes[1].set_title(f"Change on supported nodes\nmax {mx*100:.3f} vp, "
                      f"rms {rms*100:.3f} vp")

    if quote_repairs is not None:
        ax = axes[2]
        for qr in quote_repairs:
            sl = qr.slice_before
            ax.scatter(sl.k, 100 * qr.dvol, s=12,
                       c=[REP_C if not o else SABR_C for o in qr.outliers])
        ax.axhline(0, color="grey", lw=0.7)
        ax.set_xlabel("k = ln(K/F)"); ax.set_ylabel("quote adjustment (vp)")
        n_out = sum(int(q.outliers.sum()) for q in quote_repairs)
        ax.set_title(f"Quote-level repair\n{n_out} outliers flagged (red)")
    fig.suptitle(title or "Arbitrage repair diagnostics", fontweight="bold")
    return _save(fig, path)


def plot_params(sabr_fits, svi_fits, path, title=None):
    """Parameter term structures — the 'what does each knob do' figure."""
    Ts = np.array([f.T for f in sabr_fits])
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
    sp = [f.params for f in sabr_fits]
    for ax, vals, name, desc in (
            (axes[0, 0], [p.alpha for p in sp], "alpha", "level (ATM vol)"),
            (axes[0, 1], [p.rho for p in sp], "rho", "skew"),
            (axes[0, 2], [p.nu for p in sp], "nu", "vol-of-vol (curvature)")):
        ax.plot(Ts, vals, "o-", color=SABR_C, lw=1.4, ms=4)
        ax.set_xscale("log"); ax.set_xlabel("T (years)")
        ax.set_title(f"SABR {name}  —  {desc}")
        if name == "rho":
            ax.axhline(0, color="grey", lw=0.7)

    vp = [f.params for f in svi_fits]
    for ax, vals, name, desc in (
            (axes[1, 0], [p.b for p in vp], "b", "wing slope"),
            (axes[1, 1], [p.rho for p in vp], "rho", "skew / rotation"),
            (axes[1, 2], [p.sigma for p in vp], "sigma", "vertex smoothing")):
        ax.plot(Ts, vals, "s-", color=SVI_C, lw=1.4, ms=4)
        ax.set_xscale("log"); ax.set_xlabel("T (years)")
        ax.set_title(f"SVI {name}  —  {desc}")
        if name == "rho":
            ax.axhline(0, color="grey", lw=0.7)
    fig.suptitle(title or "Calibrated parameter term structures",
                 fontweight="bold")
    return _save(fig, path)


def plot_beta_rho(tradeoff_fits, sl, path, title=None):
    """The beta/rho identification problem, shown rather than asserted."""
    betas = [f.params.beta for f in tradeoff_fits]
    rhos = [f.params.rho for f in tradeoff_fits]
    rmses = [100 * f.rmse for f in tradeoff_fits]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    axes[0].plot(betas, rhos, "o-", color=SABR_C, lw=1.5, ms=5)
    axes[0].set_xlabel("beta (fixed)"); axes[0].set_ylabel("fitted rho")
    axes[0].set_title("rho slides to compensate for beta")
    axes[1].plot(betas, rmses, "o-", color=SVI_C, lw=1.5, ms=5)
    axes[1].set_xlabel("beta (fixed)"); axes[1].set_ylabel("fit RMSE (vol pts)")
    axes[1].set_title("fit quality is nearly flat in beta")
    axes[1].set_ylim(0, max(rmses) * 1.25)

    kk = np.linspace(sl.k.min(), sl.k.max(), 240)
    cmap = cm.plasma(np.linspace(0.05, 0.85, len(tradeoff_fits)))
    axes[2].scatter(sl.k, 100 * sl.iv, s=12, color=MKT, zorder=3, label="market")
    for i, f in enumerate(tradeoff_fits):
        axes[2].plot(kk, 100 * np.atleast_1d(f.vol(kk)).ravel(), color=cmap[i],
                     lw=1.2, label=f"beta={f.params.beta:.2f}")
    axes[2].set_xlabel("k = ln(K/F)"); axes[2].set_ylabel("implied vol (%)")
    axes[2].set_title("the fitted smiles nearly coincide")
    axes[2].legend(fontsize=7)
    fig.suptitle(title or f"SABR beta/rho identification, T={sl.T:.4f}y",
                 fontweight="bold")
    return _save(fig, path)


def plot_interpolation(surface, sl, path, title=None):
    """Shape-preserving vs natural cubic interpolation between quoted strikes."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    order = np.argsort(sl.k)
    k, iv = sl.k[order], sl.iv[order]
    fine = np.linspace(k[0], k[-1], 900)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].scatter(k, 100 * iv, s=20, color=MKT, zorder=4, label="quotes")
    axes[0].plot(fine, 100 * CubicSpline(k, iv)(fine), color=SABR_C, lw=1.3,
                 ls="--", label="natural cubic spline")
    axes[0].plot(fine, 100 * PchipInterpolator(k, iv)(fine), color=REP_C, lw=1.5,
                 label="PCHIP (shape-preserving)")
    axes[0].plot(fine, 100 * np.atleast_1d(surface.vol(fine, sl.T)).ravel(),
                 color=SVI_C, lw=1.5, label="surface (repaired grid)")
    axes[0].set_xlabel("k = ln(K/F)"); axes[0].set_ylabel("implied vol (%)")
    axes[0].set_title(f"Interpolated smile, T={sl.T:.4f}y")
    axes[0].legend(fontsize=7.5)

    # Zoom on the widest strike gap, where oscillation shows up first.
    gaps = np.diff(k)
    j = int(np.argmax(gaps))
    lo, hi = k[max(j - 2, 0)], k[min(j + 3, len(k) - 1)]
    m = (fine >= lo) & (fine <= hi)
    axes[1].scatter(k, 100 * iv, s=26, color=MKT, zorder=4)
    axes[1].plot(fine[m], 100 * CubicSpline(k, iv)(fine[m]), color=SABR_C,
                 lw=1.4, ls="--")
    axes[1].plot(fine[m], 100 * PchipInterpolator(k, iv)(fine[m]), color=REP_C, lw=1.7)
    axes[1].plot(fine[m], 100 * np.atleast_1d(surface.vol(fine[m], sl.T)).ravel(),
                 color=SVI_C, lw=1.7)
    axes[1].set_xlim(lo, hi)
    axes[1].set_xlabel("k = ln(K/F)")
    axes[1].set_title("zoom on the widest strike gap")
    fig.suptitle(title or "Interpolation stability between quoted strikes",
                 fontweight="bold")
    return _save(fig, path)
