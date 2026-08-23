# SABR + SVI Volatility Surface Builder with Arbitrage Repair

Builds an arbitrage-free implied volatility surface from live option chains.
Pulls quotes, recovers the forward and discount curves from put-call parity,
inverts Black-76 for implied vol, calibrates SABR and SVI per expiry, audits the
result for butterfly and calendar arbitrage, and repairs what it finds by
projecting the surface onto the arbitrage-free set with a convex QP.

Runs end to end on **SPX** (European index options, via Yahoo) and **BTC**
(Deribit public API), plus a synthetic generator with known parameters and
injectable arbitrage for testing.

---

## Results

Both surfaces built from live chains on 2026-08-21. Errors in **vol points**
(1 vp = 1% of implied vol); "liquid strikes" means within 2 ATM standard
deviations of the money.

| | **SPX** (^SPX, Yahoo) | **BTC** (Deribit) |
|---|---|---|
| Raw quotes / expiries | 5,269 / 12 | 1,070 / 12 |
| Quotes used after filtering | 2,767 | 421 |
| Maturity range | 5 days – 1.07 y | 1.6 days – 0.84 y |
| **SVI RMSE, liquid strikes** | **0.096 vp** | **0.256 vp** |
| **SABR RMSE, liquid strikes** | **0.165 vp** | **0.441 vp** |
| Butterfly violations, raw mid-quotes | 1,028 / 2,743 | 55 / 399 |
| Calendar violations, independent SVI slices | 36 / 671 | 15 / 610 |
| **Butterfly violations after repair** | **0 / 11,532** | **0 / 4,389** |
| **Calendar violations after repair** | **0 / 10,593** | **0 / 4,010** |
| Surface moved by repair (quoted strikes) | 0.008 vp rms | 0.000 vp rms |
| Interpolant overshoot between quotes | 0.006 vp | 0.019 vp |
| Wall time | 143 s | 39 s |

Against the project's acceptance criteria, **6/6 pass on both markets**.

![SPX surface](reports/figures/yahoo_SPX_surface3d.png)

Full machine-generated reports: [`reports/report_yahoo_SPX.txt`](reports/report_yahoo_SPX.txt),
[`reports/report_deribit_BTC-USD.txt`](reports/report_deribit_BTC-USD.txt).

---

## Quickstart

```bash
python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

./.venv/bin/python scripts/build_surface.py --source yahoo   --symbol '^SPX'  # equity index
./.venv/bin/python scripts/build_surface.py --source deribit --symbol BTC     # crypto
./.venv/bin/python scripts/build_surface.py --source synthetic                # offline demo
./.venv/bin/python -m pytest tests/ -q                                        # 94 tests
```

Each run writes a full diagnostic report to `reports/`, nine figures to
`reports/figures/`, and the gridded surface as CSV.

---

## Pipeline

```
option chain
   └─ forward + discount factor per expiry, from put-call parity regression
   └─ filter quotes; keep the OTM side only
   └─ invert Black-76 for implied vol  (Halley on total vol, Brent fallback)
   └─ model-free arbitrage audit of the quotes themselves
   └─ quote-level repair + outlier flagging      (per-slice convex projection)
   └─ per-expiry calibration:  SABR (Hagan 2002)  and  SVI (quasi-explicit)
   └─ global SSVI fit                            (3 parameters for all expiries)
   └─ surface assembly → arbitrage audit → convex-QP repair → re-audit
   └─ report + figures
```

---

## The modelling

### Forward and discount factor from put-call parity

You cannot take the spot and a guessed rate. For an index you would need the
exact dividend strip; for crypto the basis moves independently of any funding
rate. Instead, regress the call-put difference on strike:

```
C(K) − P(K) = DF · (F − K)      ⟹  slope = −DF,  intercept = DF·F
```

One regression gives both numbers with no curve assumption. Two independent
checks that it works:

* On **BTC**, the recovered forwards match Deribit's own listed futures prices
  to within a few basis points at every expiry — without ever reading them. The
  residual is informative: it shows up as a *common offset* across all 11
  maturities (+2.9 bp on a quiet snapshot, −15 bp when the underlying was
  moving fast) rather than growing with T. A genuine discount-curve error would
  scale with maturity; a flat offset means the option mids were sampled slightly
  later than the futures print. `scripts/validate_inversion.py` performs that
  level-versus-carry decomposition explicitly.
* On **SPX**, the recovered discount factors imply a **stable ~4.5% rate** from
  two months out (4.78, 4.54, 3.52, 6.67, 4.34, 4.37, 4.54 %) — the US risk-free
  rate backed out of option quotes alone. Inside two months the estimate is
  noisy (−1.70, 1.42, 2.26, 5.70 %) and rightly so: over a few weeks the
  discount factor is barely identifiable from the quoted strike range, which is
  exactly why the estimator falls back to pinning DF = 1 when the regression
  slope implies an implausible rate.

This is also why the project uses **^SPX and not SPY**. SPY options are
American, so parity holds only as an inequality and the early-exercise premium
in the ITM puts is read as carry: running the same regression on SPY returns
implied rates near **−15%** with discount factors above 1. That is not a bug in
the regression, it is the wrong instrument for a European framework.

### Implied volatility inversion

Halley's method (second-order Householder) on the total volatility
`s = σ√T`, with a Brent fallback so a non-converged root can never be returned.
Every quote is converted to its OTM twin by parity before inversion: an ITM
quote is almost all intrinsic value, so its tiny time value carries a large
relative rounding error against a small vega.

Validation:

* Over 720 test cases spanning T ∈ [0.005, 5] and σ ∈ [0.02, 3.0], 534 are
  invertible at all; of those, the 482 carrying meaningful vega recover σ to a
  maximum error of **1.3e-12 vol points**. The 186 failures are quotes sitting
  exactly at intrinsic in double precision, which correctly return `NaN` — such
  a quote has no implied volatility.
* Against Deribit's published `mark_iv`, inverting their own mark prices with
  their own forward reproduces their number to well **under a basis point**
  beyond a week, once their discount curve is accounted for. That curve had to
  be inferred: at face value the residual grew monotonically to ~90 bp at the
  long end — a signature of discounting, not of a bad root-finder. Solving for
  the discount factor that minimises the gap returns a **stable rate of roughly
  4.5–6%** at every expiry beyond a week, consistent with the basis recovered
  independently from put-call parity, and drops the residual to 0.3–0.6 bp.

### SABR — what each parameter controls

Hagan et al. (2002) lognormal expansion. Verified against its own ATM limit to
1e-10, with the `z/x(z)` singularity at the money handled by a Taylor branch.

| | role | measured effect |
|---|---|---|
| `α` (σ₀) | **level** — σ_ATM ≈ α/F^(1−β) | ×2 on α lifts the whole smile |
| `β` | **backbone** — how ATM vol moves as F moves; 1 = lognormal, 0 = normal | fixed a priori, see below |
| `ρ` | **skew** — spot/vol correlation; ρ<0 tilts the smile down to the right | ρ: −0.6 → +0.6 moves 10% skew from **+4.7 to −5.0 vp**, monotonically, and ρ=0 gives an exactly symmetric smile |
| `ν` | **curvature** — vol-of-vol | ν: 0.1 → 2.0 moves 20% convexity from **+0.03 to +13.8 vp**; ν→0 collapses SABR to flat Black |

On SPX the fitted term structures come out textbook: α rises 0.083 → 0.172,
**ρ falls monotonically −0.49 → −0.71** (index put skew steepening with
maturity), and **ν decays 5.86 → 0.86** (vol-of-vol mean reversion). BTC looks
structurally different — ρ near zero or positive at the front, reaching only
−0.13 at the back — which is the well-known absence of a hard downside skew in
crypto.

![SPX parameters](reports/figures/yahoo_SPX_params.png)

**Why β is fixed rather than fitted.** β and ρ both generate skew, so they are
close to unidentifiable from a single smile. Refitting the same BTC slice at
fixed β:

| β | α | ρ | ν | RMSE |
|---|---|---|---|---|
| 0.00 | 32201.5 | +0.288 | 1.165 | 0.743 vp |
| 0.25 | 1919.2 | +0.184 | 1.139 | 0.645 vp |
| 0.50 | 114.6 | +0.076 | 1.128 | 0.566 vp |
| 0.75 | 6.86 | −0.034 | 1.131 | 0.516 vp |
| 1.00 | 0.412 | −0.141 | 1.148 | 0.502 vp |

ρ slides monotonically to compensate while the fit barely moves. The data
cannot separate them, so β is a modelling choice, not an estimate.
`beta_rho_tradeoff()` reproduces this, and a test asserts it.

### SVI — and why both models

Raw SVI parameterises **total implied variance**:

```
w(k) = a + b [ ρ(k − m) + √((k − m)² + σ²) ]        k = ln(K/F)
```

The two models answer different questions. SABR is a *model*: its parameters are
dynamics, so it gives a backbone and hedge ratios. SVI is a *fit*: no dynamics,
but two more degrees of freedom, closed-form no-arbitrage conditions, and it is
linear in three of its five parameters — which makes it the better thing to
build a surface on. Empirically SVI is ~2× more accurate on liquid strikes and
much better in the wings, where Hagan's small-|k| asymptotic structurally cannot
bend far enough (on 1.6-day BTC options the smile runs 34% → 68% over ±4.5σ,
and ν pins at its bound trying to follow it).

Calibration uses **Zeliade's quasi-explicit method**: for fixed `(m, σ)` the
problem is linear in `(a, ρbσ, bσ)`, so the inner problem is a small constrained
least-squares solved exactly and only a 2-D outer search remains. It recovers
known parameters from synthetic data to **4 decimal places**.

One deliberate departure: Zeliade's feasible set requires `a ≥ 0`, which was
binding on *every* live slice. That constraint is stricter than the theory
needs — Gatheral's actual condition is that the *minimum* of w be non-negative,
`a + bσ√(1−ρ²) ≥ 0`. Replacing the box with the true
condition cut full-range RMSE on the worst BTC slices from ~1.8 vp to
0.24–0.68 vp, and improved every slice.

### SSVI

One global surface: three shared parameters `(ρ, η, γ)` plus one ATM variance
per expiry, with `θ(T)` forced monotone because a decreasing ATM variance term
structure *is* calendar arbitrage. It reaches 0.55 vp on SPX versus 0.096 vp for
per-expiry SVI — the price of calendar consistency by construction. It also
supplies a useful stability contrast: SVI's per-expiry `ρ` is erratic at the
long end (see the figure above) even where the fit is excellent, which is
exactly the parameter instability SSVI exists to remove.

---

## Arbitrage: detection and repair

Two conditions matter:

* **Butterfly** (within one expiry): a butterfly spread is a non-negative
  payoff, so the call price must be convex in strike, equivalently the implied
  risk-neutral density must be non-negative.
* **Calendar** (across expiries): total implied variance must be non-decreasing
  in T at fixed **forward** log-moneyness. The fixed-k framing matters —
  comparing at fixed *strike* is wrong whenever the forward curve isn't flat,
  which is the case for both the BTC basis and any dividend-paying index.

### Two butterfly tests, and why they can disagree

Durrleman's function

```
g(k) = (1 − k w′/2w)² − (w′²/4)(1/w + ¼) + w″/2 ≥ 0
```

is exactly proportional to the density and is the right test for a *parametric*
smile, where `w′` and `w″` are closed-form. Verified: a flat-vol slice
reproduces the exact lognormal density to **2.8e-16**, integrates to 1, and
satisfies E[e^X] = 1.

It is the wrong test for a *repaired grid*. Where the calendar constraint binds
over a range of strikes, the repaired slice picks up a **kink** — `w″` does not
exist there, and g computed from any smooth interpolant dips negative around it,
reporting arbitrage the price curve does not contain. So the module also
implements the definitional test — convexity of the call curve in strike — and
the pipeline reports both, with `min g` kept as a smoothness diagnostic. This
distinction was found the hard way; it is documented in `arbitrage.py` rather
than quietly resolved in favour of whichever test passes.

### Repair as a convex projection

The key observation is that **every static no-arbitrage condition is linear in
normalised call prices** `c = C/(DF·F)`:

```
bounds      max(1 − x, 0) ≤ c ≤ 1            (x = K/F)
vertical    −1 ≤ dc/dx ≤ 0
butterfly   d²c/dx² ≥ 0
calendar    c(k, T_{j+1}) ≥ c(k, T_j)
```

So the arbitrage-free set is a convex polytope and repair is a projection onto
it:

```
min_c  Σ ω_ij (c_ij − c_ij^obs)²    s.t.   A c ≤ b
```

a convex QP with a unique solution. That is a much stronger guarantee than an
iterative smoothing heuristic: the output is provably arbitrage-free and is the
*closest* such surface to the market. Three details make it usable:

* **Weights are 1/vega².** Since `d(vol) = d(c)/(φ(d₁)√T)`, this makes a
  price-space projection approximately a *vol-space* projection, so the repair
  minimises the quantity a trader actually reads.
* **Vega is floored at 2% of each slice's peak.** Raw 1/vega² weights span ~1e9
  across a slice, and that conditioning alone stalls the interior-point solver
  short of the optimum. Before the floor, projecting an *already arbitrage-free*
  surface moved it by 4.8 vp; after, by 0.010 vp. That no-op test is the sharpest
  correctness check available for the QP and is asserted in the test suite.
* **Verify on a finer grid, refine if needed.** The QP constrains its own nodes;
  between them the interpolant can still dip. Rather than guess a grid size,
  `repair_until_clean` solves, verifies at ≥2× resolution, and doubles the node
  count if verification fails. SPX needed 4 passes (61 → 481 nodes); BTC needed 1.

### Data quality vs arbitrage

A repair is meant to be a nudge. If a whole expiry must move by more than 2 vol
points *where it is quoted*, the input is not slightly arbitrageable — it is bad
data, and the right response is to drop the expiry rather than project it into
shape. Forcing it leaves the calendar constraint binding across a wide strike
range, which kinks the smile and defeats the repair. The pipeline flags such
slices explicitly. Verified: the guard fires on a synthetic expiry quoted 30%
too low, and stays silent on every real dataset.

---

## Interpolation

Two rules, chosen to *preserve* what the repair established:

* **In maturity: linear in total variance at fixed k.** A convex combination of
  two ordered values stays ordered, so calendar-arbitrage freedom extends from
  the pillars to everything between them for free. Interpolating *vol* instead
  does not have this property.
* **In moneyness: analytic SVI plus a smooth correction.** Storing the surface
  on a grid and interpolating it is the obvious design and it is wrong here —
  the repair grid has ~60 nodes across the whole surface while a short-dated
  expiry quotes 40 strikes inside a tenth of that span, so any grid interpolant
  is coarser than the data it represents. Instead each slice keeps its analytic
  SVI smile and the repair enters as an additive correction
  `w_j(k) = w_j^SVI(k) + δ_j(k)`. In the quoted region δ ≈ 0 and the surface *is*
  the analytic fit. This cut measured overshoot from 0.93 vp to 0.03 vp.

δ is interpolated with a **cubic spline, not PCHIP** — the opposite of the usual
advice, and for a specific reason. PCHIP is right for interpolating *data*
because it cannot overshoot. But δ is not data; it is a small smooth residual,
and what matters is that `w` stay twice differentiable, since the butterfly test
is a sign condition on `w″`. PCHIP is only C¹, so `w″` jumps at every knot and
the density picks up negative nicks: min g = −9.6e-2 with PCHIP versus +6.9e-3
with a spline, at *identical* overshoot. Not-a-knot end conditions, because a
*natural* spline forces `δ″ = 0` at the boundary — a real curvature constraint,
not a neutral one, which drove min g to −4.1e-2 at the grid edge.

The measured result on live SPX, worst over all expiries:

| interpolant | overshoot | turning points |
|---|---|---|
| **surface (SVI + repair)** | **0.006 vp** | **1** |
| PCHIP through raw quotes | 0.000 vp | 3 |
| natural cubic spline through raw quotes | 0.012 vp | 3 |

A smile should have exactly one turning point. Interpolating the raw quotes
exactly — by any method — reproduces the quote noise as spurious extrema (3 on
SPX, 7 on BTC). Fitting, then repairing, gives one. That is the case for fitting
over interpolating, measured rather than asserted.

---

## What the live data actually showed

* **Mid-quotes contain arbitrage.** 1,028 of 2,743 butterfly checks fail on raw
  SPX mid prices (37%), and 55 of 399 on BTC. Most are small and sit inside the
  bid/ask — not tradeable, but they still corrupt a least-squares fit, so the
  pipeline repairs them and flags the worst as outliers (34 on SPX, 10 on BTC).
* **Independent per-expiry fits create calendar arbitrage.** 36 violations on
  SPX, 15 on BTC, all in extrapolated wings — nothing couples the slices, so
  their tails cross. This is the specific failure the surface-level repair fixes.
* **Deribit's own ITM and OTM marks violate put-call parity** by enough to move
  implied vol by tens of vol points, which is a concrete reason to discard the
  ITM side rather than a theoretical one.

---

## Validation

94 tests (`pytest tests/ -q`, ~2.5 min). Notable ones assert properties, not
golden numbers:

* Black-76 round-trips to 1e-12; parity holds to 1e-11; arbitrage-violating
  quotes return `NaN`; ITM and OTM quotes invert identically.
* SABR's ATM limit matches its closed form; `z/x(z)` is continuous through the
  singularity; α-from-ATM round-trips over 81 parameter combinations; ρ and ν
  move skew and curvature monotonically; calibration recovers known parameters.
* SVI derivatives match finite differences; calibration recovers the generating
  parameters; SSVI is calendar-consistent by construction.
* A flat-vol slice yields the exact lognormal density; the repair is a **no-op
  on an already-feasible surface**; its output satisfies every constraint; the
  quote-level cleaner fixes butterfly but *not* calendar (the stages must stay
  separate); injected arbitrage is detected and removed.
* The assembled surface is arbitrage-free on a grid 10× finer than the one the
  QP solved on, its density is strictly positive and a martingale, and its
  interpolant does not overshoot.

---

## Limitations

* **Calendar time (ACT/365) throughout.** A business-time or event-weighted
  clock fits weekend and earnings effects better; that is a separate modelling
  choice and would change the shortest expiries most.
* **No dynamics.** This is a static surface. No local-vol (Dupire) extraction,
  no SABR-implied hedge ratios, no time-series of calibrated parameters.
* **Hagan's expansion is used as-is.** No arbitrage-free SABR (Hagan 2014 PDE)
  or normal-SABR variant; the known short-maturity wing breakdown is documented
  and worked around by fitting SABR on a ±2.5σ window rather than corrected.
* **The repair assumes small corrections.** A price-space projection is only a
  good vol-space projection when the required move is small; a grossly corrupted
  slice is flagged rather than repaired, by design.
* **Single snapshots.** No historical backtest of parameter stability or of
  whether the repaired surface prices out-of-sample quotes better.

---

## Layout

```
src/volsurface/
  black.py        Black-76 + implied-vol inversion (Halley / Brent)
  preprocess.py   parity forward & discount, filtering, weighting, slices
  sabr.py         Hagan 2002 expansion, α-from-ATM cubic, calibration
  svi.py          raw SVI, Zeliade quasi-explicit calibration, SSVI
  arbitrage.py    Durrleman g, density, price-convexity, calendar, audits
  repair.py       convex-QP projection, quote repair, refine-until-clean
  surface.py      assembled surface, interpolation, density, stability
  diagnostics.py  metrics tables and the acceptance-criteria scorecard
  plotting.py     nine diagnostic figures
  config.py       every threshold in one place
  data/           deribit.py · yahoo.py · synthetic.py
scripts/build_surface.py   the pipeline CLI
tests/                     94 tests
reports/                   generated reports, figures, surface CSVs
```

## References

- Hagan, Kumar, Lesniewski, Woodward (2002), *Managing Smile Risk*, Wilmott.
- Gatheral (2004), *A Parsimonious Arbitrage-Free Implied Volatility
  Parameterization*; Gatheral, *The Volatility Surface* (2006).
- Gatheral & Jacquier (2014), *Arbitrage-Free SVI Volatility Surfaces*,
  Quantitative Finance 14(1).
- Zeliade Systems (2009), *Quasi-Explicit Calibration of Gatheral's SVI Model*.
- Roger Lee (2004), *The Moment Formula for Implied Volatility at Extreme
  Strikes*.
- Durrleman (2010), *From Implied to Spot Volatilities*.
