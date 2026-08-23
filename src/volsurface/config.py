"""Pipeline configuration."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    """Quote-quality filters.

    The single biggest failure mode for a surface build is fitting the wings:
    illiquid far-OTM options are quoted at the minimum tick, so their implied
    vol is an artefact of the tick size, not a market view.  These thresholds
    exist to keep that noise out of the objective function.
    """
    min_bid: float = 0.0              # strictly-positive bid required
    max_rel_spread: float = 1.50      # (ask-bid)/mid ceiling
    max_vol_spread: float = 0.35      # bid/ask width expressed in vol points
    min_open_interest: float = 0.0
    require_two_sided: bool = True    # both bid and ask present
    max_abs_log_moneyness: float = 1.75
    max_std_moneyness: float = 5.0    # |k| / (atm_vol*sqrt(T)) ceiling
    min_T: float = 1.0 / 365.0        # drop same/next-day expiries
    max_T: float = 3.0
    min_quotes_per_slice: int = 8
    min_iv: float = 0.01
    max_iv: float = 5.00
    weight_power: float = 1.0         # 1 = inverse-sd, 2 = inverse-variance


@dataclass
class ForwardConfig:
    """Put-call-parity forward/discount extraction."""
    parity_band: float = 0.15         # |log(K/S)| band used for the regression
    min_pairs: int = 4
    df_floor_rate: float = 0.15       # implied |rate| must stay below this
    max_df: float = 1.005             # DF > 1 implies negative rates -- reject
    use_venue_forward: bool = False   # prefer the venue's own forward if given


@dataclass
class CalibConfig:
    beta: float = 1.0                 # SABR CEV exponent (see README on beta/rho)
    fit_beta: bool = False
    pin_atm: bool = True              # solve alpha from the ATM vol (cubic root)
    n_starts: int = 6                 # multi-start count for the local optimiser
    svi_outer_restarts: int = 8
    fit_zmax: float = 2.5             # calibrate on |k|/(atm_vol*sqrt(T)) <= this
    core_zmax: float = 2.0            # "liquid strikes" band used for headline RMSE


@dataclass
class RepairConfig:
    n_grid: int = 61                  # log-moneyness nodes in the repair QP
    grid_span_std: float = 3.5        # grid half-width in ATM standard deviations
    calendar: bool = True
    butterfly: bool = True
    vega_weighted: bool = True
    vega_floor_frac: float = 0.02     # floor vega at this fraction of the slice max
    smooth_lambda: float = 0.0        # optional curvature penalty on repaired prices
    suspect_vp: float = 0.02          # per-slice repair above this flags bad data
    taper_sd: float = 0.0             # >0 tapers support over this many ATM sd (0 = hard mask)
    max_iter: int = 3000
    max_passes: int = 5               # grid refinements allowed during verification


@dataclass
class Config:
    filters: FilterConfig = field(default_factory=FilterConfig)
    forward: ForwardConfig = field(default_factory=ForwardConfig)
    calib: CalibConfig = field(default_factory=CalibConfig)
    repair: RepairConfig = field(default_factory=RepairConfig)
    price_field: str = "mid"          # mid | mark
