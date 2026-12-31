#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ajisai.solint
=============
Data-driven solution intervals for phase self-calibration (pure numpy).

Integrations are identified from INTERVAL. For mixed integration times the candidate step follows the
integration timing. The held-out test can select nearest interpolation. Combined-spw tables use the
spectral-window labels written by gaincal.
What is measured, from the visibilities, the model and the weights only
(no gain solutions, no images):

* ``s``: noise scale per spw from adjacent integrations
  (:func:`noise_scale`);
* ``r_i``: solution-SNR rate per antenna, ``SNR_i(T) = r_i sqrt(T)``
  (:func:`snr_rates`);
* ``D_eff(tau)``: model-weighted lag structure function of the phase,
  unbiased by thermal noise in its numerator (:func:`lag_structure_function`);
* ``kappa``: interpolation geometry of the solutions
  (:func:`kappa_geometry`).

How a stage is decided (:func:`evaluate_stage`):

1. candidate solints: divisors of the median scan length in integrations,
   the scan and the execution block (:func:`candidate_solints`); for EBs of
   different integration times the step is their least common multiple
   (``integration_step``);
2. G1: predicted true SNR >= 5 per candidate and per antenna and solution
   (:func:`g1_gate`);
3. prediction of the residual phase variance ``V(T)`` on the candidate grid
   with the actual times and the interpolation weights
   (:func:`predict_residual_variance`);
4. G2: held-out coherence with an even/odd split of the integrations in
   each scan (band halves when scans have fewer than 4 integrations),
   antenna delete-one paired jackknife (:func:`holdout_coherence`);
   rule A (largest loss-table corrected improvement) and rule B (one candidate shorter
   than the held-out argmin), the longer when they disagree
   (:func:`choose_solint`); when ``2 D_eff(T_hat)`` from adjacent solutions
   exceeds 1 rad^2, nearest-interpolation variants of the evaluated
   intervals are compared with their linear twins on the same held-out rows,
   and the nearest one replaces the chosen interval's linear candidate only
   when it is better by more than 2 paired sigma (provisional; ``adjacent_solution_structure``; ``paired_coherence_difference``);
5. acceptance: corrected held-out improvement > 1 sigma (no floor for phase stages) with the
   conditional two-sided correction (:func:`acceptance`); stage 1 (one
   solution per EB) is skipped only when its corrected change is below
   -2 sigma.

Data model. Every quantity is computed from a per-row reduction of a
measurement set (one row = one baseline, integration and spw):
``y = sum w V M*`` and ``P = sum w |M|^2`` over the unflagged parallel-hand
correlations and channels (:class:`VisSummary`). A phase-only gain with
gaintype 'T' multiplies every channel and correlation of a row by the same
factor, so applying a solution to the reduced row is exact.

Time axis. The integrations are slots of width INTERVAL counted from the
start of each scan (:func:`geometry`), not the distinct TIME values: after
time averaging of data that lacked rows, the rows of one bin carry
different TIMEs (each the mean of the rows present). gaincal's intervals
are modelled from the actual row TIMEs on its grid from the first row of
the scan, fully flagged rows included, and a solution's time is the
weighted mean of its rows' times (:func:`solution_units`).

CASA is never imported here; ``ajisai.ms_utils.read_vis_summary`` fills a
:class:`VisSummary` from a measurement set.
"""
from __future__ import annotations

import math
from contextvars import ContextVar
from copy import copy
from functools import wraps
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import commonphase as _cp

# ============================================================================
# Rules (every number is pinned by tests/test_solint.py)
# ============================================================================

#: True SNR of the CASA loss table.
LOSS_TABLE_SNR = (2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0)
#: CASA gaincal phase-solution loss -ln C at that true SNR, where C is the
#: coherence of a baseline between two antennas of that SNR.
LOSS_TABLE_NEG_LN_C = (0.844, 0.400, 0.198, 0.0856, 0.0492, 0.0233, 0.0113, 0.0027)

#: G1:
#: predicted true SNR of a solution.
G1_SNR_MIN = 5.0
#: If stage 1 fails G1 per spw, repeat the same gate with the spws combined. All other rules stay the same.
STAGE1_SPW_FALLBACK_RULE = ("stage 1 per spw fails G1 (no one-solution-per-EB candidate reaches a predicted SNR of "
                            "5): G1 again with the spws combined; when it passes, stage 1 is solved combined "
                            "(polarisations by the stage-1 rule) with the same G2 rule, applied with spwmap and "
                            "linearPD")
#: gaincal minsnr: the floor on the SNR column (never 5).
GAINCAL_MINSNR = 3.0
#: Acceptance of a phase stage: corrected improvement > max(ACCEPT_SIGMA sigma, ACCEPT_FLOOR).
#: Phase stages have no floor: the reason for a floor (a tenth of the flux-ratio precision) concerns amplitude, and
#: a floor rejects held-out significant stages that remove small static per-antenna phase offsets (about 1 deg),
#: which otherwise keep the image noise well above thermal. A later stage whose sigma is not finite or not positive is
#: not accepted (stage 1 follows STAGE1_SKIP_SIGMA).
ACCEPT_SIGMA = 1.0
ACCEPT_FLOOR = 0.0
# The amplitude stage has no acceptance floor either: its rules are in ajisai.ampstage,
# where AMP_SCALE_FLOOR = 0.001 sets the floor for the flux network.
#: The no-op guard of a later phase stage: a held-out sigma below this is numerically
#: zero -- the candidate repeats the tables so far and the held-out difference is only the rounding left by the
#: loss correction -- so the stage is "no change, stop", not applied. In truth simulations 44-48 % of the no-gain
#: stages that passed 1 sigma were such stages, and the guard never stopped a stage that helped (31116 stages).
NOOP_SIGMA = 1e-10
#: Stage 1 (one solution per EB) is skipped only below -STAGE1_SKIP_SIGMA sigma.
STAGE1_SKIP_SIGMA = 2.0
#: At most this many phase stages, stage 1 included.
MAX_PHASE_STAGES = 3
#: After an accepted constants stage, the per-EB constants are re-solved against the
#: newest model again while G2 accepts (1 sigma, the no-op guard), at most this many times; not counted in
#: MAX_PHASE_STAGES. In truth simulations 1 sigma with a cap of 5 stopped within 0.5 % of the best excess in
#: 97-99 % of the cases, every miss on the side of stopping too early; n_opt <= N reached 99 % only at N = 5.
RESOLVE_MAX = 5
#: A window-resolved solve (per spw, per baseband) replaces the combined
#: solve of a stage only when its held-out coherence, corrected for the thermal loss of the half-data solve,
#: exceeds the combined one by more than max(SPW_MODE_SIGMA sigma, SPW_MODE_FLOOR) (paired jackknife)
SPW_MODE_SIGMA = 2.0
SPW_MODE_FLOOR = 0.001
SPW_MODES = ("spw", "bb", "all")
#: The lowest SNR of the measured loss tables. Below it the loss is an extrapolation.
LOSS_SNR_MIN = 2.0
#: A candidate cannot be scored when the extrapolated part of its half-data loss, the loss of the training solutions
#: below LOSS_SNR_MIN in excess of the loss at LOSS_SNR_MIN, moves its corrected -ln C by more than this
#: (a solution that passes G1 falls that low when one training set holds less than a sixth of its information).
LOSS_EXTRAPOLATED_MAX = 0.001


def spw_mode(x) -> str:
    """The solve grouping over spectral windows: "spw" (one solution per spw; the old ``combine_spw=False``),
    "all" (spws combined; ``combine_spw=True``) or "bb" (one solution per baseband)."""
    if x is None or x is False:
        return "spw"
    if x is True:
        return "all"
    x = str(x)
    if x not in SPW_MODES:
        raise ValueError(f"unknown spw mode {x!r}; one of {SPW_MODES}")
    return x
#: G2 uses band halves when available if the median scan has fewer than this many integrations.
BAND_SPLIT_BELOW_NINT = 4
#: Neighbouring divisor candidates further apart than this ratio get
#: non-divisor multiples in between.
CANDIDATE_MAX_RATIO = 2.0
#: Structure-function exponent range of the power-law fit (D(tau) = (tau/tau0)^beta).
BETA_RANGE = (0.1, 2.0)
#: A fitted structure function counts only when its amplitude exceeds this many sigma.
FIT_MIN_SIGNIFICANCE = 2.0
#: Integration times of the EBs of a run: two count as one value when they agree within
#: this fraction, and a common multiple must be an integer multiple of each within it.
IT_MATCH_RTOL = 0.01
#: The least common multiple of the integration times is the candidate step only up to
#: this many times the longest integration time.
IT_LCM_MAX_FACTOR = 4.0
#: Nearest-interpolation variants are evaluated in G2 when 2 D_eff(T_hat) from adjacent solutions,
#: noise removed, exceeds this (rad^2). The 1 rad boundary is provisional and untested.
NEAREST_TRIGGER_2D = 1.0
#: A nearest variant replaces the linear candidate of the same interval only when its
#: held-out coherence is higher by more than this many paired-jackknife sigma (one-sided; the interval itself is chosen from the linear candidates).
NEAREST_PAIRED_SIGMA = 2.0

# Sample limits for the discrete prediction (accuracy is set by the smoothness
# of D, not by the number of integrations).
_MAX_EVAL_TIMES = 600
_MAX_MEMBERS_PER_UNIT = 300
# The least common multiple is searched up to this many times the longest
# integration time (beyond IT_LCM_MAX_FACTOR only for the record).
_LCM_SEARCH_MAX = 100
# A paired held-out difference below this is rounding, not a win: a nearest
# variant whose solutions are all zero (re-solving a nested interval on top of
# the previous stage) gives the linear candidate's coherence to ~1e-16.
_PAIRED_NUMERICAL_TOL = 1e-9
# The median spacing of adjacent integration slots replaces the median
# INTERVAL as the integration time when the two agree to this fraction: they
# then differ only by the rounding of the time stamps, and the spacing is the
# grid the TIME values follow (unaveraged data keep the integration time of the distinct-time rule exactly).
_IT_SPACING_RTOL = 1e-3
# Two solution times nearer to a row than this (s) are a tie for nearest
# interpolation; ties go to the earlier solution, as CASA's applycal does.
_NEAREST_TIE_S = 1e-3


# ============================================================================
# Loss table and closed forms
# ============================================================================

def casa_loss(snr) -> np.ndarray:
    """CASA phase-solution loss ``L = -ln C`` of a baseline between two antennas of a true SNR.

    Used for gaincal solutions; the maximum-likelihood solver has its own
    table (:func:`phase_loss`).

    Log-log interpolation in the table; above SNR 20 the thermal limit
    ``L = 0.0027 (20/SNR)^2``; below SNR 2 the first segment is extended
    (the solution is noise: the loss grows steeply). ``SNR <= 0`` or NaN gives inf; an infinite SNR gives 0.
    """
    snr = np.asarray(snr, dtype=float)
    out = np.full(snr.shape, np.inf)
    xs = np.log(np.asarray(LOSS_TABLE_SNR))
    ys = np.log(np.asarray(LOSS_TABLE_NEG_LN_C))
    pos = snr > 0   # +inf stays in: the thermal limit of an infinite SNR is 0; NaN is False
    ls = np.log(np.where(pos, snr, 1.0))
    inside = pos & (snr >= LOSS_TABLE_SNR[0]) & (snr <= LOSS_TABLE_SNR[-1])
    out[inside] = np.exp(np.interp(ls[inside], xs, ys))
    high = pos & (snr > LOSS_TABLE_SNR[-1])
    out[high] = LOSS_TABLE_NEG_LN_C[-1] * (LOSS_TABLE_SNR[-1] / snr[high]) ** 2
    low = pos & (snr < LOSS_TABLE_SNR[0])
    slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
    out[low] = np.exp(ys[0] + slope * (ls[low] - xs[0]))
    return out


#: The loss table in use by the stage evaluation (thermal_rows, predict_residual_variance and through them
#: loss_correction and rule A): None = :func:`casa_loss`. The maximum-likelihood phase tables of
#: ``ajisai.mlphase`` bind ``mlphase.ml_loss`` for the stages they solve (see :func:`loss_table`).
_ACTIVE_LOSS: Optional[Callable[[Any], np.ndarray]] = None


def phase_loss(snr) -> np.ndarray:
    """The loss ``L = -ln C`` of the solver in use (:func:`casa_loss` unless :func:`loss_table` binds another)."""
    fn = _ACTIVE_LOSS
    return casa_loss(snr) if fn is None else fn(snr)


class loss_table:  # noqa: N801 - used as a context manager
    """``with loss_table(fn): ...`` evaluates the stage with the loss table ``fn`` (e.g. ``mlphase.ml_loss``) and
    restores the previous one on exit, also on an exception. ``fn=None`` is the CASA table."""

    def __init__(self, fn: Optional[Callable[[Any], np.ndarray]]):
        self.fn = fn
        self.prev: Optional[Callable[[Any], np.ndarray]] = None

    def __enter__(self) -> "loss_table":
        global _ACTIVE_LOSS
        self.prev = _ACTIVE_LOSS
        _ACTIVE_LOSS = self.fn
        return self

    def __exit__(self, *exc) -> bool:
        global _ACTIVE_LOSS
        _ACTIVE_LOSS = self.prev
        return False


def box_coefficient(beta: float) -> float:
    """``a`` of nearest (piecewise-constant) interpolation: ``1/((beta+1)(beta+2))``.

    The variance model is ``V = a (T/tau0)^beta + kappa/(r^2 T)``.
    """
    return 1.0 / ((beta + 1.0) * (beta + 2.0))


def atmospheric_coefficient(beta: float, interp: str = "linear", n_sub: int = 400,
                            n_eval: int = 201) -> float:
    """``a(beta, interp)``: residual atmospheric phase variance per ``(T/tau0)^beta``.

    For nearest interpolation, ``a = 1/((beta+1)(beta+2))``. Linear interpolation gives
    0.34-0.36, 0.77-0.80 and 0.89-0.92 times that value at beta = 5/3, 1 and 2/3, respectively.

    ``interp="nearest"``: the closed form. ``"linear"``: CASA's linear
    interpolation between the means of two neighbouring intervals of length
    T on a uniform interior grid, computed numerically with the variogram
    identity (``_interval_variance``), with ``D(tau) = |tau|^beta``.
    """
    if interp == "nearest":
        return box_coefficient(beta)
    if interp != "linear":
        raise ValueError(f"interp must be 'linear' or 'nearest'; got {interp!r}")
    x0 = -1.0 + (np.arange(n_sub) + 0.5) / n_sub
    x1 = (np.arange(n_sub) + 0.5) / n_sub
    t = -0.5 + (np.arange(n_eval) + 0.5) / n_eval
    f = t + 0.5

    def dfun(lag):
        return np.abs(lag) ** beta

    s00 = dfun(x0[:, None] - x0[None, :]).mean()
    s01 = dfun(x0[:, None] - x1[None, :]).mean()
    m0 = dfun(t[:, None] - x0[None, :]).mean(axis=1)
    m1 = dfun(t[:, None] - x1[None, :]).mean(axis=1)
    var = (1 - f) * m0 + f * m1 - 0.5 * ((1 - f) ** 2 * s00 + f ** 2 * s00
                                          + 2 * f * (1 - f) * s01)
    return float(var.mean())


#: kappa of linear interpolation on a uniform interior grid (mean of (1-f)^2 + f^2).
KAPPA_LINEAR_INTERIOR = 2.0 / 3.0


def residual_variance_closed(T, tau0: float, beta: float, r: float, a: float,
                             kappa: float = KAPPA_LINEAR_INTERIOR):
    """``V(T) = a (T/tau0)^beta + kappa/(r^2 T)`` (per antenna; baseline coherence exp(-V)).
    """
    T = np.asarray(T, dtype=float)
    return a * (T / tau0) ** beta + kappa / (r ** 2 * T)


def optimal_solint(tau0: float, beta: float, r: float, a: Optional[float] = None,
                   kappa: float = KAPPA_LINEAR_INTERIOR, interp: str = "linear") -> float:
    """``T* = [kappa tau0^beta / (a beta r^2)]^(1/(beta+1))``.

    At the optimum, ``V* = (1 + 1/beta) kappa / SNR(T*)^2``.
    """
    if a is None:
        a = atmospheric_coefficient(beta, interp)
    return float((kappa * tau0 ** beta / (a * beta * r ** 2)) ** (1.0 / (beta + 1.0)))


def variance_ratio(x, beta: float):
    """``V(x T*) / V* = (x^beta + beta/x) / (1 + beta)``.

    For ``beta`` from 1 to 5/3, 1.5 times the optimum raises the variance by 8-15 % and twice the optimum by 25-50 %.
    """
    x = np.asarray(x, dtype=float)
    return (x ** beta + beta / x) / (1.0 + beta)


# ============================================================================
# Reduced visibilities
# ============================================================================

@dataclass
class VisSummary:
    """Per-row reduction of one self-calibration state.

    Read DATA, MODEL_DATA, WEIGHT and FLAG once to compute
    ``z = sum w V M* / sum w |M|^2`` and ``P = sum w |M|^2``.

    One row = one cross-correlation baseline, integration and spw of the
    target field. ``y = sum w V M*`` and ``P = sum w |M|^2`` over the unflagged
    parallel-hand correlations and channels; ``y_half``/``P_half`` the same
    over the lower and upper half of each spw's channels (band split of G2).
    ``S = sum V`` over the same elements tracks the phase applied between
    two states of the same rows. ``phi0`` is the per-row phase that maps
    this state's data back to state 0 (``DATA_0 = DATA e^{i phi0}``), set by
    :meth:`track_phase`. One phase per row is exact while both parallel hands
    got the same corrections. ``S_hand``, ``y_hand`` and ``y_half_hand`` are
    the same sums for each parallel hand, read once a table per polarisation
    has been applied: each hand is then brought back by its own phase.

    Time axis (read by ``ajisai.ms_utils.read_vis_summary``): ``interval`` is the INTERVAL of
    each row (s), from which :func:`geometry` places the rows on integration
    slots; ``w`` the weight of the row in the predicted solution time (the
    WEIGHT, or WEIGHT_SPECTRUM, of the channels whose two parallel hands are
    unflagged, summed over both hands: gaintype 'T' drops a channel with
    either hand flagged; gaincal itself takes 1/SIGMA**2, see
    :func:`solution_units`); ``scan_bounds`` maps (observation, scan) to the
    first and last TIME of all rows of the scan, fully flagged rows
    included (gaincal's time grid starts at the first of them). Without
    them (summaries built directly, e.g. in tests) the distinct TIME values
    are the integrations, the solution times are unweighted and the grid
    starts at the first row of the summary.
    """
    time: np.ndarray
    obs: np.ndarray
    scan: np.ndarray
    spw: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    y: np.ndarray
    P: np.ndarray
    antenna_names: List[str]
    S: Optional[np.ndarray] = None
    uvdist_m: Optional[np.ndarray] = None
    y_half: Optional[np.ndarray] = None
    P_half: Optional[np.ndarray] = None
    phi0: Optional[np.ndarray] = None
    source: str = ""
    interval: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None
    scan_bounds: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None
    # the centre frequency of every spw (Hz) for the frequency scaling of a
    # combined-spw solve (applycal 'linearPD'), and the baseband of every spw (ALMA spw names "...#BB_k#...") for
    # per-baseband solves; both optional (summaries built in tests have neither)
    spw_freq_hz: Optional[Dict[int, float]] = None
    spw_baseband: Optional[Dict[int, int]] = None
    # the TOTAL_BANDWIDTH of every spw (Hz), the weights of the reference
    # frequency nu_ref of a combined-spw solve (:func:`bandwidth_weighted_frequency`); optional (None: equal weights)
    spw_bandwidth_hz: Optional[Dict[int, float]] = None
    # the FIELD_ID of every row (a mosaic's pointings), optional (None:
    # one field, or a summary built in a test). The solution units ignore it (the gains combine the fields); G1 is
    # also applied to every field's units (:func:`g1_per_field`)
    field: Optional[np.ndarray] = None
    # the sums per parallel hand, (2, rows) and for y_half_hand (2 band halves, 2, rows); optional, dropped by
    # track_phase, which keeps their sums on the scale of state 0 in _y0 and _y0_half
    S_hand: Optional[np.ndarray] = None
    y_hand: Optional[np.ndarray] = None
    y_half_hand: Optional[np.ndarray] = None
    _y0: Optional[np.ndarray] = None
    _y0_half: Optional[np.ndarray] = None

    def __post_init__(self):
        self.time = np.asarray(self.time, dtype=float)
        for name in ("obs", "scan", "spw", "a1", "a2"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        self.y = np.asarray(self.y, dtype=complex)
        self.P = np.asarray(self.P, dtype=float)
        n = self.time.size
        for name in ("obs", "scan", "spw", "a1", "a2", "y", "P"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"VisSummary.{name} must have shape ({n},)")
        for name in ("interval", "w"):
            if getattr(self, name) is not None:
                setattr(self, name, np.asarray(getattr(self, name), dtype=float))
                if getattr(self, name).shape != (n,):
                    raise ValueError(f"VisSummary.{name} must have shape ({n},)")
        if self.field is not None:
            self.field = np.asarray(self.field, dtype=np.int64)
            if self.field.shape != (n,):
                raise ValueError(f"VisSummary.field must have shape ({n},)")
        if self.scan_bounds is not None:
            self.scan_bounds = {(int(o), int(s)): (float(b[0]), float(b[1]))
                                for (o, s), b in self.scan_bounds.items()}
        if self.phi0 is None:
            self.phi0 = np.zeros(n)
        if self.spw_freq_hz is not None:
            self.spw_freq_hz = {int(k): float(v) for k, v in self.spw_freq_hz.items()}
        if self.spw_baseband is not None:
            self.spw_baseband = {int(k): (None if v is None else int(v)) for k, v in self.spw_baseband.items()}
        if self.spw_bandwidth_hz is not None:
            self.spw_bandwidth_hz = {int(k): float(v) for k, v in self.spw_bandwidth_hz.items()}

    def freq_factor(self, groups: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """``nu_s / nu_ref`` per row for a combined-spw solve, ``nu_ref`` the bandwidth-weighted mean centre
        frequency of the spws combined in the row's observation (``bandwidth_weighted_frequency``; equal
        weights without ``spw_bandwidth_hz``): all spws of the observation, or those of the row's group when
        ``groups`` (e.g. ``group_codes("bb")``) is given; None without spw frequencies.

        The same nu_ref that the core writes into the label spw
        of every combined-spw table (``label_reference_frequencies``), which applycal 'linearPD' scales from
        (CHAN_FREQ of the label spw in the table's SPECTRAL_WINDOW). The arithmetic mean of the spw centres
        generally differs from gaincal's value when the bandwidths differ. In G2's scaled solve the solved phase
        scales with nu_ref, so the applied phases usually depend on it only weakly. They can depend on it strongly
        when a phase is close to a wrap at +-pi, or when the residual phasors of the spws nearly cancel. G2 models an ideal scaled solve and does not see a wrong nu_ref in a table (gaincal solves unscaled
        and linearPD multiplies by nu_s / nu_ref).
        """
        if not self.spw_freq_hz or not self.n_rows:
            return None
        if any(int(s) not in self.spw_freq_hz for s in np.unique(self.spw)):
            return None
        nu = np.array([self.spw_freq_hz[int(x)] for x in self.spw])
        f = np.ones(self.n_rows)
        key = self.obs.astype(np.int64) * 100000 + (np.zeros(self.n_rows, np.int64) if groups is None
                                                    else np.asarray(groups, np.int64) - np.min(groups))
        for k in np.unique(key):
            sel = key == k
            ref = bandwidth_weighted_frequency(np.unique(self.spw[sel]), self.spw_freq_hz, self.spw_bandwidth_hz)
            f[sel] = nu[sel] / ref
        return f

    def baseband_known(self) -> bool:
        """Whether every spw with rows has a baseband and some observation holds more than one baseband."""
        if not self.spw_baseband or not self.n_rows:
            return False
        spws = [int(x) for x in np.unique(self.spw)]
        if any(self.spw_baseband.get(sp) is None for sp in spws):
            return False
        return any(len({self.spw_baseband[int(x)] for x in np.unique(self.spw[self.obs == o])}) > 1
                   for o in np.unique(self.obs))

    def group_codes(self, mode) -> np.ndarray:
        """The solve group of every row: its spw ("spw"), -1 ("all": spws combined) or
        ``observation * 10000 + baseband`` ("bb"; needs ``spw_baseband``)."""
        mode = spw_mode(mode)
        if mode == "all":
            return np.full(self.n_rows, -1, dtype=np.int64)
        if mode == "spw":
            return self.spw.copy()
        if not self.spw_baseband:
            raise ValueError("per-baseband solves need VisSummary.spw_baseband")
        bb = [self.spw_baseband.get(int(x)) for x in self.spw]
        if any(b is None for b in bb):
            raise ValueError("per-baseband solves need a baseband for every spw with rows")
        return self.obs.astype(np.int64) * 10000 + np.asarray(bb, dtype=np.int64)

    @property
    def n_rows(self) -> int:
        """Number of reduced rows (baseline x integration x spw)."""
        return int(self.time.size)

    @property
    def n_ant(self) -> int:
        """Number of antennas of the measurement set (``antenna_names``), with or without rows."""
        return len(self.antenna_names)

    def keys(self) -> Tuple[np.ndarray, ...]:
        """Row identity (observation, spw, antenna1, antenna2, time)."""
        return (self.obs, self.spw, self.a1, self.a2, self.time)

    def y0(self, half: Optional[int] = None) -> np.ndarray:
        """``sum w DATA_0 M*`` of this state's model: the data of state 0 against this model."""
        if self._y0 is not None:
            return self._y0 if half is None else self._y0_half[half]
        y = self.y if half is None else self.y_half[half]
        return y * np.exp(1j * self.phi0)

    def track_phase(self, state0: "VisSummary") -> None:
        """Find the phase that brings each row back to state 0, from the phase-tracking sums ``S`` of both states.

        The training half is used to re-solve the reference state from state 0,
        so every state's model must be compared with DATA_0.

        One phase per row (``phi0``) is exact for phase corrections that both parallel hands share. After a table per
        polarisation the hands differ, and one phase leaves an error that grows with their difference and with the
        noise of a row. With the sums per hand in both states (``S_hand``, ``y_hand``) each hand is brought back by its
        own phase before the hands are added, which is exact for a phase that is constant over the channels. A hand whose channels sum to exactly zero has no
        phase of its own and takes that of the row. The correction is taken as constant over the channels of a spw; the
        slope that 'linearPD' gives it is the bandwidth over the frequency times the phase.
        """
        if self.S is None or state0.S is None:
            raise ValueError("phase tracking needs the S sums of both states")
        if not all(np.array_equal(a, b) for a, b in zip(self.keys(), state0.keys())):
            raise ValueError("the rows of the two states differ; cannot track the applied phase")
        prod = state0.S * np.conj(self.S)
        self.phi0 = np.where(np.abs(prod) > 0, np.angle(prod), 0.0)
        if self.y_hand is None:
            return
        if self.S_hand is None or state0.S_hand is None:
            raise ValueError("phase tracking per hand needs the S sums per hand of both states")
        back = state0.S_hand * np.conj(self.S_hand)
        size = np.abs(back)
        back = np.where(size > 0, back / np.where(size > 0, size, 1.0), np.exp(1j * self.phi0))
        self._y0 = (self.y_hand * back).sum(axis=0)
        if self.y_half_hand is not None:
            self._y0_half = (self.y_half_hand * back[None]).sum(axis=1)
        self.S_hand = self.y_hand = self.y_half_hand = None

    #: Row arrays a later state may share with state 0 when they are bit-identical.
    SHARED_ROW_ARRAYS = ("time", "obs", "scan", "spw", "a1", "a2", "field", "interval", "uvdist_m", "w")

    def share_rows(self, state0: "VisSummary") -> List[str]:
        """Use state 0's arrays for the row arrays of this state that are bit-identical to them.

        A stage MS keeps the rows of the first one, so most row arrays repeat; sharing
        them saves memory and changes no value (no code writes into these arrays).
        Arrays that differ, such as the weights after a weight-changing stage, are kept.
        Returns the names shared.
        """
        shared = []
        for name in self.SHARED_ROW_ARRAYS:
            a, b = getattr(self, name), getattr(state0, name)
            if a is None or b is None or a is b:
                continue
            if a.dtype != b.dtype or a.shape != b.shape:
                continue
            if np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)):
                setattr(self, name, b)
                shared.append(name)
        return shared


#: casacore Stokes codes of the parallel hands (RR, LL, XX, YY): gaintype 'T' uses these.
PARALLEL_HANDS = (5, 8, 9, 12)
#: The cross hands (RL, LR, XY, YX): their source signal is not Stokes I, so no gain is solved on them.
CROSS_HANDS = (6, 7, 10, 11)


def solved_hands(corr_types) -> np.ndarray:
    """Which correlations a gain solve uses: the parallel hands, or all but the cross hands when there is none."""
    codes = np.asarray(corr_types, int).ravel()
    hands = np.isin(codes, PARALLEL_HANDS)
    return hands if hands.any() else ~np.isin(codes, CROSS_HANDS)


def _sum_per_hand(x: np.ndarray) -> np.ndarray:
    """(correlation, channel, row) summed over the channels: the first correlation and the others, (2, rows)."""
    return np.stack([x[:1].sum(axis=(0, 1)), x[1:].sum(axis=(0, 1))])


def reduce_visibilities(data, model, flag, weight, flag_row=None, corr_types=None,
                        halves: bool = False, per_hand: bool = False) -> Dict[str, np.ndarray]:
    """Per-row ``y = sum w V M*``, ``P = sum w |M|^2`` and ``S = sum V`` of one chunk.

    Compute ``z = sum w V M* / sum w |M|^2`` in one pass over DATA,
    MODEL_DATA, WEIGHT and FLAG.

    ``data``, ``model``, ``flag``: (npol, nchan, nrow) as casatools returns
    them; ``weight``: (npol, nrow) (WEIGHT) or (npol, nchan, nrow)
    (WEIGHT_SPECTRUM). Only the parallel hands (``corr_types`` in
    ``PARALLEL_HANDS``; all correlations when ``None``, and those that are
    not cross hands when there is no parallel hand) of unflagged, finite,
    positively weighted samples enter. ``halves=True`` adds the sums
    over the lower and upper half of the channels (``nchan >= 2``).
    ``per_hand=True`` adds ``S_hand``, ``y_hand`` (2, nrow) and, with
    ``halves``, ``y_half_hand`` (2, 2, nrow): the same sums for each parallel
    hand (zero for the second hand of data with one).

    ``W`` is the weight of the row in the predicted solution time: the weights of both
    parallel hands summed over the channels where both are valid (gaintype
    'T' drops a channel with either hand flagged; a channel flagged in half
    the band counts half), CASA 6.5.1 ``tests/test_casa_time_axis.py``; with
    one parallel hand, its weights.
    """
    # Peak memory: every temporary is released as soon as it is used and the
    # products are formed in place. The ufuncs, operand dtypes and summation
    # axes are those of the plain expressions, so the sums are bit-identical.
    data = np.asarray(data)
    model = np.asarray(model)
    flag = np.asarray(flag, dtype=bool)
    w = np.asarray(weight, dtype=float)
    del weight
    if w.ndim == 2:
        w = np.broadcast_to(w[:, None, :], data.shape)
    if corr_types is not None:
        sel = [int(i) for i in np.flatnonzero(solved_hands(corr_types))]
        # Always take the copy: its memory layout fixes the order of the sums over axes (0, 1).
        data, model, flag, w = data[sel], model[sel], flag[sel], w[sel]
    ok = ~flag & np.isfinite(data) & np.isfinite(w) & (w > 0)
    del flag
    if flag_row is not None:
        ok &= ~np.asarray(flag_row, dtype=bool)[None, None, :]
    v = np.where(ok, data, 0.0)
    S = v.sum(axis=(0, 1))
    S_hand = _sum_per_hand(v) if per_hand else None
    del v
    n_valid = ok.sum(axis=(0, 1))
    if data.shape[0] >= 2:
        both = ok[0] & ok[-1]
        wt = np.where(both, w[0] + w[-1], 0.0).sum(axis=0)
        del both
    else:
        wt = np.where(ok, w, 0.0).sum(axis=(0, 1))
    okm = ok & np.isfinite(model)
    del ok
    v = np.where(okm, data, 0.0)
    del data
    m = np.where(okm, model, 0.0)
    del model
    ww = np.where(okm, w, 0.0)
    del w, okm
    a2 = np.abs(m)
    a2 **= 2
    pw = ww * a2
    del a2
    prod = ww * v
    del ww, v
    if np.iscomplexobj(m) and not np.iscomplexobj(prod):       # real data against a complex model
        prod = prod.astype(np.result_type(prod, m))
    prod *= np.conj(m)
    del m
    out = {
        "y": prod.sum(axis=(0, 1)),
        "P": pw.sum(axis=(0, 1)),
        "S": S,
        "n_valid": n_valid,
        "W": wt,
    }
    nchan = prod.shape[1]
    if per_hand:
        out["S_hand"], out["y_hand"] = S_hand, _sum_per_hand(prod)
    if halves and nchan >= 2:
        h = nchan // 2
        if per_hand:
            out["y_half_hand"] = np.stack([_sum_per_hand(prod[:, :h]), _sum_per_hand(prod[:, h:])])
        out["y_half"] = np.stack([prod[:, :h].sum(axis=(0, 1)), prod[:, h:].sum(axis=(0, 1))])
        out["P_half"] = np.stack([pw[:, :h].sum(axis=(0, 1)), pw[:, h:].sum(axis=(0, 1))])
    return out


@dataclass
class _StageCalculations:
    """Results that depend on the current weights and model, unlike the row assignments."""
    state: VisSummary
    s_rows: np.ndarray
    times: Dict[int, list] = field(default_factory=dict)
    snr: Dict[int, np.ndarray] = field(default_factory=dict)
    data: Dict[Optional[int], Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    factors: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    blocks: Optional[Tuple[np.ndarray, int]] = None

    def band_data(self, half):
        if half not in self.data:
            self.data[half] = _data(self.state, half)
        return self.data[half]

    def frequency_factor(self, mode):
        if mode not in self.factors:
            self.factors[mode] = _scaled_apply(self.state, mode)
        return self.factors[mode]

    def unit_times(self, base, rows):
        # Geometry.cache owns one of_row array per assignment. There are at
        # most three masks per assignment (full data and the training halves).
        entries = self.times.setdefault(id(base[0]), [])
        for mask, times in entries:
            if mask is rows:
                return times
        times = _unit_times(self.state, base, rows)
        entries.append((rows, times))
        return times


def _stage_calculations(geom, vs):
    # Reference-chain solves can use this geometry with a different model.
    stage = getattr(geom, "_stage", None)
    return stage if stage is not None and stage.state is vs else None


@dataclass
class Geometry:
    """Time structure of the rows of a run (identical for every state).

    INTERVAL defines the integrations used to measure scan lengths and split scans into even and odd slots.

    ``it_step`` is the step of the candidate solints: ``it_ref`` unless the EBs have different integration times with a
    least common multiple (rule "lcm", ``integration_step``); then the
    scan lengths in steps (``scan_nstep``) build the candidate grid.

    ``k_in_scan`` is the row's integration slot counted from the start of
    its scan and ``slot_time`` the time of that slot (the median TIME of its
    rows); without INTERVAL (:class:`VisSummary`) the slots are the distinct
    TIME values. ``scan_origin``: gaincal's grid origin of
    every (observation, scan), its first row with fully flagged rows
    included. ``time_record``: how the integration times and slots were
    found (recorded by the caller).
    """
    int_time: Dict[int, float]          # integration time per observation (s)
    it_ref: float                       # median integration time of all rows (s)
    k_in_scan: np.ndarray               # the row's integration slot within its scan
    scan_nint: np.ndarray               # integrations (slots with rows) per scan, one entry per scan
    scan_nint_median: float
    n_scans: int
    max_scans_per_obs: int
    obs_span: Dict[int, float]          # first to last integration + one IT (s)
    utimes: Dict[int, np.ndarray]       # integration (slot) times per observation
    tgrid: np.ndarray                   # row -> index on the observation's IT grid
    cache: Dict[Any, Any] = field(default_factory=dict)   # row -> unit assignments
    it_step: float = 0.0                # step of the candidate solints (s)
    it_step_record: Dict[str, Any] = field(default_factory=dict)   # integration_step()
    scan_nstep: Optional[np.ndarray] = None   # scan lengths in steps (= scan_nint unless 'lcm')
    scan_nstep_median: float = 0.0
    scan_nstep_max: int = 0
    slot_time: Optional[np.ndarray] = None    # row -> time of its integration slot (s)
    scan_origin: Dict[Tuple[int, int], float] = field(default_factory=dict)
    time_record: Dict[str, Any] = field(default_factory=dict)
    slots_from_interval: Dict[int, bool] = field(default_factory=dict)   # per observation


def integration_step(int_times: Sequence[float], it_median: float, rtol: float = IT_MATCH_RTOL,
                     max_factor: float = IT_LCM_MAX_FACTOR) -> Dict[str, Any]:
    """Step of the candidate solints: the least common multiple of the integration times.

    For EBs with different integration times, use their least common multiple
    within 1 % so that solution intervals line up with integration boundaries
    in every EB. For example, 2.016 s and 6.048 s give a step of 6.048 s.
    If the multiple exceeds four times the longest integration time, use the
    median integration time of all rows and record a warning. Solution intervals
    are given in seconds as integer multiples of the time bin.

    ``int_times``: the integration time of each observation (s);
    ``it_median``: the median integration time of all rows (``it_ref``).
    Sorted times within ``rtol`` of the smallest of a group are one value
    (the group median). With one value the step is ``it_median`` (rule
    "single": nothing changes). Otherwise the least common multiple is the
    smallest ``L = m t_max`` (``m = 1, 2, ...``) with ``|L/(n t) - 1| <=
    rtol`` for an integer ``n`` and every value ``t``; it is the step when
    ``m <= max_factor`` (rule "lcm"); else the step is ``it_median`` (rule
    "median_fallback", with ``warning``). ``multiples``: ``n`` of each
    distinct value.
    """
    vals = sorted(float(t) for t in int_times if np.isfinite(t) and t > 0)
    groups: List[List[float]] = []
    for t in vals:
        if groups and t <= groups[-1][0] * (1.0 + rtol):
            groups[-1].append(t)
        else:
            groups.append([t])
    distinct = [float(np.median(g)) for g in groups]
    out: Dict[str, Any] = {"rule": "single", "step_s": float(it_median), "distinct_s": distinct,
                           "lcm_s": None, "multiples": None, "rtol": float(rtol),
                           "max_factor": float(max_factor), "warning": None}
    if len(distinct) <= 1:
        return out
    t_max = distinct[-1]
    found = None
    for m in range(1, _LCM_SEARCH_MAX + 1):
        L = m * t_max
        n = [max(int(round(L / t)), 1) for t in distinct]
        if all(abs(L / (k * t) - 1.0) <= rtol for k, t in zip(n, distinct)):
            found = (m, L, n)
            break
    if found is not None:
        out["lcm_s"] = float(found[1])
        out["multiples"] = [int(k) for k in found[2]]
    if found is not None and found[0] <= max_factor + 1e-9:
        out.update(rule="lcm", step_s=float(found[1]))
        return out
    lcm_txt = (f"their least common multiple is {found[1]:.6g} s" if found is not None else
               f"they have no common multiple up to {_LCM_SEARCH_MAX} x the longest")
    out["rule"] = "median_fallback"
    out["warning"] = (f"integration times {', '.join(f'{t:.6g}' for t in distinct)} s: {lcm_txt}, "
                      f"more than {max_factor:g} x the longest ({max_factor * t_max:.6g} s); the "
                      f"candidate solints step by the median integration time of all rows "
                      f"({it_median:.6g} s), so their intervals need not line up with the "
                      f"integrations of every EB")
    return out


def _group_median(values: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """Median of ``values`` in each group ``0 .. n_groups - 1`` (as ``np.median`` of each group)."""
    order = np.lexsort((values, groups))
    v = values[order]
    cnt = np.bincount(groups, minlength=n_groups)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    lo = start + (cnt - 1) // 2
    hi = start + cnt // 2
    return 0.5 * (v[lo] + v[hi])


def _median_interval(vs: VisSummary, sel: np.ndarray) -> Optional[float]:
    """Median INTERVAL (s) of the selected rows, or None without a positive INTERVAL."""
    if vs.interval is None:
        return None
    iv = vs.interval[sel]
    iv = iv[np.isfinite(iv) & (iv > 0)]
    return float(np.median(iv)) if iv.size else None


def geometry(vs: VisSummary) -> Geometry:
    """Integration time per observation, integration slots, scan positions and the even/odd parity.

    AJISAI identifies integrations from INTERVAL. Solution intervals are integer
    multiples of the time bin. When EBs have different integration times,
    ``integration_step`` sets the candidate spacing. A fallback to the median
    triggers a warning here.

    With INTERVAL (summaries read from an MS): the integration width of an
    observation is the median INTERVAL of its rows, and each row's slot in
    its scan is ``round((t - t0) / IT)`` with ``t0`` the scan's first row
    (fully flagged rows included) moved onto the slot grid by the median
    residual of the scan's rows. The even/odd split of G2 is the slot
    parity and the noise scale pairs adjacent slots. Distinct TIME values
    are not integrations: after time averaging of data that lacked rows,
    mstransform writes for each baseline the mean time of the rows present,
    so one bin carries several TIMEs (e.g. 11-12 per scan for 4 bins of 18 s
    with IT 6 s, which put 29.5 % of the rows on the wrong parity). The slot's time is the median TIME of its rows, and
    the integration time is the median spacing of adjacent slots when it
    agrees with the median INTERVAL to ``_IT_SPACING_RTOL`` (unaveraged
    data: exactly the previous value), else the median INTERVAL (one bin
    per scan; spacing distorted by partial bins). A spacing that differs from
    INTERVAL by more than ``IT_MATCH_RTOL`` is warned about.

    Without INTERVAL (summaries built directly): the distinct TIME values of
    a scan are its integrations and the integration time is the median of
    their differences (1 s with no two in a scan).
    """
    n = vs.n_rows
    int_time: Dict[int, float] = {}
    utimes: Dict[int, np.ndarray] = {}
    obs_span: Dict[int, float] = {}
    k_in_scan = np.zeros(n, dtype=np.int64)
    tgrid = np.zeros(n, dtype=np.int64)
    slot_time = np.array(vs.time, dtype=float)
    scan_origin: Dict[Tuple[int, int], float] = {}
    scan_nint: List[int] = []
    scan_obs: List[int] = []
    max_spo = 0
    per_obs_rec: Dict[str, Any] = {}
    time_warnings: List[str] = []
    by_slot: Dict[int, bool] = {}
    for o in np.unique(vs.obs):
        oi = int(o)
        sel_o = vs.obs == o
        it_iv = _median_interval(vs, sel_o)
        by_slot[oi] = it_iv is not None
        diffs = []
        n_distinct = 0
        slot0: List[Tuple[np.ndarray, float]] = []      # (rows, time of slot 0) per scan
        scans_o = np.unique(vs.scan[sel_o])
        max_spo = max(max_spo, int(scans_o.size))
        for sc in scans_o:
            idx = np.flatnonzero(sel_o & (vs.scan == sc))
            t = vs.time[idx]
            st = np.unique(t)
            n_distinct += int(st.size)
            first = float(st[0])
            if vs.scan_bounds is not None and (oi, int(sc)) in vs.scan_bounds:
                first = min(first, vs.scan_bounds[(oi, int(sc))][0])
            scan_origin[(oi, int(sc))] = first
            if it_iv is None:
                k = np.searchsorted(st, t)
                ks = np.arange(st.size)
                slots_t = st
                adjacent = np.ones(max(st.size - 1, 0), bool)
            else:
                k0 = np.rint((t - first) / it_iv)
                origin = first + float(np.median(t - first - k0 * it_iv))
                k = np.rint((t - origin) / it_iv).astype(np.int64)
                ks, kinv = np.unique(k, return_inverse=True)
                kinv = np.asarray(kinv).ravel()
                slots_t = _group_median(t, kinv, ks.size)
                slot_time[idx] = slots_t[kinv]
                adjacent = np.diff(ks) == 1
                slot0.append((idx, origin))
            k_in_scan[idx] = k
            scan_nint.append(int(ks.size))
            scan_obs.append(oi)
            if ks.size > 1:
                diffs.append(np.diff(slots_t)[adjacent])
        d = np.concatenate(diffs) if diffs else np.zeros(0)
        spacing = float(np.median(d)) if d.size else None
        if it_iv is None:
            it = spacing if spacing is not None else 1.0
            source = ("median spacing of the distinct times (no INTERVAL)" if spacing is not None
                      else "1 s (no INTERVAL and no two integrations in a scan)")
        elif spacing is not None and abs(spacing / it_iv - 1.0) <= _IT_SPACING_RTOL:
            it = spacing
            source = "median spacing of adjacent integration slots (agrees with INTERVAL)"
        else:
            it = it_iv
            source = "median INTERVAL"
            if spacing is not None and abs(spacing / it_iv - 1.0) > IT_MATCH_RTOL:
                time_warnings.append(
                    f"observation {oi}: the median spacing of adjacent integrations ({spacing:.6g} s) "
                    f"differs from the median INTERVAL ({it_iv:.6g} s) by more than "
                    f"{IT_MATCH_RTOL:.0%}; the integrations are placed with INTERVAL")
        int_time[oi] = it
        ut = np.unique(slot_time[sel_o])
        utimes[oi] = ut
        if it_iv is None:
            tgrid[sel_o] = np.floor((slot_time[sel_o] - ut[0]) / it + 0.5).astype(np.int64)
        else:
            # the scan's offset on the observation's grid plus the slot: two integrations of a
            # scan never share a cell, also when the scan starts a half-integer number of
            # integrations after the first (rint of each row's time put two in one cell)
            # Round half slots consistently across scans: ties to even
            # would merge starts at e.g. 1.5 and 2.5. Simultaneous spws
            # in different scans must still share their grid cell.
            for idx, origin in slot0:
                tgrid[idx] = math.floor((origin - ut[0]) / it + 0.5) + k_in_scan[idx]
            tgrid[sel_o] -= min(int(tgrid[sel_o].min()), 0)
        obs_span[oi] = float(ut[-1] - ut[0] + it)
        n_slots = int(sum(scan_nint[j] for j, x in enumerate(scan_obs) if x == oi))
        per_obs_rec[str(oi)] = {
            "int_time_s": it, "source": source, "interval_median_s": it_iv,
            "slot_spacing_median_s": spacing, "n_integrations": n_slots,
            "n_distinct_times": n_distinct,
        }
        if it_iv is not None and n_distinct > n_slots:
            per_obs_rec[str(oi)]["note"] = (
                f"{n_distinct} distinct TIME values on {n_slots} integrations: rows of one integration "
                f"carry different times (time-averaged data whose input lacked rows); gaincal bins "
                f"the rows by their own TIME")
    for msg in time_warnings:
        warnings.warn(f"[AJISAI] {msg}")
    time_record = {
        "rule": ("integrations from INTERVAL (slots of the median INTERVAL from the first row of each "
                 "scan, fully flagged rows included)" if vs.interval is not None
                 else "integrations are the distinct TIME values (no INTERVAL)"),
        "per_observation": per_obs_rec,
        "warnings": time_warnings,
    }
    all_it = np.array([int_time[int(o)] for o in vs.obs]) if vs.n_rows else np.ones(1)
    nint = np.asarray(scan_nint, dtype=np.int64)
    it_ref = float(np.median(all_it))
    nint_median = float(np.median(nint)) if nint.size else 0.0
    step = integration_step([int_time[o] for o in sorted(int_time)], it_ref)
    if step["rule"] == "lcm":
        # scan lengths in steps of the least common multiple (fractional for a
        # scan that does not hold a whole number of steps)
        nstep = nint * np.array([int_time[o] for o in scan_obs]) / step["step_s"]
        nstep_median = float(np.median(nstep))
        nstep_max = int(math.ceil(float(nstep.max()) - 1e-6))
    else:
        nstep = nint.astype(float)
        nstep_median = nint_median
        nstep_max = int(nint.max()) if nint.size else 0
    if step["warning"]:
        warnings.warn(f"[AJISAI] {step['warning']}")
    return Geometry(int_time=int_time, it_ref=it_ref, k_in_scan=k_in_scan,
                    scan_nint=nint, scan_nint_median=nint_median,
                    n_scans=int(nint.size), max_scans_per_obs=max_spo, obs_span=obs_span, utimes=utimes, tgrid=tgrid,
                    it_step=float(step["step_s"]), it_step_record=step, scan_nstep=nstep,
                    scan_nstep_median=nstep_median, scan_nstep_max=nstep_max,
                    slot_time=slot_time, scan_origin=scan_origin, time_record=time_record,
                    slots_from_interval=by_slot)


def _sort_order(vs: VisSummary) -> np.ndarray:
    return np.lexsort((vs.time, vs.a2, vs.a1, vs.spw, vs.obs))


_ORDER_BLOCK_ROWS = 1 << 16


def _measurement_order(vs: VisSummary, geom: Geometry) -> Union[slice, np.ndarray]:
    """Use a view for verified input order, otherwise return the stable permutation."""
    keys = vs.keys()
    slots = getattr(geom, "k_in_scan", None)
    if (getattr(slots, "shape", None) != (vs.n_rows,) or any(key.shape != (vs.n_rows,) for key in keys)
            or any(key.dtype.kind not in "iu" for key in keys[:-1]) or vs.time.dtype.kind != "f"):
        return _sort_order(vs)
    for start in range(0, vs.n_rows, _ORDER_BLOCK_ROWS):
        # Overlap by one row to compare the pair across a block boundary.
        block = slice(max(0, start - 1), start + _ORDER_BLOCK_ROWS)
        t = vs.time[block]
        if not np.isfinite(t).all():
            return _sort_order(vs)
        descending = t[1:] < t[:-1]
        # A more significant key overrides the lower keys unless it ties.
        for key in reversed(keys[:-1]):
            v = key[block]
            descending &= v[1:] == v[:-1]
            descending |= v[1:] < v[:-1]
        if descending.any():
            return _sort_order(vs)
    return slice(None)


# ============================================================================
# Measured quantities
# ============================================================================

def noise_scale(vs: VisSummary, geom: Geometry) -> Dict[int, Dict[str, Any]]:
    """Noise scale ``s`` per spw from adjacent integrations of the solve unit.

    The ratio for the summed solve unit includes channel-to-channel noise correlation.

    For each baseline and spw, consecutive integrations of a scan give
    ``d = z_{k+1} - z_k`` with ``z = y/P``. Its component parallel to the
    pair's mean ``y_k + y_{k+1}`` (whose noise is independent of the noise
    of ``d`` when both integrations have the same ``s``) carries the noise ``s (1/P_k + 1/P_{k+1})`` and only the
    second-order part of the signal-phase change between the two
    integrations. ``s`` is the mean ratio; ``s = 1`` means WEIGHT is right
    for the summed unit. Without any pair the spw gets ``s = 1``
    (``"method": "assumed (no adjacent integrations)"``).

    The recorded ``sigma`` (record only; no decision reads it) is measured from
    the scatter between chains: consecutive pairs of one baseline, spw and scan
    share an integration and are correlated, while different chains are
    independent, so ``sigma^2 = C/(C - 1) sum_c (S_c - s n_c)^2 / n^2`` over the
    C chains (S_c the sum of the chain's ratios, n_c its pairs). It needs no
    assumption on the SNR: the formula ``s sqrt(2/n)`` (kept as ``sigma_iid``)
    treats the pairs as independent and is about 0.82 times the true value for
    long scans at high SNR (sqrt(2) to sqrt(3) at low SNR; adjacent pairs share an integration). With fewer than 2 chains ``sigma`` is ``sigma_iid``.

    Adjacent integrations are adjacent slots of :func:`geometry`; without INTERVAL, rows less than
    1.5 integration times apart, as before.
    """
    return _noise_scale(vs, geom, _measurement_order(vs, geom))


def _noise_scale(vs: VisSummary, geom: Geometry, order) -> Dict[int, Dict[str, Any]]:
    t = vs.time[order]
    obs, spw = vs.obs[order], vs.spw[order]
    same = (obs[1:] == obs[:-1]) & (spw[1:] == spw[:-1])
    for col in (vs.a1, vs.a2, vs.scan):
        values = col[order]
        same &= values[1:] == values[:-1]
    o2 = obs[1:]
    n_lut = int(vs.obs.max()) + 1 if vs.n_rows else 1
    it_lut = np.ones(n_lut)
    slot_lut = np.zeros(n_lut, dtype=bool)
    for o, v in geom.int_time.items():
        it_lut[int(o)] = v
        slot_lut[int(o)] = bool(geom.slots_from_interval.get(int(o), False))
    it = it_lut[o2]
    dt = np.diff(t)
    adjacent = same & np.where(slot_lut[o2], np.diff(geom.k_in_scan[order]) == 1,
                               (dt < 1.5 * it) & (dt > 0))
    del dt, it, values
    P = vs.P[order]
    y = vs.y[order]
    ok = adjacent & (P[1:] > 0) & (P[:-1] > 0)
    i0 = np.flatnonzero(ok)
    i1 = i0 + 1
    z0 = y[i0] / P[i0]
    z1 = y[i1] / P[i1]
    theta = np.angle(y[i0] + y[i1])
    par = np.real((z1 - z0) * np.exp(-1j * theta))
    ratio = par ** 2 / (1.0 / P[i0] + 1.0 / P[i1])
    spw_pair = spw[i0]
    # a chain: consecutive pairs sharing an integration (pair j + 1 starts where pair j ends)
    chain = np.cumsum(np.r_[True, np.diff(i0) != 1]) if i0.size else np.zeros(0, np.int64)
    out: Dict[int, Dict[str, Any]] = {}
    for sp in np.unique(vs.spw):
        sel = spw_pair == sp
        n = int(sel.sum())
        if n > 0:
            ratios = ratio[sel]
            s = float(ratios.mean())
            sig_iid = s * math.sqrt(2.0 / n)
            sig, n_ch = chain_block_sigma(ratios, chain[sel])
            out[int(sp)] = {"s": s, "sigma": sig if sig is not None else sig_iid, "sigma_iid": sig_iid,
                            "n_chains": n_ch, "n_pairs": n,
                            "sigma_method": ("chain blocks" if sig is not None
                                             else "iid pairs (fewer than 2 chains)"),
                            "method": "adjacent integrations, component parallel to the pair mean"}
        else:
            out[int(sp)] = {"s": 1.0, "sigma": None, "n_pairs": 0,
                            "method": "assumed (no adjacent integrations)"}
    return out


def chain_block_sigma(values: np.ndarray, chain: np.ndarray) -> Tuple[Optional[float], int]:
    """The standard error of the mean of ``values`` whose members are correlated within a chain and independent
    between chains: ``sqrt(C/(C - 1) sum_c (S_c - m n_c)^2) / n`` (S_c the chain sums, n_c their sizes, m the mean,
    C the chains). Returns (sigma or None with fewer than 2 chains, C). Pure ."""
    v = np.asarray(values, float)
    ch = np.asarray(chain)
    if v.size == 0:
        return None, 0
    _, inv = np.unique(ch, return_inverse=True)
    C = int(inv.max()) + 1
    if C < 2:
        return None, C
    S = np.bincount(inv, v, C)
    n_c = np.bincount(inv, minlength=C).astype(float)
    m = float(v.mean())
    var = C / (C - 1.0) * float(np.sum((S - m * n_c) ** 2)) / float(v.size) ** 2
    return math.sqrt(max(var, 0.0)), C


def _s_rows(vs: VisSummary, s_map: Dict[int, Dict[str, Any]]) -> np.ndarray:
    if not vs.n_rows:
        return np.zeros(0)
    lut = np.ones(int(vs.spw.max()) + 1)
    for k, v in s_map.items():
        if 0 <= int(k) < lut.size:
            lut[int(k)] = float(v["s"])
    return lut[vs.spw]


def row_values(values):
    """Unrounded real values in ANTENNA order, with null for missing measurements."""
    return [float(v) if np.isfinite(v) else None for v in values]


def gaincal_refant(name, refant_id, names):
    """Keep the exact unique name. Select a repeated name by ANTENNA row."""
    if refant_id is None and not name:
        return ""
    if refant_id is None or not 0 <= refant_id < len(names) or names[refant_id] != name:
        raise ValueError("gaincal reference differs from the selected ANTENNA row")
    return str(refant_id) if list(names).count(name) > 1 else str(name)


def casa_references(tb, names, requested, flags=None, *, calmode="p", applied=None):
    """Count valid gaincal rows before any gate or replacement of the phases.

    Use the table's solve mode and, for an ap skeleton, the recorded
    correction. Require phase references unless the solution is amplitude only.
    """
    import warnings
    from collections import Counter

    counts = [0] * len(names)
    result = dict(requested_id=requested, counts_by_id=counts, unrecorded_count=0, fallbacks=[])
    if not tb.nrows():
        return result
    if flags is None:
        flags = tb.getcol("FLAG")
    good = ~np.asarray(flags, bool).reshape(-1, tb.nrows()).all(axis=0)
    if not good.any():
        return result
    refs = np.asarray(tb.getcol("ANTENNA2"))
    if calmode == "a" or (calmode == "ap" and applied == "amplitude only"):
        result["unrecorded_count"] = int(np.count_nonzero(good & (refs == -1)))
        good &= refs != -1
        if not good.any():
            return result
    actual = refs[good]
    if actual.min() < 0 or actual.max() >= len(names):
        raise ValueError("invalid gaincal ANTENNA2 on a valid solution")
    counts[:] = np.bincount(actual, minlength=len(names)).tolist()
    if requested is None or np.all(actual == requested):
        return result
    obs, spw, times = (np.asarray(tb.getcol(c))[good] for c in
                       ("OBSERVATION_ID", "SPECTRAL_WINDOW_ID", "TIME"))
    changed = Counter((int(o), int(s), float(t), int(a)) for o, s, t, a in zip(obs, spw, times, actual)
                      if a != requested)
    for (o, sp, t, row), count in sorted(changed.items()):
        result["fallbacks"].append(dict(observation=o, spw=sp, time=t, refant_id=row, count=count,
                                        same_name=names[row] == names[requested], reason="CASA substitution"))
    if any(x["same_name"] for x in result["fallbacks"]):
        warnings.warn(f"CASA used another ANTENNA row with the same name as row {requested}. "
                      "See casa_references for the affected intervals.")
    return result


def snr_rates(vs: VisSummary, s_map: Dict[int, Dict[str, Any]], geom: Geometry,
              combine_spw: bool = False) -> Dict[str, Any]:
    """Solution-SNR rate ``r_i`` per antenna, ``SNR_i(T) = r_i sqrt(T)``.

    The rate satisfies ``r_i^2 = sum_j sum w |M_ij|^2 / (s dt_int)``.

    ``r_i^2`` = information ``sum P/s`` of antenna i's rows divided by the
    time it has data (for the rate over all spws: the union of the times of the spws, so spws observed at the
    same time count once and spws observed at different times add). With ``combine_spw=False`` (one solution per spw) the
    rate of the solve unit is per spw; the record gives both.
    """
    return _snr_rates(vs, _s_rows(vs, s_map), geom, combine_spw, np.unique(vs.spw), _grid_sizes(vs, geom))


def _grid_sizes(vs, geom):
    """The observation grids used for both integration-time coverage and FFT lengths."""
    return {int(o): int(geom.tgrid[vs.obs == o].max()) + 1 for o in np.unique(vs.obs)}


def _snr_rates(vs, s_rows, geom, combine_spw, spws, grid_sizes):
    info = vs.P / s_rows
    n_ant = vs.n_ant
    mode = spw_mode(combine_spw)
    groups = vs.group_codes("bb") if mode == "bb" else vs.spw
    gids = [int(g) for g in (np.unique(groups) if mode == "bb" else spws)]
    r_spw = np.full((len(gids), n_ant), np.nan)
    tot_info = np.zeros(n_ant)
    # the antenna's time with data in any spw: the union of the (observation, grid cell) slots over all groups
    # (spws observed at the same time count once, spws at different times add)
    union_cells = {o: np.zeros((n_ant, size), bool) for o, size in grid_sizes.items()}
    for k, sp in enumerate(gids):
        sel = groups == sp
        weights = info[sel]
        inf_a = np.bincount(vs.a1[sel], weights, n_ant) + np.bincount(vs.a2[sel], weights, n_ant)
        tm = np.zeros(n_ant)
        for o in np.unique(vs.obs[sel]):
            so_ = sel & (vs.obs == o)
            g = geom.tgrid[so_]
            present = np.zeros((n_ant, union_cells[int(o)].shape[1]), bool)
            present[vs.a1[so_], g] = True
            present[vs.a2[so_], g] = True
            tm += present.sum(axis=1) * geom.int_time[int(o)]
            union_cells[int(o)] |= present
        with np.errstate(invalid="ignore", divide="ignore"):
            r_spw[k] = np.where(tm > 0, np.sqrt(inf_a / np.where(tm > 0, tm, 1.0)), np.nan)
        tot_info += inf_a
    tot_time = np.zeros(n_ant)
    for o, cells in union_cells.items():
        tot_time += cells.sum(axis=1) * geom.int_time[o]
    with np.errstate(invalid="ignore", divide="ignore"):
        r_all = np.where(tot_time > 0, np.sqrt(tot_info / np.where(tot_time > 0, tot_time, 1.0)),
                         np.nan)
    if mode == "all" or len(gids) == 1:
        unit = r_all
        empty = int((~np.isfinite(r_all)).sum())
    else:
        # the median over the solve units, only for antennas with a rate in at least one of them: an antenna with
        # no data in any unit stays NaN without numpy's All-NaN warning, and is counted
        has = np.isfinite(r_spw).any(axis=0)
        unit = np.full(n_ant, np.nan)
        if has.any():
            unit[has] = np.nanmedian(r_spw[:, has], axis=0)
        empty = int((~has).sum())
    good = np.isfinite(unit)
    return {
        "antennas_without_rate": empty,
        "per_antenna": {vs.antenna_names[a]: float(r_all[a]) for a in range(n_ant)
                        if np.isfinite(r_all[a])},
        "per_spw_median": {int(sp): float(np.nanmedian(r_spw[k])) for k, sp in enumerate(gids)
                           if np.isfinite(r_spw[k]).any()},
        "solve_unit": ("all spws" if mode == "all" or len(spws) == 1 else
                       ("one baseband" if mode == "bb" else "one spw")),
        "unit_per_antenna": unit,
        "per_antenna_id": row_values(r_all),
        "unit_per_antenna_id": row_values(unit),
        "median": float(np.median(unit[good])) if good.any() else float("nan"),
        "p10": float(np.percentile(unit[good], 10)) if good.any() else float("nan"),
    }


def _lag_bins(it_ref: float, max_lag_s: float) -> np.ndarray:
    """Lag-bin edges (s): single lags 1..8 IT, then x1.25 (geometric).

    The bins use the median integration time ``it_ref``, not the candidate
    step ``it_step``, because D is measured at the lags of each EB's own
    integration grid, and edges at multiples of a least common multiple would
    drop more of the short lags of the EBs with the shorter integration time
    (lags below ``it_ref/2`` are not binned).
    """
    edges = [(m + 0.5) * it_ref for m in range(0, 9)]
    while edges[-1] < max_lag_s + it_ref:
        edges.append(edges[-1] * 1.25)
    return np.asarray(edges)


def lag_structure_function(vs: VisSummary, s_map: Dict[int, Dict[str, Any]], geom: Geometry,
                           batch: int = 256) -> Dict[str, Any]:
    """``D_eff(tau) = -ln C(tau)`` from the model-weighted lag correlation.

    The correlation is ``C(tau) = sum w Re[z(t+tau) z*(t)] / sum w B`` with ``w = sqrt(P_t P_{t+tau})`` and ``B``
    the mean of ``|z|^2 - 2s/P`` over the two times. ``D_eff`` is NaN where the correlation is not positive.
    In one example the estimate agreed with the flux-weighted pair structure function within 0.018.

    Pairs of integrations of the same baseline and spw in one observation,
    enter; the numerator is a product of
    noises at different times (unbiased), the denominator subtracts the noise
    power ``2s/P`` (needs ``s``). Computed with FFTs on the integration grid
    of each observation; lags are binned (single lags up to 8 IT, then
    geometric). The uncertainty is an antenna delete-one jackknife.
    """
    order = _measurement_order(vs, geom)
    return _lag_structure_function(vs, _s_rows(vs, s_map), geom, order, batch)


def _lag_structure_function(vs: VisSummary, s_rows: np.ndarray, geom: Geometry,
                            order, batch: int = 256, *, grid_sizes=None) -> Dict[str, Any]:
    n_ant = vs.n_ant
    max_span = max(geom.obs_span.values()) if geom.obs_span else geom.it_ref
    edges = _lag_bins(geom.it_ref, max_span)
    nb = edges.size - 1
    num_ant = np.zeros((n_ant, nb))
    den_ant = np.zeros((n_ant, nb))
    num = np.zeros(nb)
    den = np.zeros(nb)
    tau_w = np.zeros(nb)
    npairs = np.zeros(nb)
    # Observation is the primary key of the verified order. Its rows form
    # one interval, so no full-array mask is needed for each observation.
    obs = vs.obs[order]
    for o in (np.unique(obs) if grid_sizes is None else grid_sizes):
        lo = np.searchsorted(obs, o)
        hi = np.searchsorted(obs, o, side="right")
        sel = np.arange(lo, hi) if isinstance(order, slice) else order[lo:hi]
        if sel.size == 0:
            continue
        it = geom.int_time[int(o)]
        G = int(geom.tgrid[sel].max()) + 1 if grid_sizes is None else grid_sizes[o]
        if G < 2:
            continue
        nfft = 1 << int(math.ceil(math.log2(2 * G)))
        lag_s = np.arange(1, G) * it
        bin_of_lag = np.searchsorted(edges, lag_s) - 1
        valid_lag = (bin_of_lag >= 0) & (bin_of_lag < nb)
        onehot = np.zeros((G - 1, nb))
        onehot[np.flatnonzero(valid_lag), bin_of_lag[valid_lag]] = 1.0
        key = np.stack([vs.spw[sel], vs.a1[sel], vs.a2[sel]])
        change = np.flatnonzero(np.any(key[:, 1:] != key[:, :-1], axis=0)) + 1
        starts = np.concatenate([[0], change])
        stops = np.concatenate([change, [sel.size]])
        for b0 in range(0, starts.size, batch):
            st = starts[b0:b0 + batch]
            sp = stops[b0:b0 + batch]
            ns = st.size
            U = np.zeros((ns, nfft), dtype=complex)
            A = np.zeros((ns, nfft))
            B = np.zeros((ns, nfft))
            ant1 = np.empty(ns, dtype=np.int64)
            ant2 = np.empty(ns, dtype=np.int64)
            rows = sel[st[0]:sp[-1]]
            ser = np.repeat(np.arange(ns), sp - st)
            okp = vs.P[rows] > 0
            rows, ser = rows[okp], ser[okp]
            g = geom.tgrid[rows]
            sq = np.sqrt(vs.P[rows])
            u = vs.y[rows] / sq
            U[ser, g] = u
            A[ser, g] = (np.abs(u) ** 2 - 2.0 * s_rows[rows]) / sq
            B[ser, g] = sq
            ant1[:] = vs.a1[sel[st]]
            ant2[:] = vs.a2[sel[st]]
            FU = np.fft.fft(U, axis=1)
            nu = np.fft.ifft(np.abs(FU) ** 2, axis=1).real[:, 1:G]
            FA = np.fft.rfft(A, axis=1)
            FB = np.fft.rfft(B, axis=1)
            dn = 0.5 * (np.fft.irfft(np.conj(FA) * FB, n=nfft, axis=1)[:, 1:G]
                        + np.fft.irfft(np.conj(FB) * FA, n=nfft, axis=1)[:, 1:G])
            cnt = np.fft.irfft(np.abs(np.fft.rfft((B > 0).astype(float), axis=1)) ** 2,
                               n=nfft, axis=1)[:, 1:G]
            for arr, tot, per in ((nu, num, num_ant), (dn, den, den_ant)):
                binned = arr @ onehot
                tot += binned.sum(axis=0)
                np.add.at(per, ant1, binned)
                np.add.at(per, ant2, binned)
            tau_w += (dn.sum(axis=0) * lag_s) @ onehot
            npairs += np.rint(cnt.sum(axis=0)) @ onehot
    present = np.flatnonzero((np.bincount(vs.a1, vs.P, n_ant)
                              + np.bincount(vs.a2, vs.P, n_ant)) > 0)
    keep = (den > 0) & (npairs > 0)
    tau = np.where(keep, tau_w / np.where(den > 0, den, 1.0), 0.5 * (edges[:-1] + edges[1:]))
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.where(keep, num / np.where(den > 0, den, 1.0), np.nan)
        n = present.size
        if n > 1:
            Cj = (num[None, :] - num_ant[present]) / (den[None, :] - den_ant[present])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sigC = np.sqrt((n - 1) / n * np.nansum((Cj - np.nanmean(Cj, axis=0)) ** 2,
                                                       axis=0))
        else:
            sigC = np.full(nb, np.nan)
        D = np.where(C > 0, -np.log(np.where(C > 0, C, 1.0)), np.nan)
        sigD = np.where(C > 0, sigC / np.where(C > 0, C, 1.0), np.nan)
    keep &= np.isfinite(C)
    return {
        "tau_s": tau[keep].tolist(),
        "C": C[keep].tolist(),
        "D": D[keep].tolist(),
        "sigma_D": sigD[keep].tolist(),
        "n_pairs": npairs[keep].astype(int).tolist(),
        "estimator": ("C(tau) = sum sqrt(P_t P_t+tau) Re[z(t+tau) z*(t)] / "
                      "sum sqrt(P_t P_t+tau) (|z|^2 - 2s/P); D_eff = -ln C; "
                      "sigma from an antenna delete-one jackknife"),
    }


def fit_structure_function(tau, D, sigma_D) -> Dict[str, Any]:
    """Power-law fit ``D_eff(tau) = (tau/tau0)^beta``.

    The fit can reach the upper limit beta = 2. Some data have no measurable structure.

    Weighted least squares in D (all lags with a finite D and a finite positive sigma), amplitude
    linear for each beta on a grid over ``BETA_RANGE``. Without at least
    two lags or with an amplitude below ``FIT_MIN_SIGNIFICANCE`` sigma
    the structure is "not significant" and the atmospheric term is zero.
    """
    tau = np.asarray(tau, dtype=float)
    D = np.asarray(D, dtype=float)
    sg = np.asarray(sigma_D, dtype=float)
    ok = np.isfinite(tau) & np.isfinite(D) & np.isfinite(sg) & (sg > 0) & (tau > 0)
    if ok.sum() < 2:
        return {"significant": False, "tau0_s": None, "beta": None, "amplitude": 0.0,
                "reason": "fewer than two lags with a measured D_eff"}
    tau, D, sg = tau[ok], D[ok], sg[ok]
    best = None
    for beta in np.arange(BETA_RANGE[0], BETA_RANGE[1] + 1e-9, 0.01):
        x = tau ** beta
        wx = x / sg ** 2
        amp = float(np.sum(wx * D) / np.sum(wx * x))
        chi2 = float(np.sum(((D - amp * x) / sg) ** 2))
        sig_amp = 1.0 / math.sqrt(float(np.sum(x * x / sg ** 2)))
        if best is None or chi2 < best[0]:
            best = (chi2, float(beta), amp, sig_amp)
    chi2, beta, amp, sig_amp = best
    significant = amp > FIT_MIN_SIGNIFICANCE * sig_amp
    out = {"significant": bool(significant), "beta": beta, "amplitude": amp,
           "amplitude_sigma": sig_amp, "chi2": chi2, "n_lags": int(tau.size),
           "tau0_s": float(amp ** (-1.0 / beta)) if amp > 0 else None,
           "beta_at_limit": bool(beta <= BETA_RANGE[0] + 1e-9 or beta >= BETA_RANGE[1] - 1e-9)}
    out["reason"] = ("power law fitted" if significant else
                     f"amplitude {amp:.3g} <= {FIT_MIN_SIGNIFICANCE:g} sigma ({sig_amp:.3g}): no "
                     f"significant phase structure; the atmospheric term is zero")
    return out


def structure_model(fit: Dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    """``D(tau)`` of a fit (zero when the fit is not significant)."""
    if not fit.get("significant"):
        return lambda lag: np.zeros_like(np.asarray(lag, dtype=float))
    amp = float(fit["amplitude"])
    beta = float(fit["beta"])
    return lambda lag: amp * np.abs(np.asarray(lag, dtype=float)) ** beta


# ============================================================================
# Candidates and solution units
# ============================================================================

def gaincal_solint_string(n_int: int, it: float, scan_nint_max: int) -> str:
    """gaincal ``solint`` that makes chunks of exactly ``n_int`` integrations.

    Solution intervals are integer multiples of the time bin, expressed in seconds.
    gaincal bins the data of a scan on a fixed time grid from its
    first integration, ``floor((t - t_first)/solint)`` (CASA 6.5.1 and 6.5.6,
    checked with ``tests/test_casa_solint.py``). ``solint = n IT - delta``
    with ``delta = IT/(4M)`` (``M`` chunks in the longest scan) keeps every
    grid edge at least ``delta`` before the integration that opens a chunk and
    ``3 IT/4`` after the one before it, so timestamp jitter cannot move an
    integration across an edge; ``n = 1`` is ``'int'``.

    ``n_int``: integrations per solution; ``it``: the integration time (s);
    ``scan_nint_max``: integrations in the longest scan. Returns the solint
    string (e.g. ``'17.9375s'``) or ``'int'``.
    """
    n = int(n_int)
    if n <= 1:
        return "int"
    m = max(1, int(math.ceil(max(int(scan_nint_max), n) / n)))
    return f"{n * it - it / (4.0 * m):.4f}s"


def gaincal_solint_string_mixed(n_step: int, step: float, int_times: Sequence[float],
                                scan_nstep_max: int) -> str:
    """gaincal ``solint`` of ``n_step`` steps when the EBs have different integration times.

    Intervals must line up with integration boundaries in every EB.
    One solint (s) serves every EB of the
    concatenated MS: EB ``i`` (integration time ``t_i``) must get chunks of
    exactly ``n_i = n_step step / t_i`` integrations, which holds for any
    solint in ``(n_i t_i - t_i/M, n_i t_i]`` (``M`` chunks in the longest
    scan). The value is a quarter of the common window below its top, which
    is :func:`gaincal_solint_string` (``n IT - IT/(4M)``) for a single
    integration time; it is never ``'int'``. If times that match the step
    only within the 1 % tolerance leave no common window, the window of the
    shortest ``n_i t_i`` is used and :func:`solution_units` models the
    chunks gaincal actually makes.
    """
    ts = sorted(set(float(t) for t in int_times))
    n = max(int(n_step), 1)
    m = max(1, int(math.ceil(max(int(scan_nstep_max), n) / n)))
    per = [(max(int(round(n * step / t)), 1), t) for t in ts]
    hi = min(k * t for k, t in per)
    lo = max(k * t - t / m for k, t in per)
    width = hi - lo if hi > lo else ts[0] / m
    return f"{hi - width / 4.0:.4f}s"


def _n_int_by_it(n_step: int, step: float, int_times: Sequence[float]) -> Dict[str, int]:
    """Integrations per solution of ``n_step`` steps for each integration time (keys: s, 4 digits)."""
    return {f"{t:.4g}": max(int(round(n_step * step / t)), 1)
            for t in sorted(set(float(x) for x in int_times))}


def candidate_solints(scan_nint_median: float, it_ref: float, scans_per_obs: int = 2,
                      eb_span_s: Optional[float] = None,
                      scan_nint_max: Optional[int] = None,
                      int_times: Optional[Sequence[float]] = None) -> List[Dict[str, Any]]:
    """Candidate solution intervals, shortest first.

    Use divisors of the median scan length in integrations, plus the full scan and EB.
    Where neighbouring divisors are more than a factor of two apart, add intermediate
    multiples. Express the intervals in seconds as integer multiples of the time bin.
    There is no fixed "N x IT" schedule.

    Each candidate: ``label``, ``kind`` ("int" | "scan" | "eb"), ``n_int``
    (integrations per solution for "int"), ``T_s`` (nominal length) and the
    gaincal arguments ``gaincal_solint`` / ``time_combine``. For "int",
    ``gaincal_solint`` (``gaincal_solint_string``) makes gaincal's chunks
    hold exactly ``n`` integrations, whatever the timestamp jitter.

    ``int_times`` (the integration times of the observations, given only when
    they differ; rule "lcm" of ``integration_step``): ``it_ref`` is then
    the step (the least common multiple), the scan lengths are in steps,
    ``n_int`` counts steps, ``n_int_by_it_s`` gives the integrations per
    solution of each integration time and ``gaincal_solint`` comes from
    ``gaincal_solint_string_mixed``.
    """
    mixed = int_times is not None and len(set(float(t) for t in int_times)) > 1
    # Python's round is half-to-even (8.5 -> 8, 9.5 -> 10): with an even number of scans the median of integer
    # lengths is often x.5, so the divisor grid depends on the parity.
    n_scan = int(round(scan_nint_median))
    n_max = int(scan_nint_max) if scan_nint_max else n_scan
    out: List[Dict[str, Any]] = []
    if n_scan >= 2:
        divs = [d for d in range(1, n_scan) if n_scan % d == 0]
        grid = sorted(set(divs + [n_scan]))
        changed = True
        while changed:
            changed = False
            for lo, hi in zip(grid[:-1], grid[1:]):
                if hi / lo > CANDIDATE_MAX_RATIO + 1e-9:
                    mid = int(round(math.sqrt(lo * hi)))
                    mid = min(max(mid, lo + 1), hi - 1)
                    grid = sorted(set(grid + [mid]))
                    changed = True
                    break
        for d in grid:
            if d >= n_scan:
                continue
            gs = (gaincal_solint_string_mixed(d, it_ref, int_times, n_max) if mixed
                  else gaincal_solint_string(d, it_ref, n_max))
            out.append({"label": f"{d * it_ref:.4g}s", "kind": "int", "n_int": int(d),
                        "divisor": bool(n_scan % d == 0), "T_s": float(d * it_ref),
                        "gaincal_solint": gs, "time_combine": ""})
            if mixed:
                out[-1]["n_int_by_it_s"] = _n_int_by_it(d, it_ref, int_times)
    if scans_per_obs > 1:
        out.append({"label": "scan", "kind": "scan", "n_int": n_scan, "divisor": True,
                    "T_s": float(max(n_scan, 1) * it_ref), "gaincal_solint": "inf",
                    "time_combine": ""})
        if mixed:
            out[-1]["n_int_by_it_s"] = _n_int_by_it(max(n_scan, 1), it_ref, int_times)
    eb_T = float(eb_span_s) if eb_span_s else float(max(n_scan, 1) * it_ref * max(scans_per_obs, 1))
    out.append({"label": "EB", "kind": "eb", "n_int": None, "divisor": True, "T_s": eb_T,
                "gaincal_solint": "inf", "time_combine": "scan"})
    return out


def geometry_candidates(geom: Geometry) -> List[Dict[str, Any]]:
    """The candidate solints of a run from its geometry.

    When :func:`integration_step` gives rule "lcm", use the least common multiple of the
    integration times. Otherwise use the median integration time and the scan lengths in integrations.
    """
    eb_span = sum(geom.obs_span.values())
    if geom.it_step_record.get("rule") == "lcm":
        return candidate_solints(geom.scan_nstep_median, geom.it_step, geom.max_scans_per_obs,
                                 eb_span, geom.scan_nstep_max,
                                 int_times=sorted(set(geom.int_time.values())))
    return candidate_solints(geom.scan_nint_median, geom.it_ref, geom.max_scans_per_obs, eb_span,
                             int(geom.scan_nint.max()) if geom.scan_nint.size else None)


def _single_integration(cand: Dict[str, Any]) -> bool:
    """An "int" candidate that solves single integrations of some EB (the even/odd split cannot score it).

    With an even/odd split, T = IT leaves only one integration per interval.
    When integration times differ, score this candidate as 2 IT for each EB.
    """
    if cand.get("kind") != "int":
        return False
    per = cand.get("n_int_by_it_s")
    return (min(per.values()) if per else cand.get("n_int")) == 1


@dataclass
class Units:
    """Solution intervals of one candidate: row -> unit, and per-unit time and group."""
    of_row: np.ndarray        # unit index of every row (-1: none)
    time: np.ndarray          # solution time per unit (weighted mean time of its rows)
    obs: np.ndarray           # observation per unit
    group: np.ndarray         # spw per unit, or -1 when spws are combined
    n_times: np.ndarray       # integrations per unit
    time_full: Optional[np.ndarray] = None   # solution time of the full data (production)
    candidate: Optional[str] = None


def solution_units(vs: VisSummary, geom: Geometry, cand: Dict[str, Any], combine_spw: bool,
                   rows: Optional[np.ndarray] = None) -> Units:
    """Assign rows to the solution intervals gaincal makes for a candidate.

    gaincal restarts the grid at each scan boundary, so the last interval may be
    fractional. The rows of a gain table are matched to the units by
    :func:`match_solution_units`.

    "eb": one interval per observation (``combine='scan'``); "scan": one
    per scan; "int": gaincal's fixed time grid inside each scan,
    ``floor((t - t_first)/solint)`` of each row's own TIME, with ``t_first``
    the first row of the scan, fully flagged rows included
    (``Geometry.scan_origin``; ``'int'``: every distinct TIME).
    The solution time is the mean time of the unit's rows weighted by
    ``VisSummary.w``. gaincal weights its solution TIME by 1/SIGMA**2, from
    SIGMA_SPECTRUM where the table has it and SIGMA otherwise; WEIGHT and
    WEIGHT_SPECTRUM do not move it. ``w`` is read from WEIGHT, so the two
    times agree where WEIGHT = 1/SIGMA**2: SIGMA / sqrt(10) with WEIGHT x10
    on the first of six integrations puts both at 6.0 s instead of 15.0 s.
    For a solution over several scans CASA also weights each scan by the
    coherent amplitude of its phase-only solve, which is left out.
    Without row weights, the mean of the unit's integration times. Only the
    rows in ``rows`` count when given (e.g. the training half). ``n_times``:
    integrations (slots) per unit.
    """
    key = (cand["kind"], cand.get("n_int"), cand.get("gaincal_solint"), spw_mode(combine_spw),
           vs.n_rows)
    base = geom.cache.get(key)
    if base is None:
        base = _unit_assignment(vs, geom, cand, combine_spw)
        geom.cache[key] = base
    of_row, ukey, pair_unit, pair_time, pair_row, n_times = base
    stage = _stage_calculations(geom, vs)
    if stage is not None:
        utime = stage.unit_times(base, rows)
        full = utime if rows is None else stage.unit_times(base, None)
    else:
        utime = _unit_times(vs, base, rows)
        full = utime if rows is None else _unit_times(vs, base, None)
    return Units(of_row=of_row, time=utime, obs=ukey[0], group=ukey[1], n_times=n_times,
                 time_full=full, candidate=cand.get("label"))


def _unit_times(vs: VisSummary, base, rows: Optional[np.ndarray]) -> np.ndarray:
    """Solution time of every unit from the rows in ``rows`` (all when None); NaN without rows."""
    of_row, ukey, pair_unit, pair_time, pair_row, n_times = base
    nu = ukey.shape[1]
    if rows is None:
        sel = np.ones(pair_unit.size, bool)
    else:
        sel = np.asarray(rows, bool)[pair_row]
    t_sum = np.bincount(pair_unit[sel], pair_time[sel], minlength=nu)
    t_cnt = np.bincount(pair_unit[sel], minlength=nu).astype(float)
    with np.errstate(invalid="ignore"):
        utime = np.where(t_cnt > 0, t_sum / np.where(t_cnt > 0, t_cnt, 1.0), np.nan)
    if vs.w is not None and nu:
        use = np.ones(vs.n_rows, bool) if rows is None else np.asarray(rows, bool)
        ok = use & (of_row >= 0) & np.isfinite(vs.w) & (vs.w > 0)
        t0 = float(vs.time.min())
        w_sum = np.bincount(of_row[ok], vs.w[ok], minlength=nu)
        wt_sum = np.bincount(of_row[ok], vs.w[ok] * (vs.time[ok] - t0), minlength=nu)
        has_w = w_sum > 0
        utime = np.where(has_w, t0 + wt_sum / np.where(has_w, w_sum, 1.0), utime)
    return utime


def _unit_assignment(vs: VisSummary, geom: Geometry, cand: Dict[str, Any], combine_spw: bool):
    """Row -> unit of a candidate and the (unit, integration slot) pairs (cached per run)."""
    group = vs.group_codes(combine_spw)
    kind = cand["kind"]
    if kind == "eb":
        sub = np.zeros(vs.n_rows, dtype=np.int64)
        scan_key = np.zeros(vs.n_rows, dtype=np.int64)
    elif kind == "scan":
        sub = np.zeros(vs.n_rows, dtype=np.int64)
        scan_key = vs.scan
    elif kind == "int":
        scan_key = vs.scan
        sub = np.zeros(vs.n_rows, dtype=np.int64)
        per_int = cand["gaincal_solint"] == "int"
        solint = None if per_int else float(cand["gaincal_solint"].rstrip("s"))
        for o in np.unique(vs.obs):
            for sc in np.unique(vs.scan[vs.obs == o]):
                sel = (vs.obs == o) & (vs.scan == sc)
                st = np.unique(vs.time[sel])
                if per_int:
                    chunk = np.arange(st.size, dtype=np.int64)
                else:
                    first = geom.scan_origin.get((int(o), int(sc)), float(st[0]))
                    chunk = np.floor((st - first) / solint).astype(np.int64)
                sub[sel] = chunk[np.searchsorted(st, vs.time[sel])]
    else:
        raise ValueError(f"unknown candidate kind {kind!r}")
    cols = [vs.obs, group, scan_key, sub]
    codes = np.zeros(vs.n_rows, dtype=np.int64)
    for c in cols:
        _, inv = np.unique(c, return_inverse=True)
        inv = np.asarray(inv).ravel()
        codes = codes * (int(inv.max()) + 1 if inv.size else 1) + inv
    ucode, first_u, of_row = np.unique(codes, return_index=True, return_inverse=True)
    of_row = np.asarray(of_row).ravel()
    ukey = np.stack([c[first_u] for c in cols])
    # (unit, integration slot) pairs, ordered by unit and slot time; unaveraged data:
    # the slots are the distinct times
    slot_t = geom.slot_time if geom.slot_time is not None else vs.time
    utime, tinv = np.unique(slot_t, return_inverse=True)
    tinv = np.asarray(tinv).ravel()
    pcode = of_row.astype(np.int64) * max(utime.size, 1) + tinv
    _, first = np.unique(pcode, return_index=True)
    pair_unit = of_row[first]
    pair_time = slot_t[first]
    n_times = np.bincount(pair_unit, minlength=ucode.size).astype(np.int64)
    return of_row, ukey, pair_unit, pair_time, first, n_times


def unit_snr(vs: VisSummary, units: Units, s_rows: np.ndarray, rows: Optional[np.ndarray] = None,
             P: Optional[np.ndarray] = None) -> np.ndarray:
    """Predicted true SNR per (unit, antenna): ``sqrt(sum P/s)`` of the antenna's rows.

    G1 tests this prediction for each antenna and solution.
    """
    P = vs.P if P is None else P
    use = np.ones(vs.n_rows, bool) if rows is None else np.asarray(rows, bool)
    info = np.where(use, P / s_rows, 0.0)
    nu = units.time.size
    acc = np.zeros(nu * vs.n_ant)
    np.add.at(acc, units.of_row * vs.n_ant + vs.a1, info)
    np.add.at(acc, units.of_row * vs.n_ant + vs.a2, info)
    return np.sqrt(acc.reshape(nu, vs.n_ant))


def _full_snr(vs, geom, units, s_rows):
    """The full-data SNR depends on row assignment, never on the training mask or interpolation."""
    stage = _stage_calculations(geom, vs)
    if stage is None or s_rows is not stage.s_rows:
        return unit_snr(vs, units, s_rows)
    key = id(units.of_row)
    if key not in stage.snr:
        stage.snr[key] = unit_snr(vs, units, s_rows)
    return stage.snr[key]


def g1_gate(snr: np.ndarray, threshold: float = G1_SNR_MIN) -> Dict[str, Any]:
    """G1: the candidate passes when the typical (median) solution's predicted SNR >= ``threshold`` (5).

    The median is taken over the solutions with a positive predicted SNR. Apply the gate to the predicted true SNR ``r_i sqrt(T)`` for each antenna
    and solution. Below the gate, applymode 'calonly' keeps the previous
    stage's correction. The candidate interval floor is ``(5/r_median)^2``.

    ``snr``: (n_units, n_ant) predicted SNR, 0 where the antenna has no data
    in the unit. Returns the candidate decision, the per-(unit, antenna)
    pass mask ``good`` and the antennas whose median solution fails.
    """
    present = snr > 0
    vals = snr[present]
    med = float(np.median(vals)) if vals.size else 0.0
    good = present & (snr >= threshold)
    ant_med = np.array([np.median(snr[present[:, a], a]) if present[:, a].any() else np.nan
                        for a in range(snr.shape[1])])
    return {
        "pass": bool(med >= threshold),
        "snr_median": med,
        "snr_p10": float(np.percentile(vals, 10)) if vals.size else 0.0,
        "solution_pass_fraction": float(good.sum() / max(int(present.sum()), 1)),
        "good": good,
        "antenna_median": ant_med,
        "failing_antennas": [int(a) for a in np.flatnonzero(np.isfinite(ant_med)
                                                            & (ant_med < threshold))],
    }


def g1_per_field(vs: VisSummary, units: Units, snr: np.ndarray,
                 threshold: float = G1_SNR_MIN) -> Optional[Dict[str, Any]]:
    """G1 on every field's units (a mosaic's pointings).

    The gains combine the fields, so a unit may hold rows of several pointings; a field's units are those with any of
    its rows. The candidate passes only when every field's median solution SNR reaches ``threshold``: a pointing
    without emission would otherwise be calibrated by noise-dominated solutions of its own intervals (they pass
    through uncalibrated, applymode 'calonly', which a mosaic's other pointings do not see). Pure; ``snr`` the
    (n_units, n_ant) matrix of :func:`unit_snr`. None with one field or without ``vs.field``.
    Returns {pass, per_field {field: {pass, snr_median, n_units}}, failing_fields, reason}."""
    if vs.field is None:
        return None
    fields = np.unique(vs.field)
    if fields.size < 2:
        return None
    per: Dict[str, Dict[str, Any]] = {}
    for f in fields:
        u = np.unique(units.of_row[(vs.field == f) & (units.of_row >= 0)])
        g = g1_gate(snr[u], threshold) if u.size else {"pass": False, "snr_median": 0.0}
        per[str(int(f))] = {"pass": bool(g["pass"]), "snr_median": float(g["snr_median"]), "n_units": int(u.size)}
    failing = [f for f, v in per.items() if not v["pass"]]
    return {"pass": not failing, "per_field": per, "failing_fields": failing,
            "reason": ("every field reaches the G1 median" if not failing else
                       f"G1 per field: field(s) {', '.join(failing)} below a median solution SNR of {threshold:g}")}


# ============================================================================
# Interpolation (applycal linearPD, perobs) and kappa
# ============================================================================

def _row_brackets(units: Units, row_time: np.ndarray, row_obs: np.ndarray,
                  row_group: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bracketing units (lo, hi) and the fraction f of every row's time.

    Interpolate within each observation ('perobs') and hold the first and
    last solutions constant beyond their respective times.
    """
    n = row_time.size
    lo = np.full(n, -1, dtype=np.int64)
    hi = np.full(n, -1, dtype=np.int64)
    f = np.zeros(n)
    for o, g in set(zip(units.obs.tolist(), units.group.tolist())):
        uidx = np.flatnonzero((units.obs == o) & (units.group == g) & np.isfinite(units.time))
        if uidx.size == 0:
            continue
        uidx = uidx[np.argsort(units.time[uidx])]
        ut = units.time[uidx]
        sel = np.flatnonzero((row_obs == o) & (row_group == g))
        t = row_time[sel]
        k = np.searchsorted(ut, t, side="right") - 1
        before = k < 0
        after = k >= ut.size - 1
        kk = np.clip(k, 0, ut.size - 1)
        kh = np.clip(k + 1, 0, ut.size - 1)
        frac = np.zeros(t.size)
        mid = ~before & ~after
        frac[mid] = (t[mid] - ut[kk[mid]]) / (ut[kh[mid]] - ut[kk[mid]])
        lo[sel] = np.where(before, uidx[0], uidx[kk])
        hi[sel] = np.where(before | after, np.where(before, uidx[0], uidx[kk]), uidx[kh])
        f[sel] = frac
    return lo, hi, f


def interpolation_weights(eval_times, sol_times) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(lo, hi, f)`` of linear interpolation between sorted solution times.

    Compute the interpolation coefficients from the actual times.
    Constant before the first and after the last solution.
    """
    st = np.asarray(sol_times, dtype=float)
    t = np.asarray(eval_times, dtype=float)
    k = np.searchsorted(st, t, side="right") - 1
    lo = np.clip(k, 0, st.size - 1)
    hi = np.clip(k + 1, 0, st.size - 1)
    f = np.zeros(t.size)
    mid = (k >= 0) & (k < st.size - 1)
    f[mid] = (t[mid] - st[lo[mid]]) / (st[hi[mid]] - st[lo[mid]])
    hi = np.where(mid, hi, lo)
    return lo, hi, f


def nearest_weights(eval_times, sol_times) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(lo, hi, f)`` of nearest interpolation: ``lo = hi`` = the nearest solution, ``f = 0``.

    Nearest interpolation is piecewise constant with ``a = 1/((beta+1)(beta+2))``. Ties go to the earlier
    solution, as CASA 6.5.1 applycal 'nearest' does
    (``tests/test_casa_solint.py``); distances within :data:`_NEAREST_TIE_S`
    are a tie (rounding of the solution times).
    """
    st = np.asarray(sol_times, dtype=float)
    t = np.asarray(eval_times, dtype=float)
    k = np.searchsorted(st, t, side="right") - 1
    lo = np.clip(k, 0, st.size - 1)
    hi = np.clip(k + 1, 0, st.size - 1)
    later = (k >= 0) & (np.abs(st[hi] - t) < np.abs(t - st[lo]) - _NEAREST_TIE_S)
    pick = np.where(later, hi, lo)
    return pick, pick.copy(), np.zeros(t.size)


def _weights_function(interp: str) -> Callable:
    if interp == "linear":
        return interpolation_weights
    if interp == "nearest":
        return nearest_weights
    raise ValueError(f"interp must be 'linear' or 'nearest'; got {interp!r}")


def kappa_geometry(eval_times, sol_times, interp: str = "linear") -> float:
    """``kappa`` = mean over the evaluated integrations of ``sum_k c_k(t)^2``.

    Linear interpolation gives 2/3 on a fine, uniform interior grid, 1 for T = IT or one solution per EB,
    about 0.95 for one solution per scan with long gaps and 0.54-0.60 for the even/odd halves of G2.
    Nearest interpolation gives 1.
    """
    lo, hi, f = _weights_function(interp)(eval_times, sol_times)
    return float(np.mean((1 - f) ** 2 + f ** 2)) if f.size else float("nan")


def _row_nearest(units: Units, row_time: np.ndarray, row_obs: np.ndarray,
                 row_group: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(lo, hi, f)`` of nearest interpolation for every row: the solution production gives it.

    Match within each observation ('perobs'). The rows are all rows of the run (``units.of_row``
    order). CASA's applycal 'nearest' gives a row the solution whose time is
    nearest to the row's TIME (same observation and group), ties (within
    :data:`_NEAREST_TIE_S`) to the earlier one (``tests/test_casa_solint.py``).
    The times are those of the full-data solutions (``Units.time_full``,
    weighted as in :func:`solution_units`): with SIGMA / sqrt(10), and WEIGHT
    x10 to match, on integrations 0 and 3 of 3-integration intervals the
    solutions sit at 1.5 s and 19.5 s and integration 2 (12 s) gets the
    second interval's solution
    (``tests/test_casa_time_axis.py``); with even weights an interior row gets
    its own interval. The value is the unit's solution in ``units`` (in G2 the
    training-half solution of the interval production would use), among the
    units that have one. A flagged nearest solution leaves the row
    uncorrected: CASA 6.5.1 'nearest' does not skip it.
    """
    n = row_time.size
    lo = np.full(n, -1, dtype=np.int64)
    ref = units.time if units.time_full is None else units.time_full
    for o, g in set(zip(units.obs.tolist(), units.group.tolist())):
        uidx = np.flatnonzero((units.obs == o) & (units.group == g) & np.isfinite(units.time)
                              & np.isfinite(ref))
        if uidx.size == 0:
            continue
        uidx = uidx[np.argsort(ref[uidx], kind="stable")]
        sel = np.flatnonzero((row_obs == o) & (row_group == g))
        pick, _, _ = nearest_weights(row_time[sel], ref[uidx])
        lo[sel] = uidx[pick]
    return lo, lo.copy(), np.zeros(n)


def _row_weights(vs: VisSummary, units: Units, interp: str = "linear"
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolation ``(lo, hi, f)`` of every row of ``vs`` for ``interp`` (linear or nearest)."""
    group = (units.group[np.maximum(units.of_row, 0)] if units.of_row.size
             else np.zeros(0, np.int64))
    if interp == "nearest":
        return _row_nearest(units, vs.time, vs.obs, group)
    if interp != "linear":
        raise ValueError(f"interp must be 'linear' or 'nearest'; got {interp!r}")
    return _row_brackets(units, vs.time, vs.obs, group)


def _row_values(values: np.ndarray, good: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                f: np.ndarray, ant: np.ndarray, phase: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolated per-antenna value at each row and whether the antenna is corrected.

    Flagged solutions are excluded from interpolation. The open interval between
    the previous and next good solutions receives no correction. Outside the table
    the correction is constant.
    """
    has = lo >= 0
    l = np.where(has, lo, 0)
    h = np.where(has, hi, 0)
    g_lo = good[l, ant] & has
    g_hi = good[h, ant] & has
    ok = g_lo & ((f == 0) | g_hi)
    v_lo = values[l, ant]
    v_hi = values[h, ant]
    if phase:
        d = np.angle(np.exp(1j * (v_hi - v_lo)))
        val = v_lo + f * d
    else:
        val = (1 - f) ** 2 * v_lo + f ** 2 * v_hi
    return np.where(ok, val, 0.0), ok


# ============================================================================
# Discrete prediction of V(T)
# ============================================================================

def _stride_sample(x: np.ndarray, nmax: int) -> np.ndarray:
    if x.size <= nmax:
        return x
    step = int(math.ceil(x.size / nmax))
    return x[::step]


def _interval_variance(eval_t: np.ndarray, members: List[np.ndarray], sol_t: np.ndarray,
                       dfun: Callable[[np.ndarray], np.ndarray],
                       interp: str = "linear") -> np.ndarray:
    """Atmospheric residual variance at ``eval_t`` after interpolation of interval means.

    For weights summing to zero, use the variogram identity
    ``Var(sum a phi) = -1/2 sum a_m a_n D(t_m - t_n)``. On a uniform interior
    grid, ``interp="nearest"`` gives ``a = 1/((beta+1)(beta+2))``
    (see :func:`box_coefficient`).
    """
    order = np.argsort(sol_t)
    sol_t = sol_t[order]
    members = [members[k] for k in order]
    lo, hi, f = _weights_function(interp)(eval_t, sol_t)
    mem = [_stride_sample(m, _MAX_MEMBERS_PER_UNIT) for m in members]
    nu = len(mem)
    m_k = np.zeros((eval_t.size, nu))
    for k in range(nu):
        m_k[:, k] = dfun(eval_t[:, None] - mem[k][None, :]).mean(axis=1)
    need = set()
    for a, b in zip(lo.tolist(), hi.tolist()):
        need.add((a, a))
        need.add((b, b))
        need.add((min(a, b), max(a, b)))
    S = {}
    for a, b in need:
        S[(a, b)] = float(dfun(mem[a][:, None] - mem[b][None, :]).mean())
    s_ll = np.array([S[(a, a)] for a in lo])
    s_hh = np.array([S[(b, b)] for b in hi])
    s_lh = np.array([S[(min(a, b), max(a, b))] for a, b in zip(lo, hi)])
    idx = np.arange(eval_t.size)
    return ((1 - f) * m_k[idx, lo] + f * m_k[idx, hi]
            - 0.5 * ((1 - f) ** 2 * s_ll + f ** 2 * s_hh + 2 * f * (1 - f) * s_lh))


def predict_residual_variance(vs: VisSummary, geom: Geometry, cand: Dict[str, Any],
                              dfun: Callable[[np.ndarray], np.ndarray], r_unit: float,
                              combine_spw: bool) -> Dict[str, float]:
    """``V_pred(T)`` of a candidate on the actual times: atmospheric + thermal terms.

    Evaluate ``V(T) = a (T/tau0)^beta + kappa/(r^2 T)`` on the discrete
    candidate grid. The thermal term uses the loss table of the solver in use (:func:`phase_loss`).

    For the typical antenna (rate ``r_unit``): the atmospheric term uses the
    fitted ``D_eff`` with the variogram identity for linear interpolation of
    interval means; the thermal term is ``mean_t sum_k c_k(t)^2 L(r sqrt(T_k))``.
    Observations are weighted by their number of integrations. A nearest
    variant (``cand["interp"] == "nearest"``) uses the nearest
    solution with the box coefficient and ``c = 1``.
    """
    interp = cand.get("interp", "linear")
    units = solution_units(vs, geom, cand, combine_spw=True)
    _, _, pair_unit, pair_time, _, _ = geom.cache[(cand["kind"], cand.get("n_int"),
                                                   cand.get("gaincal_solint"), "all", vs.n_rows)]
    cut = np.searchsorted(pair_unit, np.arange(units.time.size + 1))
    atm_sum = th_sum = k_sum = w_sum = 0.0
    for o in np.unique(units.obs):
        uidx = np.flatnonzero(units.obs == o)
        it = geom.int_time[int(o)]
        times = geom.utimes[int(o)]
        members = [pair_time[cut[u]:cut[u + 1]] for u in uidx]
        sol_t = units.time[uidx]
        ev = _stride_sample(times, _MAX_EVAL_TIMES)
        atm = _interval_variance(ev, members, sol_t, dfun, interp)
        order = np.argsort(sol_t)
        lo, hi, f = _weights_function(interp)(ev, sol_t[order])
        snr = r_unit * np.sqrt(np.array([m.size * it for m in members]))[order]
        L = phase_loss(snr)
        th = (1 - f) ** 2 * L[lo] + f ** 2 * L[hi]
        w = float(times.size)
        atm_sum += w * float(np.mean(atm))
        th_sum += w * float(np.mean(th))
        k_sum += w * float(np.mean((1 - f) ** 2 + f ** 2))
        w_sum += w
    return {"V_atm": atm_sum / w_sum, "V_th": th_sum / w_sum,
            "V_pred": (atm_sum + th_sum) / w_sum, "kappa_full": k_sum / w_sum}


# ============================================================================
# G2: phase solves in numpy and the held-out coherence
# ============================================================================

# A stage can re-solve previous stages and both band halves. Keep the trace
# local to one evaluation, including nested calls and exceptions.
_reference_log = ContextVar("reference_log", default=None)


def record_references(func):
    """Collect only exceptions to the selected reference, in solve order."""
    @wraps(func)
    def recorded(*args, **kwargs):
        log = []
        token = _reference_log.set(log)
        try:
            result = func(*args, **kwargs)
            result["refant_fallbacks"] = [x for x in log if x["units"]]
            return result
        finally:
            _reference_log.reset(token)
    return recorded


def log_references(units, refant, actual, method):
    """Record affected units by observation, spectral group and interval, including empty units."""
    log = _reference_log.get()
    if log is None or refant is None:
        return
    times = units.time if units.time_full is None else units.time_full
    changed = []
    for u in np.flatnonzero(actual != refant):
        row = int(actual[u])
        changed.append({"unit": int(u), "observation": int(units.obs[u]), "group": int(units.group[u]),
                        "time": float(times[u]) if np.isfinite(times[u]) else None,
                        "refant_id": row if row >= 0 else None,
                        "reason": "no valid solution" if row < 0 else "requested row unavailable, " + method})
    log.append({"solve_index": len(log), "candidate": units.candidate, "requested_id": int(refant),
                "method": method, "units": changed})


def _solvable(has: np.ndarray, minblperant: int) -> Tuple[np.ndarray, np.ndarray]:
    """The antennas that get a solution, and their baselines to such antennas. ``has`` (n_units, n_ant, n_ant): the
    baselines with data. Antennas below ``minblperant`` baselines are removed until the set no longer changes."""
    nb = has.sum(axis=2)
    valid = nb >= minblperant
    while True:                     # each pass that changes the set removes an antenna: it ends
        nb = (has & valid[:, :, None] & valid[:, None, :]).sum(axis=2)
        kept = valid & (nb >= minblperant)
        if np.array_equal(kept, valid):
            return valid, nb
        valid = kept


def solve_phases(Y: np.ndarray, Q: np.ndarray, refant: Optional[int] = None,
                 minblperant: int = 4, n_iter: int = 200, tol: float = 1e-10,
                 reference_ids: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Iterative phase-only fit to increase ``Re sum_ij Y_ij e^{-i(phi_i - phi_j)}``.

    The all-ones start can converge to a local solution, even for noiseless
    data on a sparse graph. Convergence does not certify a global maximum.

    Each iteration updates ``phi_i <- arg sum_j sum_k w V M* e^{i phi_j}``. Every second iteration the new
    phasor is averaged with the previous one (``g <- (g + g_new) / |g + g_new|``) to damp a two-cycle
    oscillation. The loop stops after ``n_iter`` iterations or when the largest change of a unit phasor falls
    below ``tol``. A unit that still changes after ``n_iter`` iterations keeps the phases it has then.

    ``Y``: (n_units, n_ant, n_ant) Hermitian sums ``sum w V M*`` (row i,
    column j = baseline i-j); ``Q``: the same shape, ``sum w |M|^2`` (0 where
    there is no data). Antennas with fewer than ``minblperant`` baselines to
    antennas with a solution get no solution. Phases are referred to ``refant`` (or the antenna with the
    most baselines). Returns ``(phases, valid)``. If supplied, ``reference_ids``
    receives the actual row per unit (-1 for a unit without a solution).
    """
    Y = np.array(Y, dtype=complex)
    valid, nb = _solvable(Q > 0, minblperant)
    mask = valid[:, :, None] & valid[:, None, :]
    Y = np.where(mask, Y, 0.0)
    g = np.where(valid, 1.0 + 0j, 0.0)
    for it in range(n_iter):
        h = np.einsum("uij,uj->ui", Y, g)
        mag = np.abs(h)
        new = np.where(mag > 0, h / np.where(mag > 0, mag, 1.0), 0.0)
        if it % 2 == 1:
            avg = g + new
            am = np.abs(avg)
            new = np.where(am > 0, avg / np.where(am > 0, am, 1.0), new)
        delta = np.max(np.abs(new - g)) if new.size else 0.0
        g = new
        if delta < tol:
            break
    ph = np.angle(g)
    nu = Y.shape[0]
    if reference_ids is not None:
        reference_ids[:] = -1
    for u in range(nu):
        if not valid[u].any():
            continue
        ref = refant if (refant is not None and valid[u, refant]) else int(np.argmax(nb[u]))
        if reference_ids is not None:
            reference_ids[u] = ref
        ph[u] = np.where(valid[u], np.angle(np.exp(1j * (ph[u] - ph[u, ref]))), 0.0)
    return ph, valid


def _solve_units(vs: VisSummary, units: Units, y: np.ndarray, P: np.ndarray, rows: np.ndarray,
                 refant: Optional[int], minblperant: int, batch: int = 256, trace: bool = True
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Solve every unit on the selected rows; returns (phases, valid) of shape (n_units, n_ant)."""
    n_ant = vs.n_ant
    nu = units.time.size
    ph = np.zeros((nu, n_ant))
    valid = np.zeros((nu, n_ant), bool)
    sel = np.flatnonzero(rows & (units.of_row >= 0))
    u_of = units.of_row[sel]
    refs = np.empty(nu, int) if trace and _reference_log.get() is not None and refant is not None else None
    for u0 in range(0, nu, batch):
        u1 = min(nu, u0 + batch)
        inb = (u_of >= u0) & (u_of < u1)
        r = sel[inb]
        uu = u_of[inb] - u0
        Ym = np.zeros((u1 - u0, n_ant, n_ant), dtype=complex)
        Qm = np.zeros((u1 - u0, n_ant, n_ant))
        np.add.at(Ym, (uu, vs.a1[r], vs.a2[r]), y[r])
        np.add.at(Ym, (uu, vs.a2[r], vs.a1[r]), np.conj(y[r]))
        np.add.at(Qm, (uu, vs.a1[r], vs.a2[r]), P[r])
        np.add.at(Qm, (uu, vs.a2[r], vs.a1[r]), P[r])
        p, v = solve_phases(Ym, Qm, refant=refant, minblperant=minblperant,
                            reference_ids=None if refs is None else refs[u0:u1])
        ph[u0:u1] = p
        valid[u0:u1] = v
    if refs is not None:
        log_references(units, refant, refs, "most baselines")
    return ph, valid


def solved_ends(vs: VisSummary, units: Units, P: np.ndarray, rows: np.ndarray, minblperant: int,
                batch: int = 256) -> np.ndarray:
    """(n_units, n_ant): the antennas that a solve of ``units`` on ``rows`` gives a solution (:func:`_solvable`)."""
    nu, n_ant = units.time.size, vs.n_ant
    out = np.zeros((nu, n_ant), bool)
    sel = np.flatnonzero(rows & (units.of_row >= 0) & (P > 0))
    u_of = units.of_row[sel]
    for u0 in range(0, nu, batch):
        inb = (u_of >= u0) & (u_of < u0 + batch)
        r, uu = sel[inb], u_of[inb] - u0
        has = np.zeros((min(batch, nu - u0), n_ant, n_ant), bool)
        has[uu, vs.a1[r], vs.a2[r]] = has[uu, vs.a2[r], vs.a1[r]] = True
        out[u0:u0 + batch] = _solvable(has, minblperant)[0]
    return out


def apply_units(vs: VisSummary, units: Units, phases: np.ndarray, good: np.ndarray,
                interp: str = "linear") -> Tuple[np.ndarray, np.ndarray]:
    """Per-row baseline phase ``psi_1 - psi_2`` of interpolated solutions and its mask.

    As applycal 'calonly' does, each end of a baseline is corrected on its own: an antenna without a
    good solution contributes 0 and the other antenna's phase is still applied. The mask is True where
    at least one end is corrected. For nearest interpolation, :func:`_row_nearest` matches
    table and data times.
    """
    lo, hi, f = _row_weights(vs, units, interp)
    p1, ok1 = _row_values(phases, good, lo, hi, f, vs.a1, phase=True)      # 0 where not ok
    p2, ok2 = _row_values(phases, good, lo, hi, f, vs.a2, phase=True)
    ok = ok1 | ok2
    return np.where(ok, p1 - p2, 0.0), ok


def extrapolated_loss(snr: np.ndarray, loss: Callable[[Any], np.ndarray] = phase_loss) -> np.ndarray:
    """``L(SNR) - L(LOSS_SNR_MIN)`` of the solutions below the range of the loss table, 0 for the others."""
    snr = np.asarray(snr, dtype=float)
    low = (snr > 0) & (snr < LOSS_SNR_MIN)
    out = np.zeros(snr.shape)
    if low.any():
        out[low] = loss(snr[low]) - loss(np.array([LOSS_SNR_MIN]))[0]
    return out


def thermal_rows(vs: VisSummary, units: Units, snr: np.ndarray, good: np.ndarray,
                 rows: np.ndarray, interp: str = "linear", loss: Callable[[Any], np.ndarray] = phase_loss,
                 *, power: Optional[np.ndarray] = None) -> float:
    """P-weighted mean over ``rows`` of the solution-noise loss ``(v_1 + v_2)/2``.

    Rule A estimates ``kappa L(SNR)`` from the loss table.
    ``v_a(t) = sum_k c_k(t)^2 L(SNR_ak)`` of the interpolated solutions
    (``c = 1`` for the nearest solution with ``interp="nearest"``). An end without a
    good solution is not corrected and adds no loss. ``loss`` replaces the loss table.
    ``power`` is the evaluated band's model power (default: full band).
    """
    L = loss(np.where(snr > 0, snr, np.nan))
    L = np.where(np.isfinite(L), L, 0.0)
    lo, hi, f = _row_weights(vs, units, interp)
    v1, ok1 = _row_values(L, good, lo, hi, f, vs.a1, phase=False)
    v2, ok2 = _row_values(L, good, lo, hi, f, vs.a2, phase=False)
    ok = (ok1 | ok2) & rows
    w = np.where(rows, vs.P if power is None else power, 0.0)
    tot = w.sum()
    return float(np.sum(np.where(ok, 0.5 * (v1 + v2), 0.0) * w) / tot) if tot > 0 else 0.0


@dataclass
class Split:
    """One G2 split: the rows that train and the rows held out, and their data."""
    name: str
    train: np.ndarray
    held: np.ndarray
    half_train: Optional[int] = None   # band split: index of the half used for training
    half_held: Optional[int] = None

    def held_power(self, vs):
        return vs.P if self.half_held is None else vs.P_half[self.half_held]


def make_splits(vs: VisSummary, geom: Geometry, mode: str) -> List[Split]:
    """G2 splits: even/odd integrations inside each scan, or the band halves.

    The default split uses band halves when available if the median scan has fewer
    than four integrations. Return both training and evaluation orders so the
    caller can average the results.
    """
    if mode == "time":
        even = (geom.k_in_scan % 2) == 0
        return [Split("train even / hold odd", even, ~even),
                Split("train odd / hold even", ~even, even)]
    if mode == "band":
        if vs.y_half is None or vs.P_half is None:
            raise ValueError("band split needs y_half/P_half")
        allr = np.ones(vs.n_rows, bool)
        return [Split("train lower / hold upper half", allr, allr, 0, 1),
                Split("train upper / hold lower half", allr, allr, 1, 0)]
    raise ValueError(f"unknown split mode {mode!r}")


def split_mode(geom: Geometry, have_halves: bool) -> str:
    """Even/odd unless the median scan has fewer than 4 integrations (then band halves).
    """
    if geom.scan_nint_median < BAND_SPLIT_BELOW_NINT and have_halves:
        return "band"
    return "time"


def _data(vs: VisSummary, half: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """``(y_0, P)``: state-0 data against this state's model, on a band half or the full band."""
    if half is None:
        return vs.y0(), vs.P
    return vs.y0(half), vs.P_half[half]


@dataclass
class StageSolve:
    """An accepted stage as the G2 reference chain re-solves it."""
    stage: int
    cand: Dict[str, Any]
    state: VisSummary            # the state the stage was solved on (its model)
    s_rows: np.ndarray
    corr: float                  # loss-table correction of this stage (rule A term)
    combine_spw: Any = None      # the stage's spw mode (spw_mode); None = the caller's
    # Per antenna, the candidate whose solutions the stage applied (None:
    # the antenna kept the previous stage); None = one interval for every antenna (``cand``)
    per_antenna: Optional[List[Optional[Dict[str, Any]]]] = None
    # Pairs (observation, spw) without a row in the stage's table: they kept the previous stage's correction
    left: Tuple[Tuple[int, int], ...] = ()
    # The table holds a solution per polarisation (gaintype 'G'), gated with the S/N of one hand
    per_polarisation: bool = False


def _solve_units_scaled(vs: VisSummary, units: Units, y: np.ndarray, P: np.ndarray, rows: np.ndarray,
                        refant: Optional[int], minblperant: int, f_row: np.ndarray, n_iter: int = 3
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """A combined-spw solve with the frequency scaling of applycal 'linearPD': one phase ``Phi`` per unit and
    antenna at ``nu_ref``, applied to spw ``s`` as ``f_s Phi`` (``f_s = nu_s/nu_ref``).

    The unscaled solve starts; each refinement
    removes ``f_s`` times the current solution from the rows, divides the small
    residual phases by ``f_s`` and solves the correction (no wrapping problem on
    residuals). Returns (phases, valid) like :func:`_solve_units`.

    The solution removed from a row is that of the row's own unit
    (``units.of_row``): each unit is solved from its own rows alone, as gaincal
    solves each interval. Not the solution nearest in time (applycal's choice,
    :func:`_row_nearest`): next to a short chunk at a scan end that is the
    neighbouring unit's, and its residual biased this unit's correction (scans
    of 8 and 9 integrations, 4-integration units: 0.11 rad rms in the unit
    before the 1-integration chunk, ``tests/test_spw_modes.py``).
    """
    ph, valid = _solve_units(vs, units, y, P, rows, refant, minblperant)
    u = np.maximum(units.of_row, 0)
    own = units.of_row >= 0
    for _ in range(n_iter):
        ok = own & valid[u, vs.a1] & valid[u, vs.a2]                # each row: its own unit's solution
        d = np.where(ok, ph[u, vs.a1] - ph[u, vs.a2], 0.0)
        res = y * np.exp(-1j * f_row * d)
        res = np.abs(res) * np.exp(1j * np.angle(res) / f_row)
        # Same baselines and P as the initial solve, hence the same references.
        dph, v2 = _solve_units(vs, units, res, P, rows, refant, minblperant, trace=False)
        ph = np.angle(np.exp(1j * (ph + np.where(valid & v2, dph, 0.0))))
    return ph, valid


def _scaled_apply(vs: VisSummary, combine_spw) -> Optional[np.ndarray]:
    """``f_s`` per row when the mode combines spws (all of them, or within each baseband) and the summary knows
    their frequencies, else None."""
    mode = spw_mode(combine_spw)
    if mode == "all":
        return vs.freq_factor()
    if mode == "bb":
        return vs.freq_factor(vs.group_codes("bb"))
    return None


def _train_solution(vs: VisSummary, geom: Geometry, cand: Dict[str, Any], combine_spw,
                    split: Split, base_phase: np.ndarray, s_rows: np.ndarray,
                    refant: Optional[int], minblperant: int, gate: bool = True,
                    gate_from: Optional[Tuple[VisSummary, np.ndarray]] = None,
                    per_polarisation: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Solve ``cand`` on the training rows of ``split`` on top of ``base_phase``.

    Returns the per-row phase ``psi_1 - psi_2`` (all rows) and its mask.
    The gate is G1 on the full-data predicted SNR (the same as production).
    The solutions are applied with the candidate's interpolation
    (``cand["interp"]``, linear unless the nearest variant is selected).
    ``combine_spw``: the spw mode (:func:`spw_mode`); a combined solve on a
    summary with spw frequencies is scaled by ``nu_s/nu_ref`` as applycal
    'linearPD' scales it.
    ``gate_from=(vs_g, s_rows_g)``: G1 from another summary of the same rows (another model), as when a stage is
    solved again with the eligibility of its first solve (``model_resolve_compare``).
    ``per_polarisation``: the stage was solved per polarisation, so G1 is that of one hand, the predicted SNR / sqrt 2;
    the solutions stay those of the summed hands.
    """
    units_tr = solution_units(vs, geom, cand, combine_spw, rows=split.train)
    stage = _stage_calculations(geom, vs)
    y0, P = stage.band_data(split.half_train) if stage is not None else _data(vs, split.half_train)
    y_tr = y0 * np.exp(-1j * base_phase)
    f = stage.frequency_factor(combine_spw) if stage is not None else _scaled_apply(vs, combine_spw)
    if f is None:
        ph, valid = _solve_units(vs, units_tr, y_tr, P, split.train, refant, minblperant)
    else:
        ph, valid = _solve_units_scaled(vs, units_tr, y_tr, P, split.train, refant, minblperant, f)
    good = valid
    if gate:
        gvs, gs = (vs, s_rows) if gate_from is None else gate_from
        snr_full = _full_snr(gvs, geom, units_tr, gs) / (math.sqrt(2.0) if per_polarisation else 1.0)
        good = good & (snr_full >= G1_SNR_MIN)
    d, ok = apply_units(vs, units_tr, _cp.centered(ph, good), good, cand.get("interp", "linear"))
    return (d if f is None else f * d), ok


def full_solution(vs: VisSummary, geom: Geometry, cand: Dict[str, Any], combine_spw, s_rows: np.ndarray,
                  refant: Optional[int] = None, minblperant: int = 4,
                  gate_from: Optional[Tuple[VisSummary, np.ndarray]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The production-like full-data solution of a candidate on the data of this state (gaincal solves the
    increment on the DATA of the last accepted stage): G1 gate, the candidate's interpolation, the frequency
    scaling of a combined solve; per-row baseline phase and mask. A numpy stand-in for gaincal + applycal
    (tests)."""
    units = solution_units(vs, geom, cand, combine_spw)
    rows = np.ones(vs.n_rows, bool)
    f = _scaled_apply(vs, combine_spw)
    if f is None:
        ph, valid = _solve_units(vs, units, vs.y, vs.P, rows, refant, minblperant)
    else:
        ph, valid = _solve_units_scaled(vs, units, vs.y, vs.P, rows, refant, minblperant, f)
    gvs, gs = (vs, s_rows) if gate_from is None else gate_from
    good = valid & (unit_snr(gvs, units, gs) >= G1_SNR_MIN)
    d, ok = apply_units(vs, units, _cp.centered(ph, good), good, cand.get("interp", "linear"))
    return (d if f is None else f * d), ok


def _reference_phase(chain: List[StageSolve], geom: Geometry, combine_spw: bool, split: Split,
                     refant: Optional[int], minblperant: int) -> np.ndarray:
    """Cumulative row phase of the accepted stages re-solved on the training half.

    Re-solve each stage on the training half with the model used in production.
    """
    base = np.zeros(chain[0].state.n_rows) if chain else None
    for st in chain:
        mode = combine_spw if st.combine_spw is None else st.combine_spw
        if st.per_antenna is not None:
            dphi = _train_solution_per_antenna(st.state, geom, st.per_antenna, mode, split, base, st.s_rows,
                                               refant, minblperant)
        else:
            dphi, ok = _train_solution(st.state, geom, st.cand, mode, split, base, st.s_rows,
                                       refant, minblperant, per_polarisation=st.per_polarisation)
        for o, w in st.left:
            dphi = np.where((st.state.obs == o) & (st.state.spw == w), 0.0, dphi)
        base = base + dphi
    return base


def _train_solution_per_antenna(vs: VisSummary, geom: Geometry, assign: Sequence[Optional[Dict[str, Any]]],
                                combine_spw, split: Split, base_phase: np.ndarray, s_rows: np.ndarray,
                                refant: Optional[int], minblperant: int) -> np.ndarray:
    """Row phase of a per-antenna stage re-solved on the training rows: each antenna's end of a row takes the
    G1-gated training solution of its own candidate (none: no correction of that end), as applycal 'calonly'
    applies one table per antenna group (the "antenna" rule of the held-out
    pair test, ``ajisai.perant.G2Pair``)."""
    f = _scaled_apply(vs, combine_spw)
    th1 = np.zeros(vs.n_rows)
    th2 = np.zeros(vs.n_rows)
    y0, P = _data(vs, split.half_train)
    y_tr = y0 * np.exp(-1j * base_phase)
    groups: Dict[Tuple[Any, ...], List[int]] = {}
    cand_of: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for a, c in enumerate(assign):
        if c is None:
            continue
        key = (c["kind"], c.get("n_int"), c.get("gaincal_solint"), c.get("interp", "linear"))
        groups.setdefault(key, []).append(a)
        cand_of[key] = c
    solves = []
    for key, ants in groups.items():
        c = cand_of[key]
        units_tr = solution_units(vs, geom, c, combine_spw, rows=split.train)
        if f is None:
            ph, valid = _solve_units(vs, units_tr, y_tr, P, split.train, refant, minblperant)
        else:
            ph, valid = _solve_units_scaled(vs, units_tr, y_tr, P, split.train, refant, minblperant, f)
        good = valid & (unit_snr(vs, units_tr, s_rows) >= G1_SNR_MIN)
        member = np.zeros(vs.n_ant, bool)
        member[ants] = True
        solves.append((c, units_tr, ph, valid, good, member))
    centered = _cp.centered_stage([_cp.unit_keys(vs, u) for _, u, _, _, _, _ in solves],
                                  [u.time for _, u, _, _, _, _ in solves], [x[2] for x in solves],
                                  [x[3] for x in solves], [x[4] & x[5] for x in solves])
    for (c, units_tr, _, _, good, member), ph in zip(solves, centered):
        lo, hi, fr = _row_weights(vs, units_tr, c.get("interp", "linear"))
        p1, ok1 = _row_values(ph, good, lo, hi, fr, vs.a1, phase=True)
        p2, ok2 = _row_values(ph, good, lo, hi, fr, vs.a2, phase=True)
        th1 = np.where(member[vs.a1], np.where(ok1, p1, 0.0), th1)
        th2 = np.where(member[vs.a2], np.where(ok2, p2, 0.0), th2)
    d = th1 - th2
    return d if f is None else f * d


def _phase_products(held, imag, weight, prediction):
    """The linearized phase fit uses only predictions on the held rows."""
    try:
        with np.errstate(all="ignore"):
            h = np.where(held, prediction, 0.0)
            return float(np.einsum("i,i->", imag, h)), float(np.einsum("i,i,i->", weight, h, h))
    except Exception:  # Only the optional phase products are unavailable.
        return math.nan, math.nan


def _held_sums(vs: VisSummary, split: Split, phase: np.ndarray,
               prediction: Optional[np.ndarray] = None, *, phase_rows=None, time_blocks=None,
               stage=None) -> Dict[str, Any]:
    y0, P = stage.band_data(split.half_held) if stage is not None else _data(vs, split.half_held)
    yc = np.where(split.held, y0 * np.exp(-1j * phase), 0.0)
    w = np.where(split.held, P, 0.0)
    n_ant = vs.n_ant
    N = yc.sum()
    D = w.sum()
    Na = (np.bincount(vs.a1, yc.real, n_ant) + np.bincount(vs.a2, yc.real, n_ant)
          + 1j * (np.bincount(vs.a1, yc.imag, n_ant) + np.bincount(vs.a2, yc.imag, n_ant)))
    Da = np.bincount(vs.a1, w, n_ant) + np.bincount(vs.a2, w, n_ant)
    out = {"N": N, "D": D, "Na": Na, "Da": Da}
    if time_blocks is not None:
        out["blocks"] = _bin_held_rows(yc, w, *time_blocks)
    if phase_rows is not None:
        phase_rows.extend((yc.imag, w))
    if prediction is not None:
        out["cross"], out["power"] = _phase_products(split.held, yc.imag, w, prediction)
    return out


def _coherence(sums: List[Dict[str, Any]], drop: Optional[int] = None) -> float:
    """``|sum N| / sum D`` over the splits (``drop``: without that antenna). NaN when the denominator or the
    numerator is not positive: a coherence of 0 has no ``-ln``, and NaN makes the stage's sigma unusable, so the
    stage stops with the reason recorded instead of raising ."""
    num = 0.0
    den = 0.0
    for s in sums:
        if drop is None:
            num += abs(s["N"])
            den += s["D"]
        else:
            num += abs(s["N"] - s["Na"][drop])
            den += s["D"] - s["Da"][drop]
    return num / den if (den > 0 and num > 0) else float("nan")


#: Time blocks of the record-only JT sigma (K = 10 contiguous blocks of held-out time).
K_TIME = 10


def _finite_or_none(x: float) -> Optional[float]:
    return float(x) if np.isfinite(x) else None


def _time_blocks(vs: VisSummary, splits: List[Split], k_want: Optional[int] = None) -> Tuple[np.ndarray, int]:
    """Block index (0..K-1) of every row, from the rank of its time among all held-out rows of all splits.

    The blocks are contiguous in time and hold equal numbers of distinct held-out times to within one
    (record-only JT sigma). Returns the block index of every row and the number of blocks ``K`` (at most
    ``k_want``, default :data:`K_TIME`, and at most the number of distinct times).
    """
    held_any = np.zeros(vs.time.size, dtype=bool)
    for sp in splits:
        held_any |= np.asarray(sp.held, dtype=bool)
    t = np.asarray(vs.time, dtype=float)
    ut = np.unique(t[held_any]) if held_any.any() else np.unique(t)
    k = min(k_want or K_TIME, ut.size)
    edges = ut[np.linspace(0, ut.size, k + 1).astype(int)[1:-1]] if k > 1 else np.array([])
    return np.searchsorted(edges, t, side="right"), k


def _block_sums(vs: VisSummary, sp: Split, phase: np.ndarray, blk: np.ndarray, k: int
                ) -> Tuple[np.ndarray, np.ndarray]:
    y0, P = _data(vs, sp.half_held)
    yc = np.where(sp.held, y0 * np.exp(-1j * phase), 0.0)
    w = np.where(sp.held, P, 0.0)
    return _bin_held_rows(yc, w, blk, k)


def _bin_held_rows(yc, w, blk, k):
    return (np.bincount(blk, yc.real, k) + 1j * np.bincount(blk, yc.imag, k), np.bincount(blk, w, k))


def _coh_drop_block(sums: List[Dict[str, Any]], bsums: List[Tuple[np.ndarray, np.ndarray]], b: int) -> float:
    num = den = 0.0
    for s, (Nb, Db) in zip(sums, bsums):
        num += abs(s["N"] - Nb[b])
        den += s["D"] - Db[b]
    return num / den if (den > 0 and num > 0) else float("nan")


def _jk(d: np.ndarray) -> float:
    n = d.size
    return float(math.sqrt((n - 1) / n * np.sum((d - d.mean()) ** 2))) if n > 1 else float("nan")


def reference_bases(chain: List[StageSolve], geom: Geometry, splits: List[Split],
                    combine_spw: bool, refant: Optional[int] = None, minblperant: int = 4
                    ) -> List[np.ndarray]:
    """Row phase of the reference state for every split (zeros before any stage).
    """
    out = []
    for sp in splits:
        base = _reference_phase(chain, geom, combine_spw, sp, refant, minblperant)
        out.append(base if base is not None else np.zeros(sp.train.size))
    return out


def holdout_coherence(vs: VisSummary, geom: Geometry, cand: Optional[Dict[str, Any]],
                      bases: List[np.ndarray], splits: List[Split], s_rows: np.ndarray,
                      combine_spw: bool, refant: Optional[int] = None, minblperant: int = 4,
                      gate: bool = True, keep_sums: bool = False) -> Dict[str, Any]:
    """G2: held-out coherence of a candidate against the re-solved reference state.

    Re-solve the reference on the training half (``reference_bases``) and
    evaluate only on the held-out half, then swap the halves. With
    ``N_h = |sum w V_corr M*|`` and ``D_h = sum w |M|^2`` of held-out half h,
    ``C_held = sum_h N_h / sum_h D_h`` and ``V_held = -ln C_held``.

    ``vs`` is the current state (its model is the model of the candidate
    solve and of the evaluation); ``bases[k]`` the reference row phase of
    split ``k``. ``cand=None`` evaluates only the reference. Returns
    ``V_held`` of the candidate and ``V_ref`` of the reference, the raw
    difference ``dV_raw = V_held - V_ref`` (negative = better) and its paired
    jackknife ``sigma``. ``gate=False`` switches G1 off (tests of G2 alone).
    ``keep_sums=True`` adds the candidate's held-out sums and the jackknifed
    antennas under ``"_sums"`` / ``"_present"`` (for
    ``paired_coherence_difference``).

    For a candidate, ``phase_sums`` describes the linearized squared loss on these held rows.
    The coherence uses the full predicted phase independently of the recorded fraction.

    For a mean over all baselines with equal weights, the antenna delete-one jackknife is unbiased for
    antenna-based errors (x_b = e_i + e_j); for purely baseline-based noise its variance is
    ``2(n - 1)/(n - 2)`` times the true one (sigma about 1.41 times high for many antennas, conservative). G2's difference is dominated by antenna-based solution noise.
    """
    rsums = []
    csums = []
    # Bin the same corrected rows for the time jackknife before releasing
    # them. No second phase rotation or saved candidate phase per split.
    stage = _stage_calculations(geom, vs)
    blocks = None
    if cand is not None:
        if stage is None:
            blocks = _time_blocks(vs, splits)
        else:
            if stage.blocks is None:
                stage.blocks = _time_blocks(vs, splits)
            blocks = stage.blocks
    k_time = blocks[1] if blocks is not None else 0
    if k_time <= 1:
        blocks = None
    cross = power = 0.0
    for sp, base in zip(splits, bases):
        # Keep the reference reduction before training. Release its rows
        # as soon as this split's extra prediction has been measured.
        phase_rows = [] if cand is not None else None
        rsums.append(_held_sums(vs, sp, base, phase_rows=phase_rows, time_blocks=blocks, stage=stage))
        if cand is not None:
            dphi, ok = _train_solution(vs, geom, cand, combine_spw, sp, base, s_rows, refant,
                                       minblperant, gate=gate)
            b, d = _phase_products(sp.held, *phase_rows, dphi)
            del phase_rows
            cross += b
            power += d
            csums.append(_held_sums(vs, sp, base + dphi, time_blocks=blocks, stage=stage))
    v_ref = -math.log(_coherence(rsums))
    out: Dict[str, Any] = {"V_ref": v_ref, "C_ref": math.exp(-v_ref)}
    if cand is None:
        return out
    v_c = -math.log(_coherence(csums))
    fraction = None
    if power > 0 and math.isfinite(power) and math.isfinite(cross):
        fraction = max(0.0, min(1.0, cross / power))
    out["phase_sums"] = {"weighted_cross_sum": _finite_or_none(cross),
                         "weighted_prediction_square_sum": _finite_or_none(power),
                         "best_fraction": fraction}
    present = np.flatnonzero(sum(s["Da"] for s in rsums) > 0)
    dv = np.array([-math.log(_coherence(csums, a)) + math.log(_coherence(rsums, a))
                   for a in present])
    n = dv.size
    sigma = float(math.sqrt((n - 1) / n * np.sum((dv - dv.mean()) ** 2))) if n > 1 else float("nan")
    # record only: JT = delete-one over K_TIME blocks of held-out time, JMIN = min(J0, JT); acceptance keeps
    # using "sigma" (J0)
    s_jt = float("nan")
    if k_time > 1:
        rb = [s.pop("blocks") for s in rsums]
        cb = [s.pop("blocks") for s in csums]
        dvt = np.array([-math.log(_coh_drop_block(csums, cb, b)) + math.log(_coh_drop_block(rsums, rb, b))
                        for b in range(k_time)])
        s_jt = _jk(dvt[np.isfinite(dvt)])
    s_jmin = float(np.nanmin([sigma, s_jt])) if np.isfinite([sigma, s_jt]).any() else float("nan")
    out.update({"V_held": v_c, "C_held": math.exp(-v_c), "dV_raw": v_c - v_ref, "sigma": sigma,
                "n_jackknife": int(n),
                "sigma_variants": {"J0": _finite_or_none(sigma), "JT": _finite_or_none(s_jt),
                                   "JMIN": _finite_or_none(s_jmin), "k_time": int(k_time)}})
    if keep_sums:
        out["_sums"] = csums
        out["_present"] = present
    return out


def paired_coherence_difference(sums_a: List[Dict[str, Any]], sums_b: List[Dict[str, Any]],
                                present: Sequence[int]) -> Dict[str, Any]:
    """``C_held(a) - C_held(b)`` of two candidates on the same held-out rows, with its jackknife.

    Use the paired delete-one-antenna jackknife from G2. ``sums_*``: the held-out sums of
    :func:`holdout_coherence` (``keep_sums=True``) of the same splits.
    """
    delta = _coherence(sums_a) - _coherence(sums_b)
    d = np.array([_coherence(sums_a, a) - _coherence(sums_b, a) for a in present])
    n = d.size
    sigma = float(math.sqrt((n - 1) / n * np.sum((d - d.mean()) ** 2))) if n > 1 else float("nan")
    return {"delta": float(delta), "sigma": sigma, "n_jackknife": int(n)}


def loss_correction(vs: VisSummary, geom: Geometry, cand: Dict[str, Any], splits: List[Split],
                    s_rows: np.ndarray, combine_spw: bool,
                    gate_from: Optional[Tuple[VisSummary, np.ndarray]] = None,
                    minblperant: int = 4) -> Dict[str, float]:
    """Rule-A term ``kappa_held L(SNR_half) - kappa_full L(SNR_full)`` of a candidate.

    With the loss table ``L`` of the solver in use, the correction gives
    ``V_full = V_held - kappa_held L(SNR_1/2) + kappa_full L(SNR_full)``.

    Both terms are P-weighted means of the solution-noise loss with the
    actual interpolation geometry: the full-data solutions on all rows, and
    the training-half solutions (SNR of the training rows) on the held rows,
    averaged over the splits. Solutions failing G1 (full-data predicted SNR)
    and antennas without a solution (fewer than ``minblperant`` baselines, ``solved_ends``) carry no
    correction in either: a phase that is not applied adds no solution noise. A nearest variant  uses the
    nearest solution in both (``kappa = 1``).

    ``kappa_held`` (recorded, read by no decision) is built from the union of the unit times of all groups; in
    the spw mode, where flags differ by spw, near-duplicate times give rows between them a weight near 0.5
    (negligible).

    ``held_extrapolated`` is present only when training solutions fall below the range of the loss table: their
    loss above that of the lowest tabulated SNR, averaged as ``thermal_held`` (``extrapolated_loss``). Above
    ``LOSS_EXTRAPOLATED_MAX`` the candidate cannot be scored (``scorable_loss``).
    """
    interp = cand.get("interp", "linear")
    gvs, gs = (vs, s_rows) if gate_from is None else gate_from
    units = solution_units(vs, geom, cand, combine_spw)
    snr_full = _full_snr(vs, geom, units, s_rows)
    gate_snr = snr_full if gate_from is None else _full_snr(gvs, geom, units, gs)
    good_full = gate_snr >= G1_SNR_MIN
    every = np.ones(vs.n_rows, bool)
    good = good_full & solved_ends(vs, units, vs.P, every, minblperant)
    full = thermal_rows(vs, units, snr_full, good, every, interp)
    held_vals = []
    held_w = []
    kap_h = []
    beyond = []
    for sp in splits:
        units_tr = solution_units(vs, geom, cand, combine_spw, rows=sp.train)
        P_tr = vs.P if sp.half_train is None else vs.P_half[sp.half_train]
        snr_half = unit_snr(vs, units_tr, s_rows, rows=sp.train, P=P_tr)
        good = good_full & solved_ends(vs, units_tr, P_tr, sp.train, minblperant)
        low = bool(np.any(good & (snr_half > 0) & (snr_half < LOSS_SNR_MIN)))
        # The noise comes from the training half, its weight from the
        # opposite half, exactly as in _held_sums (also for odd nchan).
        power = sp.held_power(vs)
        held_vals.append(thermal_rows(vs, units_tr, snr_half, good, sp.held, interp, power=power))
        beyond.append(thermal_rows(vs, units_tr, snr_half, good, sp.held, interp, extrapolated_loss, power=power)
                      if low else 0.0)
        held_w.append(float(np.sum(np.where(sp.held, power, 0.0))))
        for o in np.unique(vs.obs):
            uo = (units_tr.obs == o) & np.isfinite(units_tr.time)
            if not uo.any():
                continue
            st = np.unique(units_tr.time[uo])
            ev = np.unique(vs.time[(vs.obs == o) & sp.held])
            kap_h.append(kappa_geometry(ev, st, interp))
    held = float(np.average(held_vals, weights=held_w)) if sum(held_w) > 0 else 0.0
    out = {"thermal_full": full, "thermal_held": held, "corr": held - full,
           "kappa_held": float(np.mean(kap_h)) if kap_h else float("nan")}
    if any(beyond):
        out["held_extrapolated"] = float(np.average(beyond, weights=held_w)) if sum(held_w) > 0 else 0.0
    return out


def scorable_loss(loss: Dict[str, float]) -> bool:
    """False when the loss correction of a candidate (:func:`loss_correction`) rests on the extrapolated loss table."""
    return not loss.get("held_extrapolated", 0.0) > LOSS_EXTRAPOLATED_MAX


def _not_scorable(loss: Dict[str, float]) -> str:
    return (f"cannot be scored: training solutions below the loss table's SNR of {LOSS_SNR_MIN:g} would change the "
            f"corrected coherence by {loss['held_extrapolated']:.3g} (> {LOSS_EXTRAPOLATED_MAX:g}) from an "
            f"extrapolated loss")


# ============================================================================
# One re-solve of the last accepted stage against a later model after an SFG gate failure
# ============================================================================

#: Keys of the four held-out evaluations of ``model_resolve_compare``: (model the gains were solved against,
#: model the held-out rows are evaluated against).
RESOLVE_COMBINATIONS = (("old", "old"), ("old", "new"), ("new", "old"), ("new", "new"))

_SAME_ROW_FIELDS = ("time", "obs", "scan", "spw", "a1", "a2")


def same_rows(vs_a: VisSummary, vs_b: VisSummary) -> None:
    """Raise unless two summaries hold the same rows in the same order (the same data read against two models)."""
    if vs_a.n_rows != vs_b.n_rows:
        raise ValueError(f"the two summaries have {vs_a.n_rows} and {vs_b.n_rows} rows")
    for name in _SAME_ROW_FIELDS:
        if not np.array_equal(getattr(vs_a, name), getattr(vs_b, name)):
            raise ValueError(f"the two summaries differ in {name}: not the same rows")


def _weighted_rms_by_group(d: np.ndarray, w: np.ndarray, ok: np.ndarray, obs: np.ndarray, spw: np.ndarray
                           ) -> Dict[str, Any]:
    """P-weighted rms of a per-row phase over the rows where ``ok``, for all rows and per (observation, spw)."""
    def rms(m):
        ww = np.where(m & ok, w, 0.0)
        s = float(ww.sum())
        return float(math.sqrt(float(np.sum(ww * d * d)) / s)) if s > 0 else None
    per = []
    for o in np.unique(obs):
        for s in np.unique(spw[obs == o]):
            per.append({"observation": int(o), "spw": int(s), "rms_rad": rms((obs == o) & (spw == s))})
    return {"rms_rad": rms(np.ones(d.size, bool)), "per_observation_spw": per}


def model_resolve_compare(vs_old: VisSummary, vs_new: VisSummary, cand: Dict[str, Any], combine_spw, *,
                          split: Optional[str] = None, refant: Optional[int] = None, minblperant: int = 4,
                          gate: bool = True, per_polarisation: bool = False) -> Dict[str, Any]:
    """Does solving a stage against a later model move its gains beyond the held-out noise?

    If the SFG gate fails, solve the last accepted stage once more against the final model.
    Apply the result only if it passes the held-out coherence test with its delete-one-antenna
    jackknife and loss correction. Keep the solve and evaluation data disjoint.

    ``vs_old`` and ``vs_new``: the same rows (the data the stage was solved on) read against the model the stage was
    solved against and against the later (final) model; ``phi0`` zero in both (state 0 is these data). The
    comparison is conditional on the earlier stages: their gains are applied as solved, on all rows (held-out rows
    included), and fixed; unlike the stage evaluation of the run (reference chain re-solved on each training half
    from state 0), nothing of the earlier stages is re-solved. Both solves use the G1 eligibility of the old
    model (the engine's gates), so the comparison scores the solutions a table with the engine's gates applies.
    With ``per_polarisation=True``, G1 uses the old predicted SNR divided by sqrt 2 as for a G table.
    ``cand``: the stage's chosen candidate (:func:`geometry_candidates`); ``combine_spw`` its spw mode.

    On every G2 split the candidate is solved on the training rows against each model (:func:`_train_solution`)
    and each solution is evaluated on the held-out rows against each model: ``V[(solved, evaluated)] =
    -ln C_held``. The decision compares the two solves on the final model: ``improvement = V[old, new] -
    V[new, new]`` (positive = the re-solve fits held-out data better), loss-corrected as a stage of the same
    interval against its own reference (:func:`corrected_improvement`, two-sided), with the antenna delete-one
    paired jackknife ``sigma`` (J0) and the rule of a later stage (:func:`acceptance` with stage 2: applied only
    above 1 sigma). When either solve cannot be scored (:func:`scorable_loss`) the decision is "keep". The row phase
    of the two full-data solutions (:func:`full_solution`) is compared as a record: its P-weighted rms per observation
    and spw, beside the rms of the difference between the two training-half solutions against the final model (the
    half-to-half scatter). Pure.
    """
    same_rows(vs_old, vs_new)
    geom = geometry(vs_new)
    have_halves = vs_old.y_half is not None and vs_new.y_half is not None
    mode = split or split_mode(geom, have_halves)
    splits = make_splits(vs_new, geom, mode)
    vss = {"old": vs_old, "new": vs_new}
    s_rows = {k: _s_rows(v, noise_scale(v, geom)) for k, v in vss.items()}
    zeros = np.zeros(vs_new.n_rows)
    # both solves keep the eligibility (G1) of the first solve: the table that may replace the engine's keeps the
    # engine's gates, so the comparison scores exactly the solutions that table can apply
    # SNR is sqrt(sum P/s). Double s for the G gate alone, retaining
    # the measured noise for the solutions and their loss corrections.
    gate_old = (vs_old, 2.0 * s_rows["old"] if per_polarisation else s_rows["old"])
    sums: Dict[Tuple[str, str], List[Dict[str, Any]]] = {c: [] for c in RESOLVE_COMBINATIONS}
    half = {"old": [], "new": []}
    for sp in splits:
        for solved in ("old", "new"):
            d, ok = _train_solution(vss[solved], geom, cand, combine_spw, sp, zeros, s_rows[solved], refant,
                                    minblperant, gate=gate, gate_from=gate_old)
            half[solved].append((d, ok))
            for evaluated in ("old", "new"):
                sums[(solved, evaluated)].append(_held_sums(vss[evaluated], sp, d))
    coh = {c: _coherence(s) for c, s in sums.items()}
    V = {c: (-math.log(x) if np.isfinite(x) and x > 0 else float("nan")) for c, x in coh.items()}
    present = np.flatnonzero(sum(s["Da"] for s in sums[("new", "new")]) > 0)
    dv = np.array([-math.log(_coherence(sums[("new", "new")], a)) + math.log(_coherence(sums[("old", "new")], a))
                   for a in present])
    n = dv.size
    sigma = float(math.sqrt((n - 1) / n * np.sum((dv - dv.mean()) ** 2))) if n > 1 else float("nan")
    dV_raw = V[("new", "new")] - V[("old", "new")]
    loss = {k: loss_correction(v, geom, cand, splits, s_rows[k], combine_spw, gate_from=gate_old,
                               minblperant=minblperant)
            for k, v in vss.items()}
    corr = corrected_improvement(dV_raw, loss["new"]["corr"], 1.0, 1.0, loss["old"]["corr"])
    unscored = [f"the solve against the {k} model {_not_scorable(x)}" for k, x in loss.items() if not scorable_loss(x)]
    if unscored:
        corr["improvement_corr"] = float("nan")             # never accepted
    decision = acceptance(2, corr["improvement_corr"], sigma)
    if unscored:
        decision["reason"] = "; ".join(unscored)
    # record: how far the gains move, against the half-to-half scatter
    full = {k: full_solution(v, geom, cand, combine_spw, s_rows[k], refant, minblperant, gate_from=gate_old)
            for k, v in vss.items()}
    ok_f = full["old"][1] & full["new"][1]
    change = np.angle(np.exp(1j * (full["new"][0] - full["old"][0])))
    phase_change = _weighted_rms_by_group(change, vs_new.P, ok_f, vs_new.obs, vs_new.spw)
    h2h = None
    if len(half["new"]) == 2:
        (d0, k0), (d1, k1) = half["new"]
        h2h = _weighted_rms_by_group(np.angle(np.exp(1j * (d0 - d1))), vs_new.P, k0 & k1, vs_new.obs, vs_new.spw)
    return {
        "rule": ("the stage's candidate solved on the training rows against the model it was solved against "
                 "('old') and against the final model ('new'), each evaluated on the held-out rows against both; "
                 "improvement = V(old solve, final model) - V(final-model solve, final model), loss-corrected, "
                 "applied only above 1 sigma (antenna delete-one paired jackknife)"),
        "split": mode,
        "V": {f"{a}_solve_{b}_model": _finite_or_none(V[(a, b)]) for a, b in RESOLVE_COMBINATIONS},
        "dV_raw": _finite_or_none(dV_raw),
        "improvement": _finite_or_none(-dV_raw),
        "improvement_corr": _finite_or_none(corr["improvement_corr"]),
        "correction": {"old": _finite_or_none(loss["old"]["corr"]), "new": _finite_or_none(loss["new"]["corr"])},
        "sigma": _finite_or_none(sigma),
        "n_jackknife": int(n),
        "decision": "apply" if decision["accept"] else "keep",
        "acceptance": {k: (_finite_or_none(v) if isinstance(v, float) else v) for k, v in decision.items()},
        "baseline_phase_change": phase_change,
        "half_to_half": h2h,
        "phase_note": ("baseline phases (antenna i minus antenna j) per row; the change compares the two full-data "
                       "solutions, the half-to-half rms the two training-half solutions against the final model"),
        "base_phase_note": ("conditional on the earlier stages: their gains are applied as solved on all rows "
                            "(held-out rows included) and are not re-solved on the training halves"),
        "gate_note": ("both solves use the G1 eligibility of the model the stage was solved against (the engine's)"
                      + (" with predicted SNR divided by sqrt 2 per polarisation" if per_polarisation else "")),
    }


# ============================================================================
# Breakdown of linear interpolation (provisional threshold)
# ============================================================================

def _next_unit(vs: VisSummary, units: Units, within_scan: bool) -> np.ndarray:
    """Index of the next solution in time of the same observation and group (and scan), or -1."""
    nu = units.time.size
    nxt = np.full(nu, -1, dtype=np.int64)
    if nu == 0:
        return nxt
    scan_u = np.full(nu, -1, dtype=np.int64)
    rows = np.flatnonzero(units.of_row >= 0)
    uu, first = np.unique(units.of_row[rows], return_index=True)
    scan_u[uu] = vs.scan[rows[first]]
    if not within_scan:
        scan_u[:] = 0
    ok = np.isfinite(units.time)
    idx = np.flatnonzero(ok)
    order = idx[np.lexsort((units.time[idx], scan_u[idx], units.group[idx], units.obs[idx]))]
    same = ((units.obs[order][1:] == units.obs[order][:-1])
            & (units.group[order][1:] == units.group[order][:-1])
            & (scan_u[order][1:] == scan_u[order][:-1]))
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


def adjacent_solution_structure(vs: VisSummary, geom: Geometry, cand: Dict[str, Any],
                                s_rows: np.ndarray, combine_spw: bool,
                                refant: Optional[int] = None, minblperant: int = 4,
                                dfun: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                                threshold: Optional[float] = None) -> Dict[str, Any]:
    """``2 D_eff(T_hat)`` from the differences of adjacent solutions at the predicted best interval.

    When ``2 D_eff(T_hat)`` from adjacent solutions exceeds 1 rad^2, linear interpolation
    (linearPD) can break down, so nearest-interpolation candidates join G2. Record the rms
    of the adjacent differences and ``2 D_eff(T_hat)``. The 1 rad boundary is untested.
    D is per antenna and 2D per baseline, with ``eps^2 = (N_ant - 1)/N_ant / SNR^2``.

    The candidate ``cand`` is solved on all rows of the current state with
    the numpy solver of G2, gated by G1 as in production. For every row whose
    two antennas have good solutions in its interval and in the next one
    (same observation and group; same scan for "int" intervals, consecutive
    scans for "scan"), ``delta`` is the change of the baseline solution
    phase ``psi_1 - psi_2`` between them, wrapped to (-pi, pi]: independent
    of the reference antenna, it is the sum of the two antennas' changes.
    ``two_D_eff_raw`` is its P-weighted mean square (the weights of C_held
    in G2), i.e. 2 x the antenna mean square difference; the solution noise
    is ``eps^2`` of each antenna in both intervals (2 eps^2 per antenna
    difference) with ``eps`` from the predicted solution SNR
    (:func:`unit_snr`); ``two_D_eff`` is the difference. ``rms_adjacent_rad``
    = ``sqrt(two_D_eff_raw)`` (the rms of the adjacent differences of a
    gain table, whose phases are baseline phases to the reference antenna).
    ``two_D_model`` is the fitted structure function at ``tau = T_hat`` for comparison
    (interval means differ by less than the point values: 2/3 of 2D(T) for
    beta = 1, 1 for beta = 2). ``trigger``: ``two_D_eff > threshold``
    (default :data:`NEAREST_TRIGGER_2D`); then
    :func:`evaluate_stage` compares nearest variants with their linear twins.
    """
    if threshold is None:
        threshold = NEAREST_TRIGGER_2D
    rec: Dict[str, Any] = {"computed": False, "candidate": cand["label"],
                           "T_s": float(cand["T_s"]), "threshold_two_D": float(threshold),
                           "trigger": False}
    if dfun is not None:
        rec["two_D_model"] = float(2.0 * dfun(np.array([float(cand["T_s"])]))[0])
    if cand["kind"] not in ("int", "scan"):
        rec["reason"] = "one solution per EB: no adjacent solutions; linear interpolation kept"
        return rec
    units = solution_units(vs, geom, cand, combine_spw)
    ph, valid = _solve_units(vs, units, vs.y, vs.P, np.ones(vs.n_rows, bool), refant, minblperant)
    snr = _full_snr(vs, geom, units, s_rows)
    good = valid & (snr >= G1_SNR_MIN)
    n_val = valid.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        eps2 = np.where(good, ((n_val - 1.0) / np.maximum(n_val, 1.0))[:, None]
                        / np.where(snr > 0, snr, 1.0) ** 2, 0.0)
    nxt = _next_unit(vs, units, within_scan=cand["kind"] == "int")
    u = units.of_row
    v = np.where(u >= 0, nxt[np.maximum(u, 0)], -1)
    ok = (u >= 0) & (v >= 0) & (vs.P > 0)
    uu = np.where(ok, u, 0)
    vv = np.where(ok, v, 0)
    ok &= good[uu, vs.a1] & good[uu, vs.a2] & good[vv, vs.a1] & good[vv, vs.a2]
    w = np.where(ok, vs.P, 0.0)
    wsum = float(w.sum())
    if wsum <= 0:
        rec["reason"] = "no pair of adjacent good solutions; linear interpolation kept"
        return rec
    delta = np.angle(np.exp(1j * ((ph[vv, vs.a1] - ph[vv, vs.a2]) - (ph[uu, vs.a1] - ph[uu, vs.a2]))))
    noise = eps2[uu, vs.a1] + eps2[uu, vs.a2] + eps2[vv, vs.a1] + eps2[vv, vs.a2]
    raw = float(np.sum(w * delta ** 2) / wsum)
    nz = float(np.sum(w * noise) / wsum)
    two_d = raw - nz
    trig = bool(two_d > threshold)
    rec.update({
        "computed": True,
        "n_pairs": int(np.unique(uu[ok] * max(units.time.size, 1) + vv[ok]).size),
        "lag_s": float(np.sum(w * (units.time[vv] - units.time[uu])) / wsum),
        "rms_adjacent_rad": math.sqrt(raw),
        "rms_adjacent_corr_rad": math.sqrt(max(two_d, 0.0)),
        "two_D_eff_raw": raw,
        "two_D_noise": nz,
        "two_D_eff": two_d,
        "trigger": trig,
        "estimator": ("P-weighted mean square of the wrapped change of the baseline solution "
                      "phase between adjacent solutions (2 x the antenna mean square); noise = "
                      "eps^2 of both antennas in both solutions, eps^2 = (N-1)/N / SNR^2 from "
                      "the predicted solution SNR"),
        "reason": (f"2 D_eff(T_hat = {cand['label']}) = {two_d:.3f} rad^2 (noise removed) "
                   f"{'>' if trig else '<='} {threshold:g} rad^2: "
                   + ("linear interpolation can break down; nearest-interpolation variants "
                      "are compared with linear at the same intervals" if trig
                      else "linear interpolation kept")),
    })
    return rec


def applycal_interp_string(default: str, interp: str = "linear") -> str:
    """CASA applycal ``interp`` of a stage: the configured string, or its nearest form.

    Only the time part (before a comma) changes. The 'perobs' suffix is preserved.
    'linearPDperobs' -> 'nearestPDperobs' (accepted by CASA 6.5.1 applycal,
    ``tests/test_casa_solint.py``). ``interp="linear"`` returns ``default``.
    """
    if interp == "linear":
        return default
    if interp != "nearest":
        raise ValueError(f"interp must be 'linear' or 'nearest'; got {interp!r}")
    parts = str(default).split(",", 1)
    time_part = parts[0].strip()
    if not time_part.lower().startswith("linear"):
        raise ValueError(f"the configured applycal interp must start with 'linear'; got {default!r}")
    return ",".join(["nearest" + time_part[len("linear"):]] + parts[1:])


# ============================================================================
# Rules A/B, choice of T and acceptance
# ============================================================================

def corrected_improvement(dV_raw: float, corr_cand: float, T_cand: float,
                          T_prev: Optional[float], corr_prev: float = 0.0) -> Dict[str, Any]:
    """Loss-table corrected held-out improvement with the conditional two-sided correction.

    Use ``L(T_cand) - L(T_prev)`` (the corrections ``corr_cand`` and ``corr_prev``) when ``T_cand <= T_prev`` and
    ``L(T_cand)`` alone for longer intervals.

    ``improvement = -dV_raw + corr_cand - (corr_prev if T_cand <= T_prev)``.
    Stage 1 (no previous stage, ``T_prev=None``) corrects the candidate only.
    """
    two_sided = T_prev is not None and T_cand <= T_prev + 1e-9
    imp = -dV_raw + corr_cand - (corr_prev if two_sided else 0.0)
    return {"improvement_corr": float(imp), "two_sided": bool(two_sided),
            "correction_cand": float(corr_cand),
            "correction_ref": float(corr_prev) if two_sided else 0.0}


def rule_a(evaluated: List[Dict[str, Any]]) -> Optional[int]:
    """Rule A: the candidate with the largest corrected improvement.

    ``evaluated`` holds dicts with ``index``
    and ``improvement_corr``.
    """
    ok = [e for e in evaluated if e.get("improvement_corr") is not None]
    if not ok:
        return None
    fin = [e for e in ok if np.isfinite(e["improvement_corr"])]
    ok = fin or ok           # If all are NaN, use the first. It is not accepted (:func:`acceptance`).
    return int(max(ok, key=lambda e: e["improvement_corr"])["index"])


def rule_b(evaluated: List[Dict[str, Any]], passing: Sequence[int]) -> Optional[int]:
    """Rule B: one candidate shorter than the held-out argmin (no correction). The argmin is taken among the
    candidates that can be scored; the shorter one need not be.

    ``passing`` are the
    indices (shortest first) of the candidates that pass G1; when the argmin
    is the shortest of them, rule B returns the argmin itself.
    """
    ok = [e for e in evaluated if e.get("V_held") is not None]
    if not ok:
        return None
    ok = [e for e in ok if np.isfinite(e["V_held"]) and np.isfinite(e.get("improvement_corr", 0.0))] or ok
    arg = int(min(ok, key=lambda e: e["V_held"])["index"])
    order = list(passing)
    if arg not in order:
        return arg
    pos = order.index(arg)
    return int(order[pos - 1]) if pos > 0 else arg


def choose_solint(a: Optional[int], b: Optional[int], T_of: Callable[[int], float]
                  ) -> Tuple[Optional[int], str]:
    """The longer of the rule-A and rule-B answers when they disagree.

    When the rules disagree, choose the longer interval to reduce the risk of fitting noise.
    """
    if a is None and b is None:
        return None, "no candidate was evaluated"
    if a is None or b is None:
        k = a if a is not None else b
        return k, "only one rule gave an answer"
    if a == b:
        return a, "rules A and B agree"
    k = a if T_of(a) >= T_of(b) else b
    return k, "rules A and B disagree; the longer interval is taken"


def acceptance(stage: int, improvement_corr: float, sigma: float) -> Dict[str, Any]:
    """Apply the stage or stop.

    With finite sigma, skip stage 1 only when the corrected improvement is below -2 sigma.
    Later stages require more than 1 sigma. Phase stages have no absolute
    floor (see ACCEPT_FLOOR). A later stage with positive sigma below NOOP_SIGMA
    stops with ``noop`` set to True. A non-finite sigma is unavailable at
    any stage, including stage 1. The stage is then left unapplied and the
    result carries ``sigma_unusable`` set to True. Without a finite improvement
    (a candidate that cannot be scored) no stage is applied.

    ``stage``: the stage number (1 = one solution per EB); ``improvement_corr``:
    the loss-corrected held-out improvement (:func:`corrected_improvement`);
    ``sigma``: its paired jackknife sigma. Returns ``accept``, ``threshold``
    and ``reason``, for a later stage also ``noop``, and ``sigma_unusable``
    (always at stage 1; at a later stage when sigma is not finite or not
    positive). Pure.
    """
    sig = float(sigma) if np.isfinite(sigma) else 0.0
    if np.isfinite(sigma) and not np.isfinite(improvement_corr):
        return {"accept": False, "threshold": float("nan"), "noop": False, "sigma_unusable": False,
                "reason": f"no usable corrected held-out improvement; {'skipped' if stage == 1 else 'stop'}"}
    if stage == 1:
        if not np.isfinite(sigma):
            return {"accept": False, "threshold": float("nan"), "sigma_unusable": True,
                    "reason": f"stage 1 (one solution per EB): corrected held-out improvement "
                              f"{improvement_corr:+.5f} with no usable sigma ({sigma}); skipped, the gate does not "
                              f"use it (a sigma that is not found is not used)"}
        thr = -STAGE1_SKIP_SIGMA * sig
        ok = improvement_corr >= thr
        reason = (f"stage 1 (one solution per EB): corrected held-out improvement "
                  f"{improvement_corr:+.5f} {'>=' if ok else '<'} -{STAGE1_SKIP_SIGMA:g} sigma "
                  f"({thr:+.5f}); {'applied' if ok else 'skipped (it makes the held-out data worse)'}")
        return {"accept": bool(ok), "threshold": thr, "sigma_unusable": False, "reason": reason}
    if not (np.isfinite(sigma) and float(sigma) > 0.0):
        return {"accept": False, "threshold": float("nan"), "noop": False,
                "sigma_unusable": not np.isfinite(sigma),
                "reason": f"corrected held-out improvement {improvement_corr:+.3g} with no usable sigma ({sigma}); stop"}
    if float(sigma) < NOOP_SIGMA:
        return {"accept": False, "threshold": float("nan"), "noop": True,
                "reason": f"no change: held-out sigma {float(sigma):.3g} < {NOOP_SIGMA:g} (the candidate repeats the "
                          f"tables so far; improvement {improvement_corr:+.3g} is rounding); stop, nothing applied "
                          f"(no-op guard)"}
    thr = max(ACCEPT_SIGMA * sig, ACCEPT_FLOOR)
    ok = improvement_corr > thr
    # significant digits, not a fixed 5 decimals: a sigma of ~1e-5 would show as 0.00000
    reason = (f"corrected held-out improvement {improvement_corr:+.3g} "
              f"{'>' if ok else '<='} {ACCEPT_SIGMA:g} sigma = {thr:.3g}; "
              f"{'accepted' if ok else 'stop'}")
    return {"accept": bool(ok), "threshold": thr, "noop": False, "reason": reason}



#: From this stage on, a stage the held-out test accepted is applied only when its image's
#: dynamic range is not below the previous applied stage's; stage 1 (one solution per EB) keeps its own rule. The
#: image is made from the data the gains were solved on, so its DR is biased upwards by noise fitting: a rise is no
#: evidence for a stage, a fall (against that bias) is evidence against it. On real data the falls above 0.1 % among
#: accepted stages came only from 7 m EBs with 8-9 antennas, where the held-out test is known to lack power (truth
#: simulations: 64 of the 71 harmful cases at 10 antennas).
DR_VETO_FROM_STAGE = 2


def _rel_change(before: Optional[float], after: Optional[float]) -> Optional[float]:
    try:
        b, a = float(before), float(after)
    except (TypeError, ValueError):
        return None
    return a / b - 1.0 if (np.isfinite(a) and np.isfinite(b) and b != 0.0) else None


def dr_veto(stage: int, dr_before: Optional[float], dr_after: Optional[float], *,
            peak_before: Optional[float] = None, peak_after: Optional[float] = None,
            rms_before: Optional[float] = None, rms_after: Optional[float] = None,
            heldout_z: Optional[float] = None, n_antennas: Optional[int] = None) -> Dict[str, Any]:
    """The dynamic-range veto of a stage that passed the held-out test.

    ``dr_before`` is the dynamic range of the previous applied stage's image, ``dr_after`` that of this stage's
    image (peak / off-source rms, the same measurement). From ``DR_VETO_FROM_STAGE`` on, ``veto`` is True when
    ``dr_after < dr_before``; stage 1 keeps its own rule. Without two finite values nothing is vetoed and the record
    says so. Pure.

    Record only (the decision does not use them): ``peak_change`` and ``rms_change``, the
    relative changes of the two images' peak and off-source rms (the DR change splits into them), ``heldout_z``,
    the stage's corrected held-out improvement over its sigma, and ``n_antennas``, the antennas with data. They let
    the vetoes of real runs be compared with the truth simulations, where a veto acted on noise (all 56 within
    twice the CLEAN-only DR width) and a statistic that stops only harmful stages is sought."""
    rec: Dict[str, Any] = {"applies": bool(int(stage) >= DR_VETO_FROM_STAGE), "dr_before": dr_before,
                           "dr_after": dr_after, "veto": False,
                           "peak_change": _rel_change(peak_before, peak_after),
                           "rms_change": _rel_change(rms_before, rms_after),
                           "heldout_z": (float(heldout_z) if heldout_z is not None and np.isfinite(heldout_z)
                                         else None),
                           "n_antennas": (int(n_antennas) if n_antennas is not None else None)}
    if not rec["applies"]:
        rec["reason"] = "stage 1 keeps its own rule (one solution per EB); the DR is not compared"
        return rec
    ok = all(x is not None and np.isfinite(float(x)) for x in (dr_before, dr_after))
    if not ok:
        rec["reason"] = "no finite dynamic range to compare: the veto is not used"
        return rec
    b, a = float(dr_before), float(dr_after)
    rec["change"] = a / b - 1.0 if b else None
    rec["veto"] = bool(a < b)
    # the relative change only when it is defined (dr_before = 0, e.g. an empty previous image, has none)
    pct = f" ({100 * rec['change']:+.2f} %)" if rec["change"] is not None else ""
    rec["reason"] = (f"the image's dynamic range fell from {b:.5g} to {a:.5g}{pct}" if rec["veto"]
                     else f"the image's dynamic range did not fall ({b:.5g} -> {a:.5g})")
    return rec

#: Evaluation-only switch: how a stage is
#: accepted. "heldout" is the rule above (default). "same_data_snr" is the rival-like rule of auto_selfcal and of most
#: self-cal scripts: a stage is kept when the image S/N (peak / off-source rms, the same measurement as the DR) of the
#: data the gains were solved from RISES. It is never a recommended setting: the same-data S/N is biased upwards by
#: noise fitting (see DR_VETO_FROM_STAGE), which is what the held-out test avoids.
ACCEPTANCE_MODES = ("heldout", "same_data_snr")


def same_data_snr_decision(stage: int, snr_before: Optional[float], snr_after: Optional[float]) -> Dict[str, Any]:
    """The acceptance of ``acceptance="same_data_snr"``: apply the stage when the image S/N rose on the same data.

    ``snr_before`` is the S/N of the previous applied stage's image (the dirty/first image for stage 1), ``snr_after``
    that of this stage's image, both peak / off-source rms. ``accept`` is True only when both are finite and
    ``snr_after > snr_before`` (a strict rise, as auto_selfcal keeps a solution interval only for an improvement); it
    is False when either is missing, with the reason. Same keys as :func:`dr_veto` (``applies`` always True, ``veto``
    the opposite of ``accept``) so that both go into ``selection["dr_veto"]``. Pure."""
    rec: Dict[str, Any] = {"applies": True, "mode": "same_data_snr", "dr_before": snr_before, "dr_after": snr_after,
                           "accept": False, "veto": True}
    ok = all(x is not None and np.isfinite(float(x)) for x in (snr_before, snr_after))
    if not ok:
        rec["reason"] = "no finite image S/N to compare: the stage is not accepted"
        return rec
    b, a = float(snr_before), float(snr_after)
    rec["change"] = a / b - 1.0 if b else None
    rec["accept"] = bool(a > b)
    rec["veto"] = not rec["accept"]
    pct = f" ({100 * rec['change']:+.2f} %)" if rec["change"] is not None else ""
    rec["reason"] = (f"the image S/N on the same data {'rose' if rec['accept'] else 'did not rise'} "
                     f"({b:.5g} -> {a:.5g}{pct})")
    return rec


#: Rule A2' (record only): a later stage would need, besides the 1 sigma test, the information-weighted
#: improvement X' = improvement_corr * (P_M/P_N) above A2P_EPS. In truth simulations eps' = 1e-3 passed the four
#: pre-registered conditions on two independent sets of seeds, with the full-data P_M/P_N as the primary X'. No
#: decision uses it.
A2P_EPS = 1e-3


def pm_over_pn(P, s, rows=None) -> float:
    """Model-to-noise power ratio ``P_M/P_N`` of reduced rows (dimensionless).

    A reduced row (baseline, integration, spw; channels and parallel hands summed) carries
    ``y = sum w V M*`` and the model power ``P = sum w |M|^2`` (w the visibility weights, 1/Jy^2 for correct
    weights, |M|^2 in Jy^2, so P is dimensionless), and its complex noise variance is ``Var(y) = 2 s P`` with
    ``s`` AJISAI's noise scale (:func:`noise_scale`, 1 for correct weights). As one visibility of natural weight
    ``W = sum w`` the row has ``|M|^2 = P / W`` and complex noise variance ``sigma^2 = 2 s / W``, so

        P_M/P_N = sum_rows W |M|^2 / sum_rows W sigma^2 = sum_rows P / (2 sum_rows s)

    (for constant s and P it is mean_rows(P) / (2 s), i.e. mean(P)/2 for correct weights).
    Only rows with ``P > 0`` count (a row without model power has no weight in the held-out coherence either).
    ``s`` is a scalar or one value per row; ``rows`` an optional boolean mask. NaN when no row counts.
    """
    P = np.asarray(P, dtype=float)
    s = np.broadcast_to(np.asarray(s, dtype=float), P.shape)
    use = np.isfinite(P) & (P > 0) & np.isfinite(s)
    if rows is not None:
        use &= np.asarray(rows, dtype=bool)
    den = 2.0 * float(np.sum(s[use]))
    return float(np.sum(P[use])) / den if den > 0 else float("nan")


def pm_over_pn_held(vs: VisSummary, splits: List[Split], s_rows) -> float:
    """``P_M/P_N`` of the held-out rows of the G2 test, the mean over its splits (see :func:`pm_over_pn`).

    Each split's held rows with their own model power (:func:`_data`): the even/odd time split holds half the
    integrations with the full-band P (the full-data value for uniform rows); the band split holds every row with
    the half-band ``P_half`` and variance ``2 s P_half`` (half the full-data value).
    """
    vals = [pm_over_pn(vs.P if sp.half_held is None else vs.P_half[sp.half_held], s_rows, sp.held)
            for sp in splits]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def a2prime_record(stage: int, improvement_corr: Optional[float], pm_held: Optional[float],
                   pm_full: Optional[float], accepted: Optional[bool]) -> Dict[str, Any]:
    """The record-only rule A2' of a stage (``selection.a2prime``); no decision depends on it.

    ``x_prime = improvement_corr * pm_over_pn_full`` (the stage is applied to the full data; the primary X').
    ``would_accept``: the decision taken by :func:`acceptance` (``accepted``: 1 sigma and the no-op guard) and
    ``x_prime > eps``; None for stage 1 (A2' concerns the later stages) or without a number.
    ``differs_from_decision``: ``would_accept`` differs from ``accepted`` (False when None).
    """
    def fin(x):
        return float(x) if x is not None and np.isfinite(x) else None
    pm_held, pm_full, imp = fin(pm_held), fin(pm_full), fin(improvement_corr)
    xp = imp * pm_full if (imp is not None and pm_full is not None) else None
    would = None
    if stage >= 2 and xp is not None and accepted is not None:
        would = bool(accepted) and xp > A2P_EPS
    return {"pm_over_pn_held": pm_held, "pm_over_pn_full": pm_full, "x_prime": xp, "eps": A2P_EPS,
            "would_accept": would,
            "differs_from_decision": bool(would is not None and would != bool(accepted))}


def combine_spw_decision(snr_per_spw: float, snr_combined: float,
                         threshold: float = G1_SNR_MIN) -> Dict[str, Any]:
    """Whether to add 'spw' to combine for the chosen solint (a former rule, no longer recorded or applied:
    the pipeline uses the window grouping tests of :func:`evaluate_stage`).

    With the default threshold, combine only when the per-spw SNR(T) < 5 and the combined
    SNR(T) >= 5. Estimating the per-spw SNR as ``snr_combined / sqrt(n_spw)`` assumes
    spws of equal information.
    """
    combine = snr_per_spw < threshold <= snr_combined
    return {"combine_spw": bool(combine), "snr_per_spw": float(snr_per_spw),
            "snr_combined": float(snr_combined),
            "reason": ("per-spw SNR below the G1 gate and the combined SNR above it"
                       if combine else "no gain from combining spws at the G1 gate")}


def spwmap_for_combined_spw(spws_per_obs: Dict[int, Sequence[int]], nspw: int) -> List[int]:
    """Each spw -> the lowest spw of its observation (legacy helper).

    CASA gaincal does not
    always label a combined solution with the observation's lowest spw (EBs
    of one setup merged by concat, a lowest spw without rows or fully
    flagged); :func:`spwmap_from_labels` reads the labels from the table. A
    spw that would need two targets raises.
    """
    m = list(range(int(nspw)))
    owner: Dict[int, int] = {}
    for obs in sorted(spws_per_obs):
        spws = sorted(int(x) for x in spws_per_obs[obs])
        if not spws:
            continue
        lo = spws[0]
        for sp in spws:
            if sp in owner and owner[sp] != lo:
                raise ValueError(f"spw {sp} would map to both {owner[sp]} and {lo}")
            owner[sp] = lo
            m[sp] = lo
    return m


def spwmap_from_labels(labels_by_obs: Dict[int, Sequence[int]],
                       spws_by_obs: Dict[int, Sequence[int]], nspw: int) -> Dict[str, Any]:
    """applycal spwmap of a ``combine='spw'`` table from the spw labels gaincal wrote in it.

    Build the spwmap per observation from the labels in the solved table.
    If a single map cannot represent all observations, run applycal separately for each one.

    ``labels_by_obs``: observation -> the SPECTRAL_WINDOW_ID values of the
    table's rows of that observation, flagged solutions included (a fully
    flagged lowest spw still labels the solutions: CASA 6.5.1 and 6.7.0).
    ``spws_by_obs``: observation -> the spws with data in it. Each
    observation's solutions are applied from its lowest label to all its
    spws; an observation with several labels (the lowest spw without rows in
    some intervals) needs its other labels' rows relabelled to that one
    (``relabel``: observation -> (labels, target)); concat-merged setups can
    label observations differently (3 EBs x 2 spws: 0, 1, 1). ``global`` is
    one map for all observations, or None when a spw would need two targets;
    ``per_observation`` always holds each observation's map.
    """
    nspw = int(nspw)
    per_obs: Dict[int, List[int]] = {}
    label: Dict[int, int] = {}
    relabel: Dict[int, Tuple[List[int], int]] = {}
    for o in sorted(labels_by_obs):
        labs = sorted(set(int(x) for x in labels_by_obs[o]))
        if not labs:
            continue
        lab = labs[0]
        label[int(o)] = lab
        if len(labs) > 1:
            relabel[int(o)] = (labs, lab)
        m = list(range(nspw))
        for sp in set(int(x) for x in spws_by_obs.get(o, ())) | set(labs):
            if 0 <= sp < nspw:
                m[sp] = lab
        per_obs[int(o)] = m
    glob: Optional[List[int]] = list(range(nspw))
    owner: Dict[int, int] = {}
    for o, m in per_obs.items():
        for sp in set(int(x) for x in spws_by_obs.get(o, ())) | set(int(x) for x in labels_by_obs[o]):
            if not 0 <= sp < nspw:
                continue
            if sp in owner and owner[sp] != m[sp]:
                glob = None
                break
            owner[sp] = m[sp]
            glob[sp] = m[sp]
        if glob is None:
            break
    return {"global": glob, "per_observation": per_obs, "label": label, "relabel": relabel,
            "rule": ("each observation's spws -> the lowest spw label gaincal wrote for it (all "
                     "table rows, flagged ones included); one map when no spw needs two targets, "
                     "else applycal per observation")}


def spwmap_from_baseband_labels(labels_by_obs: Dict[int, Sequence[int]], spws_by_obs: Dict[int, Sequence[int]],
                                spw_baseband: Dict[int, int], nspw: int) -> Dict[str, Any]:
    """applycal spwmap of a per-baseband table (gaincal per baseband with ``append=True``): every spw of an
    observation maps to the label of its own baseband.

    Returns ``global`` (one map, or None when a spw would need two targets), ``per_observation``, per
    observation the basebands whose label is missing (``missing``: their spws keep the identity and get no
    solution, which applycal 'calonly' leaves uncorrected) and ``relabel`` ("observation:baseband" ->
    (other labels, lowest label)) for a baseband whose lowest spw had no rows in some interval, so that gaincal
    labelled those solutions with another spw of the baseband (as :func:`spwmap_from_labels` does per
    observation).
    """
    nspw = int(nspw)
    per_obs: Dict[int, List[int]] = {}
    missing: Dict[int, List[int]] = {}
    relabel: Dict[str, Tuple[List[int], int]] = {}
    for o in sorted(set(labels_by_obs) | set(spws_by_obs)):
        label_of_bb: Dict[int, int] = {}
        labs_of_bb: Dict[int, List[int]] = {}
        for lab in sorted(set(int(x) for x in labels_by_obs.get(o, ()))):
            bb = spw_baseband.get(lab)
            if bb is not None:
                labs_of_bb.setdefault(int(bb), []).append(lab)
        for bb, labs in labs_of_bb.items():
            label_of_bb[bb] = labs[0]
            if len(labs) > 1:
                relabel[f"{int(o)}:{bb}"] = (labs[1:], labs[0])
        m = list(range(nspw))
        miss = []
        for sp in sorted(set(int(x) for x in spws_by_obs.get(o, ()))):
            bb = spw_baseband.get(sp)
            if bb is not None and int(bb) in label_of_bb and 0 <= sp < nspw:
                m[sp] = label_of_bb[int(bb)]
            elif bb is not None:
                miss.append(int(bb))
        per_obs[int(o)] = m
        if miss:
            missing[int(o)] = sorted(set(miss))
    glob: Optional[List[int]] = list(range(nspw))
    owner: Dict[int, int] = {}
    for o, m in per_obs.items():
        for sp in set(int(x) for x in spws_by_obs.get(o, ())):
            if not 0 <= sp < nspw:
                continue
            if sp in owner and owner[sp] != m[sp]:
                glob = None
                break
            owner[sp] = m[sp]
            glob[sp] = m[sp]
        if glob is None:
            break
    return {"global": glob, "per_observation": per_obs, "missing": missing, "relabel": relabel,
            "rule": "each spw -> the lowest label gaincal wrote for its own baseband in that observation (other "
                    "labels of the baseband relabelled to it)"}


# Relative difference below which two reference frequencies of one label spw are the same value (float rounding of
# the same bandwidth-weighted sum; 1e-9 of 230 GHz = 230 Hz)
NU_REF_SAME_REL = 1e-9


def bandwidth_weighted_frequency(spws: Sequence[int], spw_freq_hz: Dict[int, float],
                                 spw_bandwidth_hz: Optional[Dict[int, float]] = None) -> float:
    """The reference frequency nu_ref of a solve that combines ``spws``: their centre frequencies weighted by their
    bandwidths, ``sum_s nu_s B_s / sum_s B_s`` (equal weights when ``spw_bandwidth_hz`` is None or lacks a spw).

    This is the frequency gaincal writes for a combined-spw solve
    of one EB (TOTAL_BANDWIDTH-weighted mean of the selected spws' centres; example 12 m data set: 225.4989 GHz against the
    arithmetic mean 222.950 GHz; CASA 6.5.6 and 6.7.4). In a table of several EBs gaincal writes the mean of all
    selected spws of all EBs into the first label spw only and leaves every other label at its own spw centre
    (example observation 12 m, 13 EBs: phases applied 6.5 % too large in EBs 5-8, 3.6 % too small in EBs 3-4), so the core
    writes this value per EB (:func:`label_reference_frequencies`).
    """
    sp = sorted(set(int(x) for x in spws))
    if not sp:
        raise ValueError("bandwidth_weighted_frequency needs at least one spw")
    nu = np.array([float(spw_freq_hz[s]) for s in sp])
    if spw_bandwidth_hz and all(s in spw_bandwidth_hz for s in sp):
        bw = np.abs(np.array([float(spw_bandwidth_hz[s]) for s in sp]))
        if np.all(np.isfinite(bw)) and bw.sum() > 0:
            return float(np.sum(nu * bw) / np.sum(bw))
    return float(np.mean(nu))


def _label_groups(per_observation: Dict[int, Sequence[int]], labels_by_obs: Dict[int, Sequence[int]],
                  spws_by_obs: Dict[int, Sequence[int]]) -> Dict[int, Dict[int, List[int]]]:
    """{label: {observation: its spws with data mapped to the label}} (pure)."""
    groups: Dict[int, Dict[int, List[int]]] = {}
    for o in sorted(per_observation, key=lambda x: int(x)):
        m = [int(x) for x in per_observation[o]]
        labs = set(int(x) for x in (labels_by_obs.get(int(o)) or labels_by_obs.get(str(o)) or ()))
        for sp in sorted(set(int(x) for x in (spws_by_obs.get(int(o)) or spws_by_obs.get(str(o)) or ()))):
            if not 0 <= sp < len(m) or m[sp] not in labs:
                continue
            groups.setdefault(m[sp], {}).setdefault(int(o), []).append(sp)
    return groups


def separate_shared_labels(per_observation: Dict[int, Sequence[int]], labels_by_obs: Dict[int, Sequence[int]],
                           spws_by_obs: Dict[int, Sequence[int]], spw_freq_hz: Dict[int, float],
                           spw_bandwidth_hz: Optional[Dict[int, float]] = None,
                           free: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Which observations' solutions move to another spw label so that every label of a combined-spw table serves
    observations of one reference frequency (pure).

    When concat merges a spw shared by several EBs (a wide continuum spw of one tuning), gaincal can label the combined
    solutions of several EBs with that spw while their other spws differ: their nu_ref (the
    :func:`bandwidth_weighted_frequency` of each EB's spws mapped to the label) differ and one CHAN_FREQ cannot hold
    them. The observations of a label are put in clusters of equal value (within ``NU_REF_SAME_REL``, in
    observation order); one cluster keeps the label and every other cluster's solutions are relabelled to an unused
    spw id, so that each EB is scaled from its own nu_ref, the value G2's ``freq_factor`` uses, and applycal runs per
    observation where one map cannot serve all. The new label is one of the spws mapped to the label that every EB
    of the cluster has (a cluster with none in common is split by its EBs' spws and each part moved on its own)
    (first those that are data of no other observation, then the others; lowest first) that is
    no label of the table, not taken by an earlier move and in ``free`` (the spw rows of the table with one
    channel; None: any): the label stays one of the EB's spws, and of its baseband for a per-baseband table. The
    cluster of the lowest
    observation keeps the label unless another cluster has no such spw (then the first of those keeps it). A cluster
    left without a free spw keeps the label: :func:`label_reference_frequencies` then writes the union's value and
    lists the conflict (warned). Returns {"moves": [{"observation", "from", "to", "nu_ref_hz"}], "rule"}; the
    pipeline (:mod:`ajisai.core`) makes the moves in the calibration table.
    """
    groups = _label_groups(per_observation, labels_by_obs, spws_by_obs)
    used = set(int(x) for v in labels_by_obs.values() for x in v)
    allowed = None if free is None else set(int(x) for x in free)
    data_of = {int(o): set(int(x) for x in v) for o, v in spws_by_obs.items()}
    moves: List[Dict[str, Any]] = []
    for lab in sorted(groups):
        per_o = {o: bandwidth_weighted_frequency(sp, spw_freq_hz, spw_bandwidth_hz) for o, sp in groups[lab].items()}
        clusters: List[Dict[str, Any]] = []
        for o in sorted(per_o):
            for c in clusters:
                if abs(per_o[o] - c["nu"]) <= NU_REF_SAME_REL * max(abs(per_o[o]), abs(c["nu"])):
                    c["obs"].append(o)
                    break
            else:
                clusters.append({"nu": per_o[o], "obs": [o]})
        if len(clusters) < 2:
            continue

        def options(obs: Sequence[int]) -> List[int]:
            # spws every observation of ``obs`` has (a union could give an EB a spw it lacks)
            own = sorted(set.intersection(*[set(int(x) for x in groups[lab][o]) for o in obs]))
            others = set(s for o, v in data_of.items() if o not in obs for s in v)
            ok = [s for s in own if s != lab and s not in used and (allowed is None or s in allowed)]
            return [s for s in ok if s not in others] + [s for s in ok if s in others]

        def parts(c: Dict[str, Any]) -> List[List[int]]:
            # the cluster moves as one when its EBs share a free spw, else split by the spws mapped to the label
            if options(c["obs"]):
                return [list(c["obs"])]
            by: Dict[Any, List[int]] = {}
            for o in c["obs"]:
                by.setdefault(tuple(sorted(int(x) for x in groups[lab][o])), []).append(o)
            return list(by.values())

        keep = next((c for c in clusters if not any(options(p) for p in parts(c))), clusters[0])
        for c in clusters:
            if c is keep:
                continue
            for part in parts(c):
                opts = options(part)
                if not opts:
                    continue
                used.add(opts[0])
                moves.extend({"observation": int(o), "from": int(lab), "to": int(opts[0]),
                               "nu_ref_hz": float(c["nu"])} for o in part)
    return {"moves": moves,
            "rule": "a label serving observations of different reference frequencies keeps the cluster of the lowest "
                    "observation (or one with no free spw); every other cluster's solutions are relabelled to one of "
                    "its own spws mapped to the label that is no label of the table (data of no other observation "
                    "first, lowest first) and applied per observation"}


def label_reference_frequencies(per_observation: Dict[int, Sequence[int]], labels_by_obs: Dict[int, Sequence[int]],
                                spws_by_obs: Dict[int, Sequence[int]], spw_freq_hz: Dict[int, float],
                                spw_bandwidth_hz: Optional[Dict[int, float]] = None) -> Dict[str, Any]:
    """The reference frequency to write into every label spw of a combined-spw table (applycal 'linearPD' scales
    the solution of spw ``s`` by ``nu_s / CHAN_FREQ(label)``).

    Pure. ``per_observation``: the spwmap of each observation
    (:func:`spwmap_from_labels` or :func:`spwmap_from_baseband_labels`); ``labels_by_obs``: the labels in the
    table (all rows); ``spws_by_obs``: the spws with data of each observation (the solve combined them). The spws
    of an observation that map to a label of that observation form one group (all of them, or one baseband), and
    the label's value is :func:`bandwidth_weighted_frequency` of the group; spws that map to no label of their
    observation (a baseband without solutions) are left out. A label shared by observations of different values
    is separated first (:func:`separate_shared_labels`, the data mode); one still serving several observations
    whose values differ by more than ``NU_REF_SAME_REL`` (no free spw to move them to, or the fixed schedule, which
    applies the user's spwmap) gets the bandwidth-weighted mean of the union of the groups and is listed in
    ``conflicts`` with each observation's own value (warned; G2 then scales each observation with its own value,
    so the table and G2 differ for that label). Returns {"labels": {label: {"nu_ref_hz", "observations", "spws"}},
    "conflicts": {label: {observation: nu_ref_hz}}, "rule"}.
    """
    groups = _label_groups(per_observation, labels_by_obs, spws_by_obs)
    return _label_values(groups, spw_freq_hz, spw_bandwidth_hz,
                         "per observation (and baseband), the bandwidth-weighted mean centre frequency of the spws "
                         "with data mapped to the label, written into the label spw's CHAN_FREQ of the table "
                         "(applycal linearPD scales from it); a label shared by observations with different values is "
                         "separated first (each EB's solutions relabelled to one of its own unused spws); one left "
                         "shared for want of a free spw gets the bandwidth-weighted mean of the union (conflicts, "
                         "warned)")


def combined_solve_reference_frequencies(labels_by_obs: Dict[int, Sequence[int]], spws_by_obs: Dict[int, Sequence[int]],
                                         spw_freq_hz: Dict[int, float],
                                         spw_bandwidth_hz: Optional[Dict[int, float]] = None) -> Dict[str, Any]:
    """The reference frequency of every label spw of a table solved by one gaincal over all spws with ``spw`` in
    ``combine`` (the fixed schedule, ``SelfcalSchedule(mode="fixed")`` with a user ``GainCalConfig.combine``).

    Pure. The solve combined every spw with data of an
    observation, so every label that observation's solutions carry (``labels_by_obs``, all rows of the table) gets
    the :func:`bandwidth_weighted_frequency` of the observation's spws with data (``spws_by_obs``), whichever
    ``GainCalConfig.spwmap`` then applies it: linearPD scales the solution to spw ``s`` by ``nu_s / nu_ref``. A
    label shared by observations with different values is not separated here (the user's spwmap is applied as
    configured, and an observation moved to another label would lose its solutions under that map): it gets the
    union's value and is listed in ``conflicts`` (warned), as a label left shared in
    :func:`label_reference_frequencies`. Returns the same dict.
    """
    groups: Dict[int, Dict[int, List[int]]] = {}
    for o in sorted(labels_by_obs):
        sp = sorted(set(int(x) for x in spws_by_obs.get(o, ())))
        if not sp:
            continue
        for lab in sorted(set(int(x) for x in labels_by_obs[o])):
            groups.setdefault(lab, {})[int(o)] = sp
    return _label_values(groups, spw_freq_hz, spw_bandwidth_hz,
                         "per observation, the bandwidth-weighted mean centre frequency of its spws with data (one "
                         "gaincal combined them all) for every label its solutions carry, written into the label "
                         "spw's CHAN_FREQ of the table (applycal linearPD scales from it); a label shared by "
                         "observations with different values gets the bandwidth-weighted mean of the union "
                         "(conflicts, warned; the fixed schedule applies the user's spwmap, so it is not separated)")


def _label_values(groups: Dict[int, Dict[int, List[int]]], spw_freq_hz: Dict[int, float],
                  spw_bandwidth_hz: Optional[Dict[int, float]], rule: str) -> Dict[str, Any]:
    """{label: {observation: spws}} -> the label values of :func:`label_reference_frequencies` (pure)."""
    labels: Dict[int, Dict[str, Any]] = {}
    conflicts: Dict[int, Dict[int, float]] = {}
    for lab in sorted(groups):
        per_o = {o: bandwidth_weighted_frequency(sp, spw_freq_hz, spw_bandwidth_hz) for o, sp in groups[lab].items()}
        union = sorted(set(s for sp in groups[lab].values() for s in sp))
        vals = list(per_o.values())
        if max(vals) - min(vals) > NU_REF_SAME_REL * max(vals):
            conflicts[lab] = per_o
            nu = bandwidth_weighted_frequency(union, spw_freq_hz, spw_bandwidth_hz)
        else:
            nu = vals[0]
        labels[lab] = {"nu_ref_hz": float(nu), "observations": sorted(per_o), "spws": union}
    return {"labels": labels, "conflicts": conflicts, "rule": rule}


def g3_short_baseline_ratio(vs: VisSummary, fraction: float = 0.2, s_rows: Optional[np.ndarray] = None
                            ) -> Dict[int, Dict[str, float]]:
    """G3 quantity: data/model flux ratio on the shortest ``fraction`` of the baselines (default 0.2), per EB.

    These are the rows with model power up to the 20th percentile of the projected baseline length.
    Compare the ratio before and after the stage (:func:`g3_compare`). A change above max(3 sigma, 1 %)
    rejects an amplitude stage and is recorded for phase stages. Returns {observation: {``ratio``, ``sigma``,
    ``uvdist_limit_m``}}; an empty dict when the summary has no ``uvdist_m``, and an EB without model power on
    its shortest baselines is left out. ``s_rows``: the noise variance factor of every row; ``sigma`` then holds the
    noise of the rows it is measured on (without it, of the weights as they are).
    """
    out: Dict[int, Dict[str, float]] = {}
    if vs.uvdist_m is None:
        return out
    for o in np.unique(vs.obs):
        sel = (vs.obs == o) & (vs.P > 0)
        if not sel.any():
            continue
        lim = np.percentile(vs.uvdist_m[sel], 100 * fraction)
        rows = sel & (vs.uvdist_m <= lim)
        Psum = float(vs.P[rows].sum())
        if Psum <= 0:
            continue
        ratio = float(np.real(vs.y[rows].sum()) / Psum)
        var = Psum if s_rows is None else float(np.sum(np.asarray(s_rows)[rows] * vs.P[rows]))
        out[int(o)] = {"ratio": ratio, "sigma": math.sqrt(var) / Psum,
                       "uvdist_limit_m": float(lim)}
    return out


def g3_compare(before: Dict[int, Dict[str, float]], after: Dict[int, Dict[str, float]],
               s: float = 1.0) -> Dict[int, Dict[str, Any]]:
    """G3: change of the short-baseline ratio, flagged when > max(3 sigma, 1 %).

    The sigma of the change treats before and after as independent (``hypot``), while they are the same
    visibilities with small phase changes: the 3 sigma limit is conservative (fewer flags), and for bright sources
    the 1 % floor dominates (kept). When the ratio before the stage is 0 or a value is not finite, the relative
    change cannot be evaluated: ``evaluable`` is False and ``exceeds`` True.
    """
    out: Dict[int, Dict[str, Any]] = {}
    for o in sorted(set(before) & set(after)):
        b, a = before[o], after[o]
        sig = math.sqrt(s) * math.hypot(b["sigma"], a["sigma"])
        diff = a["ratio"] - b["ratio"]
        rel = diff / b["ratio"] if b["ratio"] else float("nan")
        lim = max(3 * sig / abs(b["ratio"]) if b["ratio"] else float("inf"), 0.01)
        out[o] = {"before": b["ratio"], "after": a["ratio"], "relative_change": rel,
                  "limit": lim, "exceeds": bool(abs(rel) > lim)}
        if not (np.isfinite(rel) and np.isfinite(lim)):
            out[o].update({"exceeds": True, "evaluable": False})
    return out


# ============================================================================
# One stage
# ============================================================================

#: For later stages, "walk_ab" (the pipeline default, ``GainCalConfig.h3_rule``; :func:`evaluate_stage` itself
#: defaults to "ajisai") widens the evaluated window while rule A's pick is
#: at its edge (:func:`walk_ab`). The "ajisai" rule keeps the initial window
#: (the predicted best, its neighbours, the EB and rule B's candidate).
H3_RULES = ("walk_ab", "ajisai")


def window_walk(entry: Callable[[int], Dict[str, Any]], W0: Sequence[int], ladder: Sequence[int],
                T_of: Callable[[int], float], kind_of: Callable[[int], str]) -> Dict[str, Any]:
    """Window walk: start from the evaluated window ``W0``; while rule A's pick is the longest int/scan
    member of the window and a longer candidate of the ladder exists, add the next longer one; stop when rule A
    does not move or at the scan; then the same downward while rule A is the shortest int/scan member.

    The held-out curve is evaluated on demand. ``entry(k)`` returns candidate k's G2 record (``index``,
    ``improvement_corr``, ``V_held``), evaluating it when needed; ``ladder``: the scorable G1-passing int/scan
    candidates (the walk never leaves them).
    """
    W = set(int(k) for k in W0)
    ints = sorted([int(k) for k in ladder if kind_of(k) in ("int", "scan")], key=T_of)
    path: List[List[str]] = []
    stops: List[str] = []

    def A_of(ws):
        return rule_a([entry(k) for k in sorted(ws)])

    A = A_of(W)
    for direction in ("up", "down"):
        while True:
            if A is None or kind_of(A) not in ("int", "scan"):
                stops.append(f"{direction}: rule A is not an int/scan candidate")
                break
            wi = sorted([k for k in W if kind_of(k) in ("int", "scan")], key=T_of)
            edge = wi[-1] if direction == "up" else wi[0]
            if A != edge:
                stops.append(f"{direction}: rule A is not at the {direction} edge")
                break
            if direction == "up":
                if kind_of(A) == "scan":
                    stops.append("up: at scan")
                    break
                nxt_l = [k for k in ints if T_of(k) > T_of(A) and k not in W]
                nxt = nxt_l[0] if nxt_l else None
            else:
                nxt_l = [k for k in ints if T_of(k) < T_of(A) and k not in W]
                nxt = nxt_l[-1] if nxt_l else None
            if nxt is None:
                stops.append(f"{direction}: no further candidate")
                break
            W.add(nxt)
            path.append([direction, int(nxt)])
            A2 = A_of(W)
            if A2 == A:
                stops.append(f"{direction}: the added candidate is below the current maximum")
                break
            A = A2
    return {"W": sorted(W), "A": A, "path": path, "stop_reason": "; ".join(stops)}


def walk_ab(entry: Callable[[int], Dict[str, Any]], W0: Sequence[int], ladder: Sequence[int],
            passing: Sequence[int], T_of: Callable[[int], float], kind_of: Callable[[int], str]
            ) -> Dict[str, Any]:
    """``walk_ab``: the window walk (:func:`window_walk`), then rule B over the walked window, rule A over the
    window with rule B's candidate, the longer of the two (:func:`choose_solint`).

    ``ladder``: the scorable
    candidates (G1 passing, not a single integration under the even/odd split); a rule-B candidate outside it
    cannot be scored and rule A is taken. Returns the pick and the walk's record.
    """
    wk = window_walk(entry, W0, ladder, T_of, kind_of)
    W = list(wk["W"])
    scorable = set(int(k) for k in ladder)
    kb = rule_b([entry(x) for x in sorted(W)], list(passing)) if W else None
    W_ab = sorted(set(W) | ({kb} if (kb is not None and kb in scorable) else set()))
    ka = rule_a([entry(x) for x in W_ab]) if W_ab else None
    if kb is not None and kb not in scorable:
        pick, why = ka, "rule B's candidate cannot be scored by the split; rule A taken"
    elif kb is not None and "not_scored" in entry(kb):
        pick, why = ka, "rule B's candidate cannot be scored; rule A taken"
    else:
        pick, why = choose_solint(ka, kb, T_of)
    return {"pick": pick, "why": why, "rule_A": ka, "rule_B": kb, "W0": sorted(int(k) for k in W0),
            "W": W_ab, "path": wk["path"], "stop_reason": wk["stop_reason"],
            "extra_g2_evals": len(set(W_ab) - set(int(k) for k in W0))}


def _neighbours(passing: List[int], k: int) -> List[int]:
    if k not in passing:
        return [k]
    p = passing.index(k)
    return passing[max(p - 1, 0):p + 2]


def _candidate_g1(state: VisSummary, geom: Geometry, c: Dict[str, Any], combine_spw, s_rows: np.ndarray
                  ) -> Dict[str, Any]:
    """G1 of one candidate in one spw mode: the gate record of ``c["g1"]`` plus
    ``n_solutions`` (the caller moves it to the candidate). A mosaic needs every pointing to pass."""
    units = solution_units(state, geom, c, combine_spw)
    snr_u = _full_snr(state, geom, units, s_rows)
    g1 = g1_gate(snr_u)
    out = {k: v for k, v in g1.items() if k not in ("good", "antenna_median")}
    pf = g1_per_field(state, units, snr_u)        # a mosaic: every pointing must pass
    if pf is not None:
        out["per_field"] = pf["per_field"]
        out["failing_fields"] = pf["failing_fields"]
        if out["pass"] and not pf["pass"]:
            out["pass"] = False
            out["reason"] = pf["reason"]
    out["failing_antenna_ids"] = list(g1["failing_antennas"])
    out["antenna_snr_median_by_id"] = row_values(g1["antenna_median"])
    out["failing_antennas"] = [state.antenna_names[a] for a in g1["failing_antennas"]]
    out["antenna_snr_median"] = {state.antenna_names[a]: round(float(v), 3)
                                 for a, v in enumerate(g1["antenna_median"]) if np.isfinite(v)}
    out["n_solutions"] = int(units.time.size)
    return out


@record_references
def evaluate_stage(stage: int, state: VisSummary, chain: List[StageSolve], geom: Geometry, *,
                   combine_spw=False, refant: Optional[int] = None, minblperant: int = 4,
                   split: Optional[str] = None, spw_modes: Optional[Sequence[str]] = None,
                   only_eb: bool = False, h3: str = "ajisai", spw_fallback: bool = True) -> Dict[str, Any]:
    """Measure, gate, predict, evaluate (G2) and decide one phase stage.

    Measurement and production self-cal use the same rules. See
    ``geometry_candidates`` for the candidate step for mixed integration times.
    When ``adjacent_solution_structure`` finds ``2 D_eff(T_hat) > 1 rad^2``,
    the nearest variant of the interval
    chosen from the linear candidates replaces it when its paired held-out
    coherence is higher by more than ``NEAREST_PAIRED_SIGMA`` sigma (and by more than rounding, 1e-9); the
    per-interval comparisons are in ``interpolation["paired"]``.

    ``state``: the current data (DATA of the last accepted stage, MODEL of
    its image) with ``phi0`` tracked to state 0. ``chain``: the accepted
    stages (for the reference state re-solved on the training half). Stage 1
    evaluates one solution per EB only. Returns a JSON-able record with the
    measured quantities, every candidate (G1, prediction, G2), rules A/B,
    the chosen candidate, its interpolation (``chosen_interp``: "linear" or
    "nearest"; ``applycal_interp_string`` gives the CASA string) and the
    decision with its reason; the internal objects needed by the caller are
    under ``"_"``.

    Spectral windows: ``combine_spw`` is
    the stage's default spw mode, used for the candidate selection: False
    (the default) or None gives "spw", True gives "all", and a string must
    be one of "spw", "bb" or "all" (:func:`spw_mode`). ``spw_modes`` lists alternative modes
    to score at the chosen interval on the same held-out rows; an alternative
    replaces the default only when its held-out coherence, corrected for the
    thermal loss of the half-data solve, exceeds the default's by more than
    ``max(SPW_MODE_SIGMA sigma, SPW_MODE_FLOOR)`` (``rec["spw_mode"]``;
    ``rec["chosen_combine_spw"]`` is the mode to solve with). Every alternative
    must pass G1 with its own solutions and is compared with the default mode, whatever
    the order of ``spw_modes``. ``only_eb``
    restricts the candidates to one solution per EB with the acceptance rule
    of the given stage (the constants stage: the per-window constants
    re-measured after the short stages).

    Stage 1 per spw (``combine_spw`` "spw", several spws, not ``only_eb``) whose
    one-solution-per-EB candidate fails G1 is gated again with the spws
    combined; when that passes, the stage is evaluated and solved combined
    (``chosen_mode`` "all"). ``rec["stage1_spw_fallback"]`` records both G1
    medians and whether the combined solve was used (``STAGE1_SPW_FALLBACK_RULE``).
    The record is absent unless G1 fails per spw.
    ``spw_fallback=False`` turns this off (``gaincal.spw_mode`` "spw" forced).

    ``h3`` (:data:`H3_RULES`): "walk_ab" chooses the
    interval of a later stage with :func:`walk_ab` on the held-out curve
    (candidates evaluated on demand). The "ajisai" setting (the default of
    this function) applies rules A/B to the initial window. The record is
    ``rec["h3"]``. The evaluation uses the loss table bound by
    :class:`loss_table` (the CASA table by default).

    Raises ``ValueError`` when ``h3`` is not in :data:`H3_RULES` or
    ``combine_spw`` is not a known spw mode.
    """
    if h3 not in H3_RULES:
        raise ValueError(f"h3 must be one of {H3_RULES}; got {h3!r}")
    rec: Dict[str, Any] = {"stage": int(stage), "refant_id": refant, "antenna_names": list(state.antenna_names)}
    spw_m = spw_mode(combine_spw)
    combine_spw = spw_m
    order = _measurement_order(state, geom)
    s_map = _noise_scale(state, geom, order)
    s_rows = _s_rows(state, s_map)
    # Keep the run's row assignments, but never reuse weights, SNR or
    # solution times across evaluations (even of the same mutable state).
    geom = copy(geom)
    geom._stage = _StageCalculations(state, s_rows)
    cands = geometry_candidates(geom)
    if stage == 1 or only_eb:
        cands = [c for c in cands if c["kind"] == "eb"]
    # stage 1 per spw that fails G1 is gated once more with the spws combined (one
    # solution per EB, spws and polarisations together); when that passes, the whole stage is solved combined
    fallback = None
    gates = None
    if spw_fallback and stage == 1 and not only_eb and spw_m == "spw" and len(s_map) > 1:
        gates = per_spw = [_candidate_g1(state, geom, c, "spw", s_rows) for c in cands]
        if cands and not any(g["pass"] for g in per_spw):
            combined = [_candidate_g1(state, geom, c, "all", s_rows) for c in cands]
            used = any(g["pass"] for g in combined)
            fallback = {"rule": STAGE1_SPW_FALLBACK_RULE, "used": bool(used),
                        "per_spw": {"snr_median": per_spw[-1]["snr_median"], "pass": False,
                                    "failing_antennas": len(per_spw[-1]["failing_antennas"])},
                        "combined": {"snr_median": combined[-1]["snr_median"], "pass": bool(used),
                                     "failing_antennas": len(combined[-1]["failing_antennas"])}}
            for label, result in (("per_spw", per_spw[-1]), ("combined", combined[-1])):
                for key in ("failing_antenna_ids", "antenna_snr_median_by_id"):
                    fallback[label][key] = list(result[key])
                if result.get("reason"):
                    fallback[label]["reason"] = result["reason"]
            if used:
                spw_m = combine_spw = "all"
                gates = combined
    # _noise_scale inserts all spws in np.unique order, including those with no pairs.
    grid_sizes = _grid_sizes(state, geom)
    rates = _snr_rates(state, s_rows, geom, combine_spw, s_map, grid_sizes)
    lag = _lag_structure_function(state, s_rows, geom, order, grid_sizes=grid_sizes)
    del order
    fit = fit_structure_function(lag["tau_s"], lag["D"], lag["sigma_D"])
    dfun = structure_model(fit)
    mode = split or split_mode(geom, state.y_half is not None)
    splits = make_splits(state, geom, mode)
    r_med = rates["median"]
    rec["measured"] = {
        "s": {str(k): v for k, v in s_map.items()},
        "r": {k: v for k, v in rates.items() if k != "unit_per_antenna"},
        "D_eff": lag,
        "D_fit": fit,
        "int_time_s": {str(k): v for k, v in geom.int_time.items()},
        "it_ref_s": geom.it_ref,
        "scan_nint_median": geom.scan_nint_median,
        "n_scans": geom.n_scans,
        "g2_split": mode,
        "combine_spw": spw_m,
        "it_step_s": geom.it_step,
        "it_step": dict(geom.it_step_record),
    }
    if fit.get("significant") and np.isfinite(r_med) and r_med > 0:
        a_lin = atmospheric_coefficient(fit["beta"], "linear")
        rec["measured"]["T_star_closed_s"] = optimal_solint(fit["tau0_s"], fit["beta"], r_med, a=a_lin)
        rec["measured"]["a_linear"] = a_lin
    else:
        rec["measured"]["T_star_closed_s"] = None

    for i, c in enumerate(cands):
        c["index"] = i
        c["g1"] = gates[i] if gates is not None else _candidate_g1(state, geom, c, combine_spw, s_rows)
        c["n_solutions"] = c["g1"].pop("n_solutions")
        if np.isfinite(r_med) and r_med > 0:
            c.update(predict_residual_variance(state, geom, c, dfun, r_med, combine_spw))
        c["evaluated"] = False
    passing = [c["index"] for c in cands if c["g1"]["pass"]]
    rec["candidates"] = cands
    if fallback is not None:
        rec["stage1_spw_fallback"] = fallback
    T_prev = chain[-1].cand["T_s"] if chain else None
    corr_prev = chain[-1].corr if chain else 0.0
    rec["previous"] = ({"stage": chain[-1].stage, "label": chain[-1].cand["label"], "T_s": T_prev,
                        "correction": corr_prev} if chain else None)
    internal: Dict[str, Any] = {"s_rows": s_rows, "cands": cands}
    rec["_"] = internal

    # A longer interval can fail the median when observations contribute
    # different numbers of antennas and integrations. G1 can then leave
    # only single integrations, which even/odd cannot evaluate.
    scored = [k for k in passing if not (mode == "time" and _single_integration(cands[k]))]
    if not scored:
        rec.update({"T_pred": None, "rule_A": None, "rule_B": None, "chosen": None,
                    "decision": "stop",
                    "reason": (f"G1: no candidate reaches a predicted solution SNR of "
                               f"{G1_SNR_MIN:g} (EB median {cands[-1]['g1']['snr_median']:.2f}"
                               + (f" per spw, {fallback['combined']['snr_median']:.2f} with the spws combined"
                                  if fallback is not None else "")
                               + "); no self-calibration stage")})
        if passing:
            rec["reason"] = "Only single-integration candidates pass G1. The even/odd split cannot score them."
        elif fallback is not None and fallback["combined"].get("reason"):
            rec["reason"] = f"No candidate passes G1. With the spws combined: {fallback['combined']['reason']}"
        elif cands[-1]["g1"].get("reason"):
            rec["reason"] = f"No candidate passes G1. The EB candidate fails {cands[-1]['g1']['reason']}"
        rec["a2prime"] = a2prime_record(stage, None, pm_over_pn_held(state, splits, s_rows),
                                        pm_over_pn(state.P, s_rows), None)
        return rec

    if stage == 1 or only_eb:
        to_eval = passing
        k_pred = passing[0]
    else:
        with_pred = [k for k in passing if "V_pred" in cands[k]]
        k_pred = (min(with_pred, key=lambda k: cands[k]["V_pred"]) if with_pred else passing[-1])
        eb_k = [c["index"] for c in cands if c["kind"] == "eb" and c["index"] in passing]
        to_eval = sorted(set([k for k in _neighbours(passing, k_pred) if k in scored] + eb_k))
    rec["T_pred"] = cands[k_pred]["label"]

    bases = reference_bases(chain, geom, splits, combine_spw, refant, minblperant)
    results: Dict[int, Dict[str, Any]] = {}

    sums_of: Dict[int, Tuple[List[Dict[str, Any]], np.ndarray]] = {}

    def run_g2(k: int) -> Dict[str, Any]:
        c = cands[k]
        g2 = holdout_coherence(state, geom, c, bases, splits, s_rows, combine_spw, refant,
                               minblperant, keep_sums=True)
        sums_of[k] = (g2.pop("_sums"), g2.pop("_present"))
        lc = loss_correction(state, geom, c, splits, s_rows, combine_spw, minblperant=minblperant)
        ci = corrected_improvement(g2["dV_raw"], lc["corr"], c["T_s"], T_prev, corr_prev)
        res = {"index": k, **g2, **lc, **ci}
        if not scorable_loss(lc):
            res.update({"improvement_corr": float("nan"), "not_scored": _not_scorable(lc)})
        c["g2"] = {kk: vv for kk, vv in res.items() if kk != "index"}
        c["evaluated"] = True
        results[k] = res
        return res

    for k in to_eval:
        run_g2(k)
    evald = [dict(results[k], V_held=results[k]["V_held"]) for k in sorted(results)]
    ka = rule_a(evald)
    kb = rule_b(evald, passing)
    if kb is not None and kb not in results:
        if not (mode == "time" and _single_integration(cands[kb])):
            run_g2(kb)
    kc, why = choose_solint(ka, kb, lambda k: cands[k]["T_s"])
    if kc is not None and kc not in results:
        kc, why = ka, why + "; rule B's interval cannot be scored by the even/odd split, rule A taken"
    elif kc is not None and kc != ka and "not_scored" in results[kc]:
        kc, why = ka, why + "; rule B's interval cannot be scored, rule A taken"
    rec["rule_A"] = cands[ka]["label"] if ka is not None else None
    rec["rule_B"] = cands[kb]["label"] if kb is not None else None
    # The walk_ab interval of a later stage replaces rules A/B's choice
    if h3 == "walk_ab" and stage >= 2 and not only_eb:
        ladder = scored

        def entry(k: int) -> Dict[str, Any]:
            if k not in results:
                run_g2(k)
            return results[k]
        W0 = sorted(results)
        wk = walk_ab(entry, W0, ladder, passing, lambda k: cands[k]["T_s"], lambda k: cands[k]["kind"])
        std = {"chosen": cands[kc]["label"] if kc is not None else None, "reason": why}
        if wk["pick"] is not None:
            kc, why = wk["pick"], "walk_ab: " + wk["why"]
        rec["h3"] = {"rule": "walk_ab", "pick": cands[kc]["label"] if kc is not None else None,
                     "why": wk["why"], "rule_A": cands[wk["rule_A"]]["label"] if wk["rule_A"] is not None else None,
                     "rule_B": cands[wk["rule_B"]]["label"] if wk["rule_B"] is not None else None,
                     "window_start": [cands[k]["label"] for k in wk["W0"]],
                     "window": [cands[k]["label"] for k in wk["W"]],
                     "path": [[d, cands[k]["label"]] for d, k in wk["path"]],
                     "stop_reason": wk["stop_reason"], "extra_g2_evaluations": wk["extra_g2_evals"],
                     "rules_ab_choice": std,
                     "spec": "window walk (walk_ab)"}
    else:
        rec["h3"] = {"rule": "ajisai" if (stage >= 2 and not only_eb) else None,
                     "pick": cands[kc]["label"] if kc is not None else None}

    # When 2 D_eff(T_hat) from adjacent solutions exceeds
    # 1 rad^2, every interval G2 evaluated gets a nearest-interpolation variant
    # (same solutions, applied piecewise constant), compared with the linear
    # candidate of the same interval on the same held-out rows. The interval is
    # chosen above from the linear candidates only, so a nearest variant never
    # moves T; it replaces the chosen linear candidate when its paired held-out
    # coherence is higher by more than NEAREST_PAIRED_SIGMA sigma (one-sided).
    if stage == 1:
        rec["interpolation"] = {"computed": False, "trigger": False,
                                "reason": "stage 1 (one solution per EB): no adjacent solutions"}
    else:
        rec["interpolation"] = adjacent_solution_structure(state, geom, cands[k_pred], s_rows,
                                                           combine_spw, refant, minblperant, dfun)
    ip = rec["interpolation"]
    linear_kc = kc
    if ip["trigger"]:
        paired: List[Dict[str, Any]] = []
        for k in sorted(k for k in results if cands[k]["kind"] in ("int", "scan")):
            c = cands[k]
            nc = {kk: vv for kk, vv in c.items()
                  if kk not in ("index", "g2", "evaluated", "V_atm", "V_th", "V_pred", "kappa_full")}
            nc.update({"label": f"{c['label']}_nearest", "interp": "nearest", "linear_index": k,
                       "index": len(cands), "g1": dict(c["g1"])})
            if np.isfinite(r_med) and r_med > 0:
                nc.update(predict_residual_variance(state, geom, nc, dfun, r_med, combine_spw))
            nc["evaluated"] = False
            cands.append(nc)
            run_g2(nc["index"])
            pd = paired_coherence_difference(sums_of[nc["index"]][0], sums_of[k][0],
                                             sums_of[k][1])
            thr = NEAREST_PAIRED_SIGMA * pd["sigma"]
            replace = bool(np.isfinite(pd["sigma"]) and pd["delta"] > thr
                           and pd["delta"] > _PAIRED_NUMERICAL_TOL and "not_scored" not in results[nc["index"]])
            entry = {"T_s": float(c["T_s"]), "linear": c["label"], "nearest": nc["label"],
                     "C_held_linear": results[k]["C_held"],
                     "C_held_nearest": results[nc["index"]]["C_held"],
                     "delta": pd["delta"], "sigma_delta": pd["sigma"],
                     "n_jackknife": pd["n_jackknife"], "threshold": float(thr),
                     "nearest_wins": replace}
            paired.append(entry)
            nc["paired"] = {kk: entry[kk] for kk in ("delta", "sigma_delta", "threshold",
                                                     "nearest_wins")}
            if k == kc and replace:
                kc = nc["index"]
        ip["paired"] = paired
        ip["paired_rule"] = (f"the nearest variant replaces the linear candidate of the same "
                             f"interval when C_held(nearest) - C_held(linear) > "
                             f"{NEAREST_PAIRED_SIGMA:g} sigma (paired antenna delete-one "
                             f"jackknife); the interval is chosen from the linear candidates")
        if kc != linear_kc:
            e = [x for x in paired if x["linear"] == cands[linear_kc]["label"]][0]
            why += (f"; nearest interpolation replaces linear at {cands[linear_kc]['label']} "
                    f"(paired held-out coherence {e['delta']:+.4f} > {NEAREST_PAIRED_SIGMA:g} "
                    f"sigma = {e['threshold']:.4f})")
    rec["chosen"] = cands[kc]["label"] if kc is not None else None
    rec["chosen_reason"] = why
    rec["chosen_interp"] = cands[kc].get("interp", "linear")
    res = results[kc]
    # alternative spw modes at the chosen interval, on the same held-out rows
    chosen_mode = spw_m
    smode: Dict[str, Any] = {"default": spw_m, "chosen": spw_m, "alternatives": {},
                             "rule": (f"an alternative replaces the default when its held-out coherence, corrected "
                                      f"for the thermal loss of the half-data solve (C_full = C_held e^corr), "
                                      f"exceeds the default's by more than max({SPW_MODE_SIGMA:g} sigma_delta, "
                                      f"{SPW_MODE_FLOOR:g}) (paired antenna delete-one jackknife); of several, the "
                                      f"one with the largest corrected difference")}
    if spw_modes and stage >= 2 and not only_eb and "not_scored" not in res:
        c = cands[kc]
        base_sums, base_present = sums_of[kc]
        base_C = res["C_held"] * math.exp(res["corr"])
        adopted: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}      # mode: its G2 record and its G1
        for alt in spw_modes:
            alt = spw_mode(alt)
            if alt == spw_m:
                continue
            if alt == "bb" and not state.baseband_known():
                smode["alternatives"][alt] = {"scored": False, "reason": "no baseband information, or one baseband"}
                continue
            if alt == "spw" and len(s_map) <= 1:
                smode["alternatives"][alt] = {"scored": False, "reason": "one spectral window"}
                continue
            g1a = _candidate_g1(state, geom, c, alt, s_rows)
            if not g1a["pass"]:
                detail = g1a.get("reason") or f"EB median {g1a['snr_median']:.2f} < {G1_SNR_MIN:g}"
                smode["alternatives"][alt] = {"scored": False, "g1_snr_median": g1a["snr_median"],
                                              "reason": f"G1 fails with the solutions of this mode ({detail})"}
                continue
            g2a = holdout_coherence(state, geom, c, bases, splits, s_rows, alt, refant, minblperant,
                                    keep_sums=True)
            sa, pa = g2a.pop("_sums"), g2a.pop("_present")
            lca = loss_correction(state, geom, c, splits, s_rows, alt, minblperant=minblperant)
            if not scorable_loss(lca):
                smode["alternatives"][alt] = {"scored": False, "g1_snr_median": g1a["snr_median"],
                                              "reason": _not_scorable(lca)}
                continue
            pres = np.intersect1d(pa, base_present)
            pdiff = paired_coherence_difference(sa, base_sums, pres)
            delta_corr = g2a["C_held"] * math.exp(lca["corr"]) - base_C
            sig = pdiff["sigma"]
            adopt = bool(np.isfinite(sig) and sig > 0 and delta_corr > max(SPW_MODE_SIGMA * sig, SPW_MODE_FLOOR))
            z = float(delta_corr / sig) if np.isfinite(sig) and sig > 0 else None
            cia = corrected_improvement(g2a["dV_raw"], lca["corr"], c["T_s"], T_prev, corr_prev)
            entry = {"scored": True, "g1_snr_median": g1a["snr_median"], "C_held": g2a["C_held"],
                     "dV_raw": g2a["dV_raw"], "sigma": g2a["sigma"], "corr": lca["corr"], "delta_raw": pdiff["delta"], "delta_corr": float(delta_corr),
                     "sigma_delta": sig, "z": z, "n_jackknife": pdiff["n_jackknife"], "adopt": adopt,
                     "improvement_corr": cia["improvement_corr"], "sigma_variants": g2a.get("sigma_variants"),
                     "phase_sums": g2a.get("phase_sums")}
            smode["alternatives"][alt] = entry
            if adopt:
                adopted[alt] = ({"index": kc, **g2a, **lca, **cia}, g1a)
        if adopted:
            # among the alternatives that pass, the one with the larger corrected difference (the coherence gain
            # itself; z only says it is significant): in the strong-atmosphere simulations the larger z picked the
            # truly better of per-baseband / per-spw in 4 of 16 cases, the larger difference in 13
            chosen_mode = max(adopted, key=lambda m: smode["alternatives"][m]["delta_corr"])
            res, g1a = adopted[chosen_mode]
            # the chosen candidate's g1 and g2 records carry the adopted mode's numbers (the ones acceptance uses);
            # the default mode's numbers stay in g1_default_mode and g2_default_mode
            c["g1_default_mode"] = dict(c["g1"], n_solutions=c["n_solutions"], spw_mode=spw_m)
            c["g2_default_mode"] = dict(c.get("g2") or {}, spw_mode=spw_m)
            c["n_solutions"] = g1a.pop("n_solutions")
            c["g1"] = g1a
            c["g2"] = dict({k: v for k, v in res.items() if k != "index"}, spw_mode=chosen_mode)
        smode["chosen"] = chosen_mode
        if chosen_mode != spw_m:
            why += (f"; solved per {'baseband' if chosen_mode == 'bb' else 'spw'} instead of combined "
                    f"(held-out difference {smode['alternatives'][chosen_mode]['delta_corr']:+.4f}, "
                    f"{smode['alternatives'][chosen_mode]['z']:.1f} sigma)")
            rec["chosen_reason"] = why
    rec["spw_mode"] = smode
    rec["chosen_combine_spw"] = chosen_mode
    dec = acceptance(stage, res["improvement_corr"], res["sigma"])
    rec["decision"] = "apply" if dec["accept"] else ("skip" if stage == 1 else "stop")
    rec["noop"] = bool(dec.get("noop", False))     # the no-op guard
    rec["sigma_unusable"] = bool(dec.get("sigma_unusable", False))   # a non-finite sigma was not used by the gate
    rec["reason"] = dec["reason"] + (f" ({res['not_scored']})" if "not_scored" in res else "")
    if fallback is not None and fallback["used"]:
        failure = (fallback["per_spw"].get("reason") or
                   f"G1 EB median {fallback['per_spw']['snr_median']:.2f} per spw < {G1_SNR_MIN:g}")
        rec["reason"] += (f"; solved with the spws combined ({failure}, "
                          f"{fallback['combined']['snr_median']:.2f} combined)")
    rec["threshold"] = dec["threshold"]
    # record only: the held-out sigma variants of the chosen candidate and what acceptance() would decide with
    # JMIN = min(J0, JT); no decision depends on them until JMIN has been examined on real data
    sv = res.get("sigma_variants")
    rec["sigma_variants"] = dict(sv) if sv else None
    if res.get("phase_sums") is not None:
        rec["phase_sums"] = res["phase_sums"]
    if sv:
        jmin = sv.get("JMIN")
        dj = acceptance(stage, res["improvement_corr"], float("nan") if jmin is None else jmin)
        rec["shadow_decision_jmin"] = {"decision": "apply" if dj["accept"] else ("skip" if stage == 1 else "stop"),
                                       "threshold": dj["threshold"], "reason": dj["reason"],
                                       "differs": bool(dj["accept"]) != bool(dec["accept"])}
    else:
        rec["shadow_decision_jmin"] = None
    # record only: rule A2' on the rows of this stage's held-out test and on all rows
    rec["a2prime"] = a2prime_record(stage, res["improvement_corr"], pm_over_pn_held(state, splits, s_rows),
                                    pm_over_pn(state.P, s_rows), bool(dec["accept"]))
    internal["chosen"] = cands[kc]
    internal["chosen_corr"] = res["corr"]
    internal["chosen_mode"] = chosen_mode
    return rec


def spws_per_observation(obs: np.ndarray, spw: np.ndarray) -> int:
    """Median over the observations (EBs) of the number of distinct spws in a solve unit's reach, at least 1.

    A combined solve never spans observations, so the spws of the other EBs (13 EBs x 4 spws with per-EB ids: 52)
    are not combined with each other; it was the ``n_spw`` of the abolished ``spw_combine`` record.
    """
    obs = np.asarray(obs)
    spw = np.asarray(spw)
    if obs.size == 0:
        return 1
    counts = [np.unique(spw[obs == o]).size for o in np.unique(obs)]
    return max(int(np.median(counts)), 1)


def strip_internal(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a stage record without the internal objects (for justification.json)."""
    out = {k: v for k, v in rec.items() if k != "_"}
    return out


@dataclass
class GateTable:
    """Predicted SNR of every solution of a chosen candidate, for gating a gaincal table."""
    time: np.ndarray        # (n_units,)
    obs: np.ndarray
    group: np.ndarray       # spw, or -1 when spws are combined
    snr: np.ndarray         # (n_units, n_ant)
    n_times: Optional[np.ndarray] = None   # integrations per unit (matching tolerance)
    int_time: Dict[int, float] = field(default_factory=dict)
    coverage: Optional[Tuple[np.ndarray, np.ndarray]] = None   # first and last time (s) of each unit's rows
    spws: Optional[np.ndarray] = None      # (n_units, n_spw): the spws with rows in each unit


def gate_table(vs: VisSummary, geom: Geometry, cand: Dict[str, Any], s_rows: np.ndarray,
               combine_spw: bool) -> GateTable:
    """Predicted SNR per solution and antenna of the candidate chosen for production.

    G1 uses these predictions to gate each antenna and solution.
    """
    units = solution_units(vs, geom, cand, combine_spw)
    return GateTable(time=units.time, obs=units.obs, group=units.group,
                     snr=unit_snr(vs, units, s_rows), n_times=units.n_times,
                     int_time=dict(geom.int_time), coverage=unit_coverage(vs, units)[:2],
                     spws=unit_spws(vs, units))


def unit_spws(vs: VisSummary, units: Units) -> np.ndarray:
    """The spws with rows in each unit, as a bool array of shape (n_units, max spw id + 1)."""
    nu = units.time.size
    ns = int(vs.spw.max()) + 1 if vs.n_rows else 1
    out = np.zeros((nu, ns), bool)
    ok = units.of_row >= 0
    out[units.of_row[ok], vs.spw[ok]] = True
    return out


def unit_coverage(vs: VisSummary, units: Units) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per unit: the first and last time of its rows (s) and whether it spans more than one scan.

    Returns (tmin, tmax, multi_scan); a unit without rows has tmin = inf and tmax = -inf.
    """
    nu = units.time.size
    ok = units.of_row >= 0
    tmin = np.full(nu, np.inf)
    tmax = np.full(nu, -np.inf)
    np.minimum.at(tmin, units.of_row[ok], vs.time[ok])
    np.maximum.at(tmax, units.of_row[ok], vs.time[ok])
    smin = np.full(nu, np.iinfo(np.int64).max)
    smax = np.full(nu, -1)
    np.minimum.at(smin, units.of_row[ok], vs.scan[ok])
    np.maximum.at(smax, units.of_row[ok], vs.scan[ok])
    return tmin, tmax, smax > smin


def _unit_of_times(t: np.ndarray, cand: np.ndarray, unit_time: np.ndarray, tol: np.ndarray,
                   coverage: Optional[Tuple[np.ndarray, np.ndarray]], half: float) -> Tuple[np.ndarray, np.ndarray]:
    """For every time ``t`` one of the units ``cand`` and whether it is matched (:func:`match_solution_units`).

    With ``coverage`` (first, last) by the units that cover the time, without it by the nearest predicted time.
    ``unit_time``, ``tol`` and ``coverage`` are per unit, ``half`` is half an integration (s).
    """
    cand = cand[np.argsort(unit_time[cand])]
    ut = unit_time[cand]
    k = np.clip(np.searchsorted(ut, t), 0, ut.size - 1)
    km = np.clip(k - 1, 0, ut.size - 1)
    pick = np.where(np.abs(ut[km] - t) < np.abs(ut[k] - t), km, k)
    ok = np.abs(ut[pick] - t) <= tol[cand[pick]]
    if coverage is not None:
        first, last = coverage[0][cand], coverage[1][cand]
        ux, inv = np.unique(np.stack([t, pick.astype(float)]), axis=1, return_inverse=True)
        inv = np.asarray(inv).ravel()
        got = ux[1].astype(np.int64)
        n_cover = np.zeros(got.size, np.int64)
        for i in range(0, got.size, 1024):       # blocks: thousands of times against as many units
            x, near = ux[0, i:i + 1024, None], got[i:i + 1024]
            inside = (x >= first - half) & (x <= last + half)
            strict = (x >= first) & (x <= last)
            inside = np.where((np.count_nonzero(strict, axis=1) == 1)[:, None], strict, inside)
            n_in = np.count_nonzero(inside, axis=1)
            # the nearest unit of all when it covers the time, else the nearest of those that do
            move = (n_in > 0) & ~inside[np.arange(near.size), near]
            got[i:i + 1024] = np.where(move, np.argmin(np.where(inside, np.abs(x - ut), np.inf), axis=1), near)
            n_cover[i:i + 1024] = n_in
        pick, n_cover = got[inv], n_cover[inv]
        ok = (n_cover == 1) | ((n_cover > 1) & (np.abs(ut[pick] - t) <= tol[cand[pick]]))
    return cand[pick], ok


def match_solution_units(unit_time, unit_obs, unit_group, n_times, int_time: Dict[int, float], cal_time, cal_obs,
                         cal_spw, spw_baseband: Optional[Dict[int, int]] = None,
                         spws_of_unit: Optional[np.ndarray] = None,
                         coverage: Optional[Tuple[np.ndarray, np.ndarray]] = None
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the solution unit of every gaincal table row by observation, spw group and time.

    A row belongs to the unit whose data cover its TIME: ``coverage`` holds the first and last time of each unit's
    rows (:func:`unit_coverage`), widened by half an integration at both ends. gaincal's TIME of a solution over
    several scans is a mean in which a scan with a fainter model weighs less, so it can lie far from the time
    predicted here, but never outside the data. Where several units cover the TIME, the one whose first and last time
    enclose it is taken when it is the only one, and otherwise the one with the nearest predicted time, when that is
    within half the unit's integration time on source, ``0.5 it max(n_times, 1)``. A row that no unit covers, and
    every row when ``coverage`` is None, belongs to the unit with the nearest predicted time within the same limit.

    ``unit_time``, ``unit_obs``, ``unit_group``, ``n_times``: per unit the predicted time (s), the observation, the
    spw, baseband code or -1 (spws combined) and the integrations (None: 1); ``int_time``: the integration time (s)
    of each observation. ``cal_time``, ``cal_obs``, ``cal_spw``: the table's TIME (s), OBSERVATION_ID and
    SPECTRAL_WINDOW_ID. ``spw_baseband`` maps spw ids to basebands for a per-baseband table. ``spws_of_unit``
    (:func:`unit_spws`): the row is matched among the units that hold its label spw (gaincal labels a combined
    solution with a spw of its data), which tells units of the same times in different scans apart. gaincal also uses
    a spw as label that is fully flagged in the unit: a row that no unit with its label takes is matched among the
    units that no other row has reached.

    Returns the unit per row (-1 or any unit where the row is not matched), whether it is matched, and the distance
    (s) of the row's TIME from the unit's predicted time (NaN for -1).
    """
    cal_time = np.asarray(cal_time, dtype=float)
    cal_obs = np.asarray(cal_obs, dtype=np.int64)
    cal_spw = np.asarray(cal_spw, dtype=np.int64)
    unit_time = np.asarray(unit_time, dtype=float)
    unit_obs = np.asarray(unit_obs)
    unit_group = np.asarray(unit_group)
    count = np.ones(unit_time.size) if n_times is None else np.maximum(np.asarray(n_times), 1)
    if coverage is not None:
        coverage = (np.asarray(coverage[0], dtype=float), np.asarray(coverage[1], dtype=float))
    if spws_of_unit is not None:
        spws_of_unit = np.asarray(spws_of_unit, dtype=bool)
    n = cal_time.size
    unit = np.full(n, -1, np.int64)
    matched = np.zeros(n, bool)
    if bool(np.all(unit_group == -1)):
        grp = np.full(n, -1, np.int64)
    elif spw_baseband is not None:
        # a per-baseband table: its rows are labelled with one spw of each baseband
        grp = cal_obs * 10000 + np.array([int(spw_baseband.get(int(x), -1)) for x in cal_spw], dtype=np.int64)
    else:
        grp = cal_spw
    for o, g in set(zip(cal_obs.tolist(), grp.tolist())):
        rows = np.flatnonzero((cal_obs == o) & (grp == g))
        cand = np.flatnonzero((unit_obs == o) & (unit_group == g) & np.isfinite(unit_time))
        half = 0.5 * int_time.get(int(o), 1.0)
        for cover in ([coverage, None] if coverage is not None else [None]):
            rule = (unit_time, half * count, cover, half)
            rows = rows[~matched[rows]]
            for sl in np.unique(cal_spw[rows]) if spws_of_unit is not None else ():
                has = cand[spws_of_unit[cand, sl]] if 0 <= sl < spws_of_unit.shape[1] else cand[:0]
                if has.size:
                    r = rows[cal_spw[rows] == sl]
                    unit[r], matched[r] = _unit_of_times(cal_time[r], has, *rule)
            left, free = rows[~matched[rows]], cand
            if spws_of_unit is not None:
                free = np.setdiff1d(cand, unit[matched & (cal_obs == o) & (grp == g)])
            if free.size and left.size:
                unit[left], matched[left] = _unit_of_times(cal_time[left], free, *rule)
    dt = np.full(n, np.nan)
    known = unit >= 0
    dt[known] = np.abs(unit_time[unit[known]] - cal_time[known])
    return unit, matched, dt


def caltable_gate(gt: GateTable, cal_time, cal_obs, cal_spw, cal_ant,
                  threshold: float = G1_SNR_MIN, spw_baseband: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
    """Rows of a gaincal table to flag because their predicted SNR is below G1.

    With applymode 'calonly', antennas and solutions below the gate keep the previous
    stage's correction. Each row is matched to its predicted solution by :func:`match_solution_units`. A row that
    matches none is left alone and counted as ``unmatched`` (per observation in ``unmatched_per_observation``);
    ``matched`` is the mask of the matched rows.
    """
    cal_obs = np.asarray(cal_obs, dtype=np.int64)
    ant = np.asarray(cal_ant, dtype=np.int64)
    j, matched, _ = match_solution_units(gt.time, gt.obs, gt.group, gt.n_times, gt.int_time, cal_time, cal_obs, cal_spw,
                                         spw_baseband=spw_baseband, spws_of_unit=gt.spws, coverage=gt.coverage)
    matched &= (ant >= 0) & (ant < gt.snr.shape[1])
    flag = np.zeros(matched.size, bool)
    flag[matched] = gt.snr[j[matched], ant[matched]] < threshold
    lost, n_lost = np.unique(cal_obs[~matched], return_counts=True)
    return {"flag": flag, "n_flagged": int(flag.sum()), "n_rows": int(matched.size),
            "unmatched": int((~matched).sum()), "matched": matched,
            "unmatched_per_observation": {str(int(o)): int(c) for o, c in zip(lost, n_lost)}}
