#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ajisai.ampstage
===============
The amplitude self-calibration stage of mode="data" (pure numpy): solve, normalise, gate, test.

The solver and the statistical tests use NumPy. CASA integration is handled by the caller.

Data model: the per-row reduction of :class:`ajisai.solint.VisSummary` (one row = one baseline, integration and spw;
``y = sum w V M*`` and ``P = sum w |M|^2`` over the unflagged parallel hands and channels), read once from the
product MS with the final model in MODEL_DATA and every phase table already in DATA. An amplitude-only gain with
gaintype 'T' multiplies every channel and hand of a row by the same real factor ``a_i a_j``, so applying it to the
reduced row is exact: ``sum w |V - a_i a_j M|^2 = sum w |V|^2 - 2 a_i a_j Re y + (a_i a_j)^2 P``.

**Solving one candidate**

* :func:`solve_gains` / :func:`solve_units_ap`: the 'ap' solve (complex antenna gains, maximum likelihood) of every
  solution unit of :func:`ajisai.solint.solution_units`; the amplitude is ``|g|`` and the phase is not applied
  (the table written later holds phase 0);
* :func:`information_weights`: ``W_{u,i} = sum P`` over the rows of unit ``u`` that hold antenna ``i``.
  This is the weight of the model-residual diagnostic ``x``;
* :func:`normalise`: per EB (observation) and solved spw group, the W-weighted mean of ``ln a`` over the antennas and
  intervals is set to 0; a solution that is not applied counts as ``a = 1`` (this differs from CASA's solnorm, which
  spans every observation of a concatenated MS);
* :func:`gate_solutions`: G1a (``SNR_i(T) sigma_a >= AMP_GATE``) and the outliers (``|a - 1| > AMP_OUTLIER sigma_a``
  after the provisional normalisation);
* :func:`solve_amplitudes`: solve -> provisional normalisation -> outliers and gate -> final normalisation, once;
* :func:`amplitude_scatter` / :func:`even_odd_scatter`: the antenna amplitude scatter ``sigma_a`` and ``snr_eb`` of an
  EB from the even and odd integrations of every scan.

Closure uses :func:`closure_decomposition` (E3: gain-like excess G against the closure excess E_cl and its
expected absorption) and :func:`closure_change` (the change of E_cl after the stage with the remade model,
paired antenna jackknife).

The held-out test (G2a) uses :func:`heldout_residual` (held-out residual E with the Pi/2 correction and its thermal sigma from the
weights, ``_improvement_stats``; the antenna jackknife J0 and the other estimators recorded only),
:func:`paired_difference`, :func:`acceptance` (2 sigma, no floor), :func:`amplitude_candidates` and
:func:`evaluate_stage` (E1-E3, the candidates EB / scan / EB per spw, the selection rule, the decision and the
production solution of the chosen candidate).

The caller (:func:`ajisai.core.selfcal_amplitude`) integrates these results with CASA:

* Write ``evaluate_stage(...)["_"]["solution"]`` into a gaincal skeleton (solint and combine of the chosen
  candidate's ``gaincal`` entry, minsnr 0): the rows are matched to the units with :func:`ajisai.mlphase.match_rows`
  (``units``, ``int_time``; ``spws_of_unit`` from ``ajisai.mlphase.unit_spws``), CPARAM = ``amplitude`` (real,
  phase 0), FLAG = not ``good``, SNR = ``snr``; applied with applymode 'calonly', calwt False, interp 'linearperobs';
* Call :func:`evaluate_stage` from the entry point after precondition 2 (peak SNR above the combined coherent
  limit), pass the E2 exclusions (EBs that the caller excludes, ``{observation: reason}``) as ``excluded``, and replace the decision by
  ``ajisai.solint.same_data_snr_decision`` when ``acceptance == "same_data_snr"`` (the held-out numbers stay in the
  record);
* The checks after the stage call :func:`closure_change` with the summaries before and after.

Python 3.8 compatible, numpy only.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import solint as _so

# ============================================================================
# Rules (pinned by tests/test_ampstage.py)
# ============================================================================

#: Acceptance of the stage:
#: the corrected held-out improvement exceeds this many sigma (:data:`AMP_SIGMA`), with no
#: floor. About 16 % of null stages pass at 1 sigma and 2.3 % at 2 sigma.
AMP_ACCEPT_SIGMA = 2.0
#: A candidate with more parameters (scan intervals, per-spw solves) replaces the one with fewer only when their
#: paired corrected difference exceeds this many paired sigma.
AMP_SELECT_SIGMA = 2.0
#: Acceptance and selection use the parametric thermal uncertainty from _improvement_stats.
#: The antenna jackknife J0 also measures variation between antennas and caps dE/sigma near sqrt(N_ant/2).
#: J0, JT, JMIN and the split-half estimators are recorded only.
AMP_SIGMA = "parametric"
#: G1a:
#: Apply a solution only if its predicted SNR_i(T) times the EB's sigma_a reaches this threshold.
#: This limits the solution noise to half the scatter it corrects, using the same factor as E1.
AMP_GATE = 2.0
#: Outliers:
#: a solution with ``|a - 1|`` > AMP_OUTLIER sigma_a after the provisional normalisation is not applied and is
#: warned about.
AMP_OUTLIER = 5.0
#: Floor of a flux-scale check after the stage, ``|dln A| <= max(3 sigma_D, AMP_SCALE_FLOOR)``. AJISAI does not
#: make this comparison itself: the value is only written to the stage rules of the record
#: (:func:`rules_record`) for a calling pipeline that checks its flux network. Stage acceptance has no floor.
AMP_SCALE_FLOOR = 0.001
#: E1 and the scatter record (:func:`amplitude_scatter`):
#: the scatter is measurable when sigma_a x snr_eb exceeds this.
SCATTER_SIGNIFICANCE = 2.0
#: Outliers of the scatter record (:func:`amplitude_scatter`):
#: ``|g - 1|`` > 5 sqrt(robust scatter^2 + (1/SNR)^2).
SCATTER_OUTLIER_NSIGMA = 5.0
#: E3:
#: the (scan, baseline) cells with a predicted SNR below this do not enter the closure decomposition (the G1
#: value).
CLOSURE_SNR_MIN = 5.0
#: E3:
#: the EB is attempted when G - E_cl n_p / n_d exceeds this many sqrt(2 n_p).
CLOSURE_NSIGMA = 3.0
#: Skip the stage when E_cl with the remade model rises by more than this many paired sigma.
CLOSURE_AFTER_NSIGMA = 3.0
#: E3b tests whether the data/model ratio of the stage data has a smooth dependence on baseline length that antenna gains
#: cannot represent (a missing extended component, baseline-length decorrelation). Bins in log ``|uv|`` per EB.
UV_TREND_BINS = 8
#: A bin holds at least this many baselines; sparser bins are merged into their smaller neighbour.
UV_TREND_MIN_BASELINES = 3
#: The false-refusal rate of E3b per EB under thermal noise (chi-square of the binned trend in the closure space,
#: which antenna gains cannot change): the stage is not attempted when the statistic exceeds its 1 - alpha quantile.
UV_TREND_ALPHA = 1.0e-3
#: E3b is applied by :func:`evaluate_stage` unless its caller turns it off (evaluation only).
UV_TREND_TEST = True
#: The scan candidate is refused when the common time variation of its production solution exceeds this many times
#: its noise rms in some EB: source variability or a transmission
#: error that antenna amplitudes per scan would absorb; the EB candidate stays allowed.
COMMON_MODE_REFUSE_NSIGMA = 3.0
#: Largest number of iterations of the 'ap' solve (:func:`solve_gains`).
N_ITER = 200
#: Tolerance of the 'ap' solve: it stops when the largest change of a gain falls below this.
TOL = 1e-10
# A change of a chi^2 sum below this fraction of its size is rounding, not a change (solint's _PAIRED_NUMERICAL_TOL).
_NUMERICAL_TOL = 1e-9


# ============================================================================
# The 'ap' solve
# ============================================================================

def _prune(Q: np.ndarray, minblperant: int) -> np.ndarray:
    """Antennas with at least ``minblperant`` baselines to other such antennas, per unit (iterated to a fixed point)."""
    has = Q > 0
    valid = has.sum(axis=2) >= minblperant
    for _ in range(Q.shape[1] + 1):
        nb = (has & valid[:, None, :]).sum(axis=2)
        new = valid & (nb >= minblperant)
        if np.array_equal(new, valid):
            break
        valid = new
    return valid


def solve_gains(Y: np.ndarray, Q: np.ndarray, minblperant: int = 4, n_iter: int = N_ITER,
                tol: float = TOL) -> Tuple[np.ndarray, np.ndarray]:
    """Complex antenna gains ('ap') minimising ``sum_ij w |V_ij - g_i conj(g_j) M_ij|^2`` per unit.

    The 'ap' solve uses gaintype 'T' and per-unit sums. The update
    ``g_i <- sum_j Y_ij g_j / sum_j Q_ij |g_j|^2`` (alternating least squares, every second step averaged with the
    previous gains) has the least-squares gains as its fixed point. The overall phase is free and is referred to the
    antenna with the most baselines; the amplitudes are fixed by the model.

    Args:
        Y: (n_units, n_ant, n_ant) Hermitian sums ``sum w V M*`` (row i, column j = baseline i-j).
        Q: the same shape, ``sum w |M|^2`` (0 where there is no data).
        minblperant: antennas with fewer baselines to valid antennas get no solution (gaincal's default 4).
        n_iter, tol: iteration cap and the convergence tolerance on the largest change of a gain.

    Returns:
        tuple of numpy.ndarray: ``(gains, valid)``, the complex gains (n_units, n_ant), 0 where not valid, and the
        validity mask of the same shape.
    """
    Y = np.asarray(Y, dtype=complex)
    Q = np.asarray(Q, dtype=float)
    valid = _prune(Q, int(minblperant))
    mask = valid[:, :, None] & valid[:, None, :]
    Y = np.where(mask, Y, 0.0)
    Q = np.where(mask, Q, 0.0)
    g = np.where(valid, 1.0 + 0j, 0.0)
    for it in range(int(n_iter)):
        num = np.einsum("uij,uj->ui", Y, g)
        den = np.einsum("uij,uj->ui", Q, np.abs(g) ** 2)
        new = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        if it % 2 == 1:
            new = 0.5 * (new + g)
        delta = float(np.max(np.abs(new - g))) if new.size else 0.0
        g = new
        if delta < tol:
            break
    valid = valid & np.isfinite(g) & (np.abs(g) > 0)
    nb = (Q > 0).sum(axis=2)
    for u in range(g.shape[0]):
        if valid[u].any():
            ref = int(np.argmax(np.where(valid[u], nb[u], -1)))
            g[u] = g[u] * np.exp(-1j * np.angle(g[u, ref]))
    return np.where(valid, g, 0.0), valid


def solve_units_ap(vs: "_so.VisSummary", units: "_so.Units", y: np.ndarray, P: np.ndarray, rows: np.ndarray,
                   minblperant: int = 4, batch: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """The 'ap' solve of every solution unit on the selected rows.

    Each unit's (n_ant, n_ant) sums are formed from its selected rows: ``y`` of a row and its conjugate fill
    the two entries of the row's baseline, ``P`` fills both.

    Args:
        vs: the visibility summary (rows, antennas).
        units: solution units of a candidate (:func:`ajisai.solint.solution_units`).
        y: per-row ``sum w V M*`` (complex; the full band or one band half).
        P: per-row ``sum w |M|^2`` (the same band); rows with ``P`` not positive are left out.
        rows: bool mask of the rows used.
        minblperant: see :func:`solve_gains`.
        batch: number of solution units solved together in one vectorised block. It bounds the memory of the
            (batch, n_ant, n_ant) sums; every unit is solved on its own, but a batch iterates until its
            largest update is below the tolerance or the iteration limit is reached. Results of different batch
            sizes can therefore differ slightly, by more than the tolerance.

    Returns:
        tuple of numpy.ndarray: ``(gains, valid)`` of shape (n_units, n_ant), as :func:`solve_gains`.
    """
    n_ant = vs.n_ant
    nu = units.time.size
    g = np.zeros((nu, n_ant), dtype=complex)
    valid = np.zeros((nu, n_ant), dtype=bool)
    sel = np.flatnonzero(np.asarray(rows, bool) & (units.of_row >= 0) & (np.asarray(P) > 0))
    u_of = units.of_row[sel]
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
        gg, vv = solve_gains(Ym, Qm, minblperant)
        g[u0:u1] = gg
        valid[u0:u1] = vv
    return g, valid


def information_weights(vs: "_so.VisSummary", units: "_so.Units", rows: Optional[np.ndarray] = None,
                        P: Optional[np.ndarray] = None) -> np.ndarray:
    """``W_{u,i}``: the sum of ``P = sum w |M|^2`` over the rows of unit ``u`` that hold antenna ``i``.

    The weight includes both hands and every channel, as in the model-residual diagnostic ``x``.
    ``rows`` (bool) restricts the rows, ``P`` replaces ``vs.P`` (a band half). Returns
    (n_units, n_ant). Since every row holds two antennas, ``sum_{u,i} W = 2 sum_rows P``.
    """
    P = vs.P if P is None else np.asarray(P, dtype=float)
    use = (np.ones(vs.n_rows, bool) if rows is None else np.asarray(rows, bool)) & (units.of_row >= 0)
    n_ant = vs.n_ant
    nu = units.time.size
    u = np.where(use, units.of_row, 0)
    w = np.where(use, P, 0.0)
    acc = (np.bincount(u * n_ant + vs.a1, w, nu * n_ant) + np.bincount(u * n_ant + vs.a2, w, nu * n_ant))
    return acc.reshape(nu, n_ant)


def _unit_keys(units: "_so.Units") -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Code of every unit's (observation, spw group) and the list of the distinct pairs (code order)."""
    if units.time.size == 0:
        return np.zeros(0, np.int64), []
    pairs = np.stack([np.asarray(units.obs, np.int64), np.asarray(units.group, np.int64)])
    uk, inv = np.unique(pairs, axis=1, return_inverse=True)
    return np.asarray(inv).ravel(), [(int(o), int(g)) for o, g in zip(uk[0], uk[1])]


def normalise(amp: np.ndarray, applied: np.ndarray, W: np.ndarray, units: "_so.Units",
              on_rows: Optional[Tuple["_so.VisSummary", np.ndarray, np.ndarray]] = None
              ) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], Dict[str, Any]]]:
    """Normalise with one factor ``c`` per EB (observation) and solved spw group.

    ``ln c`` makes the W-weighted mean of ``ln`` of the applied values over every antenna and
    interval of the EB and group 0, a solution that is not applied counting as ``a = 1`` (``ln a = 0``: the
    calonly table keeps amplitude 1 there, which no ``c`` can move). Hence ``ln c = sum_applied W ln a / sum_applied
    W``, the applied values are ``a / c`` and the W-weighted geometric mean of the baseline corrections
    ``1/(a_i a_j)`` is 1 when each row takes one solution of its own unit (:func:`correction_means`; ``on_rows``
    covers the other cases). Spws solved together give one factor per EB; spws
    solved apart one per spw, which keeps the spw ratios of the EB. Not CASA's solnorm (it normalises across every
    observation of a concatenated MS), not an unweighted antenna mean (low-SNR antennas that absorbed missing model
    flux drag it), not a per-antenna mean (it would remove the static errors the stage is for).

    Args:
        amp: (n_units, n_ant) solved amplitudes.
        applied: (n_units, n_ant) bool, the solutions to be applied (the others count as 1).
        W: (n_units, n_ant) information weights (:func:`information_weights`).
        units: the solution units (their ``obs`` and ``group``).
        on_rows: (summary, row mask, P per row). When solutions are interpolated in time or partly not applied, the
            corrections of the rows differ from the solutions; ``ln c`` is then the P-weighted mean of ``ln`` over
            the ends of these rows that the applied table corrects (:func:`row_amplitudes`), so that the weighted
            geometric mean of the corrections of the rows is exactly 1. The two agree when every row takes one
            solution of its own unit.

    Returns:
        tuple: ``(values, ln_c, record)``. ``values`` (n_units, n_ant) is ``a / c`` where applied and 1
        elsewhere; ``ln_c`` is the factor of each unit; ``record`` is keyed by (observation, group) and holds
        ``ln_c``, the numbers of solutions present (W > 0) and applied, the applied share of W and the W-weighted mean of ``ln`` of the values over every solution present (0 up to rounding without ``on_rows``).
    """
    amp = np.asarray(amp, dtype=float)
    ok = np.asarray(applied, bool) & np.isfinite(amp) & (amp > 0)
    W = np.asarray(W, dtype=float)
    code, pairs = _unit_keys(units)
    ln = np.where(ok, np.log(np.where(ok, amp, 1.0)), 0.0)
    wa = np.where(ok, W, 0.0)
    nk = len(pairs)
    num = np.bincount(code, (wa * ln).sum(axis=1), nk) if nk else np.zeros(0)
    den = np.bincount(code, wa.sum(axis=1), nk) if nk else np.zeros(0)
    if on_rows is not None and nk:
        num, den = _row_log_sums(on_rows, units, np.where(ok, amp, 1.0), ok, code, nk)
    lnc_k = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    lnc_u = lnc_k[code] if nk else np.zeros(0)
    values = np.where(ok, amp * np.exp(-lnc_u)[:, None], 1.0)
    present = W > 0
    lnv = np.log(values)
    rec: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for k, (o, g) in enumerate(pairs):
        uk = code == k
        wp = np.where(present[uk], W[uk], 0.0)
        tot = float(wp.sum())
        rec[(o, g)] = {"ln_c": float(lnc_k[k]), "c": float(math.exp(lnc_k[k])),
                       "n_present": int(present[uk].sum()), "n_applied": int((ok[uk] & present[uk]).sum()),
                       "applied_weight_fraction": (float(wa[uk].sum()) / tot) if tot > 0 else None,
                       "mean_ln_after": (float(np.sum(wp * lnv[uk])) / tot) if tot > 0 else None}
    return values, lnc_u, rec


def _row_log_sums(on_rows: Tuple["_so.VisSummary", np.ndarray, np.ndarray], units: "_so.Units", values: np.ndarray,
                  good: np.ndarray, code: np.ndarray, nk: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per (EB, group) key ``code`` of the units: ``sum P ln a`` and ``sum P`` over the row ends that the applied
    solutions correct (interpolated as in :func:`row_amplitudes`)."""
    vs, rows, P = on_rows
    use = np.asarray(rows, bool) & (units.of_row >= 0) & (np.asarray(P) > 0)
    k = code[np.where(use, units.of_row, 0)]
    num, den = np.zeros(nk), np.zeros(nk)
    for a, ok, _ in _row_ends(vs, units, values, good):
        w = np.where(use & ok, P, 0.0)
        num += np.bincount(k, w * np.log(a), nk)
        den += np.bincount(k, w, nk)
    return num, den


def correction_means(vs: "_so.VisSummary", units: "_so.Units", values: np.ndarray,
                     rows: Optional[np.ndarray] = None, P: Optional[np.ndarray] = None,
                     good: Optional[np.ndarray] = None) -> Dict[Tuple[int, int], Dict[str, Optional[float]]]:
    """P-weighted geometric and arithmetic means of the baseline corrections ``1/(a_i a_j)`` per (EB, group).

    Record both means. After a normalisation with the same rows, weights and applied solutions the geometric mean is 1
    and the arithmetic mean is ``1 + O(sigma_a^2)``. Each row takes the values as the table applies them (:func:`row_amplitudes`; ``good``:
    the applied solutions, every solution by default). ``rows`` and ``P`` as in :func:`information_weights`.
    """
    if units.time.size == 0:
        return {}
    P = vs.P if P is None else np.asarray(P, dtype=float)
    use = (np.ones(vs.n_rows, bool) if rows is None else np.asarray(rows, bool)) & (units.of_row >= 0) & (P > 0)
    u = np.where(use, units.of_row, 0)
    corr = 1.0 / row_amplitudes(vs, units, values, np.ones(values.shape, bool) if good is None else good)[0]
    code, pairs = _unit_keys(units)
    rcode = np.where(use, code[u], -1)
    out: Dict[Tuple[int, int], Dict[str, Optional[float]]] = {}
    for k, key in enumerate(pairs):
        sel = rcode == k
        w = P[sel]
        tot = float(w.sum())
        if tot <= 0:
            out[key] = {"geometric_mean_after": None, "arithmetic_mean_after": None}
            continue
        out[key] = {"geometric_mean_after": float(math.exp(np.sum(w * np.log(corr[sel])) / tot)),
                    "arithmetic_mean_after": float(np.sum(w * corr[sel]) / tot)}
    return out


def gate_solutions(amp_prov: np.ndarray, valid: np.ndarray, snr: np.ndarray, sigma_a_unit: np.ndarray
                   ) -> Dict[str, np.ndarray]:
    """Apply the G1a gate and identify outliers.

    G1a: ``snr * sigma_a >= AMP_GATE`` (``snr`` the predicted SNR_i(T) = r_i sqrt(T) of the
    solution from the model and the weights; its fractional amplitude error is 1/SNR, so the solution noise is at
    most half the scatter it corrects). Outlier: ``|a - 1| > AMP_OUTLIER sigma_a`` with ``a`` provisionally
    normalised. A unit whose EB has no measured positive sigma_a passes nothing.

    Args:
        amp_prov: (n_units, n_ant) provisionally normalised amplitudes.
        valid: (n_units, n_ant) solutions that exist.
        snr: (n_units, n_ant) predicted SNR (G1a).
        sigma_a_unit: (n_units,) sigma_a of each unit's EB (NaN: not measured).

    Returns:
        ``good`` (applied), ``gated_snr`` (valid, failing G1a) and ``outlier`` (valid, passing G1a, an outlier).
    """
    s = np.asarray(sigma_a_unit, dtype=float)
    sig = np.where(np.isfinite(s) & (s > 0), s, 0.0)[:, None]
    valid = np.asarray(valid, bool)
    g1a = valid & (np.asarray(snr, float) * sig >= AMP_GATE) & (sig > 0)
    outlier = g1a & ~(np.abs(np.asarray(amp_prov, float) - 1.0) <= AMP_OUTLIER * sig)
    return {"good": g1a & ~outlier, "gated_snr": valid & ~g1a, "outlier": outlier}


def solve_amplitudes(vs: "_so.VisSummary", geom: "_so.Geometry", cand: Dict[str, Any], mode: str,
                     sigma_a: Dict[int, Optional[float]], s_rows: np.ndarray, rows: Optional[np.ndarray] = None,
                     half: Optional[int] = None, obs: Optional[Sequence[int]] = None,
                     minblperant: int = 4) -> Dict[str, Any]:
    """One candidate's amplitude solution: solve, provisional normalisation, outliers and G1a, final normalisation.

    Perform these steps once, in order. The units are those gaincal makes for ``cand`` and the spw
    mode ``mode`` ("all": spws solved together; "spw": per spw), :func:`ajisai.solint.solution_units`. G1a uses the
    full-data predicted SNR of each solution (``unit_snr`` over every row of the unit), the production value, also
    when the solve uses only training rows (as G2's training solutions do); ``snr`` is the predicted SNR of the
    solution itself (its rows and band). The EBs not in ``obs`` are not solved (their values stay 1).

    Args:
        vs, geom: the summary of the state and its time geometry.
        cand: a candidate of :func:`amplitude_candidates` (kind "eb" or "scan").
        mode: "all" or "spw".
        sigma_a: {observation: sigma_a} (None or missing: not measured, nothing passes G1a).
        s_rows: per-row noise scale (:func:`ajisai.solint.noise_scale`).
        rows: rows to solve from (None: all; a G2 training half).
        half: band half to solve from (None: the full band).
        obs: the observations to solve (None: all).
        minblperant: see :func:`solve_gains`.

    Returns:
        A dict with ``units``, ``gains`` (complex, the phases are not applied), ``amp`` (``|g|``), ``valid``, ``W``,
        ``snr_gate``, ``snr``, ``provisional`` (amplitudes / provisional factor), ``good`` (applied), ``gated_snr``,
        ``outlier``, ``amplitude`` (the values to apply: a / c, 1 where not applied), ``ln_c`` (per unit),
        ``normalisation`` (per (observation, group), :func:`normalise` and :func:`correction_means`).
    """
    units = _so.solution_units(vs, geom, cand, mode, rows=rows)
    y, P = (vs.y, vs.P) if half is None else (vs.y_half[half], vs.P_half[half])
    use = np.ones(vs.n_rows, bool) if rows is None else np.asarray(rows, bool).copy()
    if obs is not None:
        use &= np.isin(vs.obs, np.asarray(list(obs), dtype=np.int64))
    g, valid = solve_units_ap(vs, units, y, P, use, minblperant)
    amp = np.abs(g)
    W = information_weights(vs, units, use, P)
    valid = valid & (W > 0)
    snr_gate = _so.unit_snr(vs, units, s_rows)
    snr_own = _so.unit_snr(vs, units, s_rows, rows=use, P=P)
    sig_u = np.array([np.nan if sigma_a.get(int(o)) is None else float(sigma_a[int(o)]) for o in units.obs])
    prov, lnc0, _ = normalise(amp, valid, W, units)
    gates = gate_solutions(np.where(valid, prov, 1.0), valid, snr_gate, sig_u)
    values, lnc, norm = normalise(amp, gates["good"], W, units, on_rows=(vs, use, P))
    means = correction_means(vs, units, values, use, P, gates["good"])
    for key, m in means.items():
        norm.setdefault(key, {}).update(m)
    return {"units": units, "mode": mode, "cand": cand, "gains": g, "amp": amp, "valid": valid, "W": W,
            "snr_gate": snr_gate, "snr": snr_own, "sigma_a_unit": sig_u, "provisional": prov,
            "ln_c_provisional": lnc0, "good": gates["good"], "gated_snr": gates["gated_snr"],
            "outlier": gates["outlier"], "amplitude": values, "ln_c": lnc, "normalisation": norm}


def engine_gate_mask(j: np.ndarray, ok: np.ndarray, ant: np.ndarray, flagged: np.ndarray, n_units: int,
                     n_ant: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The solutions an applied amplitude table applies, as a (n_units, n_ant) mask of the units of another summary of
    the same observations (the line re-solve).

    ``j``, ``ok``: the unit of every table row and whether it was matched (:func:`ajisai.mlphase.match_rows` against the
    units of the summary); ``ant``: ANTENNA1 of the rows; ``flagged``: the row's solution flagged in every polarization
    and channel (not applied: the G1a gate, an outlier, an EB not attempted). Returns the mask and the counts (rows,
    matched, applied rows, applied rows not matched). Pure."""
    j = np.asarray(j, np.int64)
    ok = np.asarray(ok, bool)
    a = np.asarray(ant, np.int64)
    use = ok & ~np.asarray(flagged, bool)
    good = np.zeros((int(n_units), int(n_ant)), bool)
    good[j[use], a[use]] = True
    return good, {"n_rows": int(ok.size), "n_matched": int(ok.sum()), "n_applied_rows": int(use.sum()),
                  "n_applied_unmatched": int((~ok & ~np.asarray(flagged, bool)).sum())}


def resolve_amplitudes(vs: "_so.VisSummary", geom: "_so.Geometry", cand: Dict[str, Any], mode: str,
                       good_engine: np.ndarray, s_rows: Optional[np.ndarray] = None, minblperant: int = 4,
                       units: Optional["_so.Units"] = None) -> Dict[str, Any]:
    """The amplitude stage solved again on other data of the same observations, with the gates copied: the line
    re-solve.

    Use the engine table's intervals, solved spw groups and gate flags. Solve only the values
    again and normalise once per EB and solved spw group. The units are those
    of ``cand`` and ``mode`` on ``vs`` (:func:`ajisai.solint.solution_units`; ``units`` when the caller made them).
    A solution is applied when the engine's table applied it (``good_engine``, :func:`engine_gate_mask`) and the data
    give one (``lost`` otherwise: amplitude 1, counted); the G1a gate and the outlier test are not run again (the
    gates are the engine's, from the continuum data). The values are normalised by :func:`normalise` with the
    information weights W of these data.

    Returns ``units``, ``mode``, ``cand``, ``amp``, ``valid``, ``W``, ``good``, ``lost``, ``snr`` (predicted, the
    table's SNR column), ``amplitude`` (a / c where applied, 1 elsewhere), ``ln_c`` per unit and ``normalisation`` per
    (observation, group) with the geometric and arithmetic means after."""
    if units is None:
        units = _so.solution_units(vs, geom, cand, mode)
    use = np.ones(vs.n_rows, bool)
    g, valid = solve_units_ap(vs, units, vs.y, vs.P, use, minblperant)
    amp = np.abs(g)
    W = information_weights(vs, units, use)
    valid = valid & (W > 0)
    ge = np.asarray(good_engine, bool)
    if ge.shape != valid.shape:
        raise ValueError(f"the engine's gate mask has shape {ge.shape}, the units of the data {valid.shape}")
    good = ge & valid
    values, lnc, norm = normalise(amp, good, W, units, on_rows=(vs, use, vs.P))
    for key, m in correction_means(vs, units, values, use, good=good).items():
        norm.setdefault(key, {}).update(m)
    if s_rows is None:
        s_rows = _so._s_rows(vs, _so.noise_scale(vs, geom))
    snr = _so.unit_snr(vs, units, s_rows)
    return {"units": units, "mode": mode, "cand": cand, "amp": amp, "valid": valid, "W": W, "good": good,
            "lost": ge & ~valid, "snr": snr, "amplitude": values, "ln_c": lnc, "normalisation": norm}


def resolve_summary(sol: Dict[str, Any], obs: int) -> Dict[str, Any]:
    """Per-EB numbers of a line re-solve (:func:`resolve_amplitudes`): solutions present, applied, lost (the engine
    applied one, these data give none), the normalisation per solved spw group and the applied amplitudes. Pure."""
    units = sol["units"]
    uo = np.asarray(units.obs) == obs
    W = sol["W"][uo]
    good = sol["good"][uo]
    vals = sol["amplitude"][uo][good]
    rec: Dict[str, Any] = {"n_solutions": int((W > 0).sum()), "n_applied": int(good.sum()),
                           "n_lost": int(sol["lost"][uo].sum()),
                           "normalisation": {"ln_c": {}, "geometric_mean_after": {}, "arithmetic_mean_after": {}},
                           "antenna_amplitude": ({"min": float(vals.min()), "max": float(vals.max()),
                                                  "rms": float(np.sqrt(np.mean((vals - 1.0) ** 2)))}
                                                 if vals.size else {"min": None, "max": None, "rms": None})}
    for (o, g), n in sol["normalisation"].items():
        if o != obs:
            continue
        lab = _group_label(g)
        for k in ("ln_c", "geometric_mean_after", "arithmetic_mean_after"):
            rec["normalisation"][k][lab] = n.get(k)
    return rec


# ============================================================================
# Even/odd antenna amplitude scatter
# ============================================================================

def amplitude_scatter(g_even: Sequence[float], g_odd: Sequence[float], snr: Optional[Sequence[float]] = None,
                      distance_m: Optional[Sequence[float]] = None,
                      antennas: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The antenna amplitude scatter beyond the thermal noise from two amplitude solutions of the same antennas (one
    per half of the integrations).

    The amplitudes are normalised by
    the median of the mean of the halves, the scatter is 1.4826 x MAD (of the mean of the halves about 1 for the
    total, of the difference of the halves, divided by sqrt(2) for one half and by 2 for their mean, for the thermal part), and the antennas whose amplitude departs from 1 by
    more than ``SCATTER_OUTLIER_NSIGMA`` x sqrt(total scatter^2 + their own thermal error^2 (1/SNR)) are listed as
    ``outliers`` with their SNR and distance from the array centre: the robust scatter is not pulled by them.
    ``sigma_a`` is the excess of the robust total scatter over the thermal part (the positive part: near the thermal
    limit it is biased up, so the DR limit is conservative), ``snr_eb`` the amplitude SNR of the full-EB solution (1 /
    its thermal scatter). ``low_snr_gain_ratio`` (median gain of the half of the antennas with the lower SNR over the
    other half) records a mismatch on the low-SNR (long) baselines as one number.

    Args:
        g_even, g_odd: the amplitudes ``|g|`` per antenna of the two halves (same order).
        snr: the antennas' solution SNR (None: unknown).
        distance_m: their distance from the array centre (m; None: unknown).
        antennas: their ids (None: 0..n-1).

    Returns:
        dict: the record (``n_ant``, ``sigma_a``, ``sigma_thermal_half``, ``snr_eb``, ``sigma_total``,
        ``sigma_a_times_snr``, ``significant``, ``outliers``, ``rule`` and, with at least 6 antennas of known SNR
        and 2 on each side of their median, ``low_snr_gain_ratio``). With fewer than 4 antennas with a finite positive
        amplitude in both halves the record is shorter and ``sigma_a`` is None. Pure.
    """
    e = np.asarray(g_even, float)
    o = np.asarray(g_odd, float)
    n0 = e.size
    sn = np.asarray(snr, float) if snr is not None else np.full(n0, np.nan)
    d = np.asarray(distance_m, float) if distance_m is not None else np.full(n0, np.nan)
    ids = np.asarray(antennas) if antennas is not None else np.arange(n0)
    ok = np.isfinite(e) & np.isfinite(o) & (e > 0) & (o > 0)
    e, o, sn, d, ids = e[ok], o[ok], sn[ok], d[ok], ids[ok]
    n = int(e.size)
    if n < 4:
        return {"n_ant": n, "sigma_a": None, "sigma_thermal_half": None, "snr_eb": None, "significant": False,
                "note": "fewer than 4 antennas with amplitude solutions in both halves"}
    m = (e + o) / 2.0
    med = float(np.median(m))
    e = e / med
    o = o / med
    m = m / med                                                # normalised to a median of 1

    def mad(x):
        return 1.4826 * float(np.median(np.abs(x - np.median(x))))
    var_th_half = mad(e - o) ** 2 / 2.0                        # thermal variance of one half's amplitude
    s_tot = mad(m - 1.0)                                       # robust total scatter of the mean of the halves
    var_a = max(s_tot ** 2 - var_th_half / 2.0, 0.0)           # the positive part
    sigma_a = math.sqrt(var_a)
    sigma_th_full = math.sqrt(var_th_half / 2.0)
    snr_eb = 1.0 / sigma_th_full if sigma_th_full > 0 else float("inf")
    own = np.where(np.isfinite(sn) & (sn > 0), 1.0 / np.where(sn > 0, sn, 1.0), sigma_th_full)
    thr = SCATTER_OUTLIER_NSIGMA * np.sqrt(s_tot ** 2 + own ** 2)
    out_i = np.where(np.abs(m - 1.0) > thr)[0]
    outliers = [{"antenna": int(ids[k]), "gain": float(m[k]), "snr": (float(sn[k]) if np.isfinite(sn[k]) else None),
                 "distance_m": (float(d[k]) if np.isfinite(d[k]) else None)} for k in out_i]
    outliers.sort(key=lambda r: -abs(r["gain"] - 1.0))
    rec: Dict[str, Any] = {
        "n_ant": n, "sigma_a": sigma_a, "sigma_thermal_half": math.sqrt(var_th_half),
        "snr_eb": snr_eb, "sigma_total": s_tot, "normalisation": "median of the mean of the halves",
        "sigma_a_times_snr": sigma_a * snr_eb if math.isfinite(snr_eb) else None,
        "significant": (bool(sigma_a * snr_eb > SCATTER_SIGNIFICANCE) if math.isfinite(snr_eb)
                        else bool(sigma_a > 0)),
        "outliers": {"n": len(outliers), "fraction": len(outliers) / n, "antennas": outliers,
                     "rule": f"|g - 1| > {SCATTER_OUTLIER_NSIGMA:g} x sqrt(robust scatter^2 + (1/SNR)^2)",
                     "note": "gains well above 1 at antennas of low SNR: the data exceed the model on "
                             "those antennas' baselines (compact flux the model lacks, or noise made "
                             "coherent by the phase self-cal), not an antenna gain error"},
        "rule": f"sigma_a = robust (MAD) scatter of the antenna amplitudes beyond the thermal part, the "
                f"outliers listed apart; significant when sigma_a x snr_eb > {SCATTER_SIGNIFICANCE:g}"}
    good = np.isfinite(sn) & (sn > 0)
    if good.sum() >= 6:
        cut = float(np.median(sn[good]))
        lo, hi = m[good & (sn < cut)], m[good & (sn >= cut)]
        if lo.size >= 2 and hi.size >= 2:
            rec["low_snr_gain_ratio"] = {"value": float(np.median(lo) / np.median(hi)), "snr_cut": cut,
                                         "n_low": int(lo.size), "n_high": int(hi.size),
                                         "note": "median gain of the lower-SNR half of the antennas over that of the "
                                                 "higher-SNR half; above 1 when the data exceed the model on the "
                                                 "low-SNR (long) baselines"}
    return rec


def eb_candidate(geom: "_so.Geometry") -> Dict[str, Any]:
    """The candidate of one solution per EB (``solint='inf'``, ``combine='scan'``) of
    ``ajisai.solint.geometry_candidates``."""
    return dict([c for c in _so.geometry_candidates(geom) if c["kind"] == "eb"][0])


def even_odd_scatter(vs: "_so.VisSummary", geom: "_so.Geometry", s_rows: Optional[np.ndarray] = None,
                     minblperant: int = 4, minsnr: float = _so.GAINCAL_MINSNR,
                     distance_m: Optional[Dict[int, float]] = None) -> Dict[int, Dict[str, Any]]:
    """sigma_a and snr_eb of every EB from the even and the odd integrations of every scan.

    Solve once per EB on each half with spws and scans combined and a default minsnr of 3.
    Precondition 2 and E1 use these measurements. The halves follow the G2 time split
    (:func:`ajisai.solint.make_splits`: the parity of the integration slot within its scan). Each half is
    solved by :func:`solve_units_ap` ('ap' on data whose phases are already calibrated, which for the amplitudes is
    equivalent to an amplitude-only solve), a solution counts when its predicted SNR on the half is at least ``minsnr`` (gaincal's
    floor), and :func:`amplitude_scatter` gives the record. No solnorm is applied: a factor common to one
    half changes the record only at second order (the scatter is normalised by the median and the MAD is centred).

    Args:
        vs, geom: the summary of the product (final model) and its time geometry.
        s_rows: per-row noise scale (None: measured with :func:`ajisai.solint.noise_scale`).
        minblperant: see :func:`solve_gains`.
        minsnr: the floor of a half's predicted SNR.
        distance_m: {antenna: distance from the array centre (m)} for the outlier record (optional).

    Returns:
        dict: {observation: :func:`amplitude_scatter` record with ``observation_id`` and ``antennas``}, every observation of
        the summary included (``sigma_a`` None when fewer than 4 antennas are solved in both halves).
    """
    if s_rows is None:
        s_rows = _so._s_rows(vs, _so.noise_scale(vs, geom))
    cand = eb_candidate(geom)
    amps: Dict[int, Dict[int, Dict[int, float]]] = {0: {}, 1: {}}
    snrs: Dict[int, Dict[int, Dict[int, float]]] = {0: {}, 1: {}}
    for parity, sp in enumerate(_so.make_splits(vs, geom, "time")):   # split 0 trains on the even integrations
        units = _so.solution_units(vs, geom, cand, "all", rows=sp.train)
        g, valid = solve_units_ap(vs, units, vs.y, vs.P, sp.train, minblperant)
        snr = _so.unit_snr(vs, units, s_rows, rows=sp.train)
        ok = valid & (snr >= minsnr)
        for u in range(units.time.size):
            o = int(units.obs[u])
            for a in np.flatnonzero(ok[u]):
                amps[parity].setdefault(o, {})[int(a)] = float(abs(g[u, a]))
                snrs[parity].setdefault(o, {})[int(a)] = float(snr[u, a])
    dist = distance_m or {}
    out: Dict[int, Dict[str, Any]] = {}
    for o in sorted(int(x) for x in np.unique(vs.obs)):
        e, od = amps[0].get(o, {}), amps[1].get(o, {})
        common = sorted(set(e) & set(od))
        rec = amplitude_scatter([e[a] for a in common], [od[a] for a in common],
                                [min(snrs[0][o][a], snrs[1][o][a]) for a in common],
                                [float(dist.get(a, float("nan"))) for a in common], common)
        if not common:
            rec["note"] = ("no antenna with amplitude solutions in both halves (every solution of the EB below the "
                           f"SNR floor {minsnr:g} or without {minblperant} baselines in at least one half): sigma_a "
                           "not measured")
        rec["observation_id"] = o
        rec["antennas"] = common
        out[o] = rec
    return out


# ============================================================================
# The closure decomposition (E3) and its change after the stage
# ============================================================================

def closure_cells(vs: "_so.VisSummary", s_rows: np.ndarray, obs: int,
                  rows: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Scan-averaged data/model ratios of one EB per (scan, baseline), spws combined.

    E3 uses the scan average ``rho_ij = Re sum w V M* / sum w |M|^2`` for cells with predicted
    SNR >= CLOSURE_SNR_MIN. A row's ``Re y`` has the noise variance ``s P`` (:func:`ajisai.solint.noise_scale`), so
    a cell has ``Var(rho) = sum s P / (sum P)^2`` and the predicted SNR ``sum P / sqrt(sum s P)``. ``ok`` marks the
    cells that enter: SNR >= CLOSURE_SNR_MIN and ``rho > 0`` (its logarithm is taken).

    Returns:
        dict of numpy.ndarray: one value per cell under ``scan``, ``a1``, ``a2``, ``rho``, ``var`` (of rho),
        ``snr`` and ``ok``.
    """
    s_rows = np.asarray(s_rows, dtype=float)
    sel = (vs.obs == obs) & (vs.P > 0) & np.isfinite(vs.y) & np.isfinite(s_rows) & (s_rows > 0)
    if rows is not None:
        sel &= np.asarray(rows, bool)
    idx = np.flatnonzero(sel)
    if idx.size == 0:
        z = np.zeros(0)
        zi = np.zeros(0, np.int64)
        return {"scan": zi, "a1": zi, "a2": zi, "rho": z, "var": z, "snr": z, "ok": np.zeros(0, bool)}
    keys = np.stack([vs.scan[idx], vs.a1[idx], vs.a2[idx]])
    uk, inv = np.unique(keys, axis=1, return_inverse=True)
    inv = np.asarray(inv).ravel()
    m = uk.shape[1]
    re = np.bincount(inv, vs.y.real[idx], m)
    P = np.bincount(inv, vs.P[idx], m)
    sP = np.bincount(inv, s_rows[idx] * vs.P[idx], m)
    rho = re / P
    var = sP / P ** 2
    snr = P / np.sqrt(sP)
    ok = (snr >= CLOSURE_SNR_MIN) & np.isfinite(rho) & (rho > 0)
    return {"scan": uk[0], "a1": uk[1], "a2": uk[2], "rho": rho, "var": var, "snr": snr, "ok": ok}


def _closure_fit(scan: np.ndarray, a1: np.ndarray, a2: np.ndarray, lnr: np.ndarray, w: np.ndarray,
                 drop: Optional[int] = None) -> Dict[str, Any]:
    """R0 (one factor for the EB) and R1 (``ln a_i + ln a_j`` per scan) of weighted least squares on ``ln rho``.

    ``rank`` is the number of independent parameters of the per-scan model (the rank of its design matrix, scan by
    scan: the antennas of a connected baseline graph with an odd cycle); ``drop`` leaves out the cells of one
    antenna (the jackknife).
    """
    keep = np.ones(lnr.size, bool) if drop is None else (a1 != drop) & (a2 != drop)
    sc, i, j, b, ww = scan[keep], a1[keep], a2[keep], lnr[keep], w[keep]
    n = int(b.size)
    if n == 0:
        return {"R0": 0.0, "R1": 0.0, "rank": 0, "n": 0}
    c = float(np.sum(ww * b) / np.sum(ww))
    R0 = float(np.sum(ww * (b - c) ** 2))
    R1 = 0.0
    rank = 0
    for s in np.unique(sc):
        m = np.flatnonzero(sc == s)
        ants, inv = np.unique(np.concatenate([i[m], j[m]]), return_inverse=True)
        inv = np.asarray(inv).ravel()
        k = m.size
        A = np.zeros((k, ants.size))
        r = np.arange(k)
        A[r, inv[:k]] += 1.0
        A[r, inv[k:]] += 1.0
        rank += int(np.linalg.matrix_rank(A))
        sw = np.sqrt(ww[m])
        x = np.linalg.lstsq(A * sw[:, None], b[m] * sw, rcond=None)[0]
        res = (b[m] - A @ x) * sw
        R1 += float(res @ res)
    return {"R0": R0, "R1": R1, "rank": rank, "n": n}


def _cell_arrays(cells: Dict[str, np.ndarray], ok: np.ndarray) -> Tuple[np.ndarray, ...]:
    rho = cells["rho"][ok]
    return (cells["scan"][ok], cells["a1"][ok], cells["a2"][ok], np.log(rho), rho ** 2 / cells["var"][ok])


def _decomposition(fit: Dict[str, Any]) -> Dict[str, Any]:
    n_p = int(fit["rank"]) - 1
    n_d = int(fit["n"]) - int(fit["rank"])
    G = fit["R0"] - fit["R1"] - n_p
    E = fit["R1"] - n_d
    absorb = E * n_p / n_d if n_d > 0 else float("nan")
    stat = G - absorb
    thr = CLOSURE_NSIGMA * math.sqrt(2.0 * n_p) if n_p > 0 else float("nan")
    ok = bool(n_p > 0 and n_d > 0 and np.isfinite(stat) and stat > thr)
    return {"G": float(G), "E_cl": float(E), "R0": float(fit["R0"]), "R1": float(fit["R1"]), "n_p": n_p, "n_d": n_d,
            "sigma_G": math.sqrt(2.0 * n_p) if n_p > 0 else None,
            "sigma_E_cl": math.sqrt(2.0 * n_d) if n_d > 0 else None,
            "absorb_expected": float(absorb) if np.isfinite(absorb) else None,
            "statistic": float(stat) if np.isfinite(stat) else None,
            "threshold": float(thr) if np.isfinite(thr) else None, "pass": ok}


def closure_decomposition(vs: "_so.VisSummary", s_rows: Optional[np.ndarray] = None,
                          geom: Optional["_so.Geometry"] = None,
                          obs: Optional[Sequence[int]] = None) -> Dict[int, Dict[str, Any]]:
    """E3: is the data/model mismatch of an EB gain-like (antenna amplitudes) or model-like (closure)?

    Per EB, the logarithms of the scan-averaged ratios (:func:`closure_cells`) are fitted by
    weighted least squares (weights ``rho^2 / Var(rho)``, Blackburn et al. 2020's for log closure amplitudes) with one
    factor for the EB (residual ``R0``; the common factor is what the normalisation removes, so it is not counted)
    and with ``ln a_i + ln a_j`` per scan (``R1``, equal to the chi^2 of the log closure amplitudes without counting
    quadrangles). With ``r`` the rank of the design matrix summed over the scans (the number of antennas
    when enough baselines connect them), there are ``n_p = r - 1`` unknowns beyond the common factor and ``n_d =
    cells - r`` closure degrees of freedom; the gain-like excess ``G = R0 - R1 -
    n_p`` and the closure excess ``E_cl = R1 - n_d``. The EB is attempted when ``G - E_cl n_p / n_d >
    CLOSURE_NSIGMA sqrt(2 n_p)``: the second term is the share of a model error spread evenly over the baselines that
    falls into the gain space (a structured error, e.g. a deficit on the short baselines, can be absorbed beyond it;
    the checks after the stage catch that).

    Args:
        vs: the summary of the product with the final model.
        s_rows: per-row noise scale (None: measured with ``geom``).
        geom: the time geometry (needed only when ``s_rows`` is None; None: computed).
        obs: the observations (None: all).

    Returns:
        dict: {observation: {G, E_cl, R0, R1, n_p, n_d, sigma_G, sigma_E_cl, absorb_expected, statistic, threshold, pass,
        n_ant, n_bl, n_scans, n_cells, n_cells_low_snr, reason, rule}}.
    """
    if s_rows is None:
        geom = geom if geom is not None else _so.geometry(vs)
        s_rows = _so._s_rows(vs, _so.noise_scale(vs, geom))
    out: Dict[int, Dict[str, Any]] = {}
    for o in (sorted(int(x) for x in np.unique(vs.obs)) if obs is None else [int(x) for x in obs]):
        cells = closure_cells(vs, s_rows, o)
        ok = cells["ok"]
        sc, a1, a2, lnr, w = _cell_arrays(cells, ok)
        rec = _decomposition(_closure_fit(sc, a1, a2, lnr, w))
        rec.update({"n_ant": int(np.unique(np.concatenate([a1, a2])).size),
                    "n_bl": int(np.unique(a1 * 100000 + a2).size),
                    "n_scans": int(np.unique(sc).size), "n_cells": int(ok.sum()), "n_cells_low_snr": int((~ok).sum()),
                    "rule": (f"attempt when G - E_cl n_p/n_d > {CLOSURE_NSIGMA:g} sqrt(2 n_p) (scan-averaged "
                             f"Re sum w V M*/sum w|M|^2 of cells with predicted SNR >= {CLOSURE_SNR_MIN:g})")})
        if rec["n_p"] <= 0 or rec["n_d"] <= 0:
            rec["reason"] = (f"no gain or closure degrees of freedom (n_p {rec['n_p']}, n_d {rec['n_d']}; "
                             f"{rec['n_cells']} cells of SNR >= {CLOSURE_SNR_MIN:g})")
        else:
            rec["reason"] = (f"G - E_cl n_p/n_d = {rec['statistic']:.4g} {'>' if rec['pass'] else '<='} "
                             f"{CLOSURE_NSIGMA:g} sqrt(2 n_p) = {rec['threshold']:.4g} (G {rec['G']:.4g}, E_cl "
                             f"{rec['E_cl']:.4g}, n_p {rec['n_p']}, n_d {rec['n_d']})")
        out[o] = rec
    return out


def _chi2_isf(alpha: float, k: int) -> float:
    """The 1 - alpha quantile of chi-square with k degrees of freedom (Wilson-Hilferty; numpy only, no scipy)."""
    if k <= 0:
        return float("nan")
    z = statistics.NormalDist().inv_cdf(1.0 - float(alpha))
    return float(k * (1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))) ** 3)


def _row_uv(vs: "_so.VisSummary") -> Tuple[np.ndarray, str]:
    """|uv| of every row in kilo-wavelengths (from ``uvdist_m`` and the spw centre frequency) or in metres when the
    summary has no spw frequencies."""
    uv = np.asarray(vs.uvdist_m, dtype=float)
    f = vs.spw_freq_hz
    if f and all(int(x) in f for x in np.unique(vs.spw)):
        nu = np.array([f[int(x)] for x in vs.spw])
        return uv * nu / 299792458.0 / 1.0e3, "klambda"
    return uv, "m"


def _uv_bins(uv: np.ndarray, bl: np.ndarray, n_bins: int, min_bl: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bin index of every cell: ``n_bins`` equal widths in log |uv| between the shortest and the longest cell; a bin
    with fewer than ``min_bl`` distinct baselines is merged into its neighbour with fewer baselines. Returns (index,
    edges)."""
    lo, hi = float(np.min(uv)), float(np.max(uv))
    if not (lo > 0 and hi > lo):
        return np.zeros(uv.size, np.int64), np.array([lo, hi])
    edges = list(np.exp(np.linspace(math.log(lo), math.log(hi), n_bins + 1)))
    while len(edges) > 2:
        idx = np.clip(np.searchsorted(edges, uv, side="right") - 1, 0, len(edges) - 2)
        nb = np.array([np.unique(bl[idx == k]).size for k in range(len(edges) - 1)])
        k = int(np.argmin(nb))
        if nb[k] >= min_bl:
            break
        if k == 0:
            del edges[1]
        elif k == len(nb) - 1:
            del edges[-2]
        else:
            del edges[k if nb[k - 1] <= nb[k + 1] else k + 1]
    edges = np.asarray(edges)
    idx = np.clip(np.searchsorted(edges, uv, side="right") - 1, 0, edges.size - 2)
    return idx.astype(np.int64), edges


def uv_trend_test(vs: "_so.VisSummary", s_rows: Optional[np.ndarray] = None, geom: Optional["_so.Geometry"] = None,
                  obs: Optional[Sequence[int]] = None, n_bins: int = UV_TREND_BINS,
                  min_baselines: int = UV_TREND_MIN_BASELINES, alpha: float = UV_TREND_ALPHA) -> Dict[int, Dict[str, Any]]:
    """E3b: does the data/model ratio of an EB depend on baseline length in a way antenna gains cannot represent?

    In simulations, the omnibus closure test allowed the stage to apply in up to 8 of 10 realisations with 10 % of the flux missing from the model and no amplitude
    error, and in most realisations with baseline-length decorrelation: E3's omnibus closure test lets a smooth trend
    through when the gains absorb part of it (antenna position correlates with baseline length).

    The cells are E3's (:func:`closure_cells`: scan-averaged ``rho = Re sum w V M* / sum w |M|^2`` per scan and
    baseline, predicted SNR >= CLOSURE_SNR_MIN), weights ``rho^2 / Var(rho)``, with the P-weighted mean ``|uv|`` of each
    cell (kilo-wavelengths from the spw frequencies, else metres). The bins: ``n_bins`` equal widths in log ``|uv|`` (a
    missing extended component raises the shortest bins, decorrelation lowers the longest; equal widths in log keep the
    few short baselines in their own bins), sparse bins merged (``_uv_bins``). Four weighted least-squares
    fits of ``ln rho``: H0 one constant (``R0``); Hb one value per bin (``R_b``, the per-bin ratios recorded);
    Ha ``ln a_i + ln a_j`` per scan (``R1``, E3's); Ha+b both (``R_ab``). The test is ``D = R1 - R_ab`` against
    chi-square with ``k = rank(Ha+b) - rank(Ha)`` degrees of freedom: the part of a ``|uv|`` trend that no antenna gain
    can represent. Antenna gains are in both models, so true antenna errors do not change ``D`` (to the order of the
    weights). The power depends on the baselines, and trends that antenna gains can represent stay undetected; ``D_raw = R0 - R_b`` (Hb against
    H0, which antenna errors on a centrally condensed array can mimic) is recorded only. The EB fails when ``D`` exceeds
    the ``1 - alpha`` quantile.

    Returns:
        dict: {observation: {pass, D, dof, threshold, alpha, D_raw, dof_raw, threshold_raw, uv_unit, bins: [{uv_lo, uv_hi,
        uv_mean, n_cells, n_baselines, ratio, ratio_sigma, closure_factor}], n_cells, reason, rule}}; ``pass`` is True
        when the test cannot be made (fewer than two bins or no closure degrees of freedom), with the reason.
    """
    if s_rows is None:
        geom = geom if geom is not None else _so.geometry(vs)
        s_rows = _so._s_rows(vs, _so.noise_scale(vs, geom))
    uv_row, unit = _row_uv(vs) if vs.uvdist_m is not None else (None, "none")
    rule = (f"stage not attempted when D = R1 - R_ab > chi2_(1-{alpha:g})(k) (log-|uv| bins, {n_bins} before merging "
            f"bins of < {min_baselines} baselines; the trend not representable by antenna gains)")
    out: Dict[int, Dict[str, Any]] = {}
    for o in (sorted(int(x) for x in np.unique(vs.obs)) if obs is None else [int(x) for x in obs]):
        rec: Dict[str, Any] = {"pass": True, "D": None, "dof": 0, "threshold": None, "alpha": float(alpha),
                               "D_raw": None, "dof_raw": 0, "threshold_raw": None, "uv_unit": unit, "bins": [],
                               "n_cells": 0, "rule": rule}
        out[o] = rec
        if uv_row is None:
            rec["reason"] = "E3b: no baseline lengths in the summary; not tested"
            continue
        cells = closure_cells(vs, s_rows, o)
        ok = cells["ok"]
        # the P-weighted |uv| of each cell (same grouping as closure_cells)
        sel = (vs.obs == o) & (vs.P > 0) & np.isfinite(vs.y) & np.isfinite(s_rows) & (s_rows > 0)
        idx = np.flatnonzero(sel)
        keys = np.stack([vs.scan[idx], vs.a1[idx], vs.a2[idx]])
        uk, inv = np.unique(keys, axis=1, return_inverse=True)
        inv = np.asarray(inv).ravel()
        uvc = np.bincount(inv, vs.P[idx] * uv_row[idx], uk.shape[1]) / np.bincount(inv, vs.P[idx], uk.shape[1])
        sc, a1, a2, lnr, w = _cell_arrays(cells, ok)
        uvc = uvc[ok]
        n = int(lnr.size)
        rec["n_cells"] = n
        if n < 4:
            rec["reason"] = f"E3b: {n} cells of SNR >= {CLOSURE_SNR_MIN:g}; not tested"
            continue
        bl = a1.astype(np.int64) * 100000 + a2
        b_idx, edges = _uv_bins(uvc, bl, n_bins, min_baselines)
        K = int(edges.size - 1)
        sw = np.sqrt(w)
        # H0 and Hb
        c0 = float(np.sum(w * lnr) / np.sum(w))
        R0 = float(np.sum(w * (lnr - c0) ** 2))
        wb = np.bincount(b_idx, w, K)
        mb = np.bincount(b_idx, w * lnr, K) / np.where(wb > 0, wb, 1.0)
        Rb = float(np.sum(w * (lnr - mb[b_idx]) ** 2))
        # Ha and Ha+b (the gains per scan and antenna; the bins shared by the scans, bin 0 the reference), by
        # Frisch-Waugh: the weighted ln rho and the bin columns are made orthogonal to the gains scan by scan (the gain
        # design is block-diagonal in the scans), then D = R1 - R_ab is the regression sum of squares of the residual
        # ln rho on the residual bin columns, and k their rank
        ya = lnr * sw
        Xb = np.zeros((n, max(K - 1, 0)))
        if K > 1:
            m = b_idx > 0
            Xb[np.flatnonzero(m), b_idx[m] - 1] = 1.0
        Xb = Xb * sw[:, None]
        yr = np.zeros(n)
        Xr = np.zeros_like(Xb)
        for scv in np.unique(sc):
            ms = np.flatnonzero(sc == scv)
            ants, ainv = np.unique(np.concatenate([a1[ms], a2[ms]]), return_inverse=True)
            ainv = np.asarray(ainv).ravel()
            A = np.zeros((ms.size, ants.size))
            rr = np.arange(ms.size)
            A[rr, ainv[:ms.size]] += 1.0
            A[rr, ainv[ms.size:]] += 1.0
            A = A * sw[ms][:, None]
            # With missing baselines, dependent columns can precede
            # independent ones. An unpivoted QR diagonal loses that span.
            Q, dg, _ = np.linalg.svd(A, full_matrices=False)
            Q = Q[:, dg > 1e-10 * dg[0]]
            yr[ms] = ya[ms] - Q @ (Q.T @ ya[ms])
            Xr[ms] = Xb[ms] - Q @ (Q.T @ Xb[ms])
        R1 = float(yr @ yr)
        if Xr.shape[1]:
            # Test numerical rank at the scale of the original bin columns.
            # When gains span all bins, Xr itself consists only of roundoff.
            U, d, Vt = np.linalg.svd(Xr, full_matrices=False)
            tol = np.finfo(Xr.dtype).eps * max(Xr.shape) * math.sqrt(float(wb[1:].max()))
            k = int(np.count_nonzero(d > tol))
            coef = Vt[:k].T @ ((U[:, :k].T @ yr) / d[:k])
            fit = Xr @ coef
            D = float(fit @ fit)
        else:
            coef = np.zeros(0)
            D, k = 0.0, 0
        Rab = R1 - D
        thr = _chi2_isf(alpha, k)
        thr_raw = _chi2_isf(alpha, K - 1)
        cf = np.concatenate([[0.0], coef]) if K > 1 else np.zeros(1)
        for kk in range(K):
            mk = b_idx == kk
            rec["bins"].append({"uv_lo": float(edges[kk]), "uv_hi": float(edges[kk + 1]),
                                "uv_mean": float(np.sum(w[mk] * uvc[mk]) / wb[kk]) if wb[kk] > 0 else None,
                                "n_cells": int(mk.sum()), "n_baselines": int(np.unique(bl[mk]).size),
                                "ratio": float(math.exp(mb[kk])) if wb[kk] > 0 else None,
                                "ratio_sigma": float(math.exp(mb[kk]) / math.sqrt(wb[kk])) if wb[kk] > 0 else None,
                                "closure_factor": float(math.exp(cf[kk]))})
        rec.update({"D": float(D), "dof": int(k), "threshold": thr if np.isfinite(thr) else None,
                    "D_raw": float(R0 - Rb), "dof_raw": int(K - 1),
                    "threshold_raw": thr_raw if np.isfinite(thr_raw) else None, "R1": R1, "R_ab": Rab})
        if k <= 0:
            rec["reason"] = (f"E3b: no degrees of freedom of a |uv| trend beyond the antenna gains ({K} bins); "
                             f"not tested")
            continue
        fail = bool(D > thr)
        rec["pass"] = not fail
        rec["reason"] = (f"E3b: D = {D:.4g} {'>' if fail else '<='} chi2_(1-{alpha:g})({k}) = {thr:.4g}"
                         + ("; the data/model ratio depends on baseline length: the model is incomplete or the data "
                            "are decorrelated; amplitude self-calibration would absorb it" if fail else ""))
    return out


def closure_change(before: "_so.VisSummary", after: "_so.VisSummary",
                   s_map: Optional[Dict[int, Dict[str, Any]]] = None, geom: Optional["_so.Geometry"] = None,
                   obs: Optional[Sequence[int]] = None) -> Dict[int, Dict[str, Any]]:
    """The change of the closure excess after the stage, with the paired antenna jackknife.

    Reject the stage if E_cl with the remade model rises by more than CLOSURE_AFTER_NSIGMA
    paired jackknife sigma. The closure amplitudes of the data do not change with antenna
    gains, so the change is the remade model moving away from (or towards) the data. ``before``: the product with
    the final model before the stage; ``after``: the data with the stage applied and the remade model (same rows).
    Only the cells usable in both enter (SNR and ``rho > 0`` in both, noise scale ``s_map`` of ``before``), and both
    fits use the weights of ``before``: the noise of ``ln rho`` (``sigma_rho / rho``) changes neither with antenna
    gains nor with a real model factor, whereas the ``Var(rho)`` of the after summary comes from its model power and
    the unchanged WEIGHT (calwt False) and would not follow the gain scaling of the data. ``E_cl`` of each is ``R1 -
    n_d`` of :func:`closure_decomposition` on those cells, so a stage that changes only the gains changes nothing.
    The jackknife leaves out one antenna at a time from both (``d_k = R1_after(-k) - R1_before(-k)``).

    Returns:
        dict: {observation: {E_cl_before, E_cl_after, delta, sigma, n_jackknife, threshold, increase, pass, assessed, n_cells,
        n_d, reason}}; ``pass`` is False only for a significant increase.
    """
    if s_map is None:
        s_map = _so.noise_scale(before, geom if geom is not None else _so.geometry(before))
    s_b = _so._s_rows(before, s_map)
    s_a = _so._s_rows(after, s_map)
    if obs is None:
        obs = sorted(set(int(x) for x in np.unique(before.obs)) & set(int(x) for x in np.unique(after.obs)))
    nant = int(max(before.n_ant, after.n_ant)) + 1
    out: Dict[int, Dict[str, Any]] = {}
    for o in [int(x) for x in obs]:
        cb = closure_cells(before, s_b, o)
        ca = closure_cells(after, s_a, o)
        kb = (cb["scan"].astype(np.int64) * nant + cb["a1"]) * nant + cb["a2"]
        ka = (ca["scan"].astype(np.int64) * nant + ca["a1"]) * nant + ca["a2"]
        ib = np.flatnonzero(cb["ok"])
        ia = np.flatnonzero(ca["ok"])
        _, jb, ja = np.intersect1d(kb[ib], ka[ia], return_indices=True)
        mb = np.zeros(kb.size, bool)
        mb[ib[jb]] = True
        ma = np.zeros(ka.size, bool)
        ma[ia[ja]] = True
        sb, b1, b2, lnb, wb = _cell_arrays(cb, mb)
        sa, x1, x2, lna, _ = _cell_arrays(ca, ma)        # the same cells in the same (sorted key) order
        if not (np.array_equal(sa, sb) and np.array_equal(x1, b1) and np.array_equal(x2, b2)):
            raise ValueError("closure_change: the cells before and after do not line up")
        # one weight per cell for both: the noise of ln rho (sigma_rho / rho) changes neither with the gains nor
        # with a model factor, while the after summary's own Var(rho) comes from the model power and the unchanged
        # WEIGHT (calwt False) and misses the gain scaling of the data
        fb = _closure_fit(sb, b1, b2, lnb, wb)
        fa = _closure_fit(sb, b1, b2, lna, wb)
        n_d = int(fb["n"]) - int(fb["rank"])
        e_b = fb["R1"] - n_d
        e_a = fa["R1"] - n_d
        delta = e_a - e_b
        ants = np.unique(np.concatenate([b1, b2]))
        d = np.array([_closure_fit(sb, b1, b2, lna, wb, drop=int(k))["R1"]
                      - _closure_fit(sb, b1, b2, lnb, wb, drop=int(k))["R1"] for k in ants])
        sigma = _so._jk(d) if d.size > 1 else float("nan")
        assessed = bool(np.isfinite(sigma))
        thr = CLOSURE_AFTER_NSIGMA * sigma if assessed else float("nan")
        # a change at the rounding of the sums (a stage that moved only the gains) is no change
        tiny = _NUMERICAL_TOL * max(1.0, abs(fb["R1"]) + fb["n"])
        increase = bool(assessed and delta > thr and delta > tiny)
        rec = {"E_cl_before": float(e_b), "E_cl_after": float(e_a), "delta": float(delta),
               "sigma": float(sigma) if assessed else None, "n_jackknife": int(d.size),
               "threshold": float(thr) if assessed else None, "increase": increase, "pass": not increase,
               "assessed": assessed, "n_cells": int(fb["n"]), "n_d": n_d}
        if not assessed:
            rec["reason"] = "fewer than 2 antennas in the cells usable before and after: not assessed"
        else:
            rec["reason"] = (f"E_cl {e_b:.4g} -> {e_a:.4g} (change {delta:+.4g} "
                             f"{'>' if increase else '<='} {CLOSURE_AFTER_NSIGMA:g} sigma = {thr:.4g}, paired antenna "
                             f"jackknife)")
        out[o] = rec
    return out


# ============================================================================
# G2a, the held-out residual test, the candidates and the decision
# ============================================================================

def _half_data(vs: "_so.VisSummary", half: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """``(y, P)`` of this state on the full band (``half`` None) or one band half (not tracked to state 0: the
    reference of the amplitude stage is the current data with a = 1)."""
    if half is None:
        return vs.y, vs.P
    return vs.y_half[half], vs.P_half[half]


def _row_ends(vs: "_so.VisSummary", units: "_so.Units", values: np.ndarray, good: np.ndarray,
              var: Optional[np.ndarray] = None):
    """For the first and the second antenna of every row: the amplitude applied (1 where the end is not corrected),
    whether the end is corrected and the noise variance of the value (0 without ``var``)."""
    lo, hi, f = _so._row_weights(vs, units, "linear")
    has = lo >= 0
    lo_, hi_ = np.where(has, lo, 0), np.where(has, hi, 0)
    for ant in (vs.a1, vs.a2):
        ok = good[lo_, ant] & has & ((f == 0) | good[hi_, ant])
        v = 0.0 if var is None else np.where(ok, (1.0 - f) ** 2 * var[lo_, ant] + f ** 2 * var[hi_, ant], 0.0)
        yield np.where(ok, (1.0 - f) * values[lo_, ant] + f * values[hi_, ant], 1.0), ok, v


def row_amplitudes(vs: "_so.VisSummary", units: "_so.Units", values: np.ndarray, good: np.ndarray,
                   var: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row product ``a_1 a_2`` of interpolated amplitude solutions and its noise variance.

    The product multiplies the model; the data are divided by it.

    With applycal 'linearperobs' and 'calonly', an antenna without a good bracketing solution keeps
    amplitude 1. The variance enters the Pi correction.
    ``var`` (n_units, n_ant): the noise variance of each value (1/SNR^2); the row's is ``(1-f)^2 v_lo + f^2 v_hi``
    summed over its two antennas (an approximation for amplitudes near 1). Returns (product, variance), both per row.
    """
    n = vs.n_rows
    corr = np.ones(n)
    v = np.zeros(n)
    if units.time.size == 0 or n == 0:
        return corr, v
    for a, _, va in _row_ends(vs, units, values, good, var):
        corr = corr * a
        v = v + va
    return corr, v


def heldout_residual(vs: "_so.VisSummary", geom: "_so.Geometry", cand: Dict[str, Any], mode: str,
                     splits: List["_so.Split"], s_rows: np.ndarray, sigma_a: Dict[int, Optional[float]],
                     obs: Optional[Sequence[int]] = None, minblperant: int = 4) -> Dict[str, Any]:
    """G2a: the held-out residual improvement of one candidate against ``a = 1``, with Pi/2 and its sigma.

    Always evaluate on different data from those used for solving. Swap the halves and pool the results.
    For each split the candidate is solved, normalised and gated on the training rows
    (:func:`solve_amplitudes`) and applied, as the table would be (:func:`row_amplitudes`), to the held rows: with
    ``g = a_1 a_2``, ``E = sum_held w |V - g M|^2 / sum_held w |M|^2`` and ``dE = E_ref - E_cand = sum_held [2 (g - 1)
    Re y - (g^2 - 1) P] / sum_held P`` (positive is better; only ``y`` and ``P`` are needed). The two splits are
    pooled. The held-out residual is used because G2's coherence does not see a normalised amplitude correction at
    first order. The training solutions carry about twice the noise variance of the full-data ones (equal halves), so ``dE_corr = dE_raw +
    Pi_half / 2`` with ``Pi_half`` the P-weighted mean over the held rows of the noise variance of the applied
    correction (``1/SNR_i,half^2 + 1/SNR_j,half^2`` of the training solutions, with the interpolation weights; 0 for
    an end that keeps amplitude 1). ``sigma`` is the estimator named by :data:`AMP_SIGMA` (``_improvement_stats``);
    every estimator is recorded in ``sigma_variants``. Only the rows of the observations in ``obs`` are solved and held
    (the EBs the stage acts on).

    Returns:
        dict: ``dE_raw``, ``Pi_half``, ``dE_corr``, ``sigma``, ``n_jackknife``, ``sigma_variants``, ``splits`` (per
        split, the rows held and the solutions valid and applied) and ``_ctx`` (internal, for
        :func:`paired_difference`).
    """
    incl = (np.ones(vs.n_rows, bool) if obs is None
            else np.isin(vs.obs, np.asarray(list(obs), dtype=np.int64)))
    blocks = _so._time_blocks(vs, splits)
    parts: List[Dict[str, np.ndarray]] = []
    per_split = []
    for sp in splits:
        train = np.asarray(sp.train, bool) & incl
        sol = solve_amplitudes(vs, geom, cand, mode, sigma_a, s_rows, rows=train, half=sp.half_train, obs=obs,
                               minblperant=minblperant)
        snr = sol["snr"]
        var = np.where(sol["good"] & (snr > 0), 1.0 / np.where(snr > 0, snr, 1.0) ** 2, 0.0)
        g, v = row_amplitudes(vs, sol["units"], sol["amplitude"], sol["good"], var)
        yh, Ph = _half_data(vs, sp.half_held)
        held = np.asarray(sp.held, bool) & incl & (Ph > 0)
        parts.append({"g": g, "v": v, "held": held, "y": yh.real, "P": Ph})
        per_split.append({"name": sp.name, "n_held_rows": int(held.sum()), "n_valid": int(sol["valid"].sum()),
                          "n_applied": int(sol["good"].sum()), "n_gated_snr": int(sol["gated_snr"].sum()),
                          "n_gated_outlier": int(sol["outlier"].sum())})
    out: Dict[str, Any] = {"splits": per_split}
    st = _improvement_stats(vs, s_rows, parts, None, blocks)
    if st is None:
        out.update({"dE_raw": None, "Pi_half": None, "dE_corr": None, "sigma": float("nan"), "n_jackknife": 0,
                    "sigma_variants": None, "_ctx": None, "note": "no held-out rows with model power"})
        return out
    out.update(st)
    out["_ctx"] = {"vs": vs, "s_rows": s_rows, "parts": parts, "blocks": blocks}
    return out


def _improvement_stats(vs: "_so.VisSummary", s_rows: np.ndarray, parts_a: List[Dict[str, np.ndarray]],
                       parts_b: Optional[List[Dict[str, np.ndarray]]],
                       blocks: Tuple[np.ndarray, int]) -> Optional[Dict[str, Any]]:
    """The pooled held-out improvement of ``a`` over ``b`` (``b`` None: a = 1) and every estimator of its sigma.

    Per split ``h`` and held row ``r`` the
    contribution is ``n_r = 2 (g_a - g_b) Re y - (g_a^2 - g_b^2) P`` and the Pi term ``P (v_a - v_b)``. Estimators:

    * ``parametric`` (thermal, from the weights): ``sum_h sum_r s P [4 (g_a - g_b)^2 + 6 max(v_a - v_b, 0)] /
      D^2``. The first term is the variance of the held noise ``2 (g_a - g_b) Re n`` given the training solution
      (``Var Re y = s P``); the second adds what the training noise contributes to the pooled statistic: per solved
      parameter the two-split sum is ``2 mu^2 + 2 sqrt(2) mu u + u^2 - 3 w^2`` in units of ``s`` (``u``, ``w`` the
      sum and difference of the two training errors), of variance ``8 mu^2 + 20`` where the first term alone gives
      ``8 mu^2 + 8``. No signal term: a static error the stage removes does not widen it;
    * ``split_half_bl`` / ``split_half_ant``: half the spread of the differences of the two splits per baseline, or
      per antenna (rows shared by two antennas, factor 2); the static signal cancels, but so does most of the
      training-noise variance (the difference has ``8 mu^2 + 4``);
    * ``hybrid``: ``split_half_bl`` plus the parametric training-noise term ``10 s P max(v_a - v_b, 0)``;
    * ``J0``: the antenna delete-one jackknife (G2's); it also measures how the true improvement varies between
      antennas, so for static errors ``dE / J0`` stays near ``sqrt(N_ant / 2)``; ``JT``: time blocks; ``JMIN``.

    Returns None without held rows, else ``dE_raw``, ``Pi_half``, ``dE_corr``, ``sigma`` (:data:`AMP_SIGMA`),
    ``n_jackknife`` and ``sigma_variants``.
    """
    n_ant = vs.n_ant
    bl = vs.a1.astype(np.int64) * n_ant + vs.a2
    nbl = n_ant * n_ant
    blk, k_time = blocks
    s = np.asarray(s_rows, dtype=float)
    N = D = Pi = C = Z = 0.0
    Na = np.zeros(n_ant)
    Da = np.zeros(n_ant)
    Nb = np.zeros(max(k_time, 1))
    Db = np.zeros(max(k_time, 1))
    halves = []
    for h, pa in enumerate(parts_a):
        held = pa["held"]
        y, P, ga, va = pa["y"], pa["P"], pa["g"], pa["v"]
        if parts_b is None:
            gb, vb = np.ones_like(ga), np.zeros_like(va)
        else:
            gb, vb = parts_b[h]["g"], parts_b[h]["v"]
        dg = ga - gb
        dv = va - vb
        nrow = np.where(held, 2.0 * dg * y - (ga * ga - gb * gb) * P, 0.0)
        drow = np.where(held, P, 0.0)
        N_h, D_h = float(nrow.sum()), float(drow.sum())
        N += N_h
        D += D_h
        Pi += float(np.sum(np.where(held, P * dv, 0.0)))
        dvp = np.maximum(dv, 0.0)
        C += float(np.sum(np.where(held, s * P * (4.0 * dg * dg + 6.0 * dvp), 0.0)))
        Z += float(np.sum(np.where(held, 10.0 * s * P * dvp, 0.0)))
        nant_h = np.bincount(vs.a1, nrow, n_ant) + np.bincount(vs.a2, nrow, n_ant)
        Na += nant_h
        Da += np.bincount(vs.a1, drow, n_ant) + np.bincount(vs.a2, drow, n_ant)
        if k_time > 0:
            Nb += np.bincount(blk, nrow, k_time)
            Db += np.bincount(blk, drow, k_time)
        halves.append((N_h, D_h, nant_h, np.bincount(bl, nrow, nbl)))
    if D <= 0:
        return None
    dE_raw = N / D
    Pi_half = Pi / D
    present = np.flatnonzero((Da > 0) & (D - Da > 0))
    j0 = _so._jk((N - Na[present]) / (D - Da[present]))
    jt = float("nan")
    if k_time > 1:
        okb = D - Db > 0
        jt = _so._jk(((N - Nb) / np.where(okb, D - Db, 1.0))[okb])
    jmin = float(np.nanmin([j0, jt])) if np.isfinite([j0, jt]).any() else float("nan")
    sh_bl = sh_ant = float("nan")
    if len(halves) == 2 and halves[0][1] > 0 and halves[1][1] > 0:
        (_, DA, aA, bA), (_, DB, aB, bB) = halves
        wsq = ((DA / D) ** 2 + (DB / D) ** 2) / 2.0      # 1/4 for halves of equal weight
        sh_bl = math.sqrt(wsq * float(np.sum((bA / DA - bB / DB) ** 2)))
        sh_ant = math.sqrt(2.0 * wsq * float(np.sum((aA / (2 * DA) - aB / (2 * DB)) ** 2)))
    param = math.sqrt(C) / D
    hybrid = math.sqrt(sh_bl ** 2 + Z / D ** 2) if np.isfinite(sh_bl) else float("nan")
    variants = {"parametric": param, "split_half_bl": sh_bl, "split_half_ant": sh_ant, "hybrid": hybrid,
                "J0": j0, "JT": jt, "JMIN": jmin}
    return {"dE_raw": float(dE_raw), "Pi_half": float(Pi_half), "dE_corr": float(dE_raw + 0.5 * Pi_half),
            "sigma": float(variants[AMP_SIGMA]), "n_jackknife": int(present.size),
            "sigma_variants": dict({k: _so._finite_or_none(x) for k, x in variants.items()}, k_time=int(k_time),
                                   used=AMP_SIGMA)}


def paired_difference(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Candidate ``a`` against candidate ``b`` on the same held-out rows.

    Choose a candidate with more parameters only when the paired difference exceeds
    AMP_SELECT_SIGMA sigma. ``a``, ``b``: :func:`heldout_residual` results of the
    same splits. ``delta_corr = dE_corr(a) - dE_corr(b)``; ``sigma_delta`` is ``_improvement_stats``' sigma of the
    difference (:data:`AMP_SIGMA`; with nested candidates the training-noise term is that of the extra parameters,
    ``v_a - v_b``), every estimator in ``sigma_variants``.
    """
    ca, cb = a.get("_ctx"), b.get("_ctx")
    if ca is None or cb is None or a.get("dE_corr") is None or b.get("dE_corr") is None:
        return {"delta_raw": None, "delta_corr": None, "sigma_delta": float("nan"), "n_jackknife": 0,
                "sigma_variants": None}
    st = _improvement_stats(ca["vs"], ca["s_rows"], ca["parts"], cb["parts"], ca["blocks"])
    return {"delta_raw": st["dE_raw"], "delta_corr": st["dE_corr"], "sigma_delta": st["sigma"],
            "n_jackknife": st["n_jackknife"], "sigma_variants": st["sigma_variants"]}


def acceptance(dE_corr: Optional[float], sigma: float) -> Dict[str, Any]:
    """Apply the amplitude stage or not: corrected held-out improvement > AMP_ACCEPT_SIGMA sigma, no floor.

    Require ``dE_corr > 2 sigma``, compared with 1 sigma for phase stages. A floor of 0.001
    in coherence units would be unreachable in residual units.
    A sigma that is not finite is not used (not applied); a sigma of 0 means no held-out row changed (every training
    solution gated): no change, nothing applied. Returns ``accept``, ``threshold``, ``noop``, ``sigma_unusable`` and
    ``reason``. Pure.
    """
    if dE_corr is None or not np.isfinite(dE_corr) or not np.isfinite(sigma):
        return {"accept": False, "threshold": float("nan"), "noop": False, "sigma_unusable": True,
                "reason": f"corrected held-out improvement {dE_corr} with no usable sigma ({sigma}); not applied"}
    if float(sigma) <= 0.0:
        return {"accept": False, "threshold": 0.0, "noop": True, "sigma_unusable": False,
                "reason": (f"no change: held-out sigma 0 (no training solution passed the gates; improvement "
                           f"{float(dE_corr):+.3g}); nothing applied")}
    thr = AMP_ACCEPT_SIGMA * float(sigma)
    ok = float(dE_corr) > thr
    return {"accept": bool(ok), "threshold": thr, "noop": False, "sigma_unusable": False,
            "reason": (f"corrected held-out improvement {float(dE_corr):+.3g} {'>' if ok else '<='} "
                       f"{AMP_ACCEPT_SIGMA:g} sigma = {thr:.3g}; {'applied' if ok else 'not applied'}")}


def amplitude_candidates(vs: "_so.VisSummary", geom: "_so.Geometry",
                         obs: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    """The candidates of the amplitude stage: one solution per EB, per scan, and per EB and spw.

    EB and scan intervals coincide for a single-scan EB. Per-spw solves use T = EB. ``EB`` (spws
    combined) is the base; ``scan`` is evaluated only when some EB of ``obs`` has more than one scan, ``EB_per_spw``
    only when some EB of ``obs`` has more than one spw. Each entry: ``label``, ``cand`` (the solint candidate of
    ``ajisai.solint.geometry_candidates``), ``mode`` (spw mode of the solve), ``spw`` ("combined" | "per_spw"),
    ``gaincal`` (solint and combine of the table), ``evaluate`` and ``note``.
    """
    sel = (np.ones(vs.n_rows, bool) if obs is None
           else np.isin(vs.obs, np.asarray(list(obs), dtype=np.int64)))
    obs_ids = np.unique(vs.obs[sel])
    multi_scan = any(np.unique(vs.scan[sel & (vs.obs == o)]).size > 1 for o in obs_ids)
    multi_spw = any(np.unique(vs.spw[sel & (vs.obs == o)]).size > 1 for o in obs_ids)
    geo = _so.geometry_candidates(geom)
    eb = dict([c for c in geo if c["kind"] == "eb"][0])
    scans = [dict(c) for c in geo if c["kind"] == "scan"]
    out = [{"label": "EB", "cand": eb, "mode": "all", "spw": "combined",
            "gaincal": {"solint": "inf", "combine": "scan,spw"}, "evaluate": True, "note": "the base candidate"}]
    out.append({"label": "scan", "cand": scans[0] if scans else None, "mode": "all", "spw": "combined",
                "gaincal": {"solint": "inf", "combine": "spw"}, "evaluate": bool(scans and multi_scan),
                "note": ("one solution per scan" if (scans and multi_scan)
                         else "every EB has one scan: the scan candidate is the EB candidate")})
    out.append({"label": "EB_per_spw", "cand": eb, "mode": "spw", "spw": "per_spw",
                "gaincal": {"solint": "inf", "combine": "scan"}, "evaluate": bool(multi_spw),
                "note": "one solution per EB and spw" if multi_spw else "every EB has one spw"})
    return out


def select_candidate(results: Dict[str, Dict[str, Any]], base: str = "EB") -> Dict[str, Any]:
    """Choose a candidate with more parameters only if it beats the base by more than
    AMP_SELECT_SIGMA paired sigma. Among those that qualify, take the largest corrected difference.

    Compare alternatives at the chosen interval. ``results``:
    {label: :func:`heldout_residual`}. Returns ``chosen`` and ``alternatives`` ({label: paired difference, threshold,
    adopt}).
    """
    rec: Dict[str, Any] = {"base": base, "alternatives": {}, "chosen": base,
                           "rule": (f"a candidate with more parameters replaces {base} when dE_corr(candidate) - "
                                    f"dE_corr({base}) > {AMP_SELECT_SIGMA:g} sigma_delta ({AMP_SIGMA} sigma of the "
                                    f"paired difference); of several, the largest difference")}
    best = -np.inf
    for label, res in results.items():
        if label == base:
            continue
        pd = paired_difference(res, results[base])
        sig = pd["sigma_delta"]
        thr = AMP_SELECT_SIGMA * sig if np.isfinite(sig) else float("nan")
        # a difference at the rounding of the sums (the same solutions) is no difference
        scale = max(abs(x) for x in (res.get("dE_corr") or 0.0, results[base].get("dE_corr") or 0.0,
                                     results[base].get("Pi_half") or 0.0))
        adopt = bool(pd["delta_corr"] is not None and np.isfinite(sig) and sig > 0 and pd["delta_corr"] > thr
                     and pd["delta_corr"] > _NUMERICAL_TOL * scale)
        rec["alternatives"][label] = dict(pd, sigma_delta=_so._finite_or_none(sig),
                                          threshold=_so._finite_or_none(thr), adopt=adopt)
        if adopt and pd["delta_corr"] > best:
            best = pd["delta_corr"]
            rec["chosen"] = label
    return rec


def eb_conditions(scatter: Dict[int, Dict[str, Any]], closure: Dict[int, Dict[str, Any]],
                  excluded: Optional[Dict[int, str]] = None) -> Dict[int, Dict[str, Any]]:
    """E1-E3 of every EB: is the stage attempted on it?

    E1: ``sigma_a x snr_eb > SCATTER_SIGNIFICANCE`` (the scatter is measured; the
    ``significant`` flag of :func:`amplitude_scatter`). E2: not excluded by the caller (``excluded`` =
    {observation: reason}, for example an EB whose decorrelation the caller could not rule out). E3: the closure decomposition passes
    (:func:`closure_decomposition`). An EB that fails keeps amplitude 1 with its reason.
    """
    out: Dict[int, Dict[str, Any]] = {}
    exc_all = excluded or {}
    for o in sorted(set(int(x) for x in scatter) | set(int(x) for x in closure)):
        sc = scatter.get(o) or {}
        cl = closure.get(o)
        exc = exc_all.get(o)
        measurable = bool(sc.get("significant"))
        cl_pass = bool(cl is not None and cl.get("pass"))
        attempt = measurable and exc is None and cl_pass
        if not measurable:
            reason = (f"E1: sigma_a x snr_eb = {sc.get('sigma_a_times_snr')} is not > {SCATTER_SIGNIFICANCE:g} "
                      f"(sigma_a {sc.get('sigma_a')}, snr_eb {sc.get('snr_eb')})")
        elif exc is not None:
            reason = f"E2: {exc}"
        elif not cl_pass:
            reason = "E3: " + (cl.get("reason", "closure decomposition failed") if cl else "no closure decomposition")
        else:
            reason = "E1-E3 pass"
        out[o] = {"sigma_a": sc.get("sigma_a"), "snr_eb": sc.get("snr_eb"),
                  "sigma_a_times_snr": sc.get("sigma_a_times_snr"), "measurable": measurable, "excluded": exc,
                  "closure": cl, "attempt": bool(attempt), "reason": reason}
    return out


def _group_label(g: int) -> str:
    return "all spws" if int(g) == -1 else f"spw {int(g)}"


def solution_summary(sol: Dict[str, Any], obs: int, antenna_names: Sequence[str]) -> Dict[str, Any]:
    """Per-EB numbers of a production solution (``per_eb``): solutions, gates, normalisation, the applied
    amplitudes and the common time variation of scan solutions.

    Record ``ln_c`` per group, the geometric and arithmetic means after normalisation, gated counts and outlier warnings.
    For scan solutions, track the W-weighted mean of ``ln a`` per interval within each EB.
    Compare its rms with the noise and warn beyond 3 sigma.
    """
    units = sol["units"]
    uo = np.asarray(units.obs) == obs
    W = sol["W"][uo]
    present = W > 0
    good = sol["good"][uo]
    vals = sol["amplitude"][uo]
    snr = sol["snr"][uo]
    applied_vals = vals[good]
    uidx = np.flatnonzero(uo)
    rec: Dict[str, Any] = {
        "n_solutions": int(present.sum()), "n_valid": int((sol["valid"][uo] & present).sum()),
        "n_applied": int(good.sum()), "n_gated_snr": int(sol["gated_snr"][uo].sum()),
        "n_gated_outlier": int(sol["outlier"][uo].sum()),
        "outliers": [{"antenna": antenna_names[int(a)] if int(a) < len(antenna_names) else str(int(a)),
                      "unit_time": float(units.time[uidx[u]]), "group": _group_label(units.group[uidx[u]]),
                      "amplitude_provisional": float(sol["provisional"][uo][u, a])}
                     for u, a in zip(*np.nonzero(sol["outlier"][uo]))],
        "normalisation": {"weight": "W = sum w|M|^2 of the rows holding the antenna (both hands, every channel)",
                          "ln_c": {}, "geometric_mean_after": {}, "arithmetic_mean_after": {}},
        "antenna_amplitude": ({"min": float(applied_vals.min()), "max": float(applied_vals.max()),
                               "rms": float(np.sqrt(np.mean((applied_vals - 1.0) ** 2)))}
                              if applied_vals.size else {"min": None, "max": None, "rms": None}),
    }
    for (o, g), n in sol["normalisation"].items():
        if o != obs:
            continue
        lab = _group_label(g)
        rec["normalisation"]["ln_c"][lab] = n.get("ln_c")
        rec["normalisation"]["geometric_mean_after"][lab] = n.get("geometric_mean_after")
        rec["normalisation"]["arithmetic_mean_after"][lab] = n.get("arithmetic_mean_after")
    # the common time variation: per interval the W-weighted mean of ln a over the antennas present
    groups = np.asarray(units.group)[uo]
    m_list: List[float] = []
    s_list: List[float] = []
    var = np.where(good & (snr > 0), 1.0 / np.where(snr > 0, snr, 1.0) ** 2, 0.0)
    lnv = np.log(vals)
    for g in np.unique(groups):
        for u in np.flatnonzero(groups == g):
            w = np.where(present[u], W[u], 0.0)
            tot = float(w.sum())
            if tot <= 0:
                continue
            m_list.append(float(np.sum(w * lnv[u]) / tot))
            s_list.append(float(math.sqrt(np.sum(w ** 2 * var[u])) / tot))
    n_int = len(m_list)
    per_group = n_int > len(np.unique(groups))
    rms = float(np.sqrt(np.mean(np.square(m_list)))) if m_list else None
    sig = float(np.sqrt(np.mean(np.square(s_list)))) if s_list else None
    rec["common_mode"] = {"rms": rms, "sigma": sig, "n_intervals": n_int,
                          "warn": bool(per_group and rms is not None and sig is not None and rms > 3.0 * sig),
                          "rule": "rms over the intervals of the W-weighted mean of ln a > 3 x its noise rms: warn "
                                  "(source variability or a transmission error cannot be told apart)"}
    return rec


def common_mode_excess(sol: Dict[str, Any], obs: int) -> Dict[str, Any]:
    """Is the common time variation of a scan solution more than antenna amplitudes varying independently explain?

    Per interval ``u`` of the EB: ``m_u`` the W-weighted mean of ``ln a`` over the antennas present (the common
    part, as :func:`solution_summary`), ``e_u^2 = n_u^2 + d_u^2 / N_eff,u`` its expected square without a common
    cause, where ``n_u`` is the noise of ``m_u`` (from the solutions' SNR) and ``d_u`` the W-weighted rms over the
    antennas of each antenna's change from its own time mean, less the interval's common part (a static antenna error is
    not a time variation; independent antenna variations leave a common part of about ``d_u / sqrt(N_eff)``; ``N_eff
    = (sum W)^2 / sum W^2``). The scan candidate is refused when ``rms(m) > COMMON_MODE_REFUSE_NSIGMA rms(e)``: a
    source whose flux varies, or a transmission error common to the antennas, but not a random walk of each antenna.
    Returns ``rms``, ``expected``, ``n_intervals``, ``refuse``.
    """
    units = sol["units"]
    uo = np.flatnonzero(np.asarray(units.obs) == obs)
    W = sol["W"][uo]
    good = sol["good"][uo]
    snr = sol["snr"][uo]
    lnv = np.log(sol["amplitude"][uo])
    var = np.where(good & (snr > 0), 1.0 / np.where(snr > 0, snr, 1.0) ** 2, 0.0)
    # each antenna's own time mean (W-weighted over the intervals where it is applied): its static error is not a
    # time variation and must not inflate the expectation
    wa = np.where((W > 0) & good, W, 0.0)
    ant_mean = np.sum(wa * lnv, axis=0) / np.where(wa.sum(axis=0) > 0, wa.sum(axis=0), 1.0)
    m_l: List[float] = []
    e_l: List[float] = []
    for u in range(uo.size):
        w = wa[u]
        tot = float(w.sum())
        if tot <= 0 or np.count_nonzero(w) < 2:
            continue
        m = float(np.sum(w * lnv[u]) / tot)
        dev = lnv[u] - ant_mean
        md = float(np.sum(w * dev) / tot)
        d2 = float(np.sum(w * (dev - md) ** 2) / tot)
        n_eff = tot ** 2 / float(np.sum(w ** 2))
        n2 = float(np.sum(w ** 2 * var[u])) / tot ** 2
        m_l.append(m)
        e_l.append(n2 + d2 / n_eff)
    if len(m_l) < 2:
        return {"rms": None, "expected": None, "n_intervals": len(m_l), "refuse": False}
    rms = float(np.sqrt(np.mean(np.square(m_l))))
    exp_ = float(np.sqrt(np.mean(e_l)))
    return {"rms": rms, "expected": exp_, "n_intervals": len(m_l),
            "refuse": bool(exp_ > 0 and rms > COMMON_MODE_REFUSE_NSIGMA * exp_)}


def rules_record() -> Dict[str, Any]:
    """The rules of the amplitude stage, for the record (``rules.amplitude``)."""
    return {"accept": f"corrected held-out residual improvement dE_corr = dE_raw + Pi_half/2 > {AMP_ACCEPT_SIGMA:g} "
                      f"sigma, no floor; sigma = {AMP_SIGMA}: sqrt(sum_held s P [4 (g - 1)^2 + 6 v]) / sum_held P "
                      f"(thermal, from the weights; J0, JT, JMIN and the split-half estimators recorded only)",
            "select": f"scan or per-spw candidate only when it beats the EB candidate by > {AMP_SELECT_SIGMA:g} "
                      f"paired sigma",
            "gate": f"SNR_i(T) sigma_a >= {AMP_GATE:g} (predicted SNR from the model and the weights)",
            "outlier": f"|a - 1| > {AMP_OUTLIER:g} sigma_a after the provisional normalisation: not applied, warned",
            "normalisation": "per EB and solved spw group, the W-weighted mean of ln a over antennas and intervals is "
                             "0 (W = sum w|M|^2); solutions not applied count as 1; not CASA solnorm",
            "e1": f"sigma_a x snr_eb > {SCATTER_SIGNIFICANCE:g}",
            "e3": f"G - E_cl n_p/n_d > {CLOSURE_NSIGMA:g} sqrt(2 n_p) (cells of predicted SNR >= "
                  f"{CLOSURE_SNR_MIN:g})",
            "e3b": (f"stage not attempted when some EB's data/model ratio has a trend in log |uv| that antenna gains "
                    f"cannot represent: D = R1 - R_ab > chi2_(1-{UV_TREND_ALPHA:g})(k) ({UV_TREND_BINS} bins, merged "
                    f"to >= {UV_TREND_MIN_BASELINES} baselines)"),
            "scan_common_mode": (f"scan candidate refused when the rms of its common time variation > "
                                 f"{COMMON_MODE_REFUSE_NSIGMA:g} x the rms expected from noise and independent "
                                 f"antenna variations"),
            "closure_after": f"E_cl increase > {CLOSURE_AFTER_NSIGMA:g} sigma (paired antenna jackknife): not applied",
            "scale_floor": AMP_SCALE_FLOOR,
            "constants": {"AMP_ACCEPT_SIGMA": AMP_ACCEPT_SIGMA, "AMP_SELECT_SIGMA": AMP_SELECT_SIGMA,
                          "AMP_GATE": AMP_GATE, "AMP_OUTLIER": AMP_OUTLIER, "AMP_SCALE_FLOOR": AMP_SCALE_FLOOR,
                          "CLOSURE_SNR_MIN": CLOSURE_SNR_MIN, "CLOSURE_NSIGMA": CLOSURE_NSIGMA,
                          "CLOSURE_AFTER_NSIGMA": CLOSURE_AFTER_NSIGMA, "UV_TREND_BINS": UV_TREND_BINS,
                          "UV_TREND_MIN_BASELINES": UV_TREND_MIN_BASELINES, "UV_TREND_ALPHA": UV_TREND_ALPHA,
                          "COMMON_MODE_REFUSE_NSIGMA": COMMON_MODE_REFUSE_NSIGMA},
            "spec": "held-out amplitude self-calibration"}


def evaluate_stage(vs: "_so.VisSummary", geom: "_so.Geometry", *, excluded: Optional[Dict[int, str]] = None,
                   eb_names: Optional[Dict[int, str]] = None, split: Optional[str] = None, minblperant: int = 4,
                   distance_m: Optional[Dict[int, float]] = None,
                   scatter: Optional[Dict[int, Dict[str, Any]]] = None,
                   s_rows: Optional[np.ndarray] = None, uv_trend: Optional[bool] = None) -> Dict[str, Any]:
    """Decide the amplitude stage on the product: E3b, E1-E3 per EB, G2a over the candidates, selection, acceptance.

    Solve, gate and normalise the candidates and apply a 2 sigma held-out test. The caller checks that
    the peak SNR exceeds the combined coherent limit and performs the post-stage checks.
    Steps: noise scale; sigma_a per EB (:func:`even_odd_scatter`, unless
    ``scatter`` is given); E3 (:func:`closure_decomposition`); the EBs passing E1-E3 (:func:`eb_conditions`; the
    others keep 1); the G2 split (even/odd, or band halves when scans are short); every candidate of
    :func:`amplitude_candidates` scored by :func:`heldout_residual` on the same held rows; :func:`select_candidate`;
    :func:`acceptance` of the chosen; the chosen candidate's production solution on all rows of the EBs attempted
    (:func:`solve_amplitudes`), computed also when not applied (its counts are recorded).

    Args:
        vs, geom: the summary of the product (DATA with every phase table, MODEL the final model) and its geometry.
        excluded: E2, {observation: reason} of the EBs the caller excludes (None: none).
        eb_names: {observation: EB id} for the record keys (default: the observation id as text).
        split: "time" or "band" (None: ``ajisai.solint.split_mode``).
        minblperant: see :func:`solve_gains`.
        distance_m: {antenna: distance from the array centre (m)} for the scatter's outlier record.
        scatter: precomputed :func:`even_odd_scatter` (keyed by observation).
        s_rows: per-row noise scale (None: measured).
        uv_trend: apply E3b (:func:`uv_trend_test`) first (None: :data:`UV_TREND_TEST`). When some EB's data/model
            ratio depends on baseline length beyond what antenna gains represent, the stage is not attempted. Set
            False only for evaluation.

    After the selection, the scan candidate is refused when the common time variation of its production solution
    exceeds what noise and independent antenna variations explain in some EB (:func:`common_mode_excess`); the
    selection is then made again without it (recorded under ``selection["refused"]``).

    Returns:
        dict: the engine part of the ``selfcal.amplitude_stage`` record: ``attempted``, ``decision`` ("apply" |
        "reject" | "not_attempted"), ``reason``, ``per_eb``, ``candidates``, ``selection``, ``g2_split``, ``rules``;
        under ``"_"`` (internal, not JSON): ``solution`` (the chosen candidate's production solution for the table),
        ``candidate``, ``s_rows``, ``results``.
    """
    if s_rows is None:
        s_rows = _so._s_rows(vs, _so.noise_scale(vs, geom))
    names = {int(k): str(v) for k, v in (eb_names or {}).items()}

    def name(o: int) -> str:
        return names.get(int(o), str(int(o)))
    use_trend = UV_TREND_TEST if uv_trend is None else bool(uv_trend)
    trend = uv_trend_test(vs, s_rows) if use_trend else None
    trend_rec = ({"applied": use_trend, "per_eb": ({name(o): dict(r, observation_id=int(o)) for o, r in trend.items()}
                                                   if trend is not None else None),
                  "pass": bool(trend is None or all(r["pass"] for r in trend.values()))})
    if trend is not None and not trend_rec["pass"]:
        bad = [o for o, r in trend.items() if not r["pass"]]
        return {"attempted": False, "rules": rules_record(), "candidates": [], "selection": None, "g2_split": None,
                "accept": None, "chosen": None, "ebs_attempted": [], "per_eb": {}, "uv_trend": trend_rec,
                "decision": "not_attempted",
                "reason": ("E3b: " + "; ".join(f"{name(o)}: {trend[o]['reason'][len('E3b: '):]}" for o in bad)),
                "_": {"solution": None, "candidate": None, "s_rows": s_rows, "results": {}}}
    if scatter is None:
        scatter = even_odd_scatter(vs, geom, s_rows, minblperant, distance_m=distance_m)
    closure = closure_decomposition(vs, s_rows)
    cond = eb_conditions(scatter, closure, excluded)
    included = [o for o, r in cond.items() if r["attempt"]]
    sigma_a = {int(o): r.get("sigma_a") for o, r in scatter.items()}
    rec: Dict[str, Any] = {"attempted": bool(included), "rules": rules_record(), "candidates": [],
                           "selection": None, "g2_split": None, "accept": None, "chosen": None,
                           "ebs_attempted": [name(o) for o in included],
                           "per_eb": {name(o): dict(r, observation_id=int(o)) for o, r in cond.items()},
                           "uv_trend": trend_rec}
    if not included:
        rec.update({"decision": "not_attempted",
                    "reason": "no EB passes E1-E3 (" + "; ".join(f"{name(o)}: {r['reason']}"
                                                                   for o, r in cond.items()) + ")",
                    "_": {"solution": None, "candidate": None, "s_rows": s_rows, "results": {}}})
        return rec
    mode = split or _so.split_mode(geom, vs.y_half is not None and vs.P_half is not None)
    splits = _so.make_splits(vs, geom, mode)
    rec["g2_split"] = mode
    cands = amplitude_candidates(vs, geom, included)
    results: Dict[str, Dict[str, Any]] = {}
    for c in cands:
        if c["evaluate"]:
            results[c["label"]] = heldout_residual(vs, geom, c["cand"], c["mode"], splits, s_rows, sigma_a,
                                                   included, minblperant)
    sel = select_candidate(results, "EB")
    chosen = sel["chosen"]
    if chosen == "scan":
        scand = [c for c in cands if c["label"] == "scan"][0]
        ssol = solve_amplitudes(vs, geom, scand["cand"], scand["mode"], sigma_a, s_rows, obs=included,
                                minblperant=minblperant)
        cms = {name(o): common_mode_excess(ssol, o) for o in included}
        over = {eb: c for eb, c in cms.items() if c["refuse"]}
        if over:
            sel = select_candidate({k: v for k, v in results.items() if k != "scan"}, "EB")
            sel["refused"] = {"scan": {
                "reason": (f"the common time variation of the scan solution exceeds {COMMON_MODE_REFUSE_NSIGMA:g} x "
                           f"what noise and independent antenna variations explain in {', '.join(sorted(over))} "
                           f"(source variability or a transmission error; per-scan antenna amplitudes would absorb "
                           f"it): the scan candidate is refused"),
                "common_mode": {eb: c for eb, c in over.items()}}}
            chosen = sel["chosen"]
        sel["common_mode_scan"] = cms
    res = results[chosen]
    dec = acceptance(res["dE_corr"], res["sigma"])
    ccand = [c for c in cands if c["label"] == chosen][0]
    sol = solve_amplitudes(vs, geom, ccand["cand"], ccand["mode"], sigma_a, s_rows, obs=included,
                           minblperant=minblperant)
    for c in cands:
        r = results.get(c["label"])
        entry: Dict[str, Any] = {"label": c["label"], "solint": c["cand"]["label"] if c["cand"] else None,
                                 "spw": c["spw"], "gaincal": dict(c["gaincal"]), "evaluated": bool(r is not None),
                                 "note": c["note"], "chosen": c["label"] == chosen}
        if r is not None:
            a = acceptance(r["dE_corr"], r["sigma"])
            entry.update({k: r.get(k) for k in ("dE_raw", "Pi_half", "dE_corr", "sigma", "n_jackknife",
                                                 "sigma_variants", "splits")})
            entry["threshold"] = a["threshold"]
        rec["candidates"].append(entry)
    rec["selection"] = sel
    for o in included:
        rec["per_eb"][name(o)].update(solution_summary(sol, o, vs.antenna_names))
    rec.update({"decision": "apply" if dec["accept"] else "reject", "accept": dec,
                "chosen": {"label": chosen, "spw": ccand["spw"], "gaincal": dict(ccand["gaincal"])},
                "reason": (f"{chosen} ({ccand['spw']} spws): {dec['reason']}"
                           + ("; chosen over EB by the paired test" if chosen != "EB" else "")),
                "_": {"solution": sol, "candidate": ccand, "s_rows": s_rows, "results": results}})
    return rec


# ============================================================================
# Steps 6-7 (the pure parts): the table's columns and checks, G3, precondition 2, the record
# ============================================================================

#: A written table is used only when every applied amplitude reads back within this relative difference and every
#: phase within this many radians of 0 (the ML phase tables' ROUNDTRIP_MAX_RAD).
TABLE_ROUNDTRIP_MAX = 1e-6


def table_columns(j: np.ndarray, ok: np.ndarray, ant: np.ndarray, amplitude: np.ndarray, good: np.ndarray,
                  valid: np.ndarray, snr: np.ndarray, shape: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
    """CPARAM, FLAG, SNR and PARAMERR of a gaincal table holding an amplitude solution.

    On a row matched to a unit (:func:`ajisai.mlphase.match_rows`) whose antenna has a valid solution: CPARAM the
    applied amplitude ``a / c`` as a real number (phase 0: only the amplitude is applied), FLAG not ``good`` (G1a,
    outliers and the EBs not attempted keep amplitude 1 through applymode 'calonly'), SNR the predicted solution
    SNR (never 0 on a solution: an SNR that is not finite or not positive is written as -1) and PARAMERR
    1/max(SNR, 1e-6); elsewhere
    CASA's placeholder (CPARAM 1, SNR 0, PARAMERR 0, flagged). ``shape``: (npol, nchan, nrow) of the table's CPARAM.
    Returns the four columns and ``solution`` (bool per row). Pure: the caller puts the columns.
    """
    npol, nchan, nrow = shape
    jj = np.where(ok, j, 0)
    a = np.asarray(ant, np.int64)
    sol = np.asarray(ok, bool) & valid[jj, a]
    s_ = np.where(sol, snr[jj, a], 0.0)
    s_ = np.where(np.isfinite(s_) & (s_ > 0), s_, np.where(sol, -1.0, 0.0))
    cp = np.where(sol, amplitude[jj, a], 1.0).astype(complex)
    fl = np.where(sol, ~good[jj, a], True)
    pe = np.where(sol, 1.0 / np.maximum(s_, 1e-6), 0.0)
    rep = (npol, nchan, 1)
    return {"CPARAM": np.tile(cp[None, None, :], rep), "FLAG": np.tile(fl[None, None, :], rep).astype(bool),
            "SNR": np.tile(s_[None, None, :], rep).astype(float),
            "PARAMERR": np.tile(pe[None, None, :], rep).astype(float), "solution": sol}


def write_checks(j: np.ndarray, ok: np.ndarray, ant: np.ndarray, cparam: np.ndarray, flag: np.ndarray,
                 amplitude: np.ndarray, good: np.ndarray, valid: np.ndarray,
                 expected_flag: np.ndarray, left: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Checks of an amplitude table read back after the write (the ML tables' checks, mlphase.write_checks).

    The applied amplitudes within :data:`TABLE_ROUNDTRIP_MAX` (relative) and their phases within the same number of
    radians of 0, the flags identical to those written, and every applied solution (``good``) present in an
    unflagged row, except those of the units ``left`` (per unit, True: its data are not corrected by this table).
    ``pass`` False: the table must not be applied. Pure.
    """
    jj = np.where(ok, j, 0)
    a = np.asarray(ant, np.int64)
    sol = np.asarray(ok, bool) & valid[jj, a]
    applied = sol & ~np.asarray(expected_flag, bool).all(axis=(0, 1))
    cp = np.asarray(cparam)
    want = amplitude[jj, a]
    rel = np.abs(np.abs(cp) / np.where(want > 0, want, 1.0)[None, None, :] - 1.0)
    amp_err = float(np.max(np.where(applied[None, None, :], rel, 0.0))) if cp.size else 0.0
    ph_err = float(np.max(np.where(applied[None, None, :], np.abs(np.angle(cp)), 0.0))) if cp.size else 0.0
    flags_ok = bool(np.array_equal(np.asarray(flag, bool), np.asarray(expected_flag, bool)))
    have = set(zip(jj[applied].tolist(), a[applied].tolist()))
    needed = good if left is None else good & ~np.asarray(left, bool)[:, None]
    want_pairs = set(zip(*[x.tolist() for x in np.nonzero(needed)]))
    missing = len(want_pairs - have)
    ok_all = bool(amp_err <= TABLE_ROUNDTRIP_MAX and ph_err <= TABLE_ROUNDTRIP_MAX and flags_ok and missing == 0)
    return {"pass": ok_all, "max_amplitude_relative_error": amp_err, "max_phase_rad": ph_err,
            "flags_identical": flags_ok, "applied_solutions_missing": int(missing),
            "unmatched_rows": int((~np.asarray(ok, bool)).sum()), "n_rows": int(np.asarray(ok).size),
            "rule": (f"amplitudes within {TABLE_ROUNDTRIP_MAX:g} (relative), phases within {TABLE_ROUNDTRIP_MAX:g} "
                     f"rad of 0, flags as written, every applied solution in an unflagged row")}


def corrected_summary(vs: "_so.VisSummary", sol: Dict[str, Any]) -> "_so.VisSummary":
    """The summary of the data with a solution applied as applycal applies its table (:func:`row_amplitudes`:
    linear per observation, calonly), against the same model: ``y / (a_1 a_2)``, ``P`` unchanged.

    The returned summary carries only the row data (times, ids, ``y``, ``P``, ``uvdist_m``, ``w``, the band
    halves, ``interval`` and ``scan_bounds``); ``S``, ``phi0``, ``source``, the spw
    frequency, baseband and bandwidth arrays and ``field`` are not copied."""
    g, _ = row_amplitudes(vs, sol["units"], sol["amplitude"], sol["good"])
    hy = None if vs.y_half is None else vs.y_half / g[None, :]
    return _so.VisSummary(time=vs.time, obs=vs.obs, scan=vs.scan, spw=vs.spw, a1=vs.a1, a2=vs.a2, y=vs.y / g,
                          P=vs.P, antenna_names=list(vs.antenna_names), uvdist_m=vs.uvdist_m, y_half=hy,
                          P_half=vs.P_half, interval=vs.interval, w=vs.w, scan_bounds=vs.scan_bounds)


def g3_stage(vs: "_so.VisSummary", sol: Dict[str, Any], s_rows: Optional[np.ndarray] = None,
             eb_names: Optional[Dict[int, str]] = None) -> Dict[str, Any]:
    """G3 of the amplitude stage: the data/model flux ratio of the shortest 20 % of the baselines per EB
    (:func:`ajisai.solint.g3_short_baseline_ratio`), before and after the stage with the model of the final image held fixed.

    With the model fixed the change is the stage's own change of the short-baseline flux, the signature of a gain
    that absorbed missing extended flux; the remade model would follow the corrected data and hide it.
    The after-stage data are the solution applied as the table is (:func:`corrected_summary`). An EB whose ratio
    moves by more than max(3 sigma, 1 %) fails (``ajisai.solint.g3_compare``; its sigma treats the two ratios
    as independent, conservative here). An EB that the solution corrects and whose ratio cannot be evaluated (no
    baseline lengths, no model power on the shortest baselines, a ratio of 0) fails too. One failing EB rejects the
    whole stage. Returns ``per_eb``,
    ``exceeds`` (any EB) and the rule.
    """
    names = {int(k): str(v) for k, v in (eb_names or {}).items()}
    before = _so.g3_short_baseline_ratio(vs, s_rows=s_rows)
    after = _so.g3_short_baseline_ratio(corrected_summary(vs, sol), s_rows=s_rows)
    cmp = _so.g3_compare(before, after)
    corrected = set(int(o) for o in np.unique(np.asarray(sol["units"].obs)[np.asarray(sol["good"]).any(axis=1)]))
    for o in sorted(corrected - set(cmp)):
        cmp[o] = {"before": None, "after": None, "relative_change": None, "limit": None, "exceeds": True,
                  "evaluable": False}
    for o, v in cmp.items():
        if not v.get("evaluable", True):
            v["exceeds"] = o in corrected
    per = {names.get(int(o), str(int(o))): dict(v, observation_id=int(o)) for o, v in cmp.items()}
    return {"per_eb": per, "exceeds": bool(any(v["exceeds"] for v in cmp.values())),
            "model": "the final image's model before the stage, held fixed",
            "rule": ("data/model flux ratio of the shortest 20 % of the baselines per EB before and after the stage "
                     "(the table applied as applycal applies it); a change > max(3 sigma, 1 %) rejects the stage")}


def dr_limits(n_ant: int, sigma_a: Optional[float]) -> Dict[str, Any]:
    """The dynamic range that residual antenna amplitude errors allow in one EB (precondition 2).

    Args:
        n_ant: number of antennas with data in the EB (:func:`antennas_per_observation`).
        sigma_a: fractional rms of the antenna amplitude errors (:func:`amplitude_scatter`); None: not measured.

    Returns:
        dict: ``coherent`` = sqrt(n_ant) / sigma_a (errors coherent at the source) and ``incoherent`` =
        n_ant / sigma_a. Both are None when ``sigma_a`` is None, not finite or negative, or when ``n_ant`` is 0.
        When ``sigma_a`` is 0 (and ``n_ant`` is not 0) both are None and the dict also holds ``unlimited`` = True.
        Pure.
    """
    if sigma_a is None or not n_ant or not math.isfinite(float(sigma_a)) or float(sigma_a) < 0:
        return {"coherent": None, "incoherent": None}
    if float(sigma_a) == 0.0:
        return {"coherent": None, "incoherent": None, "unlimited": True}
    return {"coherent": math.sqrt(float(n_ant)) / sigma_a, "incoherent": float(n_ant) / sigma_a}


def combined_dr_limit(per_eb: Dict[Any, Dict[str, Any]], weights: Dict[Any, float]) -> Dict[str, Any]:
    """The limit of the combined image, ``1/DR^2 = sum (w_k / DR_k)^2`` over the EBs with a measured sigma_a (those
    with sigma_a = 0 keep their weight and add nothing; the EBs without one are left out and named). The weights
    are normalised over the EBs used.

    Args:
        per_eb: {EB: record with ``dr_limit``, the dict of :func:`dr_limits`}.
        weights: {EB: w_k} (:func:`eb_weight_fractions`).

    Returns:
        dict: ``coherent`` and ``incoherent`` (None when no EB has a finite limit), for each the EBs used
        (``coherent_ebs``, ``incoherent_ebs``) and left out (``coherent_left_out``, ``incoherent_left_out``),
        ``unlimited_ebs`` and ``unlimited`` (some EB has sigma_a = 0 and no EB limits the coherent value). Pure.
    """
    out: Dict[str, Any] = {}
    lims = {eb: (rec.get("dr_limit") or {}) for eb, rec in per_eb.items()}
    ebs = list(per_eb) + [eb for eb in weights if eb not in per_eb]
    unlimited = [eb for eb, d in lims.items() if d.get("unlimited")]
    for key in ("coherent", "incoherent"):
        limited = [eb for eb, d in lims.items() if d.get(key)]
        used = [eb for eb in per_eb if eb in limited or eb in unlimited]
        tot = sum(float(weights.get(eb, 0.0)) for eb in used) or 1.0
        s = 0.0
        for eb in limited:
            s += (float(weights.get(eb, 0.0)) / tot / float(lims[eb][key])) ** 2
        out[key] = (1.0 / math.sqrt(s)) if s > 0 else None
        out[key + "_ebs"] = used
        out[key + "_left_out"] = [eb for eb in ebs if eb not in used]
    out["unlimited_ebs"] = unlimited
    out["unlimited"] = bool(unlimited) and out["coherent"] is None
    return out


def eb_weight_fractions(vs: "_so.VisSummary") -> Dict[int, float]:
    """Each EB's share of the data weight, the w_k of the combined limit when the caller gives none: the sum of the
    rows' weight in the predicted solution time (``VisSummary.w``, both parallel hands, the natural weight tclean sums;
    the model power ``P`` when the summary has no ``w``). A caller may pass its own fractions instead."""
    w = vs.w if vs.w is not None else vs.P
    tot = float(np.sum(w))
    return {int(o): (float(np.sum(w[vs.obs == o])) / tot if tot > 0 else 0.0) for o in np.unique(vs.obs)}


def antennas_per_observation(vs: "_so.VisSummary") -> Dict[int, int]:
    """The number of antennas with data in each EB (the N of the DR limits)."""
    return {int(o): int(np.unique(np.concatenate([vs.a1[vs.obs == o], vs.a2[vs.obs == o]])).size)
            for o in np.unique(vs.obs)}


def precondition_effect(scatter: Dict[int, Dict[str, Any]], n_ant: Dict[int, int], weights: Dict[int, float],
                        peak_snr: Optional[float]) -> Dict[str, Any]:
    """Precondition 2 of the stage, judged by the engine: the final image's peak SNR exceeds the
    combined coherent limit sqrt(N)/sigma_a, and some EB has sigma_a x snr_eb > 2.

    ``scatter``: :func:`even_odd_scatter`; ``n_ant``: :func:`antennas_per_observation`; ``weights``: w_k per EB;
    ``peak_snr``: the final image's peak / rms (None: not given; that comparison is then skipped and recorded, the significant EBs are
    still required).
    Returns ``pass``, ``reason``, ``peak_snr``, ``dr_lim_coherent``, ``dr_lim_incoherent`` and the combination.
    """
    per = {int(o): dict(r, dr_limit=dr_limits(n_ant.get(int(o), 0), r.get("sigma_a"))) for o, r in scatter.items()}
    comb = combined_dr_limit(per, {int(k): float(v) for k, v in weights.items()})
    sig = [o for o, r in scatter.items() if r.get("significant")]
    coh = comb["coherent"]
    rec: Dict[str, Any] = {"peak_snr": None if peak_snr is None else float(peak_snr), "dr_lim_coherent": coh,
                           "dr_lim_incoherent": comb["incoherent"], "limiting": "coherent",
                           "significant_ebs": [int(o) for o in sig], "combined": comb,
                           "dr_limit_per_eb": {int(o): r["dr_limit"] for o, r in per.items()}}
    if not sig:
        rec.update({"pass": False, "reason": (f"precondition 2: no EB with sigma_a x snr_eb > "
                                              f"{SCATTER_SIGNIFICANCE:g}")})
    elif coh is None:
        rec.update({"pass": False, "reason": "precondition 2: no combined coherent limit (no EB limits the image)"})
    elif peak_snr is None or not np.isfinite(float(peak_snr)):
        rec.update({"pass": True, "checked": False,
                    "reason": "precondition 2: the peak SNR was not given; only the significant EBs are checked"})
    elif float(peak_snr) > coh:
        rec.update({"pass": True, "checked": True,
                    "reason": f"precondition 2: peak SNR {float(peak_snr):.4g} > combined coherent limit {coh:.4g}"})
    else:
        rec.update({"pass": False, "checked": True,
                    "reason": (f"precondition 2: peak SNR {float(peak_snr):.4g} <= combined coherent limit {coh:.4g}: "
                               f"the amplitude errors do not limit the image")})
    return rec


#: The keys of the ``selfcal.amplitude_stage`` record (:func:`stage_record`).
RECORD_KEYS = ("attempted", "decision", "reason", "preconditions", "per_eb", "candidates", "table", "checks",
               "products")
#: Keys of the ``preconditions`` record of :func:`stage_record`: the depth rule, the stop of the mask growth, the
#: peak SNR, the coherent and incoherent DR limits, the limiting term and the baseline-length trend test (E3b).
PRECONDITION_KEYS = ("depth_rule_met", "mask_growth_stopped", "peak_snr", "dr_lim_coherent", "dr_lim_incoherent",
                     "limiting", "uv_trend")


def stage_record(decision: str, reason: str, preconditions: Dict[str, Any],
                 rec: Optional[Dict[str, Any]] = None, table: Optional[Dict[str, Any]] = None,
                 checks: Optional[Dict[str, Any]] = None,
                 products: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The engine's part of the ``selfcal.amplitude_stage`` record, with the keys of :data:`RECORD_KEYS`.

    ``decision``: "apply" | "reject" | "not_attempted"; ``rec``: :func:`evaluate_stage`'s record (per_eb and
    candidates; ``common_mode_rms`` added per EB); ``preconditions`` is cut to the schema's keys, with ``uv_trend``
    (E3b, :func:`uv_trend_test`) taken from ``rec`` when the caller has none (None when E3b was not reached). The caller adds
    its own checks (flux network, DR, symmetric residual, F_corr, weights) and products. Pure.

    Raises:
        ValueError: if ``decision`` is not "apply", "reject" or "not_attempted".
    """
    if decision not in ("apply", "reject", "not_attempted"):
        raise ValueError(f"decision must be apply, reject or not_attempted; got {decision!r}")
    per_eb: Dict[str, Any] = {}
    for name, r in ((rec or {}).get("per_eb") or {}).items():
        r = dict(r)
        if "common_mode" in r:
            r["common_mode_rms"] = (r.get("common_mode") or {}).get("rms")
        per_eb[str(name)] = r
    pre = {k: preconditions.get(k) for k in PRECONDITION_KEYS}
    if pre.get("uv_trend") is None:
        pre["uv_trend"] = (rec or {}).get("uv_trend")
    return {"attempted": decision != "not_attempted", "decision": decision, "reason": str(reason),
            "preconditions": pre,
            "per_eb": per_eb, "candidates": list((rec or {}).get("candidates") or []),
            "table": table, "checks": dict(checks or {}), "products": dict(products or {})}


def strip_internal(rec: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of an :func:`evaluate_stage` record without the internal objects (for justification.json)."""
    return {k: v for k, v in rec.items() if k != "_"}


__all__: List[str] = [
    "AMP_ACCEPT_SIGMA", "AMP_SELECT_SIGMA", "AMP_SIGMA", "AMP_GATE", "AMP_OUTLIER", "AMP_SCALE_FLOOR",
    "SCATTER_SIGNIFICANCE",
    "SCATTER_OUTLIER_NSIGMA", "CLOSURE_SNR_MIN", "CLOSURE_NSIGMA", "CLOSURE_AFTER_NSIGMA", "N_ITER", "TOL",
    "solve_gains", "solve_units_ap", "information_weights", "normalise", "correction_means", "gate_solutions",
    "solve_amplitudes", "amplitude_scatter", "eb_candidate", "even_odd_scatter", "closure_cells",
    "closure_decomposition", "closure_change", "row_amplitudes", "heldout_residual", "paired_difference", "acceptance",
    "amplitude_candidates", "select_candidate", "eb_conditions", "solution_summary", "rules_record",
    "evaluate_stage", "strip_internal", "TABLE_ROUNDTRIP_MAX", "table_columns", "write_checks", "corrected_summary",
    "g3_stage", "dr_limits", "combined_dr_limit", "eb_weight_fractions", "antennas_per_observation",
    "precondition_effect", "RECORD_KEYS", "PRECONDITION_KEYS", "stage_record", "engine_gate_mask",
    "resolve_amplitudes", "resolve_summary", "UV_TREND_BINS", "UV_TREND_MIN_BASELINES", "UV_TREND_ALPHA",
    "UV_TREND_TEST", "COMMON_MODE_REFUSE_NSIGMA", "uv_trend_test", "common_mode_excess",
]
