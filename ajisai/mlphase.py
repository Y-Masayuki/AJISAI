#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ajisai.mlphase
==============
Maximum-likelihood phase tables for the later self-calibration stages (pure numpy).

The ML solver can be used with per-antenna intervals. For stage 2 and the later phase-only stages:

* the phases of every solution unit are solved by AJISAI's own maximum-likelihood solver
  (:func:`ajisai.solint.solve_phases`, 200 iterations, called the same way as for the training solutions of the
  held-out test G2) on the stage's data and model;
* a solution is kept iff the predicted SNR passes G1 (``solint.G1_SNR_MIN``) and the data-side cross-validated
  SNR ``z_cv`` (:func:`zcv`: each band half judged with the phases solved from the other half only) is at least
  :data:`ZCV_MIN` (flag rate matched to gaincal's minsnr 3 at a true SNR of 4);
* the phases are written into a gaincal table of the same solint and combine (the "skeleton", gaincal's rows,
  times, antennas and spw labels): CPARAM the unit phasor, FLAG = not kept, SNR = z_cv, PARAMERR = 1/max(SNR,
  1e-6); rows without a solution keep CASA's placeholder form (CPARAM 1, SNR 0, flagged). The table is applied with
  applycal as a gaincal table is (:func:`table_columns`, :func:`write_checks`);
* the stage is evaluated with the loss table measured for these solutions (:func:`ml_loss`, bound with
  ``solint.loss_table``).

The CASA side (copying the skeleton, putting the columns) lives in ``ajisai.core``; this module holds the numbers
and the checks of a written table (phases read back within 1e-6 rad, flags identical, every row matched to a unit
and every solved unit to a row, each row's TIME inside its unit's time coverage). Python 3.8 compatible, numpy
only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import solint as _so

# ============================================================================
# Rules (pinned by tests/test_mlphase.py)
# ============================================================================

#: The loss -ln C of the ML solutions at a true SNR, measured by simulation (43 antennas, 300 trials per SNR node,
#: AJISAI ``solve_phases``, a point source in the layout of the CASA loss table). The ML solutions lose
#: 0.70-0.92 of the CASA table's loss at 43 antennas.
ML_LOSS_SNR = (2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0)
#: The measured loss -ln C of the ML solutions at each SNR node of :data:`ML_LOSS_SNR` (same simulation).
ML_LOSS_NEG_LN_C = (0.5917, 0.2829, 0.1524, 0.0709, 0.0425, 0.0212, 0.0101, 0.0025)

#: The data-side floor of the gate, z_cv >= 2, used together with G1:
#: at a true SNR of 4 it flags 13 % of the
#: solutions, as gaincal's minsnr 3 does, while pure noise passes 3 % (25 % for CASA's SNR column at 3).
ZCV_MIN = 2.0

#: Iteration limit of :func:`ajisai.solint.solve_phases` (its default ``n_iter``), written to the solution record.
#: The record only: the solve uses the default of ``solve_phases``, so changing this value does not change it.
N_ITER = 200

#: Check of a written table: the largest phase difference read back (rad).
ROUNDTRIP_MAX_RAD = 1e-6

#: Later stages use "ml" (this module, default) or "casa" (gaincal 'p').
PHASE_SOLVERS = ("ml", "casa")


def ml_loss(snr) -> np.ndarray:
    """The coherence loss -ln C of an ML phase solution at a true SNR (:func:`ajisai.solint.casa_loss`'s form, ML table).

    Log-log interpolation of :data:`ML_LOSS_NEG_LN_C`; above SNR 20 the thermal limit ``0.0025 (20/SNR)^2``;
    below SNR 2 the first segment extended.

    Args:
        snr: true SNR per solution (scalar or array).

    Returns:
        -ln C with the shape of ``snr``; 0 at an infinite snr (the thermal limit); inf where ``snr <= 0`` or NaN.
    """
    snr = np.asarray(snr, dtype=float)
    out = np.full(snr.shape, np.inf)
    xs = np.log(np.asarray(ML_LOSS_SNR))
    ys = np.log(np.asarray(ML_LOSS_NEG_LN_C))
    pos = snr > 0   # +inf stays in: the thermal limit of an infinite SNR is 0; NaN is False
    ls = np.log(np.where(pos, snr, 1.0))
    inside = pos & (snr >= ML_LOSS_SNR[0]) & (snr <= ML_LOSS_SNR[-1])
    out[inside] = np.exp(np.interp(ls[inside], xs, ys))
    high = pos & (snr > ML_LOSS_SNR[-1])
    out[high] = ML_LOSS_NEG_LN_C[-1] * (ML_LOSS_SNR[-1] / snr[high]) ** 2
    low = pos & (snr < ML_LOSS_SNR[0])
    slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
    out[low] = np.exp(ys[0] + slope * (ls[low] - xs[0]))
    return out


def loss_of(solver: str):
    """The loss table of a phase solver.

    Args:
        solver: one of :data:`PHASE_SOLVERS`.

    Returns:
        :func:`ml_loss` for "ml"; None for "casa" (the caller then uses the CASA table).

    Raises:
        ValueError: for an unknown solver.
    """
    if solver not in PHASE_SOLVERS:
        raise ValueError(f"phase solver must be one of {PHASE_SOLVERS}; got {solver!r}")
    return ml_loss if solver == "ml" else None


def wrap(x) -> np.ndarray:
    """Wrap phases (rad) into (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(x, dtype=float)))


# ============================================================================
# Solves and the data-side SNR
# ============================================================================

def solve(vs: "_so.VisSummary", units: "_so.Units", y: np.ndarray, P: np.ndarray, rows: np.ndarray,
          refant: Optional[int], minblperant: int, f: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Solve the ML phases of one candidate's solution units.

    The solve is frequency-scaled (spws combined, or per baseband) when ``f`` is given, else unscaled per unit
    (per spw).

    Args:
        vs: the visibility summary of the current state.
        units: solution units of the candidate (``solint.solution_units``).
        y: per-row data sums ``sum w V M*`` to solve from.
        P: per-row model power.
        rows: bool mask of the rows used.
        refant: reference antenna index (None: none).
        minblperant: minimum number of baselines per antenna.
        f: per-row frequency scale factor, or None.

    Returns:
        (phases in rad, valid), both of shape (n_units, n_ant).
    """
    rows = np.asarray(rows, bool)
    if f is None:
        return _so._solve_units(vs, units, y, P, rows, refant, minblperant)
    return _so._solve_units_scaled(vs, units, y, P, rows, refant, minblperant, f)


def zcv(vs: "_so.VisSummary", units: "_so.Units", y_h: Sequence[np.ndarray], P_h: Sequence[np.ndarray],
        rows: np.ndarray, refant: Optional[int], minblperant: int, f: Optional[np.ndarray], s_rows: np.ndarray,
        sols=None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Band-half cross-fitted in-phase SNR ``z_cv`` per (unit, antenna).

    Each band half h is solved on ``rows`` alone; half h's data are judged with the other half's solution only:
    ``c_r = sum_h m_r^{h'} Re(y_h e^{-i f (phi_{h',a} - phi_{h',b})})``, ``q_r = s_r sum_h m_r^{h'} P_h`` (only
    the halves whose term enters the numerator), ``z_cv[u, i] = sum c / sqrt(sum q)`` over the rows of antenna i in
    unit u. Pure noise gives mean 0 (each half's noise is independent of the other half's solution); a right model
    gives about sqrt(H) (H the antenna's information); a spurious model component gives no signal. NaN where an
    antenna has no evaluated term. Both band halves are scaled with the spw-centre factor ``f``; the halves'
    centres are nu_s -+ BW/4, an error of BW/(4 nu_s) (about 0.2 % at 1.875 GHz and 230 GHz) of the phase,
    negligible.

    Args:
        vs, units, rows, refant, minblperant, f: as in :func:`solve`.
        y_h, P_h: per-row data sums and model power of the two band halves.
        s_rows: per-row noise variance factor of the sums.
        sols: the two half solutions if already solved (else they are solved here).

    Returns:
        (z of shape (n_units, n_ant), info with the half solutions and the numerator and denominator sums).
    """
    if sols is None:
        sols = [solve(vs, units, y_h[h], P_h[h], rows, refant, minblperant, f) for h in (0, 1)]
    n_ant = vs.n_ant
    nu = units.time.size
    u = units.of_row
    ok_r = np.asarray(rows, bool) & (u >= 0)
    uu = np.maximum(u, 0)
    fr = 1.0 if f is None else f
    c = np.zeros(vs.n_rows)
    q = np.zeros(vs.n_rows)
    for h in (0, 1):
        ph, v = sols[1 - h]
        m = ok_r & v[uu, vs.a1] & v[uu, vs.a2]
        d = fr * (ph[uu, vs.a1] - ph[uu, vs.a2])
        c += np.where(m, (np.asarray(y_h[h]) * np.exp(-1j * d)).real, 0.0)
        q += np.where(m, s_rows * np.asarray(P_h[h]), 0.0)
    k1 = (uu * n_ant + vs.a1)[ok_r]
    k2 = (uu * n_ant + vs.a2)[ok_r]
    num = np.bincount(k1, c[ok_r], nu * n_ant) + np.bincount(k2, c[ok_r], nu * n_ant)
    den = np.bincount(k1, q[ok_r], nu * n_ant) + np.bincount(k2, q[ok_r], nu * n_ant)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1.0)), np.nan)
    return z.reshape(nu, n_ant), {"sols": sols, "num": num.reshape(nu, n_ant), "den": den.reshape(nu, n_ant)}


def den_rows(vs: "_so.VisSummary", units: "_so.Units", P_h: Sequence[np.ndarray], rows: np.ndarray,
             s_rows: np.ndarray) -> np.ndarray:
    """``sum s (P_half0 + P_half1)`` per (unit, antenna) over ``rows``.

    This is the information that the denominator of z_cv holds with both halves evaluated (model power and
    weights only), used to rescale a training-side z_cv (:func:`rescale_train_z`). Returns shape
    (n_units, n_ant).
    """
    n_ant = vs.n_ant
    nu = units.time.size
    u = units.of_row
    ok = np.asarray(rows, bool) & (u >= 0)
    q = (s_rows * (np.asarray(P_h[0]) + np.asarray(P_h[1])))[ok]
    k1 = (u * n_ant + vs.a1)[ok]
    k2 = (u * n_ant + vs.a2)[ok]
    return (np.bincount(k1, q, nu * n_ant) + np.bincount(k2, q, nu * n_ant)).reshape(nu, n_ant)


def rescale_train_z(z_tr: np.ndarray, den_all: np.ndarray, den_tr: np.ndarray) -> np.ndarray:
    """A training-side z_cv on the full-data scale: ``z_tr sqrt(den_all / den_tr)``.

    ``den_all`` and ``den_tr`` come from ``den_rows`` on all rows and on the training rows. NaN stays NaN;
    a non-positive denominator gives NaN.

    The factor (about sqrt 2 for the even/odd and the spw halves) puts the signal on the full-data scale, and it
    widens the null distribution with it: under pure noise the rescaled z is about N(0, 2), so the training-side
    gate z >= 2 passes about 8 % of noise solutions, against about 2-3 % for the full-data gate
    (the threshold is not adjusted for it).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where((den_tr > 0) & (den_all > 0), np.sqrt(den_all / np.where(den_tr > 0, den_tr, 1.0)), np.nan)
    return z_tr * f


def gate(valid: np.ndarray, g1_snr: np.ndarray, z: np.ndarray, zmin: float = ZCV_MIN) -> Dict[str, np.ndarray]:
    """The ML table's gate per (unit, antenna): ``good = valid & G1 & z_cv >= zmin`` (a NaN z fails).

    Args:
        valid: solver validity, (n_units, n_ant).
        g1_snr: predicted SNR per (unit, antenna), compared with ``solint.G1_SNR_MIN``.
        z: z_cv per (unit, antenna).
        zmin: the z_cv floor.

    Returns:
        Bool arrays ``good``, ``g1``, ``zcv`` and ``valid`` for the record.
    """
    g1 = np.asarray(g1_snr) >= _so.G1_SNR_MIN
    zz = np.where(np.isnan(z), -np.inf, z)
    zok = zz >= zmin
    return {"good": valid & g1 & zok, "g1": g1, "zcv": zok, "valid": valid}


def gate_counts(units: "_so.Units", parts: Dict[str, np.ndarray], z: np.ndarray, snr: np.ndarray,
                antenna_names: Sequence[str]) -> Dict[str, Any]:
    """Count the gate's outcomes over the (unit, antenna) solutions present (predicted SNR > 0).

    Returns a JSON-able dict: numbers present, valid, failing G1, failing only z_cv and good; the median z_cv;
    the flagged fraction overall and per antenna name. ``units`` is not used.
    """
    present = snr > 0
    valid = parts["valid"] & present
    rec = {"n_present": int(present.sum()), "n_valid": int(valid.sum()),
           "n_fail_g1": int((valid & ~parts["g1"]).sum()),
           "n_fail_zcv_only": int((valid & parts["g1"] & ~parts["zcv"]).sum()),
           "n_good": int((parts["good"] & present).sum())}
    zv = z[valid & np.isfinite(z)]
    rec["zcv_median"] = float(np.median(zv)) if zv.size else None
    per = {}
    rec["counts_by_id"] = []
    for a, nm in enumerate(antenna_names):
        n = int(valid[:, a].sum())
        good = int((parts["good"][:, a] & present[:, a]).sum())
        rec["counts_by_id"].append({
            "n_present": int(present[:, a].sum()), "n_valid": n, "n_good": good,
            "n_fail_g1": int((valid[:, a] & ~parts["g1"][:, a]).sum()),
            "n_fail_zcv_only": int((valid[:, a] & parts["g1"][:, a] & ~parts["zcv"][:, a]).sum()),
            "flagged_fraction": 1.0 - good / n if n else None})
        if n:
            per[nm] = round(1.0 - float((parts["good"][:, a] & valid[:, a]).sum()) / n, 4)
    rec["flagged_fraction_per_antenna"] = per
    rec["flagged_fraction"] = (1.0 - rec["n_good"] / rec["n_valid"]) if rec["n_valid"] else None
    return rec


# ============================================================================
# The gaincal skeleton: rows <-> units, the columns to write, the checks
# ============================================================================

def unit_spws(vs: "_so.VisSummary", units: "_so.Units") -> np.ndarray:
    """The spws with rows in each unit, as a bool array of shape (n_units, max spw id + 1)."""
    nu = units.time.size
    ns = int(vs.spw.max()) + 1 if vs.n_rows else 1
    out = np.zeros((nu, ns), bool)
    ok = units.of_row >= 0
    out[units.of_row[ok], vs.spw[ok]] = True
    return out


def match_rows(units: "_so.Units", int_time: Dict[int, float], cal_time, cal_obs, cal_spw, cal_ant, n_ant: int,
               spw_baseband: Optional[Dict[int, int]] = None, spws_of_unit: Optional[np.ndarray] = None
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the solution unit of every gaincal table row.

    :func:`ajisai.solint.caltable_gate`'s rule: per observation and group the nearest unit time, matched within
    ``0.5 it max(n_times, 1)`` with ``it`` the observation's integration time (``int_time``, s). ``cal_*`` are the
    table's TIME (s), OBSERVATION_ID, SPECTRAL_WINDOW_ID and ANTENNA1 columns; ``spw_baseband`` maps spw ids to
    basebands for a per-baseband table. Returns (unit index per row or -1, matched, ``|dt|`` per row in s).

    ``spws_of_unit`` (``unit_spws``): a row of a combined-spw table is matched only among the units that hold
    its label spw (gaincal labels a combined solution with a spw of its data), so that units of the same times in
    different scans (spws observed in separate scans at the same times) are told apart; when no unit holds the
    label, among all units of the group."""
    cal_time = np.asarray(cal_time, float)
    cal_obs = np.asarray(cal_obs, np.int64)
    cal_spw = np.asarray(cal_spw, np.int64)
    cal_ant = np.asarray(cal_ant, np.int64)
    jrow = np.full(cal_time.size, -1, np.int64)
    matched = np.zeros(cal_time.size, bool)
    dt = np.full(cal_time.size, np.nan)
    combined = bool(np.all(units.group == -1))
    if combined:
        grp = np.full(cal_time.size, -1, np.int64)
    elif spw_baseband is not None:
        grp = cal_obs * 10000 + np.array([int(spw_baseband.get(int(x), -1)) for x in cal_spw], dtype=np.int64)
    else:
        grp = cal_spw
    lab = cal_spw if spws_of_unit is not None else np.full(cal_time.size, -1, np.int64)
    for o, g, sl in set(zip(cal_obs.tolist(), grp.tolist(), lab.tolist())):
        rows = np.flatnonzero((cal_obs == o) & (grp == g) & (lab == sl))
        cand = np.flatnonzero((units.obs == o) & (units.group == g) & np.isfinite(units.time))
        if spws_of_unit is not None and 0 <= sl < spws_of_unit.shape[1]:
            has = cand[spws_of_unit[cand, sl]]
            if has.size:
                cand = has
        if cand.size == 0:
            continue
        cand = cand[np.argsort(units.time[cand])]
        ut = units.time[cand]
        k = np.clip(np.searchsorted(ut, cal_time[rows]), 0, ut.size - 1)
        km = np.clip(k - 1, 0, ut.size - 1)
        pick = np.where(np.abs(ut[km] - cal_time[rows]) < np.abs(ut[k] - cal_time[rows]), km, k)
        j = cand[pick]
        it = int_time.get(int(o), 1.0)
        nt = units.n_times[j] if units.n_times is not None else np.ones(j.size)
        tol = 0.5 * it * np.maximum(nt, 1)
        ant = cal_ant[rows]
        d_ = np.abs(units.time[j] - cal_time[rows])
        ok = (d_ <= tol) & (ant >= 0) & (ant < n_ant)
        jrow[rows] = np.where(ok, j, -1)
        matched[rows] = ok
        dt[rows] = d_
    return jrow, matched, dt


def unit_coverage(vs: "_so.VisSummary", units: "_so.Units") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def outside_coverage(tt, tmin, tmax, it) -> np.ndarray:
    """Per row: how far (s) its TIME lies outside its unit's coverage [first - it/2, last + it/2].

    0 inside; inf for a non-finite time or coverage, so that such a row fails. ``tt``, ``tmin`` and ``tmax`` are
    times in s; ``it`` is the integration time in s, scalar or per row.
    """
    tt = np.asarray(tt, float)
    it = np.asarray(it, float)
    lo = np.asarray(tmin, float) - 0.5 * it
    hi = np.asarray(tmax, float) + 0.5 * it
    d = np.maximum(np.maximum(lo - tt, tt - hi), 0.0)
    return np.where(np.isfinite(tt) & np.isfinite(lo) & np.isfinite(hi), d, np.inf)


def table_columns(j: np.ndarray, ok: np.ndarray, ant: np.ndarray, ph: np.ndarray, good: np.ndarray,
                  valid: np.ndarray, snr_col: np.ndarray, shape: Tuple[int, int, int]) -> Dict[str, np.ndarray]:
    """The CPARAM, FLAG, SNR and PARAMERR columns of a gaincal table holding the ML solution.

    On a row matched to a unit whose antenna has a valid solution: CPARAM e^{i phi} on every polarisation, FLAG
    not good, SNR the gate statistic (never 0 on a solution: a 0 or non-finite value is written as -1) and
    PARAMERR 1/max(SNR, 1e-6); elsewhere CASA's placeholder (CPARAM 1, SNR 0, PARAMERR 0, flagged).

    Args:
        j, ok: unit index and matched flag per row (:func:`match_rows`).
        ant: ANTENNA1 per row.
        ph, good, valid, snr_col: phases (rad), gate, validity and SNR column per (unit, antenna).
        shape: (npol, nchan, nrow) of the table's CPARAM.

    Returns:
        dict of numpy.ndarray: ``CPARAM``, ``FLAG``, ``SNR`` and ``PARAMERR``, each of ``shape``, and ``solution``
        (bool per row, True where a solution was written). Pure: the caller puts the columns.
    """
    npol, nchan, nrow = shape
    jj = np.where(ok, j, 0)
    a = np.asarray(ant, np.int64)
    sol = np.asarray(ok, bool) & valid[jj, a]
    s_ = np.where(sol, snr_col[jj, a], 0.0)
    s_ = np.where(np.isfinite(s_) & (s_ != 0.0), s_, np.where(sol, -1.0, 0.0))
    cp = np.where(sol, np.exp(1j * ph[jj, a]), 1.0 + 0j)
    fl = np.where(sol, ~good[jj, a], True)
    pe = np.where(sol, 1.0 / np.maximum(s_, 1e-6), 0.0)
    rep = (npol, nchan, 1)
    return {"CPARAM": np.tile(cp[None, None, :], rep).astype(complex),
            "FLAG": np.tile(fl[None, None, :], rep).astype(bool),
            "SNR": np.tile(s_[None, None, :], rep).astype(float),
            "PARAMERR": np.tile(pe[None, None, :], rep).astype(float),
            "solution": sol}


def check_membership(ant, flag, keep, n_ant, assigned):
    """Verify the final readback of one table and claim its rows within this stage."""
    ids = list(range(n_ant)) if keep is None else [int(i) for i in keep]
    ant = np.asarray(ant, int)
    if any(i < 0 or i >= n_ant for i in ids) or np.any((ant < 0) | (ant >= n_ant)):
        raise ValueError("ANTENNA id out of range in interval table")
    if len(set(ids)) != len(ids) or assigned.intersection(ids):
        raise ValueError("duplicate ANTENNA id in interval groups")
    live = (~np.asarray(flag, bool)).any(axis=(0, 1))
    outside = np.unique(ant[live & ~np.isin(ant, ids)])
    if outside.size:
        raise ValueError(f"unflagged solutions outside interval group at rows {outside.tolist()}")
    assigned.update(ids)
    return {"antenna_ids": ids, "unflagged_outside": 0,
            "unflagged_by_id": np.bincount(ant[live], minlength=n_ant).tolist()}


def keep_antennas(flag: np.ndarray, ant: np.ndarray, keep: Sequence[int]) -> np.ndarray:
    """A copy of FLAG with every row of an antenna outside ``keep`` flagged.

    Used for the per-antenna tables: each antenna is unflagged in exactly one table, so applycal 'calonly'
    applies that table's solution to it. ``flag`` is (npol, nchan, nrow), ``ant`` the ANTENNA1 column.
    """
    out = np.array(flag, copy=True)
    out[..., ~np.isin(np.asarray(ant), list(keep))] = True
    return out


def casa_snr_summary(parts: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
                     ) -> Dict[str, Any]:
    """CASA's in-sample SNR of the solutions an ML stage applies, read from the gaincal skeleton(s) (the noise correction for the flux ratio).

    An ML table's SNR column holds z_cv, not gaincal's SNR, so a caller that needs CASA's SNR of the last stage
    (for example to correct a flux ratio for the solution noise) gets it here. ``parts``: per table of the stage (one per interval group) the
    skeleton's SNR and FLAG as gaincal wrote them (minsnr 0, read BEFORE the ML columns are put), the written table's
    final FLAG (gate, and for per-antenna intervals the antenna groups), OBSERVATION_ID and ANTENNA1; arrays (npol, nchan, nrow) and
    (nrow,). The median is over the entries unflagged in both the skeleton and the written table (the applied
    solutions: the set whose SNR column CASA's own path reads after its minsnr and G1 flags) with a finite positive
    SNR; also over every unflagged skeleton entry (``median_skeleton``, recorded only). Per observation: median, n and
    the antennas with an applied solution. Pure."""
    vals: List[np.ndarray] = []
    vals_sk: List[np.ndarray] = []
    per_obs: Dict[int, List[np.ndarray]] = {}
    ants: Dict[int, set] = {}
    for snr, sk_flag, fin_flag, obs, ant in parts:
        snr = np.asarray(snr, float)
        n = snr.shape[-1]
        s2 = snr.reshape(-1, n)
        sk = np.asarray(sk_flag, bool).reshape(-1, n)
        fi = np.asarray(fin_flag, bool).reshape(-1, n)
        good = np.isfinite(s2) & (s2 > 0)
        use = (~sk) & (~fi) & good
        vals.append(s2[use])
        vals_sk.append(s2[(~sk) & good])
        obs = np.asarray(obs).ravel()
        ant = np.asarray(ant).ravel()
        for o in np.unique(obs):
            m = use & (obs == o)[None, :]
            per_obs.setdefault(int(o), []).append(s2[m])
            ants.setdefault(int(o), set()).update(int(a) for a in ant[m.any(axis=0)])
    v = np.concatenate(vals) if vals else np.zeros(0)
    vsk = np.concatenate(vals_sk) if vals_sk else np.zeros(0)
    po = {}
    for o in sorted(per_obs):
        x = np.concatenate(per_obs[o])
        po[str(o)] = {"median": float(np.median(x)) if x.size else None, "n": int(x.size),
                      "n_ant": int(len(ants.get(o, ())))}
    return {"median": float(np.median(v)) if v.size else None, "n": int(v.size),
            "median_skeleton": float(np.median(vsk)) if vsk.size else None, "n_skeleton": int(vsk.size),
            "per_observation": po,
            "rule": "gaincal's SNR column of the skeleton (minsnr 0) over the solutions the written ML table applies "
                    "(unflagged in both), finite and positive; the ML table's own SNR column is z_cv"}


def write_checks(j: np.ndarray, ok: np.ndarray, ant: np.ndarray, cal_time: np.ndarray, ph: np.ndarray,
                 good: np.ndarray, valid: np.ndarray, cparam_back: np.ndarray, flag_back: np.ndarray,
                 vs: "_so.VisSummary", units: "_so.Units", int_time: Dict[int, float],
                 refant: Optional[int], expected_flag: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Check a written ML table against the solution it should hold: the phases read back within
    ``ROUNDTRIP_MAX_RAD``, the flags identical to the gate's (or ``expected_flag``), every table row matched to
    a unit, every unit with a valid solution matched by a row, each matched row's TIME inside its unit's coverage
    [first - it/2, last + it/2] (units within one scan; units over several scans recorded only), placeholders where
    no solution exists.

    Args:
        j, ok: unit index and matched flag per table row (:func:`match_rows`).
        ant: ANTENNA1 per table row.
        cal_time: TIME per table row (s).
        ph, good, valid: the phases (rad), gate and validity per (unit, antenna) that were written
            (:func:`table_columns`).
        cparam_back, flag_back: the CPARAM and FLAG columns read back from the table, (npol, nchan, nrow).
        vs: the visibility summary the solution was solved from (for the time coverage of each unit).
        units: the solution units of the solution.
        int_time: {observation: integration time (s)}, as in :func:`match_rows`.
        refant: the reference antenna index of the solve (None: none); recorded, with the number of units that
            have a solution but none at the reference antenna (``refant_invalid_units``).
        expected_flag: the FLAG column that was written, (npol, nchan, nrow), when it differs from not ``good``
            (for example a per-antenna table, :func:`keep_antennas`); None: not ``good``.

    Returns:
        dict: a JSON-able record of the counts and the largest phase difference, whose ``pass`` is True only when
        every check holds.
    """
    jj = np.where(ok, j, 0)
    a = np.asarray(ant, np.int64)
    sol = np.asarray(ok, bool) & valid[jj, a]
    rt = 0.0
    flags_same = True
    for p in range(cparam_back.shape[0]):
        if sol.any():
            rt = max(rt, float(np.max(np.abs(wrap(np.angle(cparam_back[p, 0, sol]) - ph[jj[sol], a[sol]])))))
        want = (~good[jj, a]) if expected_flag is None else np.asarray(expected_flag, bool)[p, 0]
        flags_same = flags_same and bool(np.array_equal(flag_back[p, 0, sol], np.asarray(want)[sol]))
    placeholder_ok = bool(np.all(flag_back[:, 0, ~sol])) if (~sol).any() else True
    matched_units = np.zeros(units.time.size, bool)
    matched_units[j[ok]] = True
    has_sol = valid.any(axis=1)
    covered = np.zeros(valid.shape, bool)
    covered[j[ok], a[ok]] = True
    tmin, tmax, multi = unit_coverage(vs, units)
    obs_u = units.obs
    it_u = np.array([int_time.get(int(o), 1.0) for o in obs_u]) if obs_u.size else np.zeros(0)
    jo = j[ok]
    d_cov = outside_coverage(np.asarray(cal_time, float)[ok], tmin[jo], tmax[jo], it_u[jo]) if jo.size else \
        np.zeros(0)
    off = (d_cov > 0) & ~multi[jo] if jo.size else np.zeros(0, bool)
    rec = {"n_rows": int(a.size), "n_solution_rows": int(sol.sum()), "unmatched_rows": int((~ok).sum()),
           "units_without_row": int((has_sol & ~matched_units).sum()),
           "solutions_without_row": int((valid & ~covered).sum()), "roundtrip_max_rad": rt,
           "flags_identical": flags_same, "placeholders_flagged": placeholder_ok,
           "rows_outside_unit_coverage": int(off.sum()),
           "max_outside_coverage_s": float(np.max(np.where(np.isfinite(d_cov), d_cov, 0.0))) if d_cov.size else 0.0,
           "multi_scan_units_recorded_only": int(multi.sum()),
           "refant_id": refant,
           "refant_invalid_units": (int((has_sol & ~valid[:, refant]).sum()) if refant is not None else None),
           "rule": ("phases read back within 1e-6 rad, flags identical to the gate, every row matched to a unit and "
                    "every valid solution written in a row, each row's TIME inside its unit's coverage [first - it/2, "
                    "last + it/2])")}
    rec["pass"] = bool(rec["unmatched_rows"] == 0 and rec["units_without_row"] == 0
                       and rec["solutions_without_row"] == 0
                       and rt <= ROUNDTRIP_MAX_RAD and flags_same and placeholder_ok
                       and rec["rows_outside_unit_coverage"] == 0)
    return rec


# ============================================================================
# One candidate's ML solution with its gate
# ============================================================================

@_so.record_references
def solve_candidate(vs: "_so.VisSummary", geom: "_so.Geometry", cand: Dict[str, Any], mode, s_rows: np.ndarray,
                    refant: Optional[int], minblperant: int, zmin: float = ZCV_MIN) -> Dict[str, Any]:
    """Solve one candidate on all data of this state and gate the solution.

    The state is the DATA of the last accepted stage against the MODEL of its image; ``cand`` is a solution
    interval candidate, ``mode`` the spw mode, ``s_rows`` the per-row noise variance factor. Needs the band
    halves (``vs.y_half``, ``vs.P_half``) for z_cv.

    Returns:
        dict: ``refant_id``, ``cand``, ``mode`` (the spw mode as a string), ``units``, ``f`` (the per-row frequency
        scale factor, or None), ``ph`` (phases, rad), ``valid``, ``snr`` (predicted SNR), ``z`` (z_cv), ``parts``
        (:func:`gate`) and ``good`` (the gate's ``good``).

    Raises:
        ValueError: when the summary has no band halves.
    """
    if vs.y_half is None or vs.P_half is None:
        raise ValueError("the ML gate needs the band halves of the summary (z_cv)")
    units = _so.solution_units(vs, geom, cand, mode)
    f = _so._scaled_apply(vs, mode)
    rows = np.ones(vs.n_rows, bool)
    ph, valid = solve(vs, units, vs.y, vs.P, rows, refant, minblperant, f)
    snr = _so.unit_snr(vs, units, s_rows)
    z, _ = zcv(vs, units, vs.y_half, vs.P_half, rows, refant, minblperant, f, s_rows)
    parts = gate(valid, snr, z, zmin)
    return {"refant_id": refant, "cand": cand, "mode": _so.spw_mode(mode), "units": units, "f": f, "ph": ph, "valid": valid,
            "snr": snr, "z": z, "parts": parts, "good": parts["good"]}


def solution_record(sol: Dict[str, Any], antenna_names: Sequence[str]) -> Dict[str, Any]:
    """The JSON-able record of one ML solution from :func:`solve_candidate`: gate counts and the rule."""
    rec = gate_counts(sol["units"], sol["parts"], sol["z"], sol["snr"], antenna_names)
    rec.update({"refant_id": sol.get("refant_id"), "refant_fallbacks": sol.get("refant_fallbacks", []),
                "candidate": sol["cand"]["label"], "spw_mode": sol["mode"], "n_units": int(sol["units"].time.size),
                "n_iter": N_ITER, "gate": f"valid and G1 (predicted SNR >= {_so.G1_SNR_MIN:g}) and z_cv >= "
                                          f"{ZCV_MIN:g}",
                "snr_column": "z_cv (band-half cross-fitted in-phase SNR)"})
    return rec


__all__: List[str] = [
    "ML_LOSS_SNR", "ML_LOSS_NEG_LN_C", "ZCV_MIN", "N_ITER", "ROUNDTRIP_MAX_RAD", "PHASE_SOLVERS",
    "ml_loss", "loss_of", "solve", "zcv", "den_rows", "rescale_train_z", "gate", "gate_counts", "match_rows",
    "unit_spws", "unit_coverage", "outside_coverage", "table_columns", "keep_antennas", "write_checks", "solve_candidate",
    "solution_record", "casa_snr_summary", "wrap",
]
