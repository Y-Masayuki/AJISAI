"""The common phase of a stage of self-calibration.

The solver sets the reference antenna to phase zero. Its error then enters every baseline
with just one corrected end. For a single table we subtract the circular mean of the
corrected antennas in each solution. This preserves phase differences within that solution.

With per-antenna intervals the two ends can come from different tables. Each mean follows
its own averaging time, so the baseline correction can change. Measurements found smaller
errors on average than with the reference antenna at zero, though a baseline can get worse.
To keep changes in antenna coverage from introducing a phase step, fit constant antenna
offsets across the stage before taking each solution's mean. Use one set of antennas per
observation and spectral-window group across all scans. Matching times and contributors
keep the original per-solution mean. The held-out tests and gain tables use the same fit.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

RULE = ("subtract the circular mean of the corrected antennas per solution for one table or matching times "
        "and contributors. Otherwise fit constant antenna offsets across tables per observation and spectral-window "
        "group and subtract each solution's residual mean plus the mean offset")
#: Minimum share of a table's solutions that use an antenna for the stage-wide fit.
SHARE_MIN = 0.5
#: The fit of the antenna offsets ends when no solution moves by more than FIT_TOLERANCE (rad), at the latest after
#: FIT_MAX_PASSES passes.
FIT_TOLERANCE, FIT_MAX_PASSES = 1e-10, 200
_CROSS_HANDS = {6, 7, 10, 11}      # RL, LR, XY, YX in CORR_TYPE


def common_phase(ph: np.ndarray, use: np.ndarray) -> np.ndarray:
    """``arg sum_a e^{i ph[u, a]}`` over the antennas ``use`` of every unit (rad); 0 for a unit without any."""
    s = np.where(use, np.exp(1j * np.asarray(ph, float)), 0.0).sum(axis=1)
    return np.where(np.any(use, axis=1), np.angle(s), 0.0)


def centered(ph: np.ndarray, use: np.ndarray) -> np.ndarray:
    """The phases (n_units, n_ant) with the common phase of the antennas ``use`` removed, in [-pi, pi]."""
    return np.angle(np.exp(1j * (ph - common_phase(ph, use)[:, None])))


def _groups(keys):
    """Indices of an observation and spectral-window group in each table, including empty arrays."""
    for q in np.unique(np.concatenate(keys)):
        if q >= 0:
            yield [np.flatnonzero(k == q) for k in keys]


def stage_antennas(keys: Sequence[np.ndarray], times: Sequence[np.ndarray], used: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Candidate antennas for the fit, before checking which solutions exist.

    ``keys`` identifies the observation and spectral-window group of each solution (-1 without
    data). In each group take the greatest fraction of solutions using each antenna in any one
    table. Keep those reaching :data:`SHARE_MIN`, or the most frequently used ones if none do.
    This set holds at all ``times``, including across scans. A single table keeps ``used``.
    See :func:`centered_stage` for the exception when times and contributors match.
    """
    if len(used) <= 1:
        return [np.array(u, bool) for u in used]
    return _fixed_masks(keys, used)


def _fixed_masks(keys, used):
    """Select the same antennas throughout each group, even if a table has no rows there."""
    out = [np.zeros_like(u, bool) for u in used]
    for rows in _groups(keys):
        share = np.maximum.reduce([u[r].mean(axis=0) for u, r in zip(used, rows) if r.size])
        keep = share >= SHARE_MIN
        if not keep.any():
            keep = (share > 0) & (share == share.max())
        for mask, r in zip(out, rows):
            mask[r] = keep
    return out


def _matching_masks(keys, times, valid, used):
    """Return the original per-solution masks only if the same antennas count at the same times."""
    if len(used) <= 1:
        return [u & v for u, v in zip(used, valid)]
    order = []
    for k, t in zip(keys, times):
        rows = np.flatnonzero(k >= 0)     # a training interval without data has no solution time
        order.append(rows[np.lexsort((t[rows], k[rows]))])
    first = order[0]
    for k, t, idx in zip(keys[1:], times[1:], order[1:]):
        if not np.array_equal(k[idx], keys[0][first]) or not np.array_equal(t[idx], times[0][first]):
            return None
    # Every used solution exists in its own table. The old masks therefore agree
    # exactly when every table knows the whole union, even outside its own assignment.
    union = np.logical_or.reduce([u[idx] for u, idx in zip(used, order)])
    masks = []
    for u, v, idx in zip(used, valid, order):
        if np.any(union & ~v[idx]):
            return None
        mask = u & v
        mask[idx] = union
        masks.append(mask)
    return masks


def _unit(z):
    """Unit phasors of circular sums. Cancellation to rounding precision gives phase zero."""
    length = np.abs(z)
    small = length <= 1e-12
    length[small] = 1
    unit = z * (1 / length)
    unit[small] = 1
    return unit


def _fit_offsets(phases, mask, fits=None):
    """Rows are solutions of all tables in one group, columns are antennas. ``fits`` receives (passes, largest change of
    the last pass in rad).

    Missing entries have zero weight. Work on the unit circle, so multiplication by a
    conjugate subtracts a phase, and the convergence test is independent of wraps.
    """
    present = mask.any(axis=0)
    # c starts at phase zero. Fit antenna offsets first so even disjoint sets
    # give c = 0 for constant phases.
    c = np.ones(len(phases), complex)
    antenna_sum = np.zeros(present.sum(), complex)
    # Build the phasors once, in blocks with each antenna's samples contiguous.
    # Omit absent antennas, so each remaining column contributes once to c0.
    blocks = []
    block_size = 1536
    for i in range(0, len(phases), block_size):
        rows = slice(i, i + block_size)
        ph = phases[rows, present]
        z = np.empty(ph.shape, complex, order="F")
        z.real = np.cos(ph)
        z.imag = np.sin(ph)
        z[~mask[rows, present]] = 0
        antenna_sum += z.sum(axis=0)
        blocks.append((z, c[rows]))
    for n in range(1, FIT_MAX_PASSES + 1):
        m = _unit(antenna_sum)
        subtract_m = m.conj()
        antenna_sum.fill(0)
        chord = 0.0
        for solutions, current in blocks:
            new = _unit(solutions @ subtract_m)
            chord = max(chord, float(np.abs(new - current).max()))
            current[:] = new
            antenna_sum += new.conj() @ solutions
        change = 2 * math.asin(min(chord / 2, 1.0))
        if change <= FIT_TOLERANCE:
            break
    if fits is not None:
        fits.append((n, change))
    total = m.sum()
    c0 = np.angle(total) if abs(total) > 1e-12 else 0.0
    return np.angle(c) + c0


def _stage_offsets(keys, times, phases, valid, used, n_pol=1, empty_table=False, fits=None):
    """Return rotations, contributing antennas and intervals with a reference.

    With cross hands, each (polarisation, antenna) is a column of the same fit.
    Otherwise call once per polarisation. Columns of each hand are contiguous.
    ``fits`` receives an entry per fit (:func:`_fit_offsets`).
    """
    masks = None if empty_table else _matching_masks(keys, times, valid, used)
    if masks is not None:
        moved, ok = [], []
        for ph, mask in zip(phases, masks):
            # Keep the original summation order, including the separate sums over each hand.
            z = np.where(mask, np.exp(1j * ph), 0.0).astype(complex, copy=False)
            s = z.reshape(len(z), n_pol, z.shape[1] // n_pol).sum(axis=2)
            total = s[:, 0] if n_pol == 1 else s.sum(axis=1)
            ok.append(mask.any(axis=1))
            moved.append(np.where(ok[-1], np.angle(total), 0.0))
        return moved, masks, ok

    masks = _fixed_masks(keys, used)
    for mask, v in zip(masks, valid):
        mask &= v
    moved = [np.zeros(len(t)) for t in times]
    ok = [np.zeros(len(t), bool) for t in times]
    for rows in _groups(keys):
        contributors = np.concatenate([mask[r] for mask, r in zip(masks, rows)])
        if not contributors.any():
            continue
        ph = np.concatenate([p[r] for p, r in zip(phases, rows)]).astype(float, copy=False)
        offsets = _fit_offsets(ph, contributors, fits)
        start = 0
        for c, active, v, r in zip(moved, ok, valid, rows):
            c[r] = offsets[start:start + r.size]
            # A solution without contributors still receives the group's constant.
            active[r] = v[r].any(axis=1)
            start += r.size
    return moved, masks, ok


def centered_stage(keys: Sequence[np.ndarray], times: Sequence[np.ndarray], phases: Sequence[np.ndarray],
                   valid: Sequence[np.ndarray], used: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Subtract the stage reference from each training table (solutions by antennas, in radians).

    Use the ordinary circular mean for one table or identical times and contributors.
    Otherwise fit offsets over :func:`stage_antennas` wherever a phase is ``valid``,
    including solutions the table does not apply. Keys come from :func:`unit_keys`.
    """
    moved, _, _ = _stage_offsets(keys, times, [np.asarray(ph, float) for ph in phases], valid, used)
    return [np.angle(np.exp(1j * (ph - c[:, None]))) for ph, c in zip(phases, moved)]


def unit_keys(vs, units) -> np.ndarray:
    """Observation and spectral-window group across all scans, -1 for an interval without data."""
    key = np.asarray(units.obs, np.int64) * (int(np.max(vs.spw)) + 2)
    return np.where(np.isfinite(units.time), key + np.asarray(units.group, np.int64) + 1, -1)


def has_cross_hands(vis) -> bool:
    """True when the measurement set holds a cross hand (XY, YX, RL or LR): the phase between the hands then matters."""
    import casatools

    tb = casatools.table()
    tb.open(str(vis) + "/POLARIZATION")
    try:
        return any(_CROSS_HANDS & {int(x) for x in np.ravel(tb.getcell("CORR_TYPE", i))} for i in range(tb.nrows()))
    finally:
        tb.close()


def _table_units(columns):
    """Group gain rows by observation, window label and time in that order.

    Sort the columns directly to avoid copying a large structured array of row keys.
    """
    obs, spw, time = (columns[k] for k in ("OBSERVATION_ID", "SPECTRAL_WINDOW_ID", "TIME"))
    order = np.lexsort((time, spw, obs))
    first = np.zeros(order.size, bool)
    first[0] = True
    for col in (obs, spw, time):
        values = col[order]
        first[1:] |= values[1:] != values[:-1]
    unit = np.empty_like(order)
    unit[order] = first.cumsum() - 1
    return unit, order[first]


def remove_common_phase(tables: Sequence[Any], vis=None, cross_hands: Optional[bool] = None,
                        combined_spw: bool = False) -> Dict[str, Any]:
    """Remove the common phase from the phase tables that one applycal will apply together, in place.

    Call it once, after the last change of the solutions and flags and before applycal, on tables that each corrects
    its own antennas (one table, or one per group of antennas). Tables applied one after another to the same
    antennas are separate calls. The call changes neither flags nor amplitudes nor the difference of two solutions of the
    same table, time and polarisation.

    Args:
        tables: paths of G or T Jones tables from gaincal, or of the same form.
        vis: the measurement set the tables are applied to; read only for its correlations.
        cross_hands: True when XY and YX (RL and LR) are used: one common phase for both polarisations, so
            that the phase between the hands does not change. False: one for each polarisation. None: True when ``vis``
            has them or is not given.
        combined_spw: True when every solution is one for all spectral windows (gaincal with ``combine="spw"`` over all of
            them). gaincal labels such a solution with the lowest window that has rows in its interval, so the labels
            of the same time can differ between the tables; they are then not compared. Matters for several tables only.

    Returns:
        dict: ``rule``, ``cross_hands`` and per table ``n_intervals``, ``moved_rms_rad`` (rms over the solution intervals of
        the net phase removed, wrapped to ±π), ``moved_max_rad``, ``moved_rms_rad_per_observation`` and
        ``n_antennas_median`` (antennas in the mean). When antenna offsets were fitted also ``fit``: ``passes`` (the most
        of any group), ``largest_change_rad`` (of the last pass) and ``converged``. A fit that has not converged after
        ``FIT_MAX_PASSES`` passes is applied and warned about: any value is a valid common phase per solution, and
        constant offsets of the antennas are removed by the first pass already.
    """
    import casatools

    if cross_hands is None:
        cross_hands = vis is None or has_cross_hands(vis)
    tb = casatools.table()
    read = []
    for path in tables:
        tb.open(str(path))
        try:
            if tb.nrows():
                c = {k: np.asarray(tb.getcol(k)) for k in ("OBSERVATION_ID", "SPECTRAL_WINDOW_ID", "TIME",
                                                          "ANTENNA1", "CPARAM", "FLAG", "SNR")}
            else:
                c = None
        finally:
            tb.close()
        read.append(c)
    record: Dict[str, Any] = {"rule": RULE, "cross_hands": bool(cross_hands), "tables": []}
    live = [i for i, c in enumerate(read) if c is not None]
    if not live:
        return record
    n_ant = 1 + max(int(read[i]["ANTENNA1"].max()) for i in live)
    n_pol = max(read[i]["CPARAM"].shape[0] for i in live)
    if any(read[i]["CPARAM"].shape[:2] != (n_pol, 1) for i in live):
        raise ValueError("the common phase needs gain tables with one channel and the same polarisations")
    unit, first = zip(*(_table_units(read[i]) for i in live))
    label = [np.stack([read[i][k][f] for k in ("OBSERVATION_ID", "SPECTRAL_WINDOW_ID")])
             for i, f in zip(live, first)]
    if combined_spw:
        for ids in label:
            ids[1] = 0
    code = np.ravel(np.unique(np.concatenate(label, axis=1), axis=1, return_inverse=True)[1])
    keys = np.split(code, np.cumsum([f.size for f in first])[:-1])
    times = [read[i]["TIME"][f] for i, f in zip(live, first)]
    moved_by_table = [np.zeros((n_pol, f.size)) for f in first]
    count = [np.zeros((n_pol, f.size), int) for f in first]
    active = [np.zeros((n_pol, f.size), bool) for f in first]
    solved = []
    for i in live:
        c = read[i]
        snr = c["SNR"][:, 0]
        # A gate or the restriction to some antennas can flag an existing solution.
        solved.append(~c["FLAG"][:, 0] | (np.isfinite(snr) & (snr != 0)))
    fits: List[Any] = []
    hands = [range(n_pol)] if cross_hands else [range(p, p + 1) for p in range(n_pol)]
    for pols in hands:
        used, known, phases = [], [], []
        for i, u, f, have in zip(live, unit, first, solved):
            c = read[i]
            shape = (f.size, len(pols) * n_ant)
            ph = np.zeros(shape, c["CPARAM"].real.dtype)
            a = np.zeros(shape, bool)
            b = np.zeros(shape, bool)
            for j, p in enumerate(pols):
                ant = j * n_ant + c["ANTENNA1"]
                good = ~c["FLAG"][p, 0]
                h = have[p]
                ph[u[h], ant[h]] = np.angle(c["CPARAM"][p, 0, h])
                a[u[good], ant[good]] = True
                b[u[h], ant[h]] = True
            used.append(a)
            known.append(b)
            phases.append(ph)
        shifts, masks, ok = _stage_offsets(keys, times, phases, known, used, len(pols),
                                          empty_table=len(live) != len(tables), fits=fits)
        for k, mask in enumerate(masks):
            moved_by_table[k][pols] = shifts[k]
            active[k][pols] = ok[k]
            count[k][pols] = mask.reshape(len(mask), len(pols), n_ant).sum(axis=2).T
    if fits:
        change = max(f[1] for f in fits)
        record["fit"] = {"passes": max(f[0] for f in fits), "largest_change_rad": change, "converged": change <= FIT_TOLERANCE}
        if not record["fit"]["converged"]:
            warnings.warn(f"[AJISAI] the common phase of {', '.join(str(t) for t in tables)} still changed by {change:.2g} rad "
                          f"after {FIT_MAX_PASSES} passes; the last pass is applied")
    for k, i in enumerate(live):
        c, u = read[i], unit[k]
        moved, ok, have = moved_by_table[k], active[k], solved[k]
        # Report the principal angle even if the fitted terms add to more than pi.
        outside = np.abs(moved) > np.pi
        moved[outside] = np.angle(np.exp(1j * moved[outside]))
        c["CPARAM"][:, 0] = np.where(have, c["CPARAM"][:, 0] * np.exp(-1j * moved[:, u]), c["CPARAM"][:, 0])
        tb.open(str(tables[i]), nomodify=False)
        try:
            tb.putcol("CPARAM", c["CPARAM"])
            tb.flush()
            back = np.asarray(tb.getcol("CPARAM"))
        finally:
            tb.close()
        if not np.allclose(back, c["CPARAM"], rtol=1e-6, atol=1e-6):
            raise ValueError(f"the phases written to {tables[i]} do not read back")
        obs = read[i]["OBSERVATION_ID"][first[k]]

        def rms(sel):
            return float(math.sqrt(np.mean(moved[sel] ** 2))) if sel.any() else None
        record["tables"].append({
            "table": str(tables[i]), "n_intervals": int(ok.any(axis=0).sum()), "moved_rms_rad": rms(ok),
            "moved_max_rad": float(np.abs(moved[ok]).max()) if ok.any() else None,
            "moved_rms_rad_per_observation": {str(int(o)): rms(ok & (obs == o)[None, :]) for o in np.unique(obs)},
            "n_antennas_median": float(np.median(count[k][count[k] > 0])) if (count[k] > 0).any() else None})
    return record


__all__ = ["RULE", "SHARE_MIN", "common_phase", "centered", "stage_antennas", "centered_stage", "unit_keys",
           "has_cross_hands", "remove_common_phase"]
