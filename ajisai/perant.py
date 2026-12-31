#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ajisai.perant
=============
Per-antenna solution intervals of a later phase stage and their held-out acceptance (pure numpy).

The ML phase solver and per-antenna intervals can be used together.

* **assignment** ``h_fisher_w_5`` (:func:`assign_first_pass` on :func:`antenna_fisher_w`): each antenna takes the
  shortest candidate interval T >= T_u (T_u the stage's interval; the candidates are the stage's int/scan
  intervals) at which its network Fisher SNR ``fisher_w`` (the phase SNR about the information-weighted mean phase
  of all antennas, from model power and weights only) reaches :data:`FISHER_W_MIN`; none: the antenna keeps the
  previous stage; the reference antenna stays on T_u;
* **held-out test** of the per-antenna table against the uniform T_u table, both made of ML solutions:
  AJISAI's G2 time split (even/odd integrations) with the training solutions gated by G1 and the training-side
  z_cv rescaled to the full-data scale (:class:`G2Pair`, variant "Bt", the ML loss table); in
  G2's band-split mode (scans of fewer than 4 integrations) the spw halves (:func:`spw_heldout`, "spw_train": train
  on one half of the spws, hold the other, goods G1 and the training spws' z_cv);
* **acceptance** with the stage rule: ``Delta_corr > 1 sigma_jk``, without a floor
  (:func:`accept`). A 2 sigma threshold lost the benefit of per-antenna intervals under ML: against an already good uniform ML table the
  held-out test has little power.

No array branch: every number is read from the data (model power, weights, the antennas present). Python 3.8
compatible, numpy only.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import commonphase as _cp
from . import mlphase as _ml
from . import solint as _so

#: The assignment threshold of h_fisher_w:
#: 5 on the scale of the network Fisher SNR (``fisher_w``). G1 uses a different scale. For a homogeneous complete array
#: ``fisher_w = unit_snr N / (N - 1)`` (1.111 at 10 antennas, 1.024 at 43), so an antenna can be assigned an
#: interval at which its solutions still fail G1.
FISHER_W_MIN = 5.0

#: Name of the per-antenna assignment rule (recorded).
RULE = "h_fisher_w_5"

#: Per-antenna intervals: "on" (default) or "off".
PER_ANTENNA_SWITCH = ("on", "off")

#: The loss correction of the band-split held-out test (:func:`global_delta`).
#: "one_sided" (default): only the ends whose state changed are corrected, on the
#: new side, also on rows where that end's new solution was gated out. "two_sided": both sides are corrected
#: (the uniform table's ends with their own training-side factor, as the time split and rule A do), each
#: factor only on the rows where that state's solution reaches that end. Both are always recorded.
BAND_CORRECTIONS = ("one_sided", "two_sided")

#: The masks of the loss terms of :meth:`G2Pair.loss`: "g1" (the rule,
#: as ``solint.loss_correction``) and "applied" (the mask of the applied phases).
LOSS_MASKS = ("g1", "applied")


# ============================================================================
# The network Fisher SNR and the assignment
# ============================================================================

def information_matrices(vs: "_so.VisSummary", units: "_so.Units", s_rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The Fisher information of the antenna phases per solution unit.

    Args:
        vs: the visibility summary.
        units: solution units (``solint.solution_units``).
        s_rows: per-row noise variance factor (a row's information is ``P / s``).

    Returns:
        tuple of numpy.ndarray: ``(I_ab, rowsum)``, with ``I_ab = sum P/s`` per (unit, a, b), symmetric, shape
        (n_units, n_ant, n_ant), and its row sums, shape (n_units, n_ant).
    """
    n_ant = vs.n_ant
    ur = units.of_row
    ok = ur >= 0
    nu = units.time.size
    acc = np.bincount((ur[ok] * n_ant + vs.a1[ok]) * n_ant + vs.a2[ok], (vs.P / s_rows)[ok],
                      nu * n_ant * n_ant).reshape(nu, n_ant, n_ant)
    Iab = acc + acc.transpose(0, 2, 1)
    return Iab, Iab.sum(axis=2)


def _fisher_ground(rowsum, present, refant):
    r = -1 if refant is None else int(refant)
    return np.where(present[:, r], r, np.argmax(rowsum, axis=1)) if r >= 0 else np.argmax(rowsum, axis=1)


def fisher_snr(Iab: np.ndarray, rowsum: np.ndarray, present: np.ndarray, refant: Optional[int],
               units: Optional["_so.Units"] = None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Per (unit, antenna): ``fisher_ref = 1/sqrt(C_ii)`` (C the covariance of the phases grounded on the refant)
    and ``fisher_w = 1/sqrt`` of the variance about the information-weighted mean phase of all antennas. A unit
    whose refant has no data is grounded on its best-connected antenna. Only antennas connected to
    the ground contribute to the mean. A detached component has no determined phase origin.

    Args:
        Iab, rowsum: from ``information_matrices``.
        present: bool (n_units, n_ant), the antennas with information in each unit.
        refant: reference antenna index (None: ground every unit on its best-connected antenna).
        units: the solution units of ``Iab`` (optional). Used only to log which antenna each unit was grounded on
            when ``refant`` is given; the result does not depend on it.

    Returns:
        tuple of numpy.ndarray: ``(fisher_ref, fisher_w)``, each of shape (n_units, n_ant).
    """
    nu, n = Iab.shape[0], Iab.shape[1]
    fref = np.full((nu, n), np.nan)
    fw = np.full((nu, n), np.nan)
    if nu == 0:
        return fref, fw
    Fm = -Iab.copy()
    Fm[:, np.arange(n), np.arange(n)] += rowsum
    ground = _fisher_ground(rowsum, present, refant)
    if units is not None and refant is not None:
        _so.log_references(units, refant, np.where(present.any(axis=1), ground, -1), "largest information sum")
    for g in np.unique(ground):
        us = np.flatnonzero(ground == g)
        keep = np.array([a for a in range(n) if a != g])
        Fr = Fm[us][:, keep][:, :, keep]
        # A disconnected Laplacian can appear invertible after rounding.
        # Check connectivity before inversion, also for the weighted mean.
        joined = present[us].copy()
        for i in np.flatnonzero(np.any(joined[:, keep] & (Iab[us, g][:, keep] == 0), axis=1)):
            joined[i] &= _grounded(Iab[us[i]], int(g))
        row, col = np.nonzero(~joined[:, keep])
        Fr[row, col, :] = 0.
        Fr[row, col, col] = 1.
        try:
            Cr_k = np.linalg.inv(Fr)
        except np.linalg.LinAlgError:
            Cr_k = np.linalg.pinv(Fr)
        Cr = np.zeros((us.size, n, n))
        Cr[:, keep[:, None], keep[None, :]] = Cr_k
        cref = Cr[:, np.arange(n), np.arange(n)]
        rs = np.where(joined, rowsum[us], 0.)
        hw = rs / np.where(rs.sum(axis=1, keepdims=True) > 0, rs.sum(axis=1, keepdims=True), 1.0)
        Crh = np.einsum("uij,uj->ui", Cr, hw)
        hCh = np.einsum("ui,ui->u", hw, Crh)
        cw = cref - 2.0 * Crh + hCh[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            fref[us] = np.where(cref > 0, 1.0 / np.sqrt(cref), np.inf)
            fw[us] = np.where(cw > 0, 1.0 / np.sqrt(cw), np.nan)
        fref[us[row], keep[col]] = 0.0
        fw[us[row], keep[col]] = np.nan
    return fref, fw


def _grounded(Iab_u: np.ndarray, ground: int) -> np.ndarray:
    """Bool (n_ant,): the antennas joined to ``ground`` through baselines with information (``Iab_u`` > 0)."""
    adj = Iab_u > 0
    reach = np.zeros(adj.shape[0], bool)
    reach[ground] = True
    while True:
        new = reach | adj[reach].any(axis=0)
        if new.sum() == reach.sum():
            return reach
        reach = new


def antenna_fisher_w(vs: "_so.VisSummary", units: "_so.Units", s_rows: np.ndarray, refant: Optional[int]
                     ) -> np.ndarray:
    """Per antenna, the median of ``fisher_w`` (:func:`fisher_snr`) over the units where it is present.

    Returns an array of length n_ant; NaN for an antenna that is never present.
    """
    Iab, rowsum = information_matrices(vs, units, s_rows)
    present = rowsum > 0
    _, fw = fisher_snr(Iab, rowsum, present, refant, units=units)
    v = np.where(present, fw, np.nan)
    out = np.full(vs.n_ant, np.nan)
    for a in range(vs.n_ant):
        m = present[:, a] & np.isfinite(v[:, a])
        if m.any():
            out[a] = float(np.median(v[m, a]))
    return out


def antenna_median_snr(snr: np.ndarray) -> np.ndarray:
    """Per antenna, the median predicted SNR over the units where it is present (as ``solint.g1_gate``).

    ``snr`` is (n_units, n_ant); returns an array of length n_ant, NaN for an antenna never present.
    """
    present = snr > 0
    return np.array([float(np.median(snr[present[:, a], a])) if present[:, a].any() else np.nan
                     for a in range(snr.shape[1])])


def assign_first_pass(values: Dict[int, np.ndarray], cand_order: Sequence[int], thr: float,
                      refant: Optional[int], n_ant: int) -> Tuple[List[Optional[int]], Dict[int, str]]:
    """Assign each antenna the first candidate of ``cand_order`` whose value reaches ``thr``.

    Args:
        values: per candidate index, the per-antenna value (here ``fisher_w``).
        cand_order: candidate indices, shortest interval first, T_u first.
        thr: the threshold (:data:`FISHER_W_MIN`).
        refant: reference antenna index; it stays on T_u.
        n_ant: number of antennas.

    Returns:
        (candidate index per antenna, None where no candidate passes, i.e. the antenna keeps the previous stage;
        the reason per antenna).
    """
    base = cand_order[0]
    assign: List[Optional[int]] = [None] * n_ant
    reason: Dict[int, str] = {}
    for a in range(n_ant):
        if refant is not None and a == refant:
            assign[a], reason[a] = base, "refant"
            continue
        got = None
        for k in cand_order:
            v = values[k][a]
            if np.isfinite(v) and v >= thr:
                got = k
                break
        assign[a] = got
        reason[a] = ("no pass up to the scan: previous stage" if got is None else
                     "passes at T_u" if got == base else "first pass at a longer interval")
    return assign, reason


# ============================================================================
# Held-out test, G2's time split (variant "Bt")
# ============================================================================

class G2Pair:
    """The per-antenna held-out test on AJISAI's even/odd G2 time split.

    Candidates are indices into ``cands`` (mode "all"); an assignment is an int array over antennas (-1: the
    previous stage, no new correction; k: candidate k). Each antenna's end of a held-out row takes the training
    solution of its own candidate (the "antenna" rule: applycal 'calonly' with one table per antenna group). The
    training solutions are gated by G1 (full-data predicted SNR) and, in variant "Bt", by z_cv of the training
    integrations' band halves rescaled to the full-data scale >= ``zstar``. The loss correction uses ``loss`` (the ML
    table) per antenna at its own interval.

    Args:
        vs, geom: the visibility summary and the time geometry.
        splits, bases: G2's time splits and the reference-state phases re-solved on each split's training rows
            (:func:`ajisai.solint.make_splits`, ``ajisai.solint.reference_bases``).
        s_rows: per-row noise variance factor.
        cands: the candidate intervals.
        refant, minblperant: as for the solver.
        loss: the loss table (default :func:`ajisai.mlphase.ml_loss`).
        zstar: the training-side z_cv floor.
        full_gate: the mask of the full-data loss term, one of :data:`LOSS_MASKS`: "g1" (solutions that pass G1, the
            default and the rule) or "applied" (the gate of the applied ML table; for measurement, see :meth:`loss`).

    Raises:
        ValueError: if ``full_gate`` is not in :data:`LOSS_MASKS`.

    Solutions are cached per (candidate, split).

    The loss terms (held and full) are gated by ``valid`` and G1, as in ``solint.loss_correction``: an antenna without
    a solution is not corrected and has no loss term. The applied phases are gated by the training z_cv too (variant
    Bt): a solution that only the z_cv gate removes still carries its loss term. Across 80 simulations (:meth:`loss`
    with ``mask="applied"``, ``full_gate="applied"``): the applied mask changes the corrected difference by -0.010 sigma on
    average (95 % within 0.036 sigma), so the rule leans very slightly towards the per-antenna table; negligible, the
    rule stays.
    """

    def __init__(self, vs: "_so.VisSummary", geom: "_so.Geometry", splits: List["_so.Split"],
                 bases: List[np.ndarray], s_rows: np.ndarray, cands: List[Dict[str, Any]], refant: Optional[int],
                 minblperant: int, loss: Callable[[Any], np.ndarray] = _ml.ml_loss, zstar: float = _ml.ZCV_MIN,
                 full_gate: str = "g1"):
        self.vs, self.geom = vs, geom
        if full_gate not in LOSS_MASKS:
            raise ValueError(f"full_gate must be one of {LOSS_MASKS}; got {full_gate!r}")
        self.full_gate = full_gate
        self.splits, self.bases, self.s_rows = splits, bases, s_rows
        self.cands, self.refant, self.mbl = cands, refant, minblperant
        self.loss_fn, self.zstar = loss, float(zstar)
        self.f = _so._scaled_apply(vs, "all")
        self.present = np.flatnonzero((np.bincount(vs.a1, vs.P, vs.n_ant)
                                       + np.bincount(vs.a2, vs.P, vs.n_ant)) > 0)
        self._tr: Dict[Any, Dict[str, np.ndarray]] = {}
        self._table: Dict[Any, Any] = {}
        self._full: Dict[Any, Dict[str, np.ndarray]] = {}
        self._solve: Dict[Any, Any] = {}
        self._ztr: Dict[Any, Optional[np.ndarray]] = {}
        self.P_all = float(np.sum(vs.P))

    def _L(self, snr: np.ndarray) -> np.ndarray:
        """The loss table at ``snr``, with 0 where the SNR is not positive or the loss is not finite."""
        L = self.loss_fn(np.where(snr > 0, snr, np.nan))
        return np.where(np.isfinite(L), L, 0.0)

    def train_z(self, k: int, i: int) -> Optional[np.ndarray]:
        """z_cv of candidate k on split i's training integrations (each band half solved on top of the split's
        reference base), rescaled by sqrt(den(all rows) / den(training rows)).

        Returns (n_units, n_ant), or None in the band-split mode or without band halves. Cached.
        """
        key = (int(k), int(i))
        if key in self._ztr:
            return self._ztr[key]
        vs = self.vs
        sp, base = self.splits[i], self.bases[i]
        if sp.half_train is not None or vs.y_half is None:
            self._ztr[key] = None
            return None
        units_tr = _so.solution_units(vs, self.geom, self.cands[k], "all", rows=sp.train)
        yh = [vs.y0(h) * np.exp(-1j * base) for h in (0, 1)]
        z, _ = _ml.zcv(vs, units_tr, yh, [vs.P_half[0], vs.P_half[1]], sp.train, self.refant, self.mbl, self.f,
                       self.s_rows)
        allr = np.ones(vs.n_rows, bool)
        z = _ml.rescale_train_z(z, _ml.den_rows(vs, units_tr, vs.P_half, allr, self.s_rows),
                                _ml.den_rows(vs, units_tr, vs.P_half, sp.train, self.s_rows))
        self._ztr[key] = z
        return z

    def _train(self, k: int, i: int, variant: str = "Bt") -> Dict[str, np.ndarray]:
        """Candidate k's gated training solution on split i, interpolated to both ends of every row (phases and
        loss terms). Variant "B" gates by ``valid`` and G1, "Bt" also by the training-side z_cv. Cached."""
        key = (int(k), int(i), variant)
        if key in self._tr:
            return self._tr[key]
        vs = self.vs
        c = self.cands[k]
        sp, base = self.splits[i], self.bases[i]
        interp = c.get("interp", "linear")
        sk = (int(k), int(i))
        if sk not in self._solve:
            units_tr = _so.solution_units(vs, self.geom, c, "all", rows=sp.train)
            y0, P = _so._data(vs, sp.half_train)
            y_tr = y0 * np.exp(-1j * base)
            ph, valid = _ml.solve(vs, units_tr, y_tr, P, sp.train, self.refant, self.mbl, self.f)
            snr_full = _so.unit_snr(vs, units_tr, self.s_rows)
            P_tr = vs.P if sp.half_train is None else vs.P_half[sp.half_train]
            snr_half = _so.unit_snr(vs, units_tr, self.s_rows, rows=sp.train, P=P_tr)
            self._solve[sk] = (units_tr, ph, valid, snr_full, snr_half)
        units_tr, ph, valid, snr_full, snr_half = self._solve[sk]
        gate = snr_full >= _so.G1_SNR_MIN
        if variant == "Bt":
            z = self.train_z(k, i)
            if z is None:
                raise RuntimeError("variant Bt needs the time split and the band halves")
            gate = gate & (np.where(np.isnan(z), -np.inf, z) >= self.zstar)
        elif variant != "B":
            raise ValueError(f"unknown variant {variant!r}")
        good = valid & gate
        lo, hi, fr = _so._row_weights(vs, units_tr, interp)
        p1, ok1 = _so._row_values(ph, good, lo, hi, fr, vs.a1, phase=True)
        p2, ok2 = _so._row_values(ph, good, lo, hi, fr, vs.a2, phase=True)
        self._table[key] = (_cp.unit_keys(vs, units_tr), units_tr.time, ph, valid, good, (lo, hi, fr))
        # the held-side loss terms as loss_correction: training-half SNR, ends with a solution and G1 on the full data
        L = self._L(snr_half)
        g1 = valid & (snr_full >= _so.G1_SNR_MIN)
        v1, okv1 = _so._row_values(L, g1, lo, hi, fr, vs.a1, phase=False)
        v2, okv2 = _so._row_values(L, g1, lo, hi, fr, vs.a2, phase=False)
        # the loss masked as the applied phases (valid; G1 and the training z_cv; measured)
        av1, aok1 = _so._row_values(L, good, lo, hi, fr, vs.a1, phase=False)
        av2, aok2 = _so._row_values(L, good, lo, hi, fr, vs.a2, phase=False)
        X = _so.extrapolated_loss(np.where(g1, snr_half, 0.0), self.loss_fn)      # the part below the table's range
        low = bool(X.any())
        x1 = _so._row_values(X, g1, lo, hi, fr, vs.a1, phase=False)[0] if low else np.zeros(vs.n_rows)
        x2 = _so._row_values(X, g1, lo, hi, fr, vs.a2, phase=False)[0] if low else np.zeros(vs.n_rows)
        out = {"p1": p1, "ok1": ok1, "p2": p2, "ok2": ok2, "v1": v1, "okv1": okv1, "v2": v2, "okv2": okv2,
               "av1": av1, "aokv1": aok1, "av2": av2, "aokv2": aok2, "x1": x1, "low1": okv1, "x2": x2, "low2": okv2}
        self._tr[key] = out
        return out

    def _full_loss(self, k: int) -> Dict[str, np.ndarray]:
        """Candidate k's full-data loss terms at both ends of every row (gated by a solution and G1). Cached."""
        if k in self._full:
            return self._full[k]
        vs = self.vs
        c = self.cands[k]
        units = _so.solution_units(vs, self.geom, c, "all")
        snr_full = _so.unit_snr(vs, units, self.s_rows)
        good = (snr_full >= _so.G1_SNR_MIN) & _so.solved_ends(vs, units, vs.P, np.ones(vs.n_rows, bool), self.mbl)
        L = self._L(snr_full)
        lo, hi, fr = _so._row_weights(vs, units, c.get("interp", "linear"))
        v1, ok1 = _so._row_values(L, good, lo, hi, fr, vs.a1, phase=False)
        v2, ok2 = _so._row_values(L, good, lo, hi, fr, vs.a2, phase=False)
        out = {"v1": v1, "ok1": ok1, "v2": v2, "ok2": ok2}
        if self.full_gate == "applied":
            # the production gate of the ML table on the full data: valid, G1 and z_cv >= ZCV_MIN (measured)
            allr = np.ones(vs.n_rows, bool)
            ph, valid = _ml.solve(vs, units, vs.y, vs.P, allr, self.refant, self.mbl, self.f)
            z, _ = _ml.zcv(vs, units, vs.y_half, vs.P_half, allr, self.refant, self.mbl, self.f, self.s_rows)
            app = valid & good & (np.where(np.isnan(z), -np.inf, z) >= _ml.ZCV_MIN)
            out["av1"], out["aokv1"] = _so._row_values(L, app, lo, hi, fr, vs.a1, phase=False)
            out["av2"], out["aokv2"] = _so._row_values(L, app, lo, hi, fr, vs.a2, phase=False)
        self._full[k] = out
        return out

    def _rows(self, assign: np.ndarray, side: str, getter, keys) -> List[np.ndarray]:
        """Per row, the values ``keys`` (last one boolean) of the candidate assigned to the row's antenna on
        ``side`` ("1" or "2"); zeros/False where the antenna keeps the previous stage."""
        vs = self.vs
        ant = vs.a1 if side == "1" else vs.a2
        ca = np.asarray(assign, np.int64)[ant]
        outs = [np.zeros(vs.n_rows) for _ in keys[:-1]] + [np.zeros(vs.n_rows, bool)]
        for k in np.unique(ca):
            if k < 0:
                continue
            m = ca == k
            d = getter(int(k))
            for j, key in enumerate(keys):
                outs[j][m] = d[key + side][m]
        return outs

    def row_phase(self, assign: np.ndarray, i: int, rule: str = "antenna", variant: str = "Bt") -> np.ndarray:
        """The per-row phase correction (rad) of an assignment on split i, from the training solutions.

        Rule "antenna": each end takes its own candidate's solution; rule "both": a row is corrected only when
        both ends have the same candidate. Frequency-scaled when the solve is. The common phase of every interval is
        removed as in the applied tables (:mod:`ajisai.commonphase`).
        """
        ca = np.asarray(assign, np.int64)
        ks = [int(k) for k in np.unique(ca) if k >= 0]
        ends = {k: self._train(k, i, variant) for k in ks}
        if rule != "both":      # corrected on both ends, a row does not see the common phase
            tabs = [self._table[(k, int(i), variant)] for k in ks]
            ph = _cp.centered_stage(*([t[j] for t in tabs] for j in range(4)),
                                    [t[4] & (ca == k) for t, k in zip(tabs, ks)])
            ends = {k: dict(ends[k], **{f"p{e}": _so._row_values(p, t[4], *t[5], a, phase=True)[0]
                                        for e, a in ((1, self.vs.a1), (2, self.vs.a2))})
                    for k, t, p in zip(ks, tabs, ph)}
        p1, ok1 = self._rows(assign, "1", ends.__getitem__, ("p", "ok"))
        p2, ok2 = self._rows(assign, "2", ends.__getitem__, ("p", "ok"))
        if rule == "both":
            ca = np.asarray(assign)
            same = (ca[self.vs.a1] == ca[self.vs.a2]) & (ca[self.vs.a1] >= 0)
            d = np.where(ok1 & ok2 & same, p1 - p2, 0.0)
        else:
            d = np.where(ok1, p1, 0.0) - np.where(ok2, p2, 0.0)
        return d if self.f is None else self.f * d

    def loss(self, assign: np.ndarray, rule: str = "antenna", variant: str = "Bt",
             mask: str = "g1") -> Dict[str, float]:
        """The loss correction of an assignment: ``corr = thermal_held - thermal_full``.

        Each row end takes its own candidate's loss (rule "both": a row counts only when both ends have the same
        candidate). Rule "antenna" with one candidate for every antenna is ``solint.loss_correction``. Returns
        ``thermal_full``, ``thermal_held``, ``corr`` and, when training solutions fall below the range of the loss
        table, ``held_extrapolated`` (as there).
        ``mask`` (``LOSS_MASKS``): "g1" (the rule: the terms of the solutions that pass G1), or "applied" (the
        terms only where the phases are applied: valid, G1 and the training z_cv on the held side; on the full side
        the ML table's gate when the pair was made with ``full_gate="applied"``, else G1). The decision uses
        "g1"; "applied" serves only to measure the effect of the convention.
        """
        if mask not in LOSS_MASKS:
            raise ValueError(f"mask must be one of {LOSS_MASKS}; got {mask!r}")
        hk = ("av", "aokv") if mask == "applied" else ("v", "okv")
        full_has = mask == "applied" and self.full_gate == "applied"
        vs = self.vs
        ca = np.asarray(assign)
        same = (ca[vs.a1] == ca[vs.a2]) & (ca[vs.a1] >= 0)

        def val(v1, ok1, v2, ok2):
            if rule == "both":
                return np.where(ok1 & ok2 & same, 0.5 * (v1 + v2), 0.0)
            return 0.5 * (np.where(ok1, v1, 0.0) + np.where(ok2, v2, 0.0))
        fk = ("av", "aokv") if full_has else ("v", "ok")
        v1, ok1 = self._rows(assign, "1", self._full_loss, fk)
        v2, ok2 = self._rows(assign, "2", self._full_loss, fk)
        full = float(np.sum(val(v1, ok1, v2, ok2) * vs.P) / self.P_all) if self.P_all > 0 else 0.0
        held_vals, held_w, beyond = [], [], []
        for i, sp in enumerate(self.splits):
            def get(k, i=i):
                return self._train(k, i, variant)
            a1v, a1o = self._rows(assign, "1", get, hk)
            a2v, a2o = self._rows(assign, "2", get, hk)
            w = np.where(sp.held, sp.held_power(vs), 0.0)
            tot = w.sum()
            held_vals.append(float(np.sum(val(a1v, a1o, a2v, a2o) * w) / tot) if tot > 0 else 0.0)
            held_w.append(float(tot))
            x = val(*self._rows(assign, "1", get, ("x", "low")), *self._rows(assign, "2", get, ("x", "low")))
            beyond.append(float(np.sum(x * w) / tot) if tot > 0 else 0.0)
        held = float(np.average(held_vals, weights=held_w)) if sum(held_w) > 0 else 0.0
        out = {"thermal_full": full, "thermal_held": held, "corr": held - full}
        if any(beyond):
            out["held_extrapolated"] = float(np.average(beyond, weights=held_w))
        return out

    def sums(self, assign: np.ndarray, rule: str = "antenna", variant: str = "Bt"):
        """The held-out sums of every split with the assignment's correction applied on top of the split's base.

        Returns (per-split held-out sums, per-split row phase corrections in rad).
        """
        out, phases = [], []
        for i, (sp, base) in enumerate(zip(self.splits, self.bases)):
            d = self.row_phase(assign, i, rule, variant)
            out.append(_so._held_sums(self.vs, sp, base + d))
            phases.append(d)
        return out, phases

    def pair(self, assign_pa: np.ndarray, assign_u: np.ndarray, rule: str = "antenna",
             variant: str = "Bt") -> Dict[str, Any]:
        """Compare a per-antenna assignment with the uniform one on the held-out data.

        Args:
            assign_pa: candidate index per antenna (-1: previous stage).
            assign_u: the uniform assignment (every antenna on T_u).
            rule, variant: as in :meth:`row_phase`.

        Returns:
            dict: the loss-corrected held-out coherence difference per-antenna minus uniform (``dC_corr``), its
            paired antenna delete-one jackknife sigma, and the parts.

        The sigma is the jackknife of the raw difference ``C_pa - C_u``, while the delta is the corrected one.
        When the corrections of the two tables differ, even by little, this sigma can differ clearly from that of the
        corrected difference, which can change the decision. It is the
        convention of the paired comparisons in ``solint``. Neither
        sigma carries the uncertainty of the corrections themselves. ``dC_corr`` is NaN (undecidable) when a loss
        correction rests on the extrapolated loss table (``solint.scorable_loss``).
        """
        vs = self.vs
        s_pa, ph_pa = self.sums(assign_pa, rule, variant)
        s_u, ph_u = self.sums(assign_u, rule, variant)
        C_pa, C_u = _so._coherence(s_pa), _so._coherence(s_u)
        pdiff = _so.paired_coherence_difference(s_pa, s_u, self.present)
        l_pa, l_u = self.loss(assign_pa, rule, variant), self.loss(assign_u, rule, variant)
        dcorr = (C_pa * math.exp(l_pa["corr"]) - C_u * math.exp(l_u["corr"])
                 if _so.scorable_loss(l_pa) and _so.scorable_loss(l_u) else float("nan"))
        th2, D = 0.0, 0.0
        for sp, a, b in zip(self.splits, ph_pa, ph_u):
            w = np.where(sp.held, sp.held_power(vs), 0.0)
            th2 += float(np.sum(2.0 * np.where(sp.held, self.s_rows, 0.0) * w * (1.0 - np.cos(a - b))))
            D += float(w.sum())
        n = pdiff["n_jackknife"]
        sig = pdiff["sigma"]
        sig_S = math.sqrt(th2) / D if D > 0 else float("nan")
        var_dr = sig ** 2 - (n / (n - 2.0)) * sig_S ** 2 if n > 2 else sig ** 2
        sig_dr = math.sqrt(max(var_dr, sig_S ** 2)) if np.isfinite(var_dr) else float("nan")
        return {"impl": "g2t", "C_pa": C_pa, "C_u": C_u, "dC_raw": pdiff["delta"], "dC_corr": float(dcorr),
                "sigma": sig, "sigma_S": sig_S, "sigma_DR": sig_dr, "n_jackknife": int(n),
                "corr_pa": l_pa["corr"], "corr_u": l_u["corr"], "rule": rule, "variant": variant}


# ============================================================================
# Held-out test, spw halves (G2's band-split mode: variant "spw_train")
# ============================================================================

class SpwSplit:
    """One spw split: ``train`` is a bool row mask, ``held`` the indices of the held-out rows (``vs`` unused)."""

    def __init__(self, name: str, train: np.ndarray, held: np.ndarray, vs: "_so.VisSummary"):
        self.name = name
        self.train = np.asarray(train, bool)
        self.held = np.flatnonzero(held)


def spw_halves(vs: "_so.VisSummary") -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """Two groups of spws per observation: the spws ordered by frequency (by id without frequencies) and taken
    alternately, so that each group spans the band; None when some observation has fewer than two spws. Returns
    (row mask of group A, record)."""
    A = np.zeros(vs.n_rows, bool)
    groups: Dict[str, Any] = {}
    for o in np.unique(vs.obs):
        spws = sorted(int(x) for x in np.unique(vs.spw[vs.obs == o]))
        if len(spws) < 2:
            return None
        if vs.spw_freq_hz and all(s in vs.spw_freq_hz for s in spws):
            spws = sorted(spws, key=lambda s: (vs.spw_freq_hz[s], s))
        ga = spws[0::2]
        groups[str(int(o))] = {"A": ga, "B": spws[1::2]}
        A |= (vs.obs == o) & np.isin(vs.spw, ga)
    return A, groups


def _bank_terms(vs: "_so.VisSummary", units: "_so.Units", ph: np.ndarray, good: np.ndarray, f: Optional[np.ndarray],
                held: np.ndarray, interp: str = "linear"):
    """The (frequency-scaled) phase terms of a gated solution at both ends of the held rows, with their flags."""
    lo, hi, fr = _so._row_weights(vs, units, interp)
    p1, ok1 = _so._row_values(ph, good, lo, hi, fr, vs.a1, phase=True)
    p2, ok2 = _so._row_values(ph, good, lo, hi, fr, vs.a2, phase=True)
    fac = np.ones(vs.n_rows) if f is None else f
    return (fac * np.where(ok1, p1, 0.0))[held], ok1[held], (fac * np.where(ok2, p2, 0.0))[held], ok2[held]


def _bank_phase(vs: "_so.VisSummary", sols: List[Dict[str, Any]], goods: List[np.ndarray], f: Optional[np.ndarray],
                held: np.ndarray, cands: List[Dict[str, Any]]) -> Callable[[np.ndarray], np.ndarray]:
    """The phase correction of the held rows as a function of the state of every antenna (0: none, t: candidate t - 1),
    with the common phase of every interval removed as in the applied tables (:mod:`ajisai.commonphase`)."""
    def phase(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, np.int64)
        ts = [int(t) - 1 for t in np.unique(s) if t > 0]
        ph = _cp.centered_stage([_cp.unit_keys(vs, sols[t]["units"]) for t in ts], [sols[t]["units"].time for t in ts],
                                [sols[t]["ph"] for t in ts], [sols[t]["valid"] for t in ts],
                                [goods[t] & (s == t + 1) for t in ts])
        out = np.zeros(held.size)
        for t, p in zip(ts, ph):
            t1, _, t2, _ = _bank_terms(vs, sols[t]["units"], p, goods[t], f, held, cands[t].get("interp", "linear"))
            out += np.where(s[vs.a1[held]] == t + 1, t1, 0.0) - np.where(s[vs.a2[held]] == t + 1, t2, 0.0)
        return out
    return phase


def pair_residuals(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The phase difference ``d`` (n_units, n_ant) of two half solutions about its information-weighted circular mean
    over the antennas (weights ``w``), scaled to the variance of ``d`` itself.

    The weighted mean contains the antenna: with independent errors and ``h_i = w_i / sum(w)``,
    ``Var(d_i - sum_j h_j d_j) = (1 - h_i) Var(d_i)`` (the mean's own variance is subtracted), so the residual is
    divided by ``sqrt(1 - h_i)``; without it every pair loss is low by about 1/N.
    """
    cm = np.angle(np.sum(w * np.exp(1j * d), axis=1))
    dp = _ml.wrap(d - cm[:, None])
    tot = w.sum(axis=1, keepdims=True)
    h = w / np.where(tot > 0, tot, 1.0)
    return dp / np.sqrt(np.where(h < 1.0 - 1e-9, 1.0 - h, 1.0))


def _pair_losses(vs: "_so.VisSummary", sols, goods, splits, s_rows: np.ndarray, loss) -> Dict[str, np.ndarray]:
    """Per antenna and candidate the loss of each split's training solution and of the full data, from the
    difference of the two half solutions: the SNR whose loss table reproduces the measured pair loss is found by
    bisection and split between the halves by their information."""
    nant = vs.n_ant
    K = len(sols[0])
    out = {k: np.full((nant, K), np.nan) for k in ("l_pair", "l_A", "l_B", "l_full")}
    for t in range(K):
        sa, sb = sols[0][t], sols[1][t]
        both = goods[0][t] & goods[1][t]
        info = _so.unit_snr(vs, sa["units"], s_rows) ** 2
        d = _ml.wrap(sa["ph"] - sb["ph"])
        w = np.where(both, info, 0.0)
        dp = pair_residuals(d, w)
        ia = _so.unit_snr(vs, sa["units"], s_rows, rows=splits[0].train) ** 2
        ib = _so.unit_snr(vs, sb["units"], s_rows, rows=splits[1].train) ** 2
        for i in range(nant):
            m = both[:, i]
            if not m.any():
                continue
            mc = float(np.cos(dp[m, i]).mean())
            pa = ia[:, i][ia[:, i] > 0]
            pb = ib[:, i][ib[:, i] > 0]
            IA = float(np.median(pa)) if pa.size else np.nan
            IB = float(np.median(pb)) if pb.size else np.nan
            if mc <= 0:
                continue
            lp = -math.log(mc)
            out["l_pair"][i, t] = lp
            if not (np.isfinite(IA) and np.isfinite(IB) and IA > 0 and IB > 0):
                continue
            I = IA + IB
            ra, rb = math.sqrt(IA / I), math.sqrt(IB / I)

            def g(lx):
                x = math.exp(lx)
                return 0.5 * float(loss(np.array([x * ra]))[0]) + 0.5 * float(loss(np.array([x * rb]))[0]) - lp
            lo_, hi_ = math.log(1e-3), math.log(1e7)
            if g(lo_) < 0:
                lx = lo_
            elif g(hi_) > 0:
                lx = hi_
            else:
                for _ in range(80):
                    mid = 0.5 * (lo_ + hi_)
                    if g(mid) > 0:
                        lo_ = mid
                    else:
                        hi_ = mid
                lx = 0.5 * (lo_ + hi_)
            x = math.exp(lx)
            out["l_A"][i, t] = 0.5 * float(loss(np.array([x * ra]))[0])
            out["l_B"][i, t] = 0.5 * float(loss(np.array([x * rb]))[0])
            out["l_full"][i, t] = 0.5 * float(loss(np.array([x]))[0])
    return out


def _correction_factors(losses: Dict[str, np.ndarray]) -> List[np.ndarray]:
    """c^k_i(t) = exp(l^train(k)_i(t) - l^full_i(t)), (nant, nstate) per split (state 0: 1)."""
    nant, K = losses["l_pair"].shape
    cf = []
    for key in ("l_A", "l_B"):
        c = np.ones((nant, K + 1))
        e = losses[key] - losses["l_full"]
        c[:, 1:] = np.where(np.isfinite(e), np.exp(np.where(np.isfinite(e), e, 0.0)), 1.0)
        cf.append(c)
    return cf


def global_delta(banks: List[Dict[str, np.ndarray]], corr: List[np.ndarray], s_new: np.ndarray,
                 s_base: np.ndarray, nant: int, use_corr: bool = True,
                 correction: str = "one_sided") -> Dict[str, Any]:
    """The held-out coherence change of the whole array from ``s_base`` to ``s_new`` over the held rows of both
    splits, with the loss correction factors of the ends whose state changed; antenna delete-one jackknife.

    Args:
        banks: per split the held rows' data, weights and phase terms per state (:func:`spw_heldout`), with the
            flags ``ok1``/``ok2`` of each state's solution at the two ends of every held row when available. With
            ``terms``, a function of the states, the phases of the rows come from it: the common phase that is
            removed depends on the assignment.
        corr: per split the correction factors (n_ant, n_states), as :func:`spw_heldout` returns them.
        s_new, s_base: state per antenna (0: no correction, t: candidate t - 1).
        nant: number of antennas.
        use_corr: apply the correction factors.
        correction: ``"one_sided"`` (default) or ``"two_sided"``. One-sided: each row's new term takes the
            factors of its changed ends, on every held row, and the base term none. This form is exact only for
            ``s_base = 0`` (factor 1): with the uniform table as the base (:func:`evaluate`) the base's
            training-side loss is not corrected, which biases the difference towards the new table by about
            ``0.5 [L(SNR / sqrt 2) - L(SNR)]`` per changed end (2.8 % at SNR 5). Two-sided: both terms take the
            factors of their own states at the changed ends,
            ``Re(N_new) prod cf[a, s_new[a]] - Re(N_base) prod cf[a, s_base[a]]``, and a factor applies only on
            the rows where that state's solution reaches that end (``ok``), as the time split
            (:meth:`G2Pair.pair`) corrects both tables.

    The replicates of the jackknife are built from the corrected rows, so they carry the factors of both sides
    in the two-sided form. A held-out set whose rows all involve one antenna (2-3 antenna arrays) gives a
    non-finite sigma, which :func:`accept` treats as undecidable.

    Returns:
        dict: ``dC``, ``sigma_jk``, ``sigma_S``, ``sigma_DR``, ``n_jackknife`` and ``correction``; only ``dC`` =
        ``sigma_jk`` = NaN and ``n_jackknife`` = 0 when the held rows carry no model power.
    """
    if correction not in BAND_CORRECTIONS:
        raise ValueError(f"correction must be one of {BAND_CORRECTIONS}; got {correction!r}")
    two = correction == "two_sided"
    tot = 0.0
    D = 0.0
    da = np.zeros(nant)
    Da = np.zeros(nant)
    th2 = 0.0
    for k, b in enumerate(banks):
        ar = np.arange(b["a1"].size)
        a1, a2 = b["a1"], b["a2"]

        def rp(s):
            if b.get("terms") is not None:
                return b["terms"](s)
            return b["th1"][s[a1], ar] - b["th2"][s[a2], ar]
        tn = rp(s_new)
        tb = rp(s_base)
        Nn = b["y"] * np.exp(-1j * tn)
        Nb = b["y"] * np.exp(-1j * tb)
        cn = np.ones(ar.size)
        cb = np.ones(ar.size)
        if use_corr:
            cf = corr[k]
            ch1 = s_new[a1] != s_base[a1]
            ch2 = s_new[a2] != s_base[a2]
            if two:
                ok1 = b.get("ok1")
                ok2 = b.get("ok2")
                if ok1 is None or ok2 is None:
                    raise ValueError("the two-sided correction needs the banks' ok1/ok2 flags (spw_heldout)")

                def fac(s, ch, a, ok):
                    return np.where(ch & ok[s[a], ar], cf[a, s[a]], 1.0)
                cn = fac(s_new, ch1, a1, ok1) * fac(s_new, ch2, a2, ok2)
                cb = fac(s_base, ch1, a1, ok1) * fac(s_base, ch2, a2, ok2)
            else:
                cn = np.where(ch1, cf[a1, s_new[a1]], 1.0) * np.where(ch2, cf[a2, s_new[a2]], 1.0)
        diff = Nn.real * cn - Nb.real * cb
        tot += diff.sum()
        D += b["P"].sum()
        da += np.bincount(a1, diff, nant) + np.bincount(a2, diff, nant)
        Da += np.bincount(a1, b["P"], nant) + np.bincount(a2, b["P"], nant)
        th2 += float(np.sum(2.0 * b["s"] * b["P"] * (1.0 - np.cos(tn - tb))))
    if D <= 0:
        return {"dC": float("nan"), "sigma_jk": float("nan"), "n_jackknife": 0, "correction": correction}
    dC = tot / D
    pres = np.flatnonzero(Da > 0)
    n = pres.size
    rep = (tot - da[pres]) / (D - Da[pres])
    sig = math.sqrt((n - 1) / n * float(np.sum((rep - rep.mean()) ** 2))) if n > 1 else float("nan")
    sig_S = math.sqrt(th2) / D
    var_dr = sig ** 2 - (n / (n - 2.0)) * sig_S ** 2 if n > 2 else sig ** 2
    sig_dr = math.sqrt(max(var_dr, sig_S ** 2)) if np.isfinite(var_dr) else float("nan")
    return {"dC": float(dC), "sigma_jk": float(sig), "sigma_S": float(sig_S), "sigma_DR": float(sig_dr),
            "n_jackknife": int(n), "correction": correction}


def spw_heldout(vs: "_so.VisSummary", geom: "_so.Geometry", cands: List[Dict[str, Any]], s_rows: np.ndarray,
                refant: Optional[int], minblperant: int, loss: Callable[[Any], np.ndarray] = _ml.ml_loss,
                zstar: float = _ml.ZCV_MIN, ztrain_inf: bool = False) -> Optional[Dict[str, Any]]:
    """The spw-halves held-out machinery of the candidates (variant "spw_train"): per split (train on spw group A,
    hold B; and back) every candidate solved on the training spws (combined, frequency-scaled), goods = valid and
    G1 (full-data predicted SNR) and the training spws' own band-half z_cv, rescaled to the full-data scale, >=
    ``zstar``; the held rows' phase terms per candidate (state t = candidate t - 1, state 0 = no correction); the
    loss correction factors from the two half solutions with ``loss``. None when an observation has a single spw
    or when the summary has no band halves (``vs.y_half`` is None).
    ``ztrain_inf``: the z_cv floor switched off (tests: the goods are G1 alone)."""
    sh = spw_halves(vs)
    if sh is None or vs.y_half is None:
        return None
    A, groups = sh
    splits = [SpwSplit("train A / hold B", A, ~A, vs), SpwSplit("train B / hold A", ~A, A, vs)]
    f = _so._scaled_apply(vs, "all")
    allr = np.ones(vs.n_rows, bool)
    sols, goods, banks = [], [], []
    for sp in splits:
        per, gk = [], []
        b = {"a1": vs.a1[sp.held], "a2": vs.a2[sp.held], "y": vs.y[sp.held], "P": vs.P[sp.held],
             "s": np.asarray(s_rows)[sp.held]}
        th1 = [np.zeros(sp.held.size)]
        th2 = [np.zeros(sp.held.size)]
        ok1 = [np.zeros(sp.held.size, bool)]     # state 0 (no correction) has no solution at any end
        ok2 = [np.zeros(sp.held.size, bool)]
        for c in cands:
            units = _so.solution_units(vs, geom, c, "all", rows=sp.train)
            if units.time_full is not None:
                units.time = np.where(np.isfinite(units.time), units.time, units.time_full)
            ph, valid = _ml.solve(vs, units, vs.y, vs.P, sp.train, refant, minblperant, f)
            snr = _so.unit_snr(vs, units, s_rows)
            g = valid & (snr >= _so.G1_SNR_MIN)
            if not ztrain_inf:
                z, _ = _ml.zcv(vs, units, vs.y_half, vs.P_half, sp.train, refant, minblperant, f, s_rows)
                z = _ml.rescale_train_z(z, _ml.den_rows(vs, units, vs.P_half, allr, s_rows),
                                        _ml.den_rows(vs, units, vs.P_half, sp.train, s_rows))
                g = g & (np.where(np.isnan(z), -np.inf, z) >= zstar)
            per.append({"units": units, "ph": ph, "valid": valid})
            gk.append(g)
            t1, o1, t2, o2 = _bank_terms(vs, units, ph, g, f, sp.held, c.get("interp", "linear"))
            th1.append(t1)
            th2.append(t2)
            ok1.append(np.asarray(o1, bool))
            ok2.append(np.asarray(o2, bool))
        b["th1"] = np.stack(th1)
        b["th2"] = np.stack(th2)
        b["ok1"] = np.stack(ok1)
        b["ok2"] = np.stack(ok2)
        b["terms"] = _bank_phase(vs, per, gk, f, sp.held, cands)
        sols.append(per)
        goods.append(gk)
        banks.append(b)
    losses = _pair_losses(vs, sols, goods, splits, s_rows, loss)
    corr = _correction_factors(losses)
    return {"banks": banks, "corr": corr, "groups": groups, "nant": vs.n_ant}


# ============================================================================
# Decision
# ============================================================================

def accept(delta: float, sigma: float) -> Dict[str, Any]:
    """Accept the per-antenna table iff ``delta > 1 sigma`` (with the
    floor ``solint.ACCEPT_FLOOR``, 0 for phase stages); a sigma or delta that is not finite,
    or a sigma that is not positive (a per-antenna table identical to the uniform one gives delta = sigma = 0),
    makes the pair undecidable (the uniform table is kept)."""
    if (delta is None or sigma is None or not np.isfinite(delta) or not np.isfinite(sigma)
            or not float(sigma) > 0.0):
        return {"accept": False, "undecidable": True, "threshold": None,
                "reason": "the held-out difference or its sigma is not finite, or sigma is 0 (the per-antenna table is identical to the uniform one): the uniform table is kept"}
    thr = max(_so.ACCEPT_SIGMA * float(sigma), _so.ACCEPT_FLOOR)
    ok = bool(delta > thr)
    return {"accept": ok, "undecidable": False, "threshold": float(thr),
            "reason": (f"per-antenna held-out difference {delta:+.5f} {'>' if ok else '<='} "
                       f"{_so.ACCEPT_SIGMA:g} sigma = {float(thr):.5f}; "
                       f"{'per-antenna intervals applied' if ok else 'the uniform interval is kept'}")}


@_so.record_references
def evaluate(vs: "_so.VisSummary", geom: "_so.Geometry", chain: List["_so.StageSolve"],
             cands_all: List[Dict[str, Any]], base: Dict[str, Any], s_rows: np.ndarray, refant: Optional[int],
             minblperant: int, g2_split: str, band_correction: str = "one_sided") -> Dict[str, Any]:
    """Per-antenna intervals for one stage: applicability, the h_fisher_w_5 assignment on the int/scan candidates from the stage's
    interval ``base`` up to the scan, the held-out pair test (time split "g2t", band split "spw_train") and the
    decision. Returns a JSON-able record; ``"_"`` holds the candidates (index order) and the assignment for the
    caller (indices into ``"_"["cands"]``, None = previous stage).

    Args:
        vs, geom: the visibility summary and the time geometry.
        chain: the accepted stages so far (for the reference bases of the time split).
        cands_all: all solution-interval candidates of the stage.
        base: the stage's uniform interval T_u (a candidate).
        s_rows: per-row noise variance factor.
        refant, minblperant: as for the solver.
        g2_split: "time" (even/odd integrations) or the band-split mode.
        band_correction: the loss correction of the band-split test (:data:`BAND_CORRECTIONS`,
            :func:`global_delta`). Both forms are computed and recorded (``heldout.dC_one_sided``,
            ``dC_two_sided`` and their sigmas); the decision uses this one. The time split corrects both tables
            always (``heldout.correction`` "two_sided").
    """
    if band_correction not in BAND_CORRECTIONS:
        raise ValueError(f"band_correction must be one of {BAND_CORRECTIONS}; got {band_correction!r}")
    names = vs.antenna_names
    rec: Dict[str, Any] = {"rule": RULE, "base": base["label"], "refant_id": refant, "applicable": False, "accepted": False,
                           "spec": "per-antenna intervals with ML phase tables"}
    if base["kind"] != "int":
        rec["reason"] = f"the stage interval is a {base['kind']} solution (per-antenna intervals need T_u < scan)"
        return rec
    if base.get("interp", "linear") != "linear":
        rec["reason"] = "the stage uses nearest interpolation"
        return rec
    if refant is None:
        rec["reason"] = "no reference antenna in the data"
        return rec
    if vs.y_half is None or vs.P_half is None:
        rec["reason"] = "the summary has no band halves (the training-side z_cv gate needs them)"
        return rec
    units_u = _so.solution_units(vs, geom, base, "all")
    medians = antenna_median_snr(_so.unit_snr(vs, units_u, s_rows))
    dref = medians[refant]
    rec["antenna_snr_median_by_id"] = _so.row_values(medians)
    rec["refant_snr_median"] = rec["antenna_snr_median_by_id"][refant]
    if not (np.isfinite(dref) and dref >= _so.G1_SNR_MIN):
        rec["reason"] = f"the reference antenna is below G1 at {base['label']} (median predicted SNR {dref:.2f})"
        return rec
    lin = [c for c in cands_all if c.get("interp", "linear") == "linear" and c["kind"] in ("int", "scan")
           and float(c["T_s"]) >= float(base["T_s"]) - 1e-9]
    lin = sorted(lin, key=lambda c: float(c["T_s"]))
    if not lin or lin[0]["label"] != base["label"]:
        lin = [base] + [c for c in lin if c["label"] != base["label"]]
    cands = [dict(c) for c in lin]
    fw = {k: antenna_fisher_w(vs, _so.solution_units(vs, geom, c, "all"), s_rows, refant) for k, c in enumerate(cands)}
    assign, why = assign_first_pass(fw, list(range(len(cands))), FISHER_W_MIN, refant, vs.n_ant)
    rec.update({"applicable": True, "candidates": [c["label"] for c in cands],
                "assignment_by_id": [None if k is None else cands[k]["label"] for k in assign],
                "assignment_reasons_by_id": [why[a] for a in range(vs.n_ant)],
                "fisher_w_by_id": {c["label"]: _so.row_values(fw[k]) for k, c in enumerate(cands)},
                "assignment": {names[a]: (None if assign[a] is None else cands[assign[a]]["label"])
                               for a in range(vs.n_ant)},
                "assignment_reasons": {names[a]: why[a] for a in range(vs.n_ant)},
                "fisher_w": {c["label"]: {names[a]: (round(float(fw[k][a]), 3) if np.isfinite(fw[k][a]) else None)
                                          for a in range(vs.n_ant)} for k, c in enumerate(cands)},
                "n_previous_stage": int(sum(1 for a in range(vs.n_ant) if assign[a] is None)),
                "n_longer": int(sum(1 for a in range(vs.n_ant) if assign[a] not in (None, 0)))})
    rec["_"] = {"cands": cands, "assign": assign}
    a_pa = np.array([-1 if x is None else int(x) for x in assign], np.int64)
    a_u = np.zeros(vs.n_ant, np.int64)
    if np.array_equal(a_pa, a_u):
        rec["reason"] = "every antenna stays on the stage interval: nothing to test"
        rec["heldout"] = None
        return rec
    if g2_split == "time":
        splits = _so.make_splits(vs, geom, "time")
        bases = _so.reference_bases(chain, geom, splits, "all", refant, minblperant)
        gp = G2Pair(vs, geom, splits, bases, s_rows, cands, refant, minblperant)
        ho = gp.pair(a_pa, a_u, "antenna", "Bt")
        ho["correction"] = "two_sided"
        delta, sigma = ho["dC_corr"], ho["sigma"]
    else:
        st = spw_heldout(vs, geom, cands, s_rows, refant, minblperant)
        if st is None:
            rec["reason"] = ("G2's band-split mode and an observation with a single spw: no held-out test of the "
                             "per-antenna table; the uniform interval is kept")
            rec["heldout"] = None
            rec["applicable"] = False
            return rec
        both = {c: global_delta(st["banks"], st["corr"], a_pa + 1, a_u + 1, vs.n_ant, use_corr=True, correction=c)
                for c in BAND_CORRECTIONS}
        g = both[band_correction]
        ho = dict(g, impl="spw_train", spw_groups=st["groups"])
        for c, gc in both.items():
            ho[f"dC_{c}"] = gc["dC"]
            ho[f"sigma_{c}"] = gc["sigma_jk"]
        delta, sigma = g["dC"], g["sigma_jk"]
    dec = accept(delta, sigma)
    rec["heldout"] = {k: v for k, v in ho.items()}
    rec["heldout"].update({"delta": delta, "sigma": sigma, "threshold": dec["threshold"],
                           "undecidable": dec["undecidable"], "loss_table": "ml",
                           "zcv_min_train": _ml.ZCV_MIN})
    rec["accepted"] = bool(dec["accept"])
    rec["reason"] = dec["reason"]
    return rec


__all__: List[str] = [
    "FISHER_W_MIN", "RULE", "PER_ANTENNA_SWITCH", "information_matrices", "fisher_snr", "antenna_fisher_w",
    "antenna_median_snr", "assign_first_pass", "G2Pair", "spw_halves", "spw_heldout", "global_delta", "accept",
    "evaluate", "BAND_CORRECTIONS", "LOSS_MASKS",
]
