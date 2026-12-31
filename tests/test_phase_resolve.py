"""One re-solve of the last accepted stage against a later model (solint.model_resolve_compare)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ajisai import core
from ajisai import solint as so
from tests.solint_sim import phase_screen

ARCSEC = math.pi / 180.0 / 3600.0


def _pair(amp_missing, *, seed=7, n_ant=10, n_scans=4, n_int=20, it=6.0, gap=60.0, w=2.0, offset_arcsec=0.5,
          new_has_component=True):
    """The same rows read against two models: ``old`` = the point source alone, ``new`` = the point source and the
    offset component that the sky has (``amp_missing`` of the point source's flux)."""
    rng = np.random.default_rng(seed)
    times, scans = [], []
    t = 0.0
    for k in range(n_scans):
        for _ in range(n_int):
            times.append(t)
            scans.append(k + 1)
            t += it
        t += gap - it
    times, scans = np.asarray(times), np.asarray(scans)
    phases = phase_screen(times, n_ant, 300.0, 1.0, rng) + rng.uniform(-math.pi, math.pi, n_ant)
    a1, a2 = np.triu_indices(n_ant, 1)
    nbl = a1.size
    ti = np.repeat(np.arange(times.size), nbl)
    A1, A2 = np.tile(a1, times.size), np.tile(a2, times.size)
    U, Vb = rng.uniform(-1.5e5, 1.5e5, nbl), rng.uniform(-1.5e5, 1.5e5, nbl)
    om = 2 * math.pi / 86164.0 * times[ti]
    u = np.tile(U, times.size) * np.cos(om) - np.tile(Vb, times.size) * np.sin(om)
    v = np.tile(U, times.size) * np.sin(om) + np.tile(Vb, times.size) * np.cos(om)
    lm = offset_arcsec * ARCSEC
    comp = amp_missing * np.exp(-2j * math.pi * (u * lm + v * lm))
    n = ti.size
    sky = 1.0 + comp
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / math.sqrt(2 * w)
    data = np.exp(1j * (phases[ti, A1] - phases[ti, A2])) * sky + noise
    models = {"old": np.ones(n, complex), "new": (1.0 + comp) if new_has_component else np.ones(n, complex)}
    out = {}
    for k, m in models.items():
        out[k] = so.VisSummary(time=times[ti], obs=np.zeros(n, int), scan=scans[ti], spw=np.zeros(n, int),
                               a1=A1, a2=A2, y=w * data * np.conj(m), P=w * np.abs(m) ** 2,
                               antenna_names=[f"A{k:02d}" for k in range(n_ant)])
    return out["old"], out["new"]


def _cand(vs, kind):
    geom = so.geometry(vs)
    return [c for c in so.geometry_candidates(geom) if c["kind"] == kind][0]


def test_strong_missing_component_moves_the_gains_and_is_applied():
    old, new = _pair(0.5)
    r = so.model_resolve_compare(old, new, _cand(new, "scan"), "spw", refant=0)
    assert r["decision"] == "apply" and r["acceptance"]["accept"]
    assert r["improvement_corr"] > r["sigma"] > 0
    # the final-model solve is the better one on the final model, the old solve on the old model
    assert r["V"]["new_solve_new_model"] < r["V"]["old_solve_new_model"]
    assert r["V"]["old_solve_old_model"] < r["V"]["new_solve_old_model"]
    assert r["baseline_phase_change"]["rms_rad"] > r["half_to_half"]["rms_rad"]
    json.dumps(r, allow_nan=False)


def test_weak_missing_component_is_kept():
    old, new = _pair(0.003)
    r = so.model_resolve_compare(old, new, _cand(new, "scan"), "spw", refant=0)
    assert r["decision"] == "keep" and not r["acceptance"]["accept"]
    assert r["improvement_corr"] <= r["sigma"]
    assert r["baseline_phase_change"]["rms_rad"] < r["half_to_half"]["rms_rad"]


def test_same_model_is_no_change_and_kept():
    old, new = _pair(0.5, new_has_component=False)
    r = so.model_resolve_compare(old, new, _cand(new, "eb"), "spw", refant=0)
    assert r["decision"] == "keep"
    assert r["improvement"] == 0.0 and r["V"]["old_solve_new_model"] == r["V"]["new_solve_new_model"]
    assert r["baseline_phase_change"]["rms_rad"] == 0.0


def test_one_solution_per_eb_does_not_see_a_rotating_component():
    """With one solution per EB a component whose phase turns with the baselines averages out of the gains."""
    old, new = _pair(0.1)
    r = so.model_resolve_compare(old, new, _cand(new, "eb"), "spw", refant=0)
    assert r["decision"] == "keep"


def test_rows_must_be_the_same():
    old, new = _pair(0.1)
    other, _ = _pair(0.1, n_int=18)
    with pytest.raises(ValueError, match="rows"):
        so.model_resolve_compare(other, new, _cand(new, "eb"), "spw")
    flipped = so.VisSummary(time=new.time, obs=new.obs, scan=new.scan, spw=new.spw, a1=new.a2, a2=new.a1,
                            y=new.y, P=new.P, antenna_names=new.antenna_names)
    with pytest.raises(ValueError, match="a1"):
        so.model_resolve_compare(old, flipped, _cand(new, "eb"), "spw")


def test_both_solves_keep_the_eligibility_of_the_first():
    """An antenna below G1 against the old model stays unsolved in the final-model solve too (the engine's gates)."""
    old, new = _pair(0.5)
    cand = _cand(new, "scan")
    geom = so.geometry(new)
    s_old = so._s_rows(old, so.noise_scale(old, geom))
    s_new = so._s_rows(new, so.noise_scale(new, geom))
    sp = so.make_splits(new, geom, "time")[0]
    z = np.zeros(new.n_rows)
    weak = old.P.copy()
    weak[(old.a1 == 4) | (old.a2 == 4)] *= 1e-4             # antenna 4 below G1 against the old model only
    old_w = so.VisSummary(time=old.time, obs=old.obs, scan=old.scan, spw=old.spw, a1=old.a1, a2=old.a2,
                          y=old.y * np.where((old.a1 == 4) | (old.a2 == 4), 1e-4, 1.0), P=weak,
                          antenna_names=old.antenna_names)
    s_w = so._s_rows(old_w, so.noise_scale(old_w, geom))
    d_own, _ = so._train_solution(new, geom, cand, "spw", sp, z, s_new, 0, 4)
    d_gated, _ = so._train_solution(new, geom, cand, "spw", sp, z, s_new, 0, 4, gate_from=(old_w, s_w))
    rows4 = (new.a1 == 4) | (new.a2 == 4)
    assert np.any(d_own[rows4] != 0)
    other = ~rows4
    assert np.allclose(np.exp(1j * d_gated[other]), np.exp(1j * d_own[other]))
    del s_old


def test_an_unusable_jackknife_replicate_makes_sigma_unusable(monkeypatch):
    old, new = _pair(0.5)
    real = so._coherence

    def broken(sums, drop=None):
        return float("nan") if drop == 2 else real(sums, drop)
    monkeypatch.setattr(so, "_coherence", broken)
    r = so.model_resolve_compare(old, new, _cand(new, "scan"), "spw", refant=0)
    assert r["sigma"] is None and r["decision"] == "keep"
    json.dumps(r, allow_nan=False)


def test_a_nearest_selection_resolves_to_its_linear_candidate():
    from ajisai import core
    old, new = _pair(0.1)
    geom = so.geometry(new)
    lab = _cand(new, "scan")["label"]
    cand, interp = core._resolve_candidate(lab + "_nearest", geom)
    assert cand["label"] == lab and interp == "nearest" and cand["interp"] == "nearest"
    assert core._resolve_candidate(lab, geom)[1] == "linear"
    with pytest.raises(ValueError, match="not among"):
        core._resolve_candidate("no_such", geom)


def test_the_reference_row_of_a_shared_name_is_its_first_row():
    """A record without the row: a name on several rows (an antenna on another pad in another execution block)
    compares with the first of them, and gaincal keeps the name. A recorded row, a number and a name on one row give
    the same row and the same gaincal reference (or the same error) as the rule they had before."""
    names = ["DA41", "DV04", "DV11", "DA41", "DV04"]

    def earlier(refant, refant_id):
        row = refant_id
        if row is None and refant not in (None, ""):
            if str(refant).isdigit():
                row = int(refant)
            elif names.count(str(refant)) == 1:
                row = names.index(str(refant))
            else:
                raise AssertionError("no row before")
        return row, (so.gaincal_refant(str(refant or ""), row, names) if row is not None else str(refant or ""))

    def now(refant, refant_id):
        row, shared = core._resolve_reference(refant, refant_id, names)
        return row, shared, core._resolve_gaincal_refant(refant, row, shared, names)

    for refant, refant_id in (("DV04", 4), ("DV11", None), ("DA41", 3), (None, None)):
        row, shared, selector = now(refant, refant_id)
        assert shared is None and (row, selector) == earlier(refant, refant_id)
    # a number: the same row, and gaincal refuses it as before
    assert core._resolve_reference("3", None, names) == (3, None)
    for rule in (earlier, lambda r, i: now(r, i)[1:]):
        with pytest.raises(ValueError, match="gaincal reference"):
            rule("3", None)
    # a shared name without its row: the first row, the rows, and the name for gaincal
    assert now("DV04", None) == (1, [1, 4], "DV04")
    with pytest.raises(ValueError, match="not in ANTENNA"):
        core._resolve_reference("PM01", None, names)
