"""
Per-antenna solution intervals of the later stages (``ajisai.perant``).

Pins the network Fisher SNR, the h_fisher_w_5 assignment, the held-out pair test on G2's even/odd split (its
identities with AJISAI's own G2 and the training-side z_cv gate), the spw-halves test, the stage rule of the
decision and the per-antenna re-solve of the G2 reference chain.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from ajisai import mlphase as ml
from ajisai import perant as pa
from ajisai import solint as so
from tests.solint_sim import simulate


def heterogeneous(n_ant=12, n_scans=3, n_int=12, it=6.0, r=3.0, weak=(8, 9, 10, 11), w_weak=0.08, n_spw=1,
                  seed=5, tau0=300.0):
    """A simulation whose ``weak`` antennas carry ``w_weak`` of the model power on every baseline (y and its band
    halves rebuilt with Var Re y_h = P_h)."""
    vs, ph = simulate(n_ant=n_ant, n_scans=n_scans, n_int=n_int, it=it, r=r, tau0=tau0, halves=True,
                      n_spw=n_spw, seed=seed)
    rng = np.random.default_rng(seed + 77)
    w = np.ones(n_ant)
    w[list(weak)] = w_weak
    ti = np.searchsorted(np.unique(vs.time), vs.time)
    P = vs.P * w[vs.a1] * w[vs.a2]
    sig = np.exp(1j * (ph[ti, vs.a1] - ph[ti, vs.a2]))
    Ph = np.stack([P / 2, P / 2])
    yh = np.stack([Ph[h] * sig + np.sqrt(Ph[h]) * (rng.standard_normal(P.size) + 1j * rng.standard_normal(P.size))
                   for h in (0, 1)])
    y = yh[0] + yh[1]
    return dataclasses.replace(vs, y=y, P=P, y_half=yh, P_half=Ph, S=y.copy()), ph


# ----------------------------------------------------------------------------- Fisher SNR and the assignment

def test_fisher_w_of_a_uniform_network():
    # complete graph of N antennas, information I per baseline: the phase variance about the mean phase is
    # (N - 1) / (I N^2), so fisher_w = sqrt(I N^2 / (N - 1)) for every antenna
    N, I = 7, 2.5
    Iab = np.full((1, N, N), I)
    Iab[0, np.arange(N), np.arange(N)] = 0.0
    rowsum = Iab.sum(axis=2)
    fref, fw = pa.fisher_snr(Iab, rowsum, rowsum > 0, refant=0)
    np.testing.assert_allclose(fw[0], math.sqrt(I * N * N / (N - 1)), rtol=1e-9)
    # relative to the refant: C_ii = 2 / (I N) for i != refant
    np.testing.assert_allclose(fref[0, 1:], math.sqrt(I * N / 2.0), rtol=1e-9)
    assert pa.FISHER_W_MIN == 5.0 and pa.RULE == "h_fisher_w_5"


def test_assign_first_pass():
    vals = {0: np.array([9.0, 4.0, 2.0, np.nan]), 1: np.array([12.0, 6.0, 3.0, 1.0]),
            2: np.array([15.0, 8.0, 4.9, 1.0])}
    asg, why = pa.assign_first_pass(vals, [0, 1, 2], 5.0, refant=3, n_ant=4)
    assert asg == [0, 1, None, 0]
    assert why[3] == "refant" and "previous stage" in why[2]


def test_antenna_fisher_w_follows_the_model_power():
    vs, _ = heterogeneous()
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == 2][0]
    fw = pa.antenna_fisher_w(vs, so.solution_units(vs, geom, cand, "all"), np.ones(vs.n_rows), 0)
    assert np.all(fw[:8] > 8.0) and np.all(fw[8:] < 5.0)


# ----------------------------------------------------------------------------- the time-split pair test

def _setup(n_spw=1):
    vs, _ = heterogeneous(n_spw=n_spw)
    geom = so.geometry(vs)
    cands = [c for c in so.geometry_candidates(geom) if c["kind"] in ("int", "scan")]
    cands = sorted([c for c in cands if c.get("n_int") is None or c["n_int"] >= 2], key=lambda c: c["T_s"])
    return vs, geom, cands


def test_g2pair_reproduces_ajisai_g2():
    """One group with the "antenna" rule (each end corrected on its own) and variant B (G1 only) reproduces
    holdout_coherence's held-out sums and loss_correction's corr under the same loss table."""
    vs, geom, cands = _setup()
    s_rows = np.ones(vs.n_rows)
    splits = so.make_splits(vs, geom, "time")
    bases = so.reference_bases([], geom, splits, "all", 0, 4)
    gp = pa.G2Pair(vs, geom, splits, bases, s_rows, cands, 0, 4, loss=ml.ml_loss)
    k = 1
    assign = np.full(vs.n_ant, k, np.int64)
    s, _ = gp.sums(assign, "antenna", "B")
    g2 = so.holdout_coherence(vs, geom, cands[k], bases, splits, s_rows, "all", 0, 4, keep_sums=True)
    for a, b in zip(s, g2["_sums"]):
        assert abs(a["N"] - b["N"]) <= 1e-9 * abs(b["D"])
        np.testing.assert_allclose(a["Na"], b["Na"], rtol=0, atol=1e-9 * abs(b["D"]))
    with so.loss_table(ml.ml_loss):
        lc = so.loss_correction(vs, geom, cands[k], splits, s_rows, "all")
    assert gp.loss(assign, "antenna", "B")["corr"] == pytest.approx(lc["corr"], abs=1e-12)


def test_g2pair_identities():
    vs, geom, cands = _setup()
    s_rows = np.ones(vs.n_rows)
    splits = so.make_splits(vs, geom, "time")
    bases = so.reference_bases([], geom, splits, "all", 0, 4)
    gp = pa.G2Pair(vs, geom, splits, bases, s_rows, cands, 0, 4)
    u = np.zeros(vs.n_ant, np.int64)
    r = gp.pair(u, u)
    assert r["dC_corr"] == 0.0 and r["dC_raw"] == 0.0 and r["sigma"] == 0.0
    # Bt with the z_cv floor switched off equals B
    gp2 = pa.G2Pair(vs, geom, splits, bases, s_rows, cands, 0, 4, zstar=-np.inf)
    a_pa = np.array([0] * 8 + [2] * 4, np.int64)
    rb = gp2.pair(a_pa, u, "antenna", "B")
    rt = gp2.pair(a_pa, u, "antenna", "Bt")
    assert rb["dC_corr"] == pytest.approx(rt["dC_corr"], abs=1e-15)
    # the training-side z_cv exists in the time split and is on the full-data scale (about the unit SNR)
    z = gp.train_z(0, 0)
    snr = so.unit_snr(vs, so.solution_units(vs, geom, cands[0], "all", rows=splits[0].train), s_rows)
    strong = np.isfinite(z[:, 1:8]) & (snr[:, 1:8] > 0)
    assert 0.6 < np.median(z[:, 1:8][strong] / snr[:, 1:8][strong]) < 1.2


def test_evaluate_time_split():
    vs, geom, cands = _setup()
    base = cands[0]
    rec = pa.evaluate(vs, geom, [], so.geometry_candidates(geom), base, np.ones(vs.n_rows), 0, 4, "time")
    assert rec["applicable"] and rec["base"] == base["label"]
    asg = rec["assignment"]
    assert all(asg[vs.antenna_names[a]] == base["label"] for a in range(8))
    assert all(asg[vs.antenna_names[a]] != base["label"] for a in range(8, 12))
    ho = rec["heldout"]
    assert ho["impl"] == "g2t" and np.isfinite(ho["delta"]) and np.isfinite(ho["sigma"])
    assert rec["accepted"] == (ho["sigma"] > 0 and ho["delta"] > ho["sigma"])
    assert "_" in rec and len(rec["_"]["assign"]) == vs.n_ant


def test_evaluate_not_applicable():
    vs, geom, cands = _setup()
    scan = [c for c in so.geometry_candidates(geom) if c["kind"] == "scan"][0]
    r = pa.evaluate(vs, geom, [], so.geometry_candidates(geom), scan, np.ones(vs.n_rows), 0, 4, "time")
    assert not r["applicable"] and "scan" in r["reason"]
    # the refant below G1 at T_u (a weak antenna as refant)
    r = pa.evaluate(vs, geom, [], so.geometry_candidates(geom), cands[0], np.ones(vs.n_rows), 10, 4, "time")
    assert not r["applicable"] and "reference antenna" in r["reason"]
    # every antenna strong: nothing to test
    vs2, _ = heterogeneous(w_weak=1.0)
    g2 = so.geometry(vs2)
    c2 = [c for c in so.geometry_candidates(g2) if c["kind"] == "int" and c["n_int"] == 2][0]
    r = pa.evaluate(vs2, g2, [], so.geometry_candidates(g2), c2, np.ones(vs2.n_rows), 0, 4, "time")
    assert r["applicable"] and r["heldout"] is None and not r["accepted"]


# ----------------------------------------------------------------------------- the spw-halves test

def test_spw_halves_groups():
    vs, _ = heterogeneous(n_spw=4)
    vs = dataclasses.replace(vs, spw_freq_hz={0: 230e9, 1: 245e9, 2: 232e9, 3: 247e9})
    A, groups = pa.spw_halves(vs)
    assert groups["0"] == {"A": [0, 1], "B": [2, 3]}   # by frequency: 0 (230), 2 (232), 1 (245), 3 (247)
    assert np.array_equal(A, np.isin(vs.spw, [0, 1]))
    one, _ = heterogeneous(n_spw=1)
    assert pa.spw_halves(one) is None


def test_spw_heldout_identities_and_evaluate():
    vs, geom, cands = _setup(n_spw=2)
    s_rows = np.ones(vs.n_rows)
    st = pa.spw_heldout(vs, geom, cands, s_rows, 0, 4)
    u = np.ones(vs.n_ant, np.int64)
    g = pa.global_delta(st["banks"], st["corr"], u, u, vs.n_ant)
    assert g["dC"] == 0.0
    a_pa = np.array([1] * 8 + [3] * 4, np.int64)
    g1 = pa.global_delta(st["banks"], st["corr"], a_pa, u, vs.n_ant)
    assert np.isfinite(g1["dC"]) and np.isfinite(g1["sigma_jk"]) and g1["n_jackknife"] == vs.n_ant
    st_inf = pa.spw_heldout(vs, geom, cands, s_rows, 0, 4, ztrain_inf=True)
    assert st_inf is not None
    rec = pa.evaluate(vs, geom, [], so.geometry_candidates(geom), cands[0], s_rows, 0, 4, "band")
    assert rec["applicable"] and rec["heldout"]["impl"] == "spw_train"
    assert rec["accepted"] == (rec["heldout"]["sigma"] > 0 and rec["heldout"]["delta"] > rec["heldout"]["sigma"])


def _toy_banks(two_states_ok=True):
    """Two splits of three held rows each over antennas 0-2: states 0 (none), 1 (T_u), 2 (longer)."""
    banks = []
    for k in range(2):
        a1 = np.array([0, 0, 1])
        a2 = np.array([1, 2, 2])
        y = np.array([1.0, 0.8, 0.6]) * (1.0 + 0.1 * k) + 0j
        th = np.zeros((3, 3))
        ok = np.ones((3, 3), bool)
        ok[0] = False
        if not two_states_ok:
            ok[2, 1] = False            # state 2's solution does not reach the second row's first end
        banks.append({"a1": a1, "a2": a2, "y": y, "P": np.ones(3), "s": np.ones(3), "th1": th, "th2": th,
                      "ok1": ok, "ok2": ok})
    cf = np.array([[1.0, 1.10, 1.02], [1.0, 1.08, 1.01], [1.0, 1.06, 1.03]])
    return banks, [cf, cf]


def test_global_delta_two_sided_corrects_the_base():
    # Antenna 0 moves from T_u (state 1) to the longer candidate (state 2).
    banks, corr = _toy_banks()
    s_base = np.array([1, 1, 1])
    s_new = np.array([2, 1, 1])
    one = pa.global_delta(banks, corr, s_new, s_base, 3)
    two = pa.global_delta(banks, corr, s_new, s_base, 3, correction="two_sided")
    assert one["correction"] == "one_sided" and two["correction"] == "two_sided"
    # rows 0 (0-1) and 1 (0-2) have antenna 0 changed; row 2 (1-2) is unchanged and cancels
    y = np.concatenate([b["y"].real for b in banks])
    yy = np.array([y[0], y[1], y[3], y[4]])
    exp_one = float(np.sum(yy * (1.02 - 1.0))) / 6.0
    exp_two = float(np.sum(yy * (1.02 - 1.10))) / 6.0
    assert one["dC"] == pytest.approx(exp_one, abs=1e-12)
    assert two["dC"] == pytest.approx(exp_two, abs=1e-12)
    assert two["dC"] < one["dC"]                      # the one-sided form favours the new table


def test_global_delta_forms_agree_on_a_zero_base_and_gate_by_row():
    banks, corr = _toy_banks()
    s0 = np.array([0, 0, 0])
    s_new = np.array([2, 1, 0])
    one = pa.global_delta(banks, corr, s_new, s0, 3)
    two = pa.global_delta(banks, corr, s_new, s0, 3, correction="two_sided")
    assert two["dC"] == pytest.approx(one["dC"], abs=1e-12)     # base state 0 has factor 1: the forms coincide
    assert two["sigma_jk"] == pytest.approx(one["sigma_jk"], abs=1e-12)
    # a state whose solution does not reach a row end gives that end no factor in the two-sided form only
    banks_g, corr_g = _toy_banks(two_states_ok=False)
    one_g = pa.global_delta(banks_g, corr_g, s_new, s0, 3)
    two_g = pa.global_delta(banks_g, corr_g, s_new, s0, 3, correction="two_sided")
    assert one_g["dC"] == pytest.approx(one["dC"], abs=1e-12)  # the one-sided form ignores the flags (as before)
    assert two_g["dC"] < one_g["dC"]
    with pytest.raises(ValueError):
        pa.global_delta(banks, corr, s_new, s0, 3, correction="both")
    no_ok = [{k: v for k, v in b.items() if k not in ("ok1", "ok2")} for b in banks]
    assert pa.global_delta(no_ok, corr, s_new, s0, 3)["dC"] == pytest.approx(one["dC"])
    with pytest.raises(ValueError):
        pa.global_delta(no_ok, corr, s_new, s0, 3, correction="two_sided")


def test_evaluate_band_split_records_both_corrections():
    vs, geom, cands = _setup(n_spw=2)
    s_rows = np.ones(vs.n_rows)
    st = pa.spw_heldout(vs, geom, cands, s_rows, 0, 4)
    for b in st["banks"]:
        assert b["ok1"].shape == b["th1"].shape and not b["ok1"][0].any()
    recs = {c: pa.evaluate(vs, geom, [], so.geometry_candidates(geom), cands[0], s_rows, 0, 4, "band",
                           band_correction=c) for c in pa.BAND_CORRECTIONS}
    for c, rec in recs.items():
        ho = rec["heldout"]
        assert ho["correction"] == c
        assert ho["delta"] == ho[f"dC_{c}"] and ho["sigma"] == ho[f"sigma_{c}"]
        assert np.isfinite(ho["dC_one_sided"]) and np.isfinite(ho["dC_two_sided"])
    assert recs["one_sided"]["heldout"]["dC_two_sided"] == recs["two_sided"]["heldout"]["dC_two_sided"]
    with pytest.raises(ValueError):
        pa.evaluate(vs, geom, [], so.geometry_candidates(geom), cands[0], s_rows, 0, 4, "band",
                    band_correction="none")
    t = pa.evaluate(vs, geom, [], so.geometry_candidates(geom), cands[0], s_rows, 0, 4, "time")
    assert t["heldout"]["correction"] == "two_sided"


def test_accept_is_the_stage_rule():
    assert pa.accept(0.0021, 0.002)["accept"]
    assert not pa.accept(0.0019, 0.002)["accept"]
    assert pa.accept(0.0009, 0.0001)["accept"]           # no floor  (was 0.001)
    assert pa.accept(0.00026, 0.00010)["accept"]         # Observational example
    assert not pa.accept(0.0, 0.0)["accept"]             # identical to the uniform table: undecidable
    d = pa.accept(0.01, float("nan"))
    assert not d["accept"] and d["undecidable"]


# ----------------------------------------------------------------------------- the reference chain of a stage with per-antenna intervals

def test_per_antenna_reference_resolve():
    vs, geom, cands = _setup()
    s_rows = np.ones(vs.n_rows)
    split = so.make_splits(vs, geom, "time")[0]
    base = np.zeros(vs.n_rows)
    # every antenna on the same strong candidate: the per-antenna re-solve equals the uniform one on every row
    c = cands[2]
    d_u, ok = so._train_solution(vs, geom, c, "all", split, base, s_rows, 0, 4)
    d_pa = so._train_solution_per_antenna(vs, geom, [c] * vs.n_ant, "all", split, base, s_rows, 0, 4)
    np.testing.assert_allclose(d_pa, d_u, atol=1e-12)
    # an antenna with no interval keeps its end uncorrected
    asg = [c] * vs.n_ant
    asg[5] = None
    d5 = so._train_solution_per_antenna(vs, geom, asg, "all", split, base, s_rows, 0, 4)
    other = (vs.a1 != 5) & (vs.a2 != 5)
    # between two corrected antennas; the weak ones have no solution, and on their baselines the common phase stays,
    # which is that of the antennas with an interval
    both = other & (vs.a1 < 8) & (vs.a2 < 8)
    np.testing.assert_allclose(np.exp(1j * d5[both]), np.exp(1j * d_pa[both]), atol=1e-12)
    assert np.all(d5[(vs.a1 >= 8) & (vs.a2 >= 8)] == 0)
    with5 = ~other & ok
    assert np.max(np.abs(d5[with5] - d_pa[with5])) > 1e-3
    # the chain uses it for a per-antenna stage
    st = so.StageSolve(2, c, vs, s_rows, 0.0, combine_spw="all", per_antenna=asg)
    b = so.reference_bases([st], geom, [split], "all", 0, 4)[0]
    np.testing.assert_allclose(b, d5)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_reference_follows_the_pad_across_observations(monkeypatch, order):
    from itertools import combinations
    from ajisai import core, mlphase, ms_utils
    names = list("XXABCDE")
    pads = ["P", "Q"] + list("ABCDE")
    xyz = np.zeros((7, 3))
    xyz[list(order), 0] = [60., 10.]
    stations = [pads[i] for i in order] + pads[2:]
    rows = [(o, t + o * 12, a, b) for o in range(2) for t in range(6)
            for a, b in combinations([order[o], 2, 3, 4, 5, 6], 2)]
    obs, time, a1, a2 = np.array(rows).T
    flags = (a1 == order[0]) & (time % 2 == 0)
    counts = ms_utils.flag_counts_by_id(7, a1, a2, flags)
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "get_antenna_rows", lambda vis: (names, stations, xyz))
    monkeypatch.setattr(core, "get_antenna_ids_with_rows", lambda vis: set(a1) | set(a2))
    monkeypatch.setattr(core, "get_antenna_flag_counts", lambda vis, field=None: counts)
    info = core.select_refant("input.ms")
    assert info["refant_id"] == order[1] and stations[info["refant_id"]] == "Q"
    assert info["center_xyz"] == (10., 0., 0.)
    assert [info["antenna_flag_frac"][i] for i in order] == [.5, 0.]
    manual = core.select_refant("input.ms", strategy="manual", manual="X")
    assert manual["refant_id"] == order[1] and "hybrid" in manual["reason"]
    assert core.select_refant("input.ms", strategy="manual", manual=0)["refant_id"] == 0
    power = np.where(a1 < 2, np.array([1.18, 9.483])[obs] ** 2 / 5., 16.)
    halves = np.stack([power / 2] * 2)
    vs = so.VisSummary(time.astype(float), obs, obs, np.zeros_like(obs), a1, a2, power.astype(complex),
                       power, names, y_half=halves.astype(complex), P_half=halves)
    aj = object.__new__(core.AJISAI)
    aj._derived = {"refant": "X", "refant_id": info["refant_id"]}
    ref = aj._refant_index(vs)
    geom = so.geometry(vs)
    cand = {"kind": "int", "n_int": 1, "T_s": 1., "label": "short", "gaincal_solint": "int"}
    s = np.ones(len(rows))
    def trial(i):
        return pa.evaluate(vs, geom, [], [cand], cand, s, i, 4, "time")
    rec = trial(ref)
    assert rec["refant_snr_median"] == pytest.approx(9.483)
    assert rec["applicable"] and rec["assignment_reasons_by_id"][ref] == "refant"
    weak = trial(order[0])
    assert weak["refant_snr_median"] == pytest.approx(1.18)
    assert "below G1" in weak["reason"] and not weak["applicable"]
    g1 = so._candidate_g1(vs, geom, cand, "all", s)
    assert g1["failing_antenna_ids"] == [order[0]]
    assert g1["antenna_snr_median_by_id"][ref] == pytest.approx(9.483)
    assert g1["antenna_snr_median"]["X"] == [1.18, 9.483][order[1]]
    sol = mlphase.solve_candidate(vs, geom, cand, "all", s, ref, 4)
    record = mlphase.solution_record(sol, names)
    assert record["counts_by_id"][order[0]]["n_fail_g1"] == 6
    assert record["counts_by_id"][ref]["n_fail_g1"] == 0
    changes = record["refant_fallbacks"][0]["units"]
    assert len(changes) == 6
    assert all(x["observation"] == 0 and x["refant_id"] == order[0] and "baselines" in x["reason"]
               for x in changes)
    assert rec["refant_fallbacks"][0]["units"][0]["refant_id"] >= 2
    monkeypatch.setattr(core, "get_antenna_ids_with_rows", lambda vis: set(range(7)) - {order[1]})
    assert core.select_refant("input.ms", strategy="manual", manual="X")["refant_id"] == order[0]
    monkeypatch.setattr(core, "get_antenna_ids_with_rows", lambda vis: set(range(2, 7)))
    with pytest.raises(ValueError, match="no row"):
        core.select_refant("input.ms", strategy="manual", manual="X")


def test_duplicate_assignments_keep_the_unrounded_values(monkeypatch):
    vs, geom, cands = _setup()
    vs.antenna_names[1:3] = ["X", "X"]
    values = [np.array([0., 4., 8., 5., np.nan, 4.] + [8.] * 6),
              np.array([0., 6., 9., 6., np.inf, 4.99999] + [8.] * 6)]
    it = iter(values)
    monkeypatch.setattr(pa, "antenna_fisher_w", lambda *args: next(it))
    rec = pa.evaluate(vs, geom, [], cands[:2], cands[0], np.ones(vs.n_rows), 0, 4, "time")
    short, long = rec["candidates"]
    assert rec["assignment_by_id"][:6] == [short, long, short, short, None, None]
    assert rec["assignment_reasons_by_id"][0] == "refant"
    assert all("previous stage" in r for r in rec["assignment_reasons_by_id"][4:6])
    assert rec["assignment"]["X"] == short and rec["fisher_w"][short]["X"] == 8.
    assert rec["fisher_w_by_id"][long][1:6] == [6., 9., 6., None, 4.99999]


def test_unique_names_keep_assignment_and_display_keys(monkeypatch):
    vs, geom, cands = _setup()
    values = np.array([0., 4., 8., 5., np.nan] + [7.] * 7)
    monkeypatch.setattr(pa, "antenna_fisher_w", lambda *args: values)
    rec = pa.evaluate(vs, geom, [], cands[:1], cands[0], np.ones(vs.n_rows), 0, 4, "time")
    label = cands[0]["label"]
    assert rec["_"]["assign"] == [0, None, 0, 0, None] + [0] * 7
    assert rec["assignment"] == {n: None if i in (1, 4) else label for i, n in enumerate(vs.antenna_names)}
    assert rec["fisher_w"][label] == dict(zip(vs.antenna_names, [0., 4., 8., 5., None] + [7.] * 7))
    assert rec["n_previous_stage"] == 2 and rec["n_longer"] == 0
