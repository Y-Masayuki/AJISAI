"""Rules of the held-out test at its edges: baselines with one solved end, solutions below the range of the loss table,
the limits of the phase solver, the spw alternatives of a stage, and the short-baseline flux test (G3)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ajisai import ampstage as am
from ajisai import mlphase as ml
from ajisai import perant as pa
from ajisai import solint as so
from tests import solint_sim as sim


INT = {"kind": "int", "n_int": 1, "label": "int", "gaincal_solint": "int", "T_s": 1.0}


def _wrap(x):
    return np.angle(np.exp(1j * np.asarray(x)))


def _summary(times, n_ant=6, P=1.0, obs=None, scan=None):
    a, b = np.triu_indices(n_ant, 1)
    nt, nb = len(times), a.size
    t = np.repeat(np.asarray(times, float), nb)
    z = np.zeros(t.size, int)
    o = z if obs is None else np.repeat(obs, nb)
    sc = z if scan is None else np.repeat(scan, nb)
    P = np.full(t.size, float(P))
    y = P.astype(complex)
    return so.VisSummary(time=t, obs=o, scan=sc, spw=z, a1=np.tile(a, nt), a2=np.tile(b, nt), y=y, P=P,
                         antenna_names=[f"A{k}" for k in range(n_ant)], y_half=np.stack([y, y]) / 2,
                         P_half=np.stack([P, P]) / 2, interval=np.full(t.size, 1.0))


# ------------------------------------------------------------------------------------------- one solved end of a baseline

def test_a_baseline_with_one_solved_end_takes_that_end():
    vs = _summary([0.0, 1.0, 2.0])
    units = so.solution_units(vs, so.geometry(vs), INT, True)
    rng = np.random.default_rng(3)
    ph = rng.uniform(-1, 1, (3, 6))
    good = np.ones((3, 6), bool)
    good[:, 2] = False
    good[1, 4] = good[1, 5] = False
    for interp in ("linear", "nearest"):
        d, ok = so.apply_units(vs, units, ph, good, interp)
        u = units.of_row
        e1, e2 = good[u, vs.a1], good[u, vs.a2]
        want = np.where(e1, ph[u, vs.a1], 0.0) - np.where(e2, ph[u, vs.a2], 0.0)
        assert np.allclose(_wrap(d - want), 0.0, atol=1e-12)
        assert np.array_equal(ok, e1 | e2) and not np.any(d[~(e1 | e2)])


def test_the_thermal_loss_counts_the_solved_ends_only():
    vs = _summary([0.0])
    units = so.solution_units(vs, so.geometry(vs), INT, True)
    snr = np.array([[4.0, 6.0, 1.0, 8.0, 10.0, 1.0]])
    gate = snr >= 3.0
    L = np.where(gate[0], so.phase_loss(snr[0]), 0.0)
    for rows in (np.ones(vs.n_rows, bool), (vs.a1 == 0) & (vs.a2 == 2), (vs.a1 == 2) & (vs.a2 == 5)):
        assert so.thermal_rows(vs, units, snr, gate, rows) == pytest.approx(
            np.mean(0.5 * (L[vs.a1] + L[vs.a2])[rows]), rel=1e-12)
    assert so.thermal_rows(vs, units, snr, gate, (vs.a1 == 0) & (vs.a2 == 2)) > 0


# ------------------------------------------------------------------------------- solutions below the range of the loss table

def _weak_half(fraction):
    """Two spws; one band half of spw 0 holds only ``fraction`` of the information of the spw."""
    vs, _ = sim.simulate(n_ant=12, n_scans=2, n_int=1, n_spw=2, it=6.0, interval=True, halves=True, tau0=None, r=3.5,
                         seed=8)
    vs.spw_freq_hz = {0: 225e9, 1: 227e9}
    vs.spw_bandwidth_hz = {0: 2e9, 1: 2e9}
    s = np.sqrt(2 * np.where(vs.spw[None, :] == 0, np.array([[fraction], [1 - fraction]]), 0.5))
    vs.y_half = vs.P_half * s ** 2 + (vs.y_half - vs.P_half) * s
    vs.P_half = vs.P_half * s ** 2
    vs.y = vs.y_half.sum(0)
    vs.S = vs.y.copy()
    return vs


@pytest.mark.parametrize("fraction", [0.01, 1.0 / 2048])
def test_a_candidate_whose_loss_is_extrapolated_is_not_chosen(fraction):
    vs = _weak_half(fraction)
    geom = so.geometry(vs)
    r1 = so.evaluate_stage(1, vs, [], geom, combine_spw="spw", spw_fallback=True, refant=0)
    assert r1["decision"] == "skip" and "cannot be scored" in r1["reason"]
    with so.loss_table(ml.ml_loss):
        r2 = so.evaluate_stage(2, vs, [], geom, combine_spw="all", refant=0, spw_modes=("bb", "spw"), h3="walk_ab",
                               spw_fallback=True)
    assert r2["chosen_combine_spw"] != "spw"
    alt = (r2.get("spw_mode") or {}).get("alternatives", {}).get("spw")
    assert alt is None or not alt["scored"]


def _one_unsolved_antenna(first_half):
    """12 antennas, one solution per EB at SNR 5.1. The last antenna has three baselines, fewer than ``minblperant``:
    it is never solved. ``first_half`` of its information lies in the first band half."""
    vs, _ = sim.simulate(n_ant=12, n_scans=2, n_spw=1, n_int=1, tau0=None, halves=True, interval=True)
    phase = np.linspace(-0.8, 0.8, 12)
    last = vs.a2 == 11
    vs.P = np.where(last, np.where(vs.a1 < 3, 5.1 ** 2 / 6, 0.0), 5.1 ** 2 / 20)
    share = np.where(last, first_half, 0.5)
    vs.P_half = np.array([vs.P * share, vs.P * (1 - share)])
    turn = np.exp(1j * (phase[vs.a1] - phase[vs.a2]))
    vs.y, vs.y_half = vs.P * turn, vs.P_half * turn
    vs.S = vs.y.copy()
    return vs


def test_an_antenna_without_a_solution_has_no_part_in_the_loss_correction():
    vs = _one_unsolved_antenna(1.0 / 2048)
    geom, one = so.geometry(vs), np.ones(vs.n_rows)
    r = so.evaluate_stage(1, vs, [], geom, refant=0)
    g2 = r["_"]["chosen"]["g2"]
    assert r["decision"] == "apply" and "held_extrapolated" not in g2
    # the per-antenna test of the same solutions agrees
    splits = so.make_splits(vs, geom, "band")
    pair = pa.G2Pair(vs, geom, splits, [np.zeros(vs.n_rows)] * 2, one, [r["_"]["chosen"]], 0, 4, loss=so.phase_loss)
    loss = pair.loss(np.zeros(vs.n_ant, int), "antenna", "B")
    assert "held_extrapolated" not in loss
    # the loss is that of the solved ends alone, on the full data and on the training halves
    unit = so.solution_units(vs, geom, r["_"]["chosen"], "spw")
    full = np.where(np.arange(12) < 11, so.phase_loss(so.unit_snr(vs, unit, one)[0]), 0.0)
    half = [np.where(np.arange(12) < 11, so.phase_loss(so.unit_snr(vs, unit, one, P=p)[0]), 0.0) for p in vs.P_half]
    # Each training loss occurs on the opposite (held) half.
    held = sum(np.dot(p, (v[vs.a1] + v[vs.a2]) / 2)
               for p, v in zip(vs.P_half[::-1], half)) / vs.P.sum()
    for x in (g2, loss):
        assert x["thermal_full"] == pytest.approx(np.average((full[vs.a1] + full[vs.a2]) / 2, weights=vs.P), abs=1e-12)
        assert x["thermal_held"] == pytest.approx(held, abs=1e-12)
    # with minblperant=3 the last antenna is solved, and its extrapolated loss counts
    assert not so.scorable_loss(so.loss_correction(vs, geom, r["_"]["chosen"], splits, one, "spw", None, 3))


@pytest.mark.parametrize("first_half", [1.0 / 2048, 1.0 / 8])
def test_an_unsolved_antenna_does_not_hide_a_harmful_stage(first_half):
    """A stage 2 whose two band halves have opposite antenna phases lowers the held-out coherence."""
    vs = _one_unsolved_antenna(first_half)
    vs.P, vs.P_half = 2 * vs.P, 2 * vs.P_half
    phase = 0.5 * np.random.default_rng(1).normal(size=12)
    turn = np.exp(1j * (phase[vs.a1] - phase[vs.a2]))
    vs.y_half = vs.P_half * np.array([turn, 1 / turn])
    vs.y = vs.y_half.sum(0)
    vs.S = vs.y.copy()
    r = so.evaluate_stage(2, vs, [], so.geometry(vs), refant=0)
    assert r["_"]["chosen"]["g2"]["dV_raw"] > 0 and r["decision"] != "apply"


def test_solved_ends_are_those_of_the_solver():
    vs, _ = sim.simulate(n_ant=9, n_scans=3, n_spw=1, n_int=4, tau0=None)
    rng = np.random.default_rng(3)
    geom, every = so.geometry(vs), np.ones(vs.n_rows, bool)
    P = np.where(rng.random(vs.n_rows) < 0.45, 0.0, vs.P)
    n = 0
    for cand in so.geometry_candidates(geom):
        units = so.solution_units(vs, geom, cand, "all")
        for rows in (every, geom.k_in_scan % 2 == 0):
            ends = so.solved_ends(vs, units, P, rows, 4, batch=3)
            assert np.array_equal(ends, so._solve_units(vs, units, P * np.exp(1j * vs.a1), P, rows, 0, 4)[1])
            n += (~ends).sum()
    assert n > 0


def test_a_resolve_that_cannot_be_scored_is_not_applied():
    vs, _ = sim.simulate(n_ant=12, n_spw=1, n_int=1, n_scans=2, it=6.0, halves=True, interval=True, r=3.5, tau0=None,
                         seed=8)
    cand = next(c for c in so.geometry_candidates(so.geometry(vs)) if c["kind"] == "eb")
    turn = np.exp(-0.05j * (vs.a1 - vs.a2))
    for scale, scored in ((1.0, True), (1.0 / 32, False)):
        f = np.array([scale, 1.0])[:, None]
        yh, Ph = vs.y_half * f * turn, vs.P_half * f ** 2
        new = dataclasses.replace(vs, y_half=yh, P_half=Ph, y=yh.sum(0), P=Ph.sum(0))
        for old, later in ((vs, new), (new, vs)):
            r = so.model_resolve_compare(old, later, cand, "spw", refant=0)
            assert ("cannot be scored" in r["acceptance"]["reason"]) == (not scored)
            if not scored:
                assert r["decision"] == "keep" and not r["acceptance"]["accept"]


def test_the_extrapolated_part_of_the_loss():
    assert not np.any(so.extrapolated_loss(np.array([2.0, 5.0, 100.0])))
    x = so.extrapolated_loss(np.array([0.0, 1.0, 1.9]))
    assert x[0] == 0.0 and x[1] == pytest.approx(so.phase_loss(1.0) - so.phase_loss(2.0)) and 0 < x[2] < x[1]
    assert so.scorable_loss({"corr": 0.1}) and so.scorable_loss({"corr": 0.1, "held_extrapolated": 5e-4})
    assert not so.scorable_loss({"corr": 0.1, "held_extrapolated": 2e-3})
    # equal halves: nothing is extrapolated and the record has no such key
    vs = _weak_half(0.5)
    r = so.evaluate_stage(1, vs, [], so.geometry(vs), combine_spw="spw", spw_fallback=True, refant=0)
    assert r["decision"] == "apply" and "cannot be scored" not in r["reason"]


# ----------------------------------------------------------------------------------------------------- the phase solver

def _matrix(i, j, P, y, n):
    q, z = np.zeros((1, n, n)), np.zeros((1, n, n), complex)
    q[:, i, j] = q[:, j, i] = P
    z[:, i, j], z[:, j, i] = y, np.conj(y)
    return z, q


def test_a_solution_that_reaches_the_iteration_limit_is_used_as_it_is():
    n = 12                                      # two groups of antennas, weak baselines between them
    i, j = np.triu_indices(n, 1)
    true = np.r_[np.zeros(6), np.full(6, 2.0)]
    P = np.where(true[i] == true[j], 50000.0, 100.0)
    z, q = _matrix(i, j, P, P * np.exp(1j * (true[i] - true[j])), n)
    ph, valid = so.solve_phases(z, q, 0)
    assert valid.all()
    np.testing.assert_array_equal(ph, so.solve_phases(z, q, 0, n_iter=200)[0])
    error = np.max(np.abs(_wrap(ph[0] - true)))
    assert 0.1 < error < 2.0 and np.max(np.abs(_wrap(so.solve_phases(z, q, 0, n_iter=20000)[0][0] - true))) < 1e-6


def test_the_minimum_number_of_baselines_is_applied_until_the_antennas_stay():
    n, edges = 12, list(zip(*np.triu_indices(5, 1)))      # five antennas and a tail that falls off one by one
    for k in range(5, n):
        edges.extend((h, k) for h in range(3 if k == 5 else 2))
        if k > 5:
            edges.append((k - 1, k))
    i, j = np.array(edges).T
    z, q = _matrix(i, j, 1.0, np.ones(i.size), n)
    _, valid = so.solve_phases(z, q, 0, minblperant=4)
    assert np.flatnonzero(valid[0]).tolist() == [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------------------------------- the spw alternatives

def _per_spw_phases(n_ant=16, a=0.45, b=0.2, r=20.0, seed=30, common=0.27):
    """Four spws in two basebands whose phases differ by baseband (``a``) and by spw (``b``), reversed in scan 2."""
    vs, _ = sim.simulate(n_ant=n_ant, n_scans=2, n_int=6, n_spw=4, it=6.0, interval=True, halves=True, tau0=None, r=r,
                         seed=seed)
    vs.spw_baseband = {0: 1, 1: 1, 2: 2, 3: 2}
    vs.spw_freq_hz = {s: 225e9 + s * 1e9 for s in range(4)}
    vs.spw_bandwidth_hz = {s: 2e9 for s in range(4)}
    rng = np.random.default_rng(seed)
    q, p = rng.choice([-1, 1], size=n_ant) * a, rng.choice([-1, 1], size=n_ant) * b
    c = rng.normal(size=n_ant) * common
    phi = np.stack([q + p, q - p, -q + p, -q - p]) + c
    rot = np.exp(1j * (phi[vs.spw, vs.a1] - phi[vs.spw, vs.a2]) * np.where(vs.scan == 1, 1, -1))
    vs.y, vs.y_half = vs.y * rot, vs.y_half * rot
    vs.S = vs.y.copy()
    return vs


def _stage2(vs, order):
    with so.loss_table(ml.ml_loss):
        return so.evaluate_stage(2, vs, [], so.geometry(vs), combine_spw="all", refant=0, spw_modes=order, h3="walk_ab",
                                 spw_fallback=True)


def test_the_spw_alternatives_are_compared_with_one_base_in_any_order():
    vs = _per_spw_phases()
    r1, r2 = _stage2(vs, ("bb", "spw")), _stage2(vs, ("spw", "bb"))
    assert r1["chosen_combine_spw"] == r2["chosen_combine_spw"] == "spw"
    a1, a2 = r1["spw_mode"]["alternatives"], r2["spw_mode"]["alternatives"]
    for mode in ("bb", "spw"):
        assert a1[mode]["delta_corr"] == a2[mode]["delta_corr"] > 0
    assert a1["spw"]["delta_corr"] > a1["bb"]["delta_corr"]
    for r in (r1, r2):                                  # the record is that of the mode chosen
        c = r["_"]["chosen"]
        g1 = so._candidate_g1(vs, so.geometry(vs), c, "spw", r["_"]["s_rows"])
        assert c["g1"]["snr_median"] == g1["snr_median"] and g1["pass"]
        assert c["g2"]["V_held"] == pytest.approx(-np.log(c["g2"]["C_held"]), abs=1e-12)
        assert c["g2"]["C_held"] == a1["spw"]["C_held"]


def test_an_spw_alternative_that_fails_g1_is_not_chosen():
    vs, _ = sim.simulate(n_ant=24, n_scans=2, n_int=6, n_spw=5, it=6.0, interval=True, halves=True, tau0=None, r=4.0,
                         seed=3)
    vs.spw_freq_hz = {s: 225e9 + s * 1e9 for s in range(5)}
    vs.spw_bandwidth_hz = {0: 2e9, 1: 2e9, 2: 125e6, 3: 125e6, 4: 125e6}
    rng = np.random.default_rng(52)
    p, atm = rng.choice([-1, 1], size=vs.n_ant) * 0.55, rng.normal(size=vs.n_ant) * 0.65
    d = ((p[vs.a1] - p[vs.a2]) * np.where(vs.spw == 0, 1, -1) + (atm[vs.a1] - atm[vs.a2])) * np.where(vs.scan == 1, 1, -1)
    s = np.where(vs.spw <= 1, 1.0, 0.25)                 # three spws with 1/16 of the information
    vs.y_half = vs.P_half * s * s * np.exp(1j * d) + (vs.y_half - vs.P_half) * s
    vs.field = vs.scan % 2
    vs.y, vs.P, vs.P_half = vs.y_half.sum(0), vs.P * s * s, vs.P_half * s * s
    vs.S = vs.y.copy()
    geom = so.geometry(vs)
    r = _stage2(vs, ("spw",))
    alt = r["spw_mode"]["alternatives"]["spw"]
    assert not alt["scored"] and "G1 fails" in alt["reason"] and alt["g1_snr_median"] < so.G1_SNR_MIN
    c = r["_"]["chosen"]
    assert r["chosen_combine_spw"] == "all"
    g1 = so._candidate_g1(vs, geom, c, "all", r["_"]["s_rows"])
    assert c["g1"]["snr_median"] == g1["snr_median"] >= so.G1_SNR_MIN and all(f["pass"] for f in g1["per_field"].values())


# --------------------------------------------------------------------------------------- the short-baseline flux test (G3)

def _two_ebs(n_eb, gain):
    """``n_eb`` EBs of one scan; the first with antenna amplitudes ``gain``, the second with noise variance 25."""
    n = len(gain)
    times = [o * 86400.0 + dt for o in range(n_eb) for dt in range(0, 12 * (o + 1), 6)]
    obs = [o for o in range(n_eb) for _ in range(0, 12 * (o + 1), 6)]
    vs = _summary(times, n_ant=n, P=20000.0, obs=obs)
    vs.interval[:] = 6.0
    pos = np.array([[0, 0], [1, 0], [0, 2], [2, 4], [100, 0], [0, 200], [100, 300]], float)
    vs.uvdist_m = np.linalg.norm(pos[vs.a1] - pos[vs.a2], axis=1)
    vs.y = np.where(vs.obs == 0, vs.P * gain[vs.a1] * gain[vs.a2], vs.P).astype(complex)
    vs.y[(vs.obs == 0) & (vs.uvdist_m < 10)] = 20000.0
    vs.y_half = np.stack([vs.y, vs.y]) / 2
    return vs, np.where(vs.obs == 0, 1.0, 25.0)


def test_the_g3_limit_of_an_eb_does_not_depend_on_the_other_ebs():
    gain = np.r_[np.full(4, 1.045 ** -0.5), np.full(3, 1.045 ** (2 / 3))]
    out = []
    for n_eb in (1, 2):
        vs, s_rows = _two_ebs(n_eb, gain)
        geom = so.geometry(vs)
        sol = am.solve_amplitudes(vs, geom, am.eb_candidate(geom), "all", {0: 0.1, 1: 0.1}, s_rows)
        out.append(am.g3_stage(vs, sol, s_rows)["per_eb"]["0"])
    assert out[0]["exceeds"] and out[1]["exceeds"]
    assert out[0]["limit"] == out[1]["limit"] == pytest.approx(0.01)
    assert out[0]["relative_change"] == pytest.approx(out[1]["relative_change"], abs=1e-12)


def test_g3_fails_when_the_ratio_cannot_be_evaluated():
    c = so.g3_compare({0: {"ratio": 0.0, "sigma": 0.001}}, {0: {"ratio": 0.15, "sigma": 0.001}})[0]
    assert c["exceeds"] and c["evaluable"] is False
    ok = so.g3_compare({0: {"ratio": 1.0, "sigma": 0.001}}, {0: {"ratio": 1.001, "sigma": 0.001}})[0]
    assert not ok["exceeds"]


# ------------------------------------------------------------------------------- the mean of the applied amplitude corrections

def test_the_geometric_mean_of_the_applied_amplitude_corrections_is_one():
    """Two scans; antenna 0 has 1.10 in the first and no solution in the second."""
    vs = _summary([0, 1, 2, 3, 6, 7, 8, 9], scan=[0] * 4 + [1] * 4)
    units = so.solution_units(vs, so.geometry(vs), {"kind": "scan", "label": "scan", "T_s": 4.0}, True)
    a = np.ones((2, 6))
    a[0, 0] = 1.10
    good = np.ones(a.shape, bool)
    good[1, 0] = False
    W, rows = am.information_weights(vs, units), np.ones(vs.n_rows, bool)
    values, _, _ = am.normalise(a, good, W, units, on_rows=(vs, rows, vs.P))
    corr = 1.0 / am.row_amplitudes(vs, units, values, good)[0]
    assert np.exp(np.average(np.log(corr), weights=vs.P)) == pytest.approx(1.0, abs=1e-12)
    (m,) = am.correction_means(vs, units, values, good=good).values()
    assert m["geometric_mean_after"] == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------------------------------------- real data, complex model

def test_real_data_with_a_complex_model():
    one = np.ones((1, 1, 1))
    r = so.reduce_visibilities(one, 1j * one, np.zeros((1, 1, 1), bool), one)
    assert r["y"][0] == pytest.approx(-1j) and r["P"][0] == pytest.approx(1.0)
