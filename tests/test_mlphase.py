"""
The ML phase tables of the later stages (``ajisai.mlphase``).

Pins the ML loss table and its binding into the stage evaluation, the cross-validated SNR z_cv (null and signal),
the gate, matching rows to units in a gaincal skeleton, the written columns and their validation,
and the window walk of ``ajisai.solint``.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ajisai import mlphase as ml
from ajisai import solint as so
from tests.solint_sim import simulate


# ----------------------------------------------------------------------------- the ML loss table

def test_ml_loss_table_is_pinned():
    assert ml.ML_LOSS_SNR == (2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 20.0)
    assert ml.ML_LOSS_NEG_LN_C == (0.5917, 0.2829, 0.1524, 0.0709, 0.0425, 0.0212, 0.0101, 0.0025)
    assert ml.ZCV_MIN == 2.0 and ml.N_ITER == 200
    # the recorded limit is the one the phase solver uses
    import inspect
    assert inspect.signature(so.solve_phases).parameters["n_iter"].default == ml.N_ITER
    np.testing.assert_allclose(ml.ml_loss(np.array(ml.ML_LOSS_SNR)), ml.ML_LOSS_NEG_LN_C, rtol=1e-12)
    # thermal limit above SNR 20, extended first segment below 2, inf at 0
    assert ml.ml_loss(np.array([40.0]))[0] == pytest.approx(0.0025 / 4)
    assert ml.ml_loss(np.array([1.0]))[0] > ml.ML_LOSS_NEG_LN_C[0]
    assert np.isinf(ml.ml_loss(np.array([0.0]))[0])
    # At 43 antennas the ML loss is 0.70–0.92 times that of the CASA table.
    assert np.all(ml.ml_loss(np.array(ml.ML_LOSS_SNR)) < so.casa_loss(np.array(ml.ML_LOSS_SNR)))
    assert ml.loss_of("ml") is ml.ml_loss and ml.loss_of("casa") is None
    with pytest.raises(ValueError):
        ml.loss_of("gaincal")


def test_loss_table_binding_is_restored():
    x = np.array([3.0, 7.0])
    np.testing.assert_allclose(so.phase_loss(x), so.casa_loss(x))
    with so.loss_table(ml.ml_loss):
        np.testing.assert_allclose(so.phase_loss(x), ml.ml_loss(x))
        with so.loss_table(None):
            np.testing.assert_allclose(so.phase_loss(x), so.casa_loss(x))
        np.testing.assert_allclose(so.phase_loss(x), ml.ml_loss(x))
    np.testing.assert_allclose(so.phase_loss(x), so.casa_loss(x))
    with pytest.raises(RuntimeError):
        with so.loss_table(ml.ml_loss):
            raise RuntimeError("boom")
    np.testing.assert_allclose(so.phase_loss(x), so.casa_loss(x))


def test_stage_evaluation_uses_the_bound_loss():
    vs, _ = simulate(n_ant=12, n_scans=3, n_int=12, it=6.0, r=1.5, tau0=200.0, seed=4)
    geom = so.geometry(vs)
    c = [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == 4][0]   # passes G1
    s_rows = np.ones(vs.n_rows)
    splits = so.make_splits(vs, geom, "time")
    a = so.loss_correction(vs, geom, c, splits, s_rows, False)
    with so.loss_table(ml.ml_loss):
        b = so.loss_correction(vs, geom, c, splits, s_rows, False)
    assert b["thermal_full"] < a["thermal_full"] and b["thermal_held"] < a["thermal_held"]


# ----------------------------------------------------------------------------- z_cv and the gate

def _with_halves(vs, signal: bool, seed: int):
    """The summary with band halves of pure noise (signal=False) or the simulation's own halves."""
    if signal:
        return vs
    rng = np.random.default_rng(seed)
    yh = np.stack([np.sqrt(vs.P_half[h]) * (rng.standard_normal(vs.n_rows) + 1j * rng.standard_normal(vs.n_rows))
                   for h in (0, 1)])
    return dataclasses.replace(vs, y=yh[0] + yh[1], y_half=yh, S=yh[0] + yh[1])


def test_zcv_null_and_signal():
    vs, _ = simulate(n_ant=16, n_scans=3, n_int=12, it=6.0, r=2.0, tau0=None, halves=True, seed=7)
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == 2][0]
    units = so.solution_units(vs, geom, cand, False)
    rows = np.ones(vs.n_rows, bool)
    s_rows = np.ones(vs.n_rows)
    # For pure noise, z_cv has mean near zero and rarely exceeds the floor of 2.
    vn = _with_halves(vs, False, 11)
    z0, _ = ml.zcv(vn, units, vn.y_half, vn.P_half, rows, 0, 4, None, s_rows)
    v = z0[:, 1:][np.isfinite(z0[:, 1:])]
    assert abs(float(np.median(v))) < 0.2
    assert float(np.mean(v >= ml.ZCV_MIN)) < 0.08
    # With the correct model, z_cv tracks the predicted SNR sqrt(H), typically 0.83-1.0 times sqrt(H).
    z1, info = ml.zcv(vs, units, vs.y_half, vs.P_half, rows, 0, 4, None, s_rows)
    snr = so.unit_snr(vs, units, s_rows)
    ratio = np.median(z1[:, 1:] / snr[:, 1:])
    assert 0.75 < ratio < 1.1
    assert len(info["sols"]) == 2


def test_rescaled_training_zcv():
    den_all = np.array([[4.0, 0.0], [9.0, 1.0]])
    den_tr = np.array([[1.0, 1.0], [9.0, 0.0]])
    z = np.array([[1.0, 2.0], [3.0, 4.0]])
    out = ml.rescale_train_z(z, den_all, den_tr)
    assert out[0, 0] == 2.0 and out[1, 0] == 3.0
    assert np.isnan(out[0, 1]) and np.isnan(out[1, 1])


def test_gate_parts():
    valid = np.array([[True, True, True, False]])
    snr = np.array([[6.0, 4.9, 6.0, 6.0]])
    z = np.array([[2.0, 3.0, np.nan, 5.0]])
    g = ml.gate(valid, snr, z)
    assert g["good"].tolist() == [[True, False, False, False]]
    assert g["g1"].tolist() == [[True, False, True, True]]


def test_solve_candidate_needs_halves():
    vs, _ = simulate(n_ant=8, n_scans=2, n_int=8, it=6.0, r=3.0, halves=False, seed=1)
    geom = so.geometry(vs)
    cand = so.geometry_candidates(geom)[0]
    with pytest.raises(ValueError):
        ml.solve_candidate(vs, geom, cand, "spw", np.ones(vs.n_rows), 0, 4)


def test_solve_candidate_recovers_the_phases():
    vs, ph_true = simulate(n_ant=10, n_scans=2, n_int=8, it=6.0, r=6.0, tau0=300.0, halves=True, seed=5)
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == 2][0]
    sol = ml.solve_candidate(vs, geom, cand, "spw", np.ones(vs.n_rows), 0, 4)
    rec = ml.solution_record(sol, vs.antenna_names)
    assert rec["n_good"] > 0.9 * rec["n_valid"] and rec["n_iter"] == 200
    assert rec["snr_column"].startswith("z_cv")
    # each unit's solution against the mean true phase of its integrations (refant 0)
    t = np.unique(vs.time)
    ut = sol["units"].time
    for u in range(ut.size):
        sel = np.abs(t - ut[u]) <= 6.0
        want = np.angle(np.mean(np.exp(1j * (ph_true[sel] - ph_true[sel, :1])), axis=0))
        assert np.max(np.abs(ml.wrap(sol["ph"][u] - want))) < 0.35


# ----------------------------------------------------------------------------- the skeleton and its checks

def _skeleton(vs, units, n_ant, shift=None):
    """Rows of a gaincal table: one per unit and antenna at the unit time, label spw 0."""
    nu = units.time.size
    t = np.repeat(units.time, n_ant)
    if shift is not None:
        t = t + shift
    ant = np.tile(np.arange(n_ant), nu)
    return t, np.zeros(t.size, int), np.zeros(t.size, int), ant


def _sol(vs, geom):
    cand = [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == 2][0]
    return ml.solve_candidate(vs, geom, cand, "all", np.ones(vs.n_rows), 0, 4)


def test_table_columns_and_write_checks_roundtrip():
    vs, _ = simulate(n_ant=8, n_scans=2, n_int=8, it=6.0, r=3.0, halves=True, seed=2)
    geom = so.geometry(vs)
    sol = _sol(vs, geom)
    units = sol["units"]
    t, obs, spw, ant = _skeleton(vs, units, vs.n_ant)
    j, ok, dt = ml.match_rows(units, geom.int_time, t, obs, spw, ant, vs.n_ant)
    assert ok.all() and np.max(dt) == 0.0
    cols = ml.table_columns(j, ok, ant, sol["ph"], sol["good"], sol["valid"], sol["z"], (2, 1, t.size))
    assert cols["CPARAM"].shape == (2, 1, t.size)
    np.testing.assert_allclose(np.abs(cols["CPARAM"]), 1.0)
    s_ = cols["SNR"][0, 0][cols["solution"]]
    assert np.all(s_ != 0.0)
    np.testing.assert_allclose(cols["PARAMERR"][0, 0][cols["solution"]], 1.0 / np.maximum(s_, 1e-6))
    # CASA stores CPARAM as complex64: the read-back phases still agree within 1e-6 rad
    back = cols["CPARAM"].astype(np.complex64)
    chk = ml.write_checks(j, ok, ant, t, sol["ph"], sol["good"], sol["valid"], back, cols["FLAG"], vs, units,
                          geom.int_time, 0)
    assert chk["pass"], chk
    assert chk["unmatched_rows"] == 0 and chk["units_without_row"] == 0 and chk["roundtrip_max_rad"] < 1e-6
    # a flag that differs from the gate fails
    bad = cols["FLAG"].copy()
    k = int(np.flatnonzero(cols["solution"])[0])
    bad[:, :, k] = ~bad[:, :, k]
    assert not ml.write_checks(j, ok, ant, t, sol["ph"], sol["good"], sol["valid"], back, bad, vs, units,
                               geom.int_time, 0)["pass"]
    # a phase written wrong fails
    wrong = back.copy()
    wrong[:, :, k] *= np.exp(1j * 1e-3)
    assert not ml.write_checks(j, ok, ant, t, sol["ph"], sol["good"], sol["valid"], wrong, cols["FLAG"], vs,
                               units, geom.int_time, 0)["pass"]


def _two_observations():
    """The solution of two scans whose second scan is made a second observation, and its table rows."""
    vs, _ = simulate(n_ant=8, n_scans=2, n_int=8, it=6.0, r=3.0, halves=True, seed=2)
    geom = so.geometry(vs)
    sol = _sol(vs, geom)
    units = sol["units"]
    second = units.time > 0.5 * (units.time.min() + units.time.max())
    units = dataclasses.replace(units, obs=second.astype(units.obs.dtype))
    t = np.repeat(units.time, vs.n_ant)
    ant = np.tile(np.arange(vs.n_ant), units.time.size)
    return vs, sol, units, {0: 6.0, 1: 6.0}, t, np.repeat(units.obs, vs.n_ant), np.zeros(t.size, int), ant


def _checked(rows, units, vs, sol, int_time, t, obs, spw, ant, gaps):
    t, obs, spw, ant = t[rows], obs[rows], spw[rows], ant[rows]
    j, ok, _ = ml.match_rows(units, int_time, t, obs, spw, ant, vs.n_ant)
    cols = ml.table_columns(j, ok, ant, sol["ph"], sol["good"], sol["valid"], sol["z"], (1, 1, t.size))
    left = ml.units_of_missing_groups(units, j, ok)
    return left, ml.write_checks(j, ok, ant, t, sol["ph"], sol["good"], sol["valid"], cols["CPARAM"], cols["FLAG"],
                                 vs, units, int_time, 0, left=left if gaps else None)


def test_an_observation_without_rows_is_left_and_the_table_of_the_others_is_good():
    vs, sol, units, int_time, t, obs, spw, ant = _two_observations()
    rest = (units, vs, sol, int_time, t, obs, spw, ant)
    # every row there: nothing is left, and the record has no new key
    left, chk = _checked(np.ones(t.size, bool), *rest, gaps=True)
    assert not left.any() and chk["pass"] and "units_left" not in chk
    # the second observation has no row: its units are left, the others are checked as before
    left, chk = _checked(obs == 0, *rest, gaps=True)
    assert np.array_equal(left, units.obs == 1)
    assert chk["pass"] and chk["units_left"] == int((units.obs == 1).sum()), chk
    # a caller that would apply the table to every observation gets a failure
    _, chk = _checked(obs == 0, *rest, gaps=False)
    assert not chk["pass"] and chk["units_without_row"] > 0
    # one missing solution of an observation that has rows is a failure all the same
    one = np.ones(t.size, bool)
    one[np.flatnonzero((obs == 1) & sol["valid"][np.repeat(np.arange(units.time.size), vs.n_ant), ant])[0]] = False
    left, chk = _checked(one, *rest, gaps=True)
    assert not left.any() and not chk["pass"] and chk["solutions_without_row"] == 1
    # no row at all is not a table of left observations
    left, chk = _checked(np.zeros(t.size, bool), *rest, gaps=True)
    assert not left.any() and not chk["pass"]


def test_write_checks_catch_rows_outside_their_unit():
    vs, _ = simulate(n_ant=8, n_scans=2, n_int=8, it=6.0, r=3.0, halves=True, seed=2)
    geom = so.geometry(vs)
    sol = _sol(vs, geom)
    units = sol["units"]
    # solution times 7 s late (a unit model that disagrees with gaincal's): every row matches its unit (dt 0) but
    # lies outside the unit's coverage [first - it/2, last + it/2]
    late = dataclasses.replace(units, time=units.time + 7.0)
    t, obs, spw, ant = _skeleton(vs, late, vs.n_ant)
    j, ok, _ = ml.match_rows(late, geom.int_time, t, obs, spw, ant, vs.n_ant)
    assert ok.all()
    cols = ml.table_columns(j, ok, ant, sol["ph"], sol["good"], sol["valid"], sol["z"], (1, 1, t.size))
    chk = ml.write_checks(j, ok, ant, t, sol["ph"], sol["good"], sol["valid"], cols["CPARAM"], cols["FLAG"], vs,
                          late, geom.int_time, 0)
    assert not chk["pass"] and chk["rows_outside_unit_coverage"] == t.size
    assert chk["max_outside_coverage_s"] == pytest.approx(1.0)
    # a row far from every unit is unmatched and fails
    t1, obs, spw, ant = _skeleton(vs, units, vs.n_ant)
    t1[0] += 1000.0
    j1, ok1, _ = ml.match_rows(units, geom.int_time, t1, obs, spw, ant, vs.n_ant)
    assert int((~ok1).sum()) == 1
    # a missing row: a valid solution without its row fails
    t2, obs2, spw2, ant2 = _skeleton(vs, units, vs.n_ant)
    keep = ~((ant2 == 3) & (np.arange(t2.size) < vs.n_ant))
    j2, ok2, _ = ml.match_rows(units, geom.int_time, t2[keep], obs2[keep], spw2[keep], ant2[keep], vs.n_ant)
    cols2 = ml.table_columns(j2, ok2, ant2[keep], sol["ph"], sol["good"], sol["valid"], sol["z"],
                             (1, 1, int(keep.sum())))
    chk2 = ml.write_checks(j2, ok2, ant2[keep], t2[keep], sol["ph"], sol["good"], sol["valid"], cols2["CPARAM"],
                           cols2["FLAG"], vs, units, geom.int_time, 0)
    assert chk2["solutions_without_row"] == 1 and chk2["units_without_row"] == 0 and not chk2["pass"]


def test_match_rows_tells_same_time_units_apart_by_label_spw():
    # two spws observed in separate scans at the same times (a combined solve has one unit per scan): the rows of a
    # combined table carry their solution's spw as label, which picks the unit holding that spw
    vs, _ = simulate(n_ant=6, n_scans=1, n_int=4, it=6.0, r=3.0, n_spw=2, halves=True, seed=3)
    vs = dataclasses.replace(vs, scan=np.where(vs.spw == 1, 2, 1))
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == 2][0]
    units = so.solution_units(vs, geom, cand, "all")
    assert units.time.size == 4
    has = ml.unit_spws(vs, units)
    t = np.repeat(units.time, vs.n_ant)
    ant = np.tile(np.arange(vs.n_ant), units.time.size)
    label = np.repeat(np.argmax(has, axis=1), vs.n_ant)
    j, ok, _ = ml.match_rows(units, geom.int_time, t, np.zeros(t.size, int), label, ant, vs.n_ant,
                             spws_of_unit=has)
    assert ok.all() and np.array_equal(j, np.repeat(np.arange(units.time.size), vs.n_ant))
    j0, _, _ = ml.match_rows(units, geom.int_time, t, np.zeros(t.size, int), label, ant, vs.n_ant)
    assert np.unique(j0).size < units.time.size          # by time alone two units share their rows


def test_outside_coverage_and_keep_antennas():
    d = ml.outside_coverage([10.0, 0.0, 30.0, np.nan], [5.0, 5.0, 5.0, 5.0], [20.0, 20.0, 20.0, 20.0], 6.0)
    assert d[0] == 0.0 and d[1] == pytest.approx(2.0) and d[2] == pytest.approx(7.0) and np.isinf(d[3])
    flag = np.zeros((2, 1, 4), bool)
    out = ml.keep_antennas(flag, np.array([0, 1, 2, 3]), [1, 3])
    assert out[0, 0].tolist() == [True, False, True, False]
    assert not flag.any()


def test_casa_snr_summary_reads_the_applied_skeleton_solutions():
    # two tables of a stage with per-antenna intervals: the skeleton's SNR over the entries unflagged in the skeleton AND the written table
    snr_a = np.array([[[4.0, 6.0, 0.0, 8.0]]])          # (npol, nchan, nrow)
    sk_a = np.array([[[False, False, True, False]]])     # gaincal's own flag (no solution) on row 2
    fin_a = np.array([[[False, True, True, False]]])     # the ML gate flags row 1; row 2 has no solution
    snr_b = np.array([[[10.0, 3.0]]])
    sk_b = np.zeros((1, 1, 2), bool)
    fin_b = np.array([[[False, True]]])                  # Antenna 3 is kept in the other table
    parts = [(snr_a, sk_a, fin_a, np.array([0, 0, 1, 1]), np.array([0, 1, 2, 3])),
             (snr_b, sk_b, fin_b, np.array([1, 1]), np.array([1, 3]))]
    s = ml.casa_snr_summary(parts)
    assert s["n"] == 3 and s["median"] == pytest.approx(8.0)              # 4, 8, 10
    assert s["n_skeleton"] == 5 and s["median_skeleton"] == pytest.approx(6.0)   # 4, 6, 8, 10, 3
    assert s["per_observation"]["0"] == {"median": 4.0, "n": 1, "n_ant": 1}
    assert s["per_observation"]["1"]["median"] == pytest.approx(9.0) and s["per_observation"]["1"]["n_ant"] == 2
    one = ml.casa_snr_summary(parts[:1])
    assert one["n"] == 2 and one["median"] == pytest.approx(6.0)
    empty = ml.casa_snr_summary([(snr_b, sk_b, np.ones((1, 1, 2), bool), np.array([0, 0]), np.array([0, 1]))])
    assert empty["median"] is None and empty["n"] == 0 and empty["per_observation"]["0"]["median"] is None


# ----------------------------------------------------------------------------- The window walk

def _curve(imps, kinds=None):
    kinds = kinds or ["int"] * (len(imps) - 1) + ["scan"]
    return {k: {"index": k, "improvement_corr": v, "V_held": -v, "T_s": 6.0 * (k + 1), "kind": kinds[k]}
            for k, v in enumerate(imps)}


def test_walk_goes_up_while_rule_a_sits_at_the_edge():
    curve = _curve([0.010, 0.020, 0.030, 0.035, 0.032, 0.020])
    evaluated = []

    def entry(k):
        evaluated.append(k)
        return curve[k]
    wk = so.walk_ab(entry, [0, 1, 2], list(curve), list(curve), lambda k: curve[k]["T_s"],
                    lambda k: curve[k]["kind"])
    assert wk["path"] == [["up", 3], ["up", 4]]
    assert 5 not in evaluated                       # stopped when the added candidate was below the maximum
    # rule A = 3, rule B = one shorter than the held-out argmin (2); the longer is taken
    assert wk["rule_A"] == 3 and wk["rule_B"] == 2 and wk["pick"] == 3
    assert wk["extra_g2_evals"] == 2


def test_walk_goes_down_and_stops_at_the_shortest():
    curve = _curve([0.040, 0.030, 0.020, 0.010])
    wk = so.walk_ab(lambda k: curve[k], [2, 3], list(curve), list(curve), lambda k: curve[k]["T_s"],
                    lambda k: curve[k]["kind"])
    assert [p[1] for p in wk["path"]] == [1, 0]
    assert wk["rule_A"] == 0 and wk["pick"] == 0
    assert "no further candidate" in wk["stop_reason"]


def test_walk_rule_b_outside_the_ladder_takes_rule_a():
    curve = _curve([0.010, 0.030, 0.020])
    # candidate 0 is G1-passing but not scorable (a single integration under the even/odd split)
    wk = so.walk_ab(lambda k: curve[k], [1, 2], [1, 2], [0, 1, 2], lambda k: curve[k]["T_s"],
                    lambda k: curve[k]["kind"])
    assert wk["rule_B"] == 0 and wk["pick"] == 1 and "rule A taken" in wk["why"]


def test_evaluate_stage_with_the_walk():
    vs, _ = simulate(n_ant=12, n_scans=4, n_int=20, it=6.0, r=1.2, tau0=300.0, seed=3)
    geom = so.geometry(vs)
    chain = []
    for h3 in ("ajisai", "walk_ab"):
        with so.loss_table(ml.ml_loss):
            rec = so.evaluate_stage(2, vs, chain, geom, combine_spw=False, refant=0, h3=h3)
        assert rec["h3"]["rule"] == h3
        if h3 == "walk_ab":
            assert rec["chosen"] == rec["h3"]["pick"]
            assert rec["chosen"] in rec["h3"]["window"]
            assert set(rec["h3"]["window_start"]) <= set(rec["h3"]["window"])
    with pytest.raises(ValueError):
        so.evaluate_stage(2, vs, chain, geom, h3="longest")
    # stage 1 and the constants stage ignore the walk
    rec1 = so.evaluate_stage(1, vs, chain, geom, combine_spw=False, refant=0, h3="walk_ab")
    assert rec1["h3"]["rule"] is None


def test_display_available_skips_plotms_without_x(monkeypatch, tmp_path):
    """plotms hangs without an X display: AJISAI must see that before calling it, also when DISPLAY is
    set to a server that is gone (the forwarded localhost:10.0 of a closed ssh session)."""
    import socket
    import sys
    from ajisai import core
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    assert core._display_available() is False
    # a forwarded display whose port nobody listens on
    s = socket.socket(); s.bind(("127.0.0.1", 0)); free = s.getsockname()[1]; s.close()
    if free > 6000:
        monkeypatch.setenv("DISPLAY", "127.0.0.1:%d.0" % (free - 6000))
        assert core._display_available() is False
    # a forwarded display that answers
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1); port = srv.getsockname()[1]
    try:
        if port > 6000:
            monkeypatch.setenv("DISPLAY", "127.0.0.1:%d.0" % (port - 6000))
            assert core._display_available() is True
    finally:
        srv.close()
    monkeypatch.setenv("DISPLAY", "garbage")
    assert core._display_available() is False
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert core._display_available() is True


def test_interval_membership_after_restriction():
    ant = np.array([0, 1, 2])
    flag = np.array([[[False, True, True]], [[False, True, False]]])
    seen = set()
    with pytest.raises(ValueError, match="outside"):
        ml.check_membership(ant, flag, [0], 3, seen)
    f = ml.keep_antennas(flag, ant, [0, 1])
    got = ml.check_membership(ant, f, [0, 1], 3, seen)
    assert got["unflagged_by_id"] == [1, 0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        ml.check_membership(ant, ml.keep_antennas(flag, ant, [2]), [1, 2], 3, seen)
    assert ml.check_membership(ant, ml.keep_antennas(flag, ant, [2]), [2], 3, seen)["unflagged_outside"] == 0


@pytest.mark.parametrize("outcome", ["apply", "reject", "failed_extra", "bad_readback"])
def test_stage_reads_restricted_tables_and_preserves_uniform_on_failure(tmp_path, monkeypatch, outcome):
    from types import SimpleNamespace
    from ajisai import core, perant
    vs, _ = simulate(n_ant=8, n_scans=2, n_int=8, it=6., r=9., halves=True, seed=2)
    vs.antenna_names[:2] = ["X", "X"]
    geom = so.geometry(vs)
    cands = [next(c for c in so.geometry_candidates(geom) if c.get("n_int") == n and c["kind"] == "int")
             for n in (2, 4)]
    assign = [1, 0, None, 0, 0, 0, 0, 0]
    monkeypatch.setattr(perant, "evaluate", lambda *a, **kw: {
        "accepted": outcome != "reject", "reason": "test", "_": {"cands": cands, "assign": assign}})
    tables = {}
    first = str(tmp_path / "common.cal")

    class Table:
        def open(self, path, **kwargs):
            self.columns = tables[path]

        def getcol(self, col):
            return self.columns[col].copy()

        def putcol(self, col, values):
            self.columns[col] = values.copy()
            if outcome == "bad_readback" and col == "FLAG" and self.columns is tables[first] and values.any():
                self.columns[col][..., 0] = False

        def close(self):
            pass

    def skeleton(path, cand, minsnr):
        if outcome == "failed_extra" and str(path) != first:
            return 0, False
        u = so.solution_units(vs, geom, cand, "all")
        t, obs, spw, ant = _skeleton(vs, u, vs.n_ant)
        shape = (1, 1, len(ant))
        tables[str(path)] = {"TIME": t, "OBSERVATION_ID": obs, "SPECTRAL_WINDOW_ID": spw, "ANTENNA1": ant,
                             "FLAG": np.zeros(shape, bool), "CPARAM": np.ones(shape, complex), "SNR": np.ones(shape)}
        return len(ant), True

    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=Table))
    aj = object.__new__(core.AJISAI)
    aj.cfg = SimpleNamespace(gaincal=core.GainCalConfig())
    aj._derived = {"refant_id": 1, "refant": "X"}
    aj._sc = {"geom": geom, "chain": []}
    rec = {"_": {"s_rows": np.ones(vs.n_rows), "cands": cands}, "measured": {"g2_split": "time"}}
    sel = {}

    def stage():
        return aj._ml_stage(2, first, vs, rec, cands[0], "all", 1, skeleton, sel)

    if outcome == "bad_readback":
        with pytest.raises(ValueError, match="readback"):
            stage()
        return
    if outcome == "failed_extra":
        with pytest.warns(UserWarning, match="not applied"):
            result = stage()
    else:
        result = stage()
    assert sel["ml_table"]["write_check"]["refant_id"] == 1
    checks = sel["ml_table"]["membership_checks"]
    assert all(c["unflagged_outside"] == 0 for c in checks)
    for table, info in result["tables"]:
        cols = tables[table]
        flags = cols["FLAG"]
        empty = core.placeholder_rows(flags, cols["SNR"], cols["CPARAM"])
        reasons = core.flag_reasons(result["histories"][table], flags, empty)
        assert reasons["counts"]["solve"] == reasons["counts"]["other"] == 0
        assert (reasons["counts"]["assignment"] > 0) == (outcome == "apply")
        assert sum(reasons["counts"].values()) == int((flags.all(axis=(0, 1)) & ~empty).sum())
    if outcome == "apply":
        assert sel["ml_table"]["restricted_write_check"]["pass"]
        assert [x["antenna_ids"] for x in checks] == [[1, 3, 4, 5, 6, 7], [0]]
        assert all(c["unflagged_by_id"][2] == 0 for c in checks)
        assert sel["per_antenna"]["applied_by_id"][:3] == [cands[1]["label"], cands[0]["label"], None]
    else:
        assert len(result["tables"]) == 1 and result["per_antenna_assign"] is None
        assert checks[0]["unflagged_by_id"][0] > 0
        assert sel["per_antenna"]["applied_by_id"] == [cands[0]["label"]] * vs.n_ant


def test_gaincal_selection_and_actual_reference_rows():
    from types import SimpleNamespace
    names = ["X", "X", "Y"]
    assert [so.gaincal_refant(name, i, names) for i, name in enumerate(names)] == ["0", "1", "Y"]
    assert so.gaincal_refant(None, None, names) == ""
    with pytest.raises(ValueError, match="reference"):
        so.gaincal_refant("X", None, names)
    cols = dict(FLAG=np.array([[[False, True, True, False, False]], [[False, False, True, True, False]]]),
                ANTENNA2=np.array([1, 0, -1, 0, 2]), OBSERVATION_ID=[0, 0, 0, 0, 1],
                SPECTRAL_WINDOW_ID=[3, 3, 3, 3, 4], TIME=[1., 2., 2., 2., 3.])
    tb = SimpleNamespace(nrows=lambda: 5, getcol=cols.__getitem__)
    with pytest.warns(UserWarning, match="same name"):
        audit = so.casa_references(tb, names, 1)
    assert audit["counts_by_id"] == [2, 1, 1]
    assert audit["unrecorded_count"] == 0
    assert audit["fallbacks"] == [
        dict(observation=0, spw=3, time=2., refant_id=0, count=2, same_name=True, reason="CASA substitution"),
        dict(observation=1, spw=4, time=3., refant_id=2, count=1, same_name=False, reason="CASA substitution")]
    cols["FLAG"][0, 0, 2] = False
    with pytest.raises(ValueError, match="ANTENNA2"):
        so.casa_references(tb, names, 1)


def test_amplitude_references_count_rows_and_preserve_substitution_times():
    from types import SimpleNamespace
    cols = dict(FLAG=np.array([[[False, True, True, False]], [[False, False, True, True]]]),
                ANTENNA2=np.array([-1, 1, -1, 0]), OBSERVATION_ID=[0, 1, 2, 3],
                SPECTRAL_WINDOW_ID=[1, 2, 3, 4], TIME=[10., 11., 12., 13.])
    tb = SimpleNamespace(nrows=lambda: 4, getcol=cols.__getitem__)
    audit = so.casa_references(tb, ["A", "B"], 0, calmode="a")
    assert audit["unrecorded_count"] == 1 and audit["counts_by_id"] == [1, 1]
    assert audit["fallbacks"] == [dict(observation=1, spw=2, time=11., refant_id=1, count=1,
                                        same_name=False, reason="CASA substitution")]
    cols["ANTENNA2"][:] = -1
    audit = so.casa_references(tb, ["A", "B"], None, calmode="a")
    assert audit["unrecorded_count"] == 3 and audit["counts_by_id"] == [0, 0] and not audit["fallbacks"]
    cols["FLAG"][:] = True
    assert so.casa_references(tb, ["A", "B"], None, calmode="a")["unrecorded_count"] == 0


@pytest.mark.parametrize("mode, applied, invalid", [
    ("p", None, -1), ("ap", None, -1), ("p", None, 2),
    ("a", None, -2), ("a", None, 2), ("ap", "amplitude only", 2),
])
def test_invalid_reference_on_one_valid_row_stops_the_table(mode, applied, invalid):
    from types import SimpleNamespace
    cols = dict(FLAG=np.zeros((1, 1, 2), bool), ANTENNA2=np.array([0, invalid]))
    tb = SimpleNamespace(nrows=lambda: 2, getcol=cols.__getitem__)
    with pytest.raises(ValueError, match="ANTENNA2"):
        so.casa_references(tb, ["A", "B"], 0, calmode=mode, applied=applied)


def test_gaincal_call_and_readback(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from ajisai import core
    aj = core.AJISAI(core.AJISAIConfig(vis=str(tmp_path)))
    aj._derived.update(antenna_names=["X", "X", "Y"], refant_id=1)
    aj._casa_references = []
    calls = []
    cols = dict(FLAG=np.zeros((1, 1, 2), bool), ANTENNA2=np.ones(2, int), SNR=np.ones((1, 1, 2)),
                OBSERVATION_ID=np.zeros(2, int), SPECTRAL_WINDOW_ID=np.zeros(2, int))
    tb = SimpleNamespace(nrows=lambda: 2, getcol=cols.__getitem__, open=lambda path: None, close=lambda: None)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    tab = tmp_path / "g.cal"
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(gaincal=lambda **kw: (calls.append(kw), tab.mkdir())))
    assert aj._run_gaincal(str(tmp_path), str(tab), "inf", core.SelfcalStep("p", "inf"), "0", "X") == (2, True)
    assert calls[0]["refant"] == "1" and aj._casa_references[0]["counts_by_id"] == [0, 2, 0]
    cols["ANTENNA2"][:] = -1
    tab.rmdir()
    assert aj._run_gaincal(str(tmp_path), str(tab), "inf", core.SelfcalStep("a", "inf"), "0", "X") == (2, True)
    assert aj._casa_references[-1]["unrecorded_count"] == 2
    tab.rmdir()
    with pytest.raises(ValueError, match="ANTENNA2"):
        aj._run_gaincal(str(tmp_path), str(tab), "inf", core.SelfcalStep("p", "inf"), "0", "X", minsnr=0.)


def test_common_phase_origins_only_constrain_mixed_components():
    from ajisai.core import _check_common_origins
    obs, window = [0, 0], [1, 1]
    _check_common_origins(obs, window, [0, 0], [1, 1], [False, False])
    _check_common_origins(obs, window, [0, 0], [0, 1], [False, True])
    _check_common_origins([0, 1], window, [0, 0], [1, 1], [False, True])
    with pytest.raises(ValueError, match="ANTENNA2"):
        _check_common_origins(obs, window, [0, 0], [1, 1], [False, True])
    with pytest.raises(ValueError, match="ANTENNA2"):
        _check_common_origins(obs, window, [0, -1], [1, 1], [False, False])
