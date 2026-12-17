"""Record P_M/P_N and X' as held-out diagnostics."""
from __future__ import annotations

import json

import numpy as np

from ajisai import solint as so
from tests import solint_sim as sim

KEYS = {"pm_over_pn_held", "pm_over_pn_full", "x_prime", "eps", "would_accept", "differs_from_decision"}


def test_pm_over_pn_is_half_mean_power_on_the_simulator():
    """Point source of solint_sim (s = 1): P_M/P_N = mean(P)/2 on all rows and on the held rows of the time
    split; the band split holds P/2 (half the value); with a per-row s it is sum P / (2 sum s)."""
    vs, _ = sim.simulate(n_ant=10, n_scans=4, n_int=20, r=2.0, tau0=200.0, seed=3)
    geom = so.geometry(vs)
    want = float(np.mean(vs.P)) / 2.0
    assert abs(so.pm_over_pn(vs.P, 1.0) / want - 1.0) < 1e-6
    assert abs(so.pm_over_pn_held(vs, so.make_splits(vs, geom, "time"), np.ones(vs.n_rows)) / want - 1.0) < 1e-6
    vb, _ = sim.simulate(n_ant=10, n_scans=10, n_int=3, gap=30.0, r=2.0, tau0=200.0, seed=3, halves=True)
    gb = so.geometry(vb)
    held = so.pm_over_pn_held(vb, so.make_splits(vb, gb, "band"), np.ones(vb.n_rows))
    assert abs(held / (float(np.mean(vb.P)) / 4.0) - 1.0) < 1e-6
    s = np.linspace(0.5, 1.5, vs.n_rows)
    assert abs(so.pm_over_pn(vs.P, s) / (np.sum(vs.P) / (2.0 * np.sum(s))) - 1.0) < 1e-12
    assert np.isnan(so.pm_over_pn(np.zeros(3), 1.0))


def _loop_with_truth(vs, phases, times):
    """sim.run_loop, also returning the true coherence of the state before every stage."""
    geom = so.geometry(vs)
    state, chain, records, c_true = vs, [], [], []
    for stage in range(1, so.MAX_PHASE_STAGES + 1):
        c_true.append(sim.true_coherence(state, phases, times))
        rec = so.evaluate_stage(stage, state, chain, geom, refant=0)
        records.append(rec)
        if rec["decision"] != "apply":
            break
        cand = rec["_"]["chosen"]
        chain.append(so.StageSolve(stage, cand, state, rec["_"]["s_rows"], rec["_"]["chosen_corr"]))
        state = sim.production(state, geom, cand, vs, False, 0)
    c_true.append(sim.true_coherence(state, phases, times))
    return records, c_true


def test_keys_decisions_noop_and_calibration_slope(monkeypatch):
    """Every stage records the a2prime keys. The decisions match a run with no P_M/P_N measurement.
    The no-op guard rejects stage 3 of test_small_phase_steps_add_no_nearest_candidates even though
    X' exceeds eps'. The test prints the accepted later stage's slope -dE^2/X' (observed range
    1.44-1.53) without asserting a particular value."""
    vs, phases = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    times = np.unique(vs.time)
    recs, c_true = _loop_with_truth(vs, phases, times)
    assert [r["decision"] for r in recs] == ["apply", "apply", "stop"]
    for r in recs:
        a = r["a2prime"]
        assert set(a) == KEYS and a["eps"] == so.A2P_EPS == 1e-3
        json.dumps(a, allow_nan=False)
        assert a["differs_from_decision"] == (a["would_accept"] is not None
                                              and a["would_accept"] != (r["decision"] == "apply"))
    assert recs[0]["a2prime"]["would_accept"] is None            # stage 1: A2' concerns the later stages
    # (d) stage 3: a true no-op, stopped by the no-op guard
    a3 = recs[2]["a2prime"]
    assert recs[2]["noop"] is True and a3["would_accept"] is False and a3["differs_from_decision"] is False
    # its improvement +0.00082 is only the loss correction, and X' = 0.00082 * 1.76 = 1.4e-3 > eps' = 1e-3: A2'
    # alone would not stop this no-op, the no-op guard does
    assert a3["x_prime"] > so.A2P_EPS
    print(f"\nstage 3 (no-op): imp {recs[2]['_']['chosen']['g2']['improvement_corr']:+.3g}, "
          f"P_M/P_N full {a3['pm_over_pn_full']:.4g} held {a3['pm_over_pn_held']:.4g}, x' {a3['x_prime']:.3g}")
    # (e) stage 2 (accepted): -dE^2 = (P_M/P_N)_true d(C_true^2), true P_M/P_N = mean(P)/2 (s = 1)
    a2 = recs[1]["a2prime"]
    pm_true = float(np.mean(vs.P)) / 2.0
    d_e2 = -pm_true * (c_true[2] ** 2 - c_true[1] ** 2)
    print(f"stage 2: C_true {c_true[1]:.6f} -> {c_true[2]:.6f}, -dE^2 {-d_e2:.4g}, x' {a2['x_prime']:.4g}, "
          f"P_M/P_N full {a2['pm_over_pn_full']:.4g} (true {pm_true:.4g}), slope -dE^2/x' {-d_e2 / a2['x_prime']:.3f}")
    assert np.isfinite(a2["x_prime"]) and a2["would_accept"] is not None

    monkeypatch.setattr(so, "pm_over_pn", lambda *a, **k: float("nan"))
    monkeypatch.setattr(so, "pm_over_pn_held", lambda *a, **k: float("nan"))
    before, _ = _loop_with_truth(vs, phases, times)
    assert len(before) == len(recs)
    for r, b in zip(recs, before):
        for key in ("decision", "chosen", "reason", "noop", "chosen_combine_spw"):
            assert r.get(key) == b.get(key)
        assert b["a2prime"]["x_prime"] is None and b["a2prime"]["would_accept"] is None
