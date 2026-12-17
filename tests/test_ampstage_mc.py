"""Reproducibility checks of the amplitude-stage Monte Carlo simulation, without CASA.

These tests pin the grids, seed ranges, fixed-seed realisations of the whole stage and of G2a alone,
and the simulated time behaviours. The grid digest covers every configuration.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from tests import ampstage_sim as sim


def _grid_hash(grid):
    h = hashlib.sha256()
    for c in grid:
        h.update((sim.config_key(c) + f"|R={c['R']}\n").encode())
    return h.hexdigest()[:16]


def test_frozen_grid_pinned():
    g = sim.frozen_grid()
    assert len(g) == 772
    assert sum(c["R"] for c in g) == 58600
    assert _grid_hash(g) == "981f3e16d6b69af3"
    assert sim.FROZEN_SEED_BASE == 5_300_000 and sim.PILOT_SEED_BASE == 1_100_000 and sim.SEED_STRIDE == 10_000
    assert max(c["R"] for c in g) < sim.SEED_STRIDE
    # The original reduced grid used a seed range below that of the full grid.
    assert sim.PILOT_SEED_BASE + sim.SEED_STRIDE * 328 < sim.FROZEN_SEED_BASE and "pilot" not in sim.GRIDS
    # The reduced grid uses a separate seed range.
    p2 = sim.pilot2_grid()
    assert len(p2) == 412 and sum(c["R"] for c in p2) == 4240 and _grid_hash(p2) == "4b6c1e5ca96177fb"
    assert sim.PILOT2_SEED_BASE == 30_000_000
    assert sim.FROZEN_SEED_BASE + sim.SEED_STRIDE * len(g) < sim.PILOT2_SEED_BASE


def test_simulate_time_behaviours():
    kw = dict(n_ant=8, n_scans=4, n_int=4, it=30.0, r=50.0, sigma_amp=0.02, seed=31)
    vs0, t0 = sim.simulate(**kw)
    # the draws of the earlier arguments do not change when a time behaviour is added
    vs1, t1 = sim.simulate(steps=0.01, **kw)
    lna0, lna1 = t0["ln_a"][0], t1["ln_a"][0]
    assert np.all(lna0[0, 0] == lna0[3, 0])                      # static only
    d = lna1 - lna0
    assert np.std(d) > 0.004 and not np.allclose(d[0], d[1])   # independent per-scan offsets
    _, t2 = sim.simulate(drift=0.02, **kw)
    dd = t2["ln_a"][0] - lna0
    assert np.allclose(dd[0] + dd[3], 0.0) and np.allclose(dd[1] * 3, dd[0])   # linear, centred
    vs3, t3 = sim.simulate(variability=0.05, **kw)
    assert np.allclose(t3["ln_a"][0], lna0)                     # the source, not the antennas
    assert t3["ln_flux"][0][-1] - t3["ln_flux"][0][0] == pytest.approx(0.05)
    # y0 is the noise-free y: the residual has the thermal variance s P per component
    res = (vs0.y - t0["y0"]) / np.sqrt(vs0.P)
    assert np.var(res.real) == pytest.approx(1.0, rel=0.1)
    assert np.allclose(t0["y0"].real, vs0.P * np.exp(np.add(*sim.true_ln_a_rows(vs0, t0))))


def test_run_stage_pinned():
    c = sim.mc_config(n_ant=12, layout="10x10", snr_eb=1000.0, sigma_true=0.01)
    r = sim.run_stage(c, 4242)
    assert r["decision"] == "apply" and r["chosen"] == "EB"
    assert r["z"] == pytest.approx(11.479524277945739, rel=1e-6)
    assert r["gain"]["rms_before"] == pytest.approx(0.006783914639643649, rel=1e-6)
    assert r["gain"]["rms_after"] == pytest.approx(0.000953187553150216, rel=1e-6)
    assert r["flux"]["max_abs_dlnA"] == pytest.approx(5.1904039456817516e-05, rel=1e-6)
    assert r["g3"]["exceeds"] is False and r["closure_after"]["fail"] is False


def test_run_stage_null_not_attempted():
    r = sim.run_stage(sim.mc_config(n_ant=9, layout="1x20", snr_eb=300.0), 4243)
    assert r["decision"] == "not_attempted" and "gain" not in r


def test_run_g2a_pinned():
    c = sim.mc_config(mode="g2a", n_ant=9, layout="1x20", snr_eb=300.0, sigma_true=1.0 / 300.0)
    r = sim.run_g2a(c, 4244)
    assert r["dE_corr"] == pytest.approx(-3.359440021065729e-05, rel=1e-6)
    assert r["sigma"] == pytest.approx(3.2730343477067406e-05, rel=1e-6)
    assert r["pull"] == pytest.approx(-1.1596925912752887, rel=1e-6)
    assert r["accept"] is False


def test_remade_model_factor_null():
    vs, truth = sim.simulate(n_ant=10, n_scans=2, n_int=6, r=1e6, seed=45)
    k = sim.remade_model_factor(vs, np.ones(vs.n_rows))
    assert np.allclose(k, 1.0, atol=1e-4)
    # a missing extended component: the remade model recovers it on the shortest baselines
    vs2, tr2 = sim.simulate(n_ant=10, n_scans=2, n_int=6, r=1e6, deficit=0.1, b0=300.0, seed=45)
    k2 = sim.remade_model_factor(vs2, np.ones(vs2.n_rows))
    short = vs2.uvdist_m <= np.quantile(vs2.uvdist_m, 0.1)
    assert np.mean(k2[short]) > 1.01 and np.all(np.isfinite(k2))
