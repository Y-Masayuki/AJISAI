"""Tests of the baseline-length trend and common time variation gates, without CASA.

E3b (``ajisai.ampstage.uv_trend_test``) checks the data/model ratio before any antenna solve.
The simulations include missing model flux and decorrelation with baseline length, which antenna gains cannot
represent. The scan candidate's common-mode test checks source variability.
"""
from __future__ import annotations

import numpy as np
import pytest

from ajisai import ampstage as am
from ajisai import solint as so
from tests import ampstage_sim as sim


def _setup(**kw):
    vs, truth = sim.simulate(**kw)
    geom = so.geometry(vs)
    return vs, truth, geom, so._s_rows(vs, so.noise_scale(vs, geom))


def test_chi2_quantile():
    assert am._chi2_isf(0.05, 1) == pytest.approx(3.841, rel=0.03)      # Wilson-Hilferty at k = 1
    assert am._chi2_isf(0.001, 10) == pytest.approx(29.59, rel=0.01)
    assert am._chi2_isf(0.001, 7) == pytest.approx(24.32, rel=0.01)


def test_rules_pinned():
    assert am.UV_TREND_BINS == 8 and am.UV_TREND_MIN_BASELINES == 3 and am.UV_TREND_ALPHA == 1.0e-3
    assert am.UV_TREND_TEST is True and am.COMMON_MODE_REFUSE_NSIGMA == 3.0
    assert "e3b" in am.rules_record() and "uv_trend" in am.PRECONDITION_KEYS


def test_null_passes_and_true_antenna_errors_do_not_trigger():
    # complete model: noise only, then strong antenna errors on a centrally condensed array (where Hb against H0,
    # recorded as D_raw, is mimicked by the gains)
    vs, _, _, s_rows = _setup(n_ant=24, n_scans=1, n_int=20, it=15.0, r=3000.0 / np.sqrt(300.0), seed=101,
                              array="condensed", radius_m=300.0)
    t = am.uv_trend_test(vs, s_rows)[0]
    assert t["pass"] and t["dof"] >= 3 and t["D"] < t["threshold"]
    vs, _, _, s_rows = _setup(n_ant=24, n_scans=1, n_int=20, it=15.0, r=3000.0 / np.sqrt(300.0), sigma_amp=0.02,
                              seed=101, array="condensed", radius_m=300.0)
    t = am.uv_trend_test(vs, s_rows)[0]
    assert t["pass"] and t["D"] < t["threshold"]
    assert t["D_raw"] > t["threshold_raw"]          # the raw test would refuse a true antenna error
    assert len(t["bins"]) == t["dof_raw"] + 1 and t["uv_unit"] == "m"


@pytest.mark.parametrize("kw", [dict(deficit=0.10, b0=200.0), dict(decor=0.03)])
def test_model_error_and_decorrelation_fail(kw):
    vs, _, _, s_rows = _setup(n_ant=24, n_scans=1, n_int=20, it=15.0, r=3000.0 / np.sqrt(300.0), seed=102, **kw)
    t = am.uv_trend_test(vs, s_rows)[0]
    assert not t["pass"] and "depends on baseline length" in t["reason"]
    ratios = [b["ratio"] for b in t["bins"]]
    if "deficit" in kw:
        assert ratios[0] > ratios[-1] + 0.02        # the shortest baselines see the missing flux
    else:
        assert ratios[-1] < ratios[0] - 0.02        # the longest baselines lose amplitude


def test_klambda_with_spw_frequencies():
    vs, _, _, s_rows = _setup(n_ant=10, n_scans=1, n_int=6, r=200.0, seed=103)
    vs.spw_freq_hz = {0: 230.0e9}
    t = am.uv_trend_test(vs, s_rows)[0]
    assert t["uv_unit"] == "klambda"
    assert t["bins"][-1]["uv_hi"] == pytest.approx(np.max(vs.uvdist_m) * 230.0e9 / 299792458.0 / 1e3, rel=0.01)


def test_evaluate_stage_refuses_on_a_missing_component():
    vs, _, geom, s_rows = _setup(n_ant=24, n_scans=1, n_int=20, it=15.0, r=3000.0 / np.sqrt(300.0), seed=104,
                                 deficit=0.10, b0=200.0, sigma_amp=0.01)
    rec = am.evaluate_stage(vs, geom, s_rows=s_rows)
    assert rec["decision"] == "not_attempted" and rec["reason"].startswith("E3b: ")
    assert rec["uv_trend"]["pass"] is False and rec["uv_trend"]["per_eb"]["0"]["bins"]
    off = am.evaluate_stage(vs, geom, s_rows=s_rows, uv_trend=False)
    assert off["uv_trend"]["applied"] is False and off["attempted"]
    out = am.stage_record(rec["decision"], rec["reason"], {}, rec)
    assert out["preconditions"]["uv_trend"]["pass"] is False


def test_evaluate_stage_complete_model_unchanged():
    vs, _, geom, s_rows = _setup(n_ant=24, n_scans=1, n_int=20, it=15.0, r=1000.0 / np.sqrt(300.0), seed=105,
                                 sigma_amp=0.01)
    on = am.evaluate_stage(vs, geom, s_rows=s_rows)
    off = am.evaluate_stage(vs, geom, s_rows=s_rows, uv_trend=False)
    assert on["uv_trend"]["pass"] and on["decision"] == off["decision"] == "apply"
    assert on["accept"] == off["accept"]


def test_scan_candidate_refused_on_variability():
    c = sim.mc_config(array="12e", n_ant=24, layout="10x10", snr_eb=3000.0, sigma_true=0.01, variability=0.05)
    vs, _ = sim.simulate_config(c, 106)
    geom = so.geometry(vs)
    rec = am.evaluate_stage(vs, geom)
    assert rec["decision"] == "apply" and rec["chosen"]["label"] == "EB"
    assert "scan" in rec["selection"]["refused"]
    assert "common time variation" in rec["selection"]["refused"]["scan"]["reason"]


@pytest.mark.parametrize("n_ant", [9, 40])
def test_scan_refusal_ignores_static_errors_and_keeps_true_steps(n_ant):
    # variability with a static antenna error on few antennas: refused (the static error is not a time variation)
    c = sim.mc_config(n_ant=n_ant, layout="10x10", snr_eb=3000.0, sigma_true=0.01, variability=0.05)
    vs, _ = sim.simulate_config(c, 107)
    rec = am.evaluate_stage(vs, so.geometry(vs))
    assert rec["chosen"]["label"] == "EB" and "scan" in rec["selection"]["refused"]
    # independent per-scan antenna steps: the scan candidate is kept
    c = sim.mc_config(n_ant=n_ant, layout="10x10", snr_eb=3000.0, sigma_true=0.02, behaviour="steps")
    vs, _ = sim.simulate_config(c, 108)
    rec = am.evaluate_stage(vs, so.geometry(vs))
    assert rec["chosen"]["label"] == "scan" and "refused" not in rec["selection"]
