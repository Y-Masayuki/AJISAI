"""Amplitude self-calibration tests using known answers and simulations without CASA.

Covers the 'ap' solve and W-weighted normalisation per EB and solved spw group, the G1a gate with outliers, the
even/odd estimate of sigma_a, the E3 closure decomposition, and G2a's Pi/2 correction, paired jackknife, candidate
selection, and 2 sigma acceptance. The simulations use ``tests/ampstage_sim.py``.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ajisai import ampstage as am
from ajisai import solint as so
from tests import ampstage_sim as sim


def _setup(**kw):
    vs, truth = sim.simulate(**kw)
    geom = so.geometry(vs)
    return vs, truth, geom, so._s_rows(vs, so.noise_scale(vs, geom))


def _summary(time, a1, a2, P, y=None, obs=None, scan=None, spw=None, n_ant=3):
    n = len(time)
    return so.VisSummary(time=np.asarray(time, float), obs=np.zeros(n, int) if obs is None else obs,
                         scan=np.ones(n, int) if scan is None else scan, spw=np.zeros(n, int) if spw is None else spw,
                         a1=a1, a2=a2, y=np.asarray(P, float) if y is None else y, P=P,
                         antenna_names=[f"A{k}" for k in range(n_ant)])


def _clean(vs, truth, deficit=0.0, b0=300.0):
    """The same rows without noise: y = P a_1 a_2 rho(b)."""
    l1, l2 = sim.true_ln_a_rows(vs, truth)
    rho = 1.0 + deficit * np.exp(-0.5 * (vs.uvdist_m / b0) ** 2)
    scale = np.asarray(truth["eb_scale"])[vs.obs]
    y = vs.P * scale * np.exp(l1 + l2) * rho
    return so.VisSummary(time=vs.time, obs=vs.obs, scan=vs.scan, spw=vs.spw, a1=vs.a1, a2=vs.a2, y=y.astype(complex),
                         P=vs.P, antenna_names=list(vs.antenna_names), uvdist_m=vs.uvdist_m, interval=vs.interval)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def test_rule_constants_and_the_renamed_floor():
    assert (am.AMP_ACCEPT_SIGMA, am.AMP_SELECT_SIGMA, am.AMP_GATE, am.AMP_OUTLIER) == (2.0, 2.0, 2.0, 5.0)
    assert am.AMP_SIGMA == "parametric"  # J0 is recorded for diagnostics.
    assert am.AMP_SCALE_FLOOR == 0.001
    assert (am.SCATTER_SIGNIFICANCE, am.SCATTER_OUTLIER_NSIGMA) == (2.0, 5.0)
    assert (am.CLOSURE_SNR_MIN, am.CLOSURE_NSIGMA, am.CLOSURE_AFTER_NSIGMA) == (5.0, 3.0, 3.0)
    # The 0.001 floor is used by the flux-network check.
    assert not hasattr(so, "AMPLITUDE_ACCEPT_FLOOR")
    assert "ampstage" in __import__("ajisai").__all__


# ---------------------------------------------------------------------------
# The 'ap' solve, W, the normalisation, the gates
# ---------------------------------------------------------------------------
def test_solve_gains_recovers_complex_gains_without_noise():
    rng = np.random.default_rng(0)
    n = 9
    g = (1 + 0.05 * rng.standard_normal((2, n))) * np.exp(1j * rng.uniform(-2, 2, (2, n)))
    Q = rng.uniform(0.5, 3.0, (2, n, n))
    Q = Q + Q.transpose(0, 2, 1)
    Q[:, np.arange(n), np.arange(n)] = 0.0
    Y = g[:, :, None] * np.conj(g)[:, None, :] * Q
    sol, valid = am.solve_gains(Y, Q)
    assert valid.all()
    np.testing.assert_allclose(np.abs(sol), np.abs(g), atol=1e-9)
    rot = np.angle(sol * np.conj(g))            # one free phase per unit
    np.testing.assert_allclose(np.angle(np.exp(1j * (rot - rot[:, :1]))), 0.0, atol=1e-9)


def test_solve_gains_needs_minblperant_baselines():
    n = 7
    Q = np.ones((1, n, n)) - np.eye(n)[None]
    Q[0, 0, 4:] = Q[0, 4:, 0] = 0.0             # antenna 0 has 3 baselines
    Q[0, 6, :] = Q[0, :, 6] = 0.0               # antenna 6 none
    _, valid = am.solve_gains(Q.astype(complex), Q, minblperant=4)
    assert valid[0].tolist() == [False, True, True, True, True, True, False]


def test_information_weights_known_answer():
    vs = _summary(time=[0, 0, 0, 6, 6, 6], a1=[0, 0, 1, 0, 0, 1], a2=[1, 2, 2, 1, 2, 2], P=[1, 2, 3, 4, 5, 6])
    geom = so.geometry(vs)
    units = so.solution_units(vs, geom, am.eb_candidate(geom), "all")
    W = am.information_weights(vs, units)
    assert W.tolist() == [[12.0, 14.0, 16.0]]   # 1+2+4+5, 1+3+4+6, 2+3+5+6
    assert W.sum() == 2 * vs.P.sum()
    half = am.information_weights(vs, units, rows=vs.time < 1)
    assert half.tolist() == [[3.0, 4.0, 5.0]]


def _units(obs, group):
    k = len(obs)
    return so.Units(of_row=np.zeros(0, np.int64), time=np.arange(k, dtype=float), obs=np.asarray(obs),
                    group=np.asarray(group), n_times=np.ones(k, int))


def test_normalise_known_answer_with_a_solution_not_applied():
    amp = np.array([[1.02, 0.98, 1.10], [1.01, 0.97, 1.05], [0.90, 1.00, 1.20]])
    W = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 1.0, 2.0]])
    applied = np.ones((3, 3), bool)
    applied[0, 2] = False                       # e.g. failed G1a: counts as a = 1
    units = _units([0, 0, 1], [-1, -1, -1])
    values, lnc, rec = am.normalise(amp, applied, W, units)
    lnc0 = (np.log(1.02) + 2 * np.log(0.98) + 4 * np.log(1.01) + 5 * np.log(0.97) + 6 * np.log(1.05)) / 18.0
    lnc1 = (np.log(0.90) + np.log(1.00) + 2 * np.log(1.20)) / 4.0
    assert rec[(0, -1)]["ln_c"] == pytest.approx(lnc0, rel=1e-13)
    assert rec[(1, -1)]["ln_c"] == pytest.approx(lnc1, rel=1e-13)
    assert values[0, 2] == 1.0
    np.testing.assert_allclose(values[1], amp[1] / math.exp(lnc0), rtol=1e-13)
    np.testing.assert_allclose(lnc, [lnc0, lnc0, lnc1], rtol=1e-13)
    # the W-weighted mean of ln of the applied values over every solution (1 for the one not applied) is 0
    for key in rec:
        assert abs(rec[key]["mean_ln_after"]) < 1e-15
    assert rec[(0, -1)]["n_applied"] == 5 and rec[(0, -1)]["n_present"] == 6
    assert rec[(0, -1)]["applied_weight_fraction"] == pytest.approx(18.0 / 21.0)


def test_normalise_per_spw_group_keeps_the_spw_ratio():
    # the same EB solved per spw: one factor per spw, so a 2 % spw-to-spw scale difference stays
    amp = np.array([[1.0, 1.0, 1.0], [1.02, 1.02, 1.02]])
    values, _, rec = am.normalise(amp, np.ones((2, 3), bool), np.ones((2, 3)), _units([0, 0], [3, 5]))
    assert rec[(0, 3)]["ln_c"] == pytest.approx(0.0, abs=1e-15)
    assert rec[(0, 5)]["ln_c"] == pytest.approx(math.log(1.02), rel=1e-12)
    np.testing.assert_allclose(values, 1.0, atol=1e-12)
    # solved together, the two spws share one factor
    _, _, rec1 = am.normalise(amp, np.ones((2, 3), bool), np.ones((2, 3)), _units([0, 0], [-1, -1]))
    assert rec1[(0, -1)]["ln_c"] == pytest.approx(0.5 * math.log(1.02), rel=1e-12)


def test_gate_solutions_known_answer():
    prov = np.array([[1.00, 1.00, 1.06, 1.0499, 1.00]])
    snr = np.array([[199.0, 200.0, 1000.0, 1000.0, 1000.0]])
    valid = np.array([[True, True, True, True, False]])
    g = am.gate_solutions(prov, valid, snr, np.array([0.01]))
    assert g["good"].tolist() == [[False, True, False, True, False]]       # 200 x 0.01 = 2 passes (>=)
    assert g["gated_snr"].tolist() == [[True, False, False, False, False]]
    assert g["outlier"].tolist() == [[False, False, True, False, False]]   # 0.06 > 5 x 0.01; 0.0499 is not
    none = am.gate_solutions(prov, valid, snr, np.array([np.nan]))         # sigma_a not measured: nothing passes
    assert not none["good"].any() and none["gated_snr"].sum() == 4


def test_solve_amplitudes_without_noise_is_the_normalised_truth():
    vs, truth, geom, s_rows = _setup(n_ant=10, n_scans=3, n_int=8, sigma_amp=0.03, r=1e6, seed=3)
    sol = am.solve_amplitudes(vs, geom, am.eb_candidate(geom), "all", {0: 0.03}, s_rows)
    lna = truth["ln_a"][0][0, 0]
    W = sol["W"][0]
    assert sol["good"].all()
    np.testing.assert_allclose(np.log(sol["amplitude"][0]), lna - np.sum(W * lna) / np.sum(W), atol=1e-6)
    m = sol["normalisation"][(0, -1)]
    assert m["geometric_mean_after"] == pytest.approx(1.0, abs=1e-12)
    # the arithmetic mean of 1/(a_i a_j) is 1 + O(sigma_a^2), above 1 (Jensen)
    assert 1.0 < m["arithmetic_mean_after"] < 1.0 + 4 * 0.03 ** 2


def test_solve_amplitudes_outlier_and_excluded_eb():
    vs, truth, geom, s_rows = _setup(n_ant=12, n_obs=2, n_scans=3, n_int=8, sigma_amp=0.02, r=1e4,
                                     bad={3: 1.5}, seed=5)
    sol = am.solve_amplitudes(vs, geom, am.eb_candidate(geom), "all", {0: 0.02, 1: 0.02}, s_rows, obs=[0])
    u0 = int(np.flatnonzero(sol["units"].obs == 0)[0])
    u1 = int(np.flatnonzero(sol["units"].obs == 1)[0])
    assert sol["outlier"][u0].tolist() == [a == 3 for a in range(12)]
    assert sol["amplitude"][u0, 3] == 1.0 and not sol["good"][u0, 3]
    # the final factor uses the applied solutions only, so the others are the truth normalised without antenna 3
    lna = truth["ln_a"][0][0, 0]
    good = sol["good"][u0]
    W = sol["W"][u0]
    ref = lna - np.sum(W[good] * lna[good]) / np.sum(W[good])
    np.testing.assert_allclose(np.log(sol["amplitude"][u0][good]), ref[good], atol=5e-4)
    # an EB not attempted is not solved: amplitude 1, nothing applied
    assert not sol["good"][u1].any() and (sol["amplitude"][u1] == 1.0).all()


# ---------------------------------------------------------------------------
# sigma_a with the qa's definition
# ---------------------------------------------------------------------------
D_EVEN = np.array([-0.03, -0.02, -0.01, 0.0, 0.0, 0.01, 0.02, 0.03])
H_HALF = np.array([0.001, -0.001] * 4)


def test_amplitude_scatter_known_numbers():
    e, o = 1 + D_EVEN + H_HALF, 1 + D_EVEN - H_HALF   # mean of the halves 1 + d (median 1), difference 2 h
    rec = am.amplitude_scatter(e, o)
    s_tot = 1.4826 * 0.015                            # 1.4826 median |d|
    var_th_half = (1.4826 * 0.002) ** 2 / 2.0         # 1.4826 MAD(e - o), squared, halved
    assert rec["sigma_total"] == pytest.approx(s_tot, rel=1e-12)
    assert rec["sigma_thermal_half"] == pytest.approx(math.sqrt(var_th_half), rel=1e-12)
    assert rec["sigma_a"] == pytest.approx(math.sqrt(s_tot ** 2 - var_th_half / 2.0), rel=1e-12)
    assert rec["snr_eb"] == pytest.approx(1.0 / math.sqrt(var_th_half / 2.0), rel=1e-12)
    assert rec["significant"] is True and rec["outliers"]["n"] == 0 and rec["n_ant"] == 8
    assert rec["normalisation"] == "median of the mean of the halves"
    # a common factor of both halves changes nothing (median normalisation)
    rec2 = am.amplitude_scatter(1.3 * e, 1.3 * o)
    assert rec2["sigma_a"] == pytest.approx(rec["sigma_a"], rel=1e-12)


def test_amplitude_scatter_outlier_and_too_few_antennas():
    e = np.append(1 + D_EVEN + H_HALF, 1.5)
    o = np.append(1 + D_EVEN - H_HALF, 1.5)
    rec = am.amplitude_scatter(e, o, antennas=list(range(10, 19)))
    thr = 5 * math.sqrt((1.4826 * 0.02) ** 2 + (1.4826 * 0.002) ** 2 / 4.0)
    assert rec["outliers"]["n"] == 1 and rec["outliers"]["antennas"][0]["antenna"] == 18
    assert rec["outliers"]["antennas"][0]["gain"] == pytest.approx(1.5) and 0.5 > thr > 0.03
    few = am.amplitude_scatter([1.0, 1.01, np.nan], [1.0, 0.99, 1.0])
    assert few["sigma_a"] is None and few["significant"] is False and few["n_ant"] == 2


def test_even_odd_scatter_measures_sigma_a_and_snr_eb():
    for seed in range(3):
        vs, _, geom, s_rows = _setup(n_ant=24, n_scans=4, n_int=10, sigma_amp=0.03, r=30.0, seed=seed)
        rec = am.even_odd_scatter(vs, geom, s_rows)[0]
        assert 0.02 < rec["sigma_a"] < 0.045 and rec["significant"]
        assert rec["snr_eb"] == pytest.approx(30.0 * math.sqrt(240.0), rel=0.3)   # r sqrt(T_EB)
        assert rec["n_ant"] == 24 and rec["antennas"] == list(range(24)) and rec["observation_id"] == 0
        null = am.even_odd_scatter(*_setup(n_ant=24, n_scans=4, n_int=10, r=30.0, seed=seed)[::2])[0]
        assert not null["significant"]


# ---------------------------------------------------------------------------
# Closure decomposition (E3) and its change after the stage
# ---------------------------------------------------------------------------
def test_closure_decomposition_known_answer_without_noise():
    vs, truth, geom, _ = _setup(n_ant=10, n_scans=3, n_int=6, sigma_amp=0.03, r=30.0, seed=1)
    cl = am.closure_decomposition(_clean(vs, truth), s_rows=np.ones(vs.n_rows))[0]
    assert (cl["n_p"], cl["n_d"], cl["n_cells"], cl["n_scans"]) == (3 * 10 - 1, 3 * 45 - 3 * 10, 135, 3)
    assert cl["R1"] < 1e-12 * cl["R0"]                    # gains only: no closure residual
    assert cl["E_cl"] == pytest.approx(-cl["n_d"], abs=1e-6)
    # statistic = G - E_cl n_p/n_d = (R0 - n_p) + n_p = R0
    assert cl["statistic"] == pytest.approx(cl["R0"], rel=1e-9) and cl["pass"]
    deficit = am.closure_decomposition(_clean(vs, truth, deficit=0.05), s_rows=np.ones(vs.n_rows))[0]
    assert deficit["R1"] > 1.0                             # a baseline-length pattern is not antenna-based


@pytest.mark.parametrize("kw, expect", [
    (dict(sigma_amp=0.03), True),                              # gains only
    (dict(sigma_amp=0.0, deficit=0.05, b0=300.0), False),      # model deficit only
    (dict(sigma_amp=0.03, deficit=0.02, b0=300.0), True),      # mixed, gain-like dominant
    (dict(sigma_amp=0.001, deficit=0.05, b0=300.0), False),    # mixed, model-like dominant
])
def test_closure_decomposition_gains_model_and_mixed(kw, expect):
    seeds = [1, 2] if kw.get("sigma_amp") == 0.001 else [0, 1, 2, 3]
    for seed in seeds:
        vs, _ = sim.simulate(n_ant=16, n_scans=4, n_int=10, r=30.0, seed=seed, **kw)
        cl = am.closure_decomposition(vs)[0]
        assert cl["pass"] is expect, (seed, cl["reason"])
        if kw.get("deficit", 0.0) >= 0.05:
            assert cl["E_cl"] > 3 * cl["sigma_E_cl"]
        elif not kw.get("deficit"):
            assert abs(cl["E_cl"]) < 4 * cl["sigma_E_cl"]


def test_closure_decomposition_null_is_calibrated():
    zE, zG = [], []
    for seed in range(20):
        vs, _ = sim.simulate(n_ant=12, n_scans=3, n_int=8, r=20.0, seed=seed)
        cl = am.closure_decomposition(vs)[0]
        zE.append(cl["E_cl"] / cl["sigma_E_cl"])
        zG.append(cl["G"] / cl["sigma_G"])
        assert not cl["pass"]
    for z in (zE, zG):
        assert abs(np.mean(z)) < 0.6 and 0.6 < np.std(z) < 1.5


def test_closure_change_after_the_stage():
    for seed in range(2):
        vs, truth = sim.simulate(n_ant=16, n_scans=4, n_int=10, r=30.0, sigma_amp=0.02, walk=0.01, deficit=0.04,
                                 b0=300.0, seed=seed)
        l1, l2 = sim.true_ln_a_rows(vs, truth)
        gain = np.exp(l1 + l2)
        short = np.exp(-0.5 * (vs.uvdist_m / 300.0) ** 2)
        same = am.closure_change(vs, vs)[0]
        assert same["delta"] == 0.0 and same["pass"] and same["assessed"]
        # the stage moves only the gains: the closure of the data does not change
        gains = am.closure_change(vs, sim.remodel(vs, gain_row=gain))[0]
        assert abs(gains["delta"]) < 1e-9 * gains["n_cells"] and gains["pass"]
        # the remade model recovers the missing short-baseline flux: E_cl falls
        better = am.closure_change(vs, sim.remodel(vs, k_row=1 + 0.04 * short, gain_row=gain))[0]
        assert better["delta"] < 0 and better["pass"]
        # the remade model lost more short-baseline flux (absorbed by the gains): a significant rise
        worse = am.closure_change(vs, sim.remodel(vs, k_row=1 - 0.03 * short, gain_row=gain))[0]
        assert worse["increase"] and not worse["pass"] and worse["delta"] > 3 * worse["sigma"]
        assert worse["n_jackknife"] == 16


# ---------------------------------------------------------------------------
# G2a
# ---------------------------------------------------------------------------
def test_row_amplitudes_interpolate_linearly_and_keep_one_without_a_good_bracket():
    vs = _summary(time=[0, 5, 10, 15], a1=[0, 0, 0, 0], a2=[1, 1, 1, 1], P=[1, 1, 1, 1], n_ant=2)
    units = so.Units(of_row=np.array([0, 0, 1, 1]), time=np.array([0.0, 10.0]), obs=np.array([0, 0]),
                     group=np.array([-1, -1]), n_times=np.array([1, 1]))
    values = np.array([[1.1, 1.0], [1.3, 1.0]])
    var = np.array([[1e-4, 0.0], [4e-4, 0.0]])
    g, v = am.row_amplitudes(vs, units, values, np.ones((2, 2), bool), var)
    np.testing.assert_allclose(g, [1.1, 1.2, 1.3, 1.3])
    np.testing.assert_allclose(v, [1e-4, 0.25 * 1e-4 + 0.25 * 4e-4, 4e-4, 4e-4])
    good = np.ones((2, 2), bool)
    good[1, 0] = False                          # flagged: the open interval and beyond keep amplitude 1
    g2, v2 = am.row_amplitudes(vs, units, values, good, var)
    np.testing.assert_allclose(g2, [1.1, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(v2, [1e-4, 0.0, 0.0, 0.0])


def test_heldout_residual_without_noise_is_the_removed_error_power():
    vs, truth, geom, _ = _setup(n_ant=10, n_scans=4, n_int=8, sigma_amp=0.02, r=30.0, seed=4)
    clean = _clean(vs, truth)
    s_rows = np.ones(vs.n_rows)
    splits = so.make_splits(clean, geom, "time")
    res = am.heldout_residual(clean, geom, am.eb_candidate(geom), "all", splits, s_rows, {0: 0.02})
    # every training half gives the normalised truth; dE = sum P [(a - 1)^2 - (g - a)^2] / sum P
    l1, l2 = sim.true_ln_a_rows(vs, truth)
    lna = truth["ln_a"][0][0, 0]
    sol = am.solve_amplitudes(clean, geom, am.eb_candidate(geom), "all", {0: 0.02}, s_rows)
    lnc = float(sol["ln_c"][0])
    a = np.exp(l1 + l2)
    g = np.exp(l1 + l2 - 2 * lnc)
    expect = np.sum(vs.P * ((a - 1) ** 2 - (g - a) ** 2)) / np.sum(vs.P)
    assert sol["good"].all() and lnc == pytest.approx(np.sum(sol["W"][0] * lna) / np.sum(sol["W"][0]), abs=1e-9)
    assert res["dE_raw"] == pytest.approx(expect, rel=1e-6)
    assert res["dE_corr"] == pytest.approx(res["dE_raw"] + res["Pi_half"] / 2, rel=1e-12)
    assert res["n_jackknife"] == 10 and res["sigma_variants"]["parametric"] == res["sigma"]
    assert res["sigma_variants"]["used"] == "parametric" and res["sigma_variants"]["J0"] is not None


def test_parametric_sigma_known_answer():
    # sigma^2 = sum_splits sum_held s P [4 (g - 1)^2 + 6 v] / (sum_held P)^2: the held noise given the training
    # solution plus the training-noise part of the pooled statistic (8 mu^2 + 20 per parameter)
    vs, _, geom, s_rows = _setup(n_ant=10, n_scans=3, n_int=8, sigma_amp=0.02, r=30.0, seed=6)
    res = am.heldout_residual(vs, geom, am.eb_candidate(geom), "all", so.make_splits(vs, geom, "time"), s_rows,
                              {0: 0.02})
    C = D = 0.0
    for part in res["_ctx"]["parts"]:
        h = part["held"]
        C += np.sum((s_rows * part["P"] * (4 * (part["g"] - 1) ** 2 + 6 * part["v"]))[h])
        D += np.sum(part["P"][h])
    assert res["sigma"] == pytest.approx(math.sqrt(C) / D, rel=1e-12)
    # a candidate against itself: no difference, no sigma
    pd = am.paired_difference(res, res)
    assert pd["delta_corr"] == 0.0 and pd["sigma_delta"] == 0.0


def test_paired_difference_selection_and_acceptance_rules():
    assert am.acceptance(3.0, 1.0)["accept"] and am.acceptance(3.0, 1.0)["threshold"] == 2.0
    assert not am.acceptance(2.0, 1.0)["accept"]                    # strictly above 2 sigma
    assert am.acceptance(1e-5, 0.0)["noop"] and not am.acceptance(1e-5, 0.0)["accept"]
    assert am.acceptance(1.0, float("nan"))["sigma_unusable"]
    vs, _, geom, s_rows = _setup(n_ant=12, n_scans=3, n_int=8, sigma_amp=0.02, r=30.0, seed=2)
    splits = so.make_splits(vs, geom, "time")
    r = am.heldout_residual(vs, geom, am.eb_candidate(geom), "all", splits, s_rows, {0: 0.02})
    pd = am.paired_difference(r, r)
    assert pd["delta_corr"] == 0.0 and pd["sigma_delta"] == 0.0
    sel = am.select_candidate({"EB": r, "scan": dict(r)})
    assert sel["chosen"] == "EB" and not sel["alternatives"]["scan"]["adopt"]


def _heldout(seed, sigma_gate, **kw):
    vs, _, geom, s_rows = _setup(seed=seed, **kw)
    splits = so.make_splits(vs, geom, "time")
    return am.heldout_residual(vs, geom, am.eb_candidate(geom), "all", splits, s_rows, {0: sigma_gate})


def test_heldout_null_short_simulation():
    # no amplitude error, the gates held open by a large sigma_a: the stage fits noise only
    acc, dE, sig = 0, [], []
    for seed in range(40):
        r = _heldout(seed, 0.05, n_ant=12, n_scans=4, n_int=10, r=30.0)
        acc += am.acceptance(r["dE_corr"], r["sigma"])["accept"]
        dE.append(r["dE_corr"])
        sig.append(r["sigma"])
    dE, sig = np.array(dE), np.array(sig)
    assert acc <= 1                                                 # 2 sigma: about 2.3 % or less
    assert np.mean(dE) < 0                                          # the full-data solution's noise remains
    pull = (dE - dE.mean()) / sig                                   # the thermal sigma is calibrated
    assert 0.75 < np.std(pull) < 1.3


@pytest.mark.parametrize("n_ant", [9, 12, 24])
def test_heldout_power_short_simulation(n_ant):
    # sigma_a 2 %, SNR_EB about 465 (sigma_a SNR about 9). The antenna jackknife J0 of the first version accepted 4/20
    # (9 antennas) and 9/20 (12): it also measured how the true improvement varies between antennas (z near
    # sqrt(N/2)); it is still recorded and stays far below the thermal sigma's z
    acc, z_j0 = 0, []
    for seed in range(10):
        r = _heldout(seed, 0.02, n_ant=n_ant, n_scans=4, n_int=10, r=30.0, sigma_amp=0.02)
        acc += am.acceptance(r["dE_corr"], r["sigma"])["accept"]
        z_j0.append(r["dE_corr"] / r["sigma_variants"]["J0"])
    assert acc >= 9
    assert np.median(z_j0) < math.sqrt(n_ant / 2.0) + 0.5


@pytest.mark.parametrize("kw, chosen", [
    (dict(sigma_amp=0.02), "EB"),                              # static errors: the extra parameters cost noise
    (dict(sigma_amp=0.0, walk=0.02), "scan"),                  # a 2 % random walk from scan to scan
    (dict(sigma_amp=0.0, spw_sigma=0.02, n_spw=2), "EB_per_spw"),   # errors that differ between the spws
])
def test_selection_of_the_candidates(kw, chosen):
    for seed in range(3):
        vs, _, geom, _ = _setup(n_ant=24, n_scans=4, n_int=10, r=30.0, seed=seed, **kw)
        rec = am.evaluate_stage(vs, geom)
        assert rec["decision"] == "apply" and rec["chosen"]["label"] == chosen
        assert rec["selection"]["chosen"] == chosen
        assert [c["chosen"] for c in rec["candidates"]].count(True) == 1


def test_amplitude_candidates_and_their_tables():
    vs, _, geom, _ = _setup(n_ant=8, n_scans=1, n_int=8, r=30.0, seed=0)
    c = {x["label"]: x for x in am.amplitude_candidates(vs, geom)}
    assert c["EB"]["evaluate"] and c["EB"]["gaincal"] == {"solint": "inf", "combine": "scan,spw"}
    assert not c["scan"]["evaluate"] and "one scan" in c["scan"]["note"]
    assert not c["EB_per_spw"]["evaluate"]
    vs2, _, geom2, _ = _setup(n_ant=8, n_scans=3, n_int=8, n_spw=2, r=30.0, seed=0)
    c2 = {x["label"]: x for x in am.amplitude_candidates(vs2, geom2)}
    assert c2["scan"]["evaluate"] and c2["scan"]["gaincal"]["combine"] == "spw"
    assert c2["EB_per_spw"]["evaluate"] and c2["EB_per_spw"]["mode"] == "spw"
    assert c2["EB_per_spw"]["gaincal"]["combine"] == "scan"


def test_evaluate_stage_end_to_end_keeps_the_eb_scale():
    vs, truth, geom, _ = _setup(n_ant=24, n_obs=2, n_scans=3, n_int=8, r=30.0, sigma_amp=0.02,
                                eb_scale=[1.005, 0.995], seed=2)
    rec = am.evaluate_stage(vs, geom, eb_names={0: "X1", 1: "X2"})
    assert rec["attempted"] and rec["decision"] == "apply" and rec["ebs_attempted"] == ["X1", "X2"]
    sol = rec["_"]["solution"]
    g, _ = am.row_amplitudes(vs, sol["units"], sol["amplitude"], sol["good"])
    for o, name in ((0, "X1"), (1, "X2")):
        eb = rec["per_eb"][name]
        assert eb["attempt"] and eb["n_applied"] == 24 and eb["n_gated_snr"] == eb["n_gated_outlier"] == 0
        assert eb["normalisation"]["geometric_mean_after"]["all spws"] == pytest.approx(1.0, abs=1e-12)
        sel = vs.obs == o
        # the EB scale against the model is the same before and after (P-weighted mean of ln Re y/P), so the
        # 1 % scale difference between the EBs stays
        before = np.sum(vs.P[sel] * np.log(vs.y[sel].real / vs.P[sel])) / np.sum(vs.P[sel])
        after = np.sum(vs.P[sel] * np.log(vs.y[sel].real / g[sel] / vs.P[sel])) / np.sum(vs.P[sel])
        assert after == pytest.approx(before, abs=1e-12)
        # the applied amplitudes are the truth to the solution noise
        lna = truth["ln_a"][o][0, 0]
        u = int(np.flatnonzero(sol["units"].obs == o)[0])
        W = sol["W"][u]
        err = np.log(sol["amplitude"][u]) - (lna - np.sum(W * lna) / np.sum(W))
        assert np.sqrt(np.mean(err ** 2)) < max(0.01, 1.5 * np.median(1.0 / sol["snr"][u]))
    out = am.strip_internal(rec)
    assert "_" not in out
    json.dumps(out)                                 # the record is JSON


def test_evaluate_stage_not_attempted_and_excluded():
    vs, _, geom, _ = _setup(n_ant=16, n_scans=3, n_int=8, r=30.0, seed=1)
    rec = am.evaluate_stage(vs, geom)                              # no amplitude error: E1
    assert rec["decision"] == "not_attempted" and not rec["attempted"]
    assert rec["per_eb"]["0"]["reason"].startswith("E1") and rec["candidates"] == []
    # a model deficit only, sigma_a given as measured: the closure decomposition stops it (E3)
    vs, _, geom, _ = _setup(n_ant=16, n_scans=4, n_int=10, r=30.0, deficit=0.05, b0=300.0, seed=0)
    fake = {0: {"sigma_a": 0.01, "snr_eb": 500.0, "sigma_a_times_snr": 5.0, "significant": True}}
    rec = am.evaluate_stage(vs, geom, scatter=fake, uv_trend=False)
    assert rec["decision"] == "not_attempted" and rec["per_eb"]["0"]["reason"].startswith("E3")
    # E3b rejects the baseline-length trend in the data/model ratio before solving.
    rec = am.evaluate_stage(vs, geom, scatter=fake)
    assert rec["decision"] == "not_attempted" and rec["reason"].startswith("E3b") and rec["per_eb"] == {}
    # E2: an EB excluded by ASEBI keeps amplitude 1, the other is attempted
    vs, _, geom, _ = _setup(n_ant=16, n_obs=2, n_scans=3, n_int=8, r=30.0, sigma_amp=0.03, seed=3)
    rec = am.evaluate_stage(vs, geom, excluded={1: "decorrelation held"})
    assert rec["per_eb"]["1"]["reason"] == "E2: decorrelation held" and not rec["per_eb"]["1"]["attempt"]
    sol = rec["_"]["solution"]
    assert not sol["good"][sol["units"].obs == 1].any() and rec["ebs_attempted"] == ["0"]


def test_band_split_for_short_scans():
    vs, _, geom, _ = _setup(n_ant=24, n_scans=8, n_int=3, r=30.0, sigma_amp=0.02, halves=True, seed=1)
    rec = am.evaluate_stage(vs, geom)
    assert rec["g2_split"] == "band" and rec["decision"] == "apply"


# ---------------------------------------------------------------------------
# Steps 6-7 (pure parts): the table's columns and checks, G3, precondition 2, the record
# ---------------------------------------------------------------------------
def test_table_columns_and_write_checks_known_answer():
    amp = np.array([[1.02, 0.97, 1.0]])
    good = np.array([[True, True, False]])
    valid = np.array([[True, True, True]])
    snr = np.array([[400.0, 300.0, 200.0]])
    j = np.array([0, 0, 0, -1])
    ok = np.array([True, True, True, False])
    ant = np.array([0, 1, 2, 0])
    cols = am.table_columns(j, ok, ant, amp, good, valid, snr, (1, 1, 4))
    np.testing.assert_allclose(cols["CPARAM"][0, 0], [1.02, 0.97, 1.0, 1.0])
    assert np.all(np.angle(cols["CPARAM"]) == 0)                      # amplitude only: phase 0
    assert cols["FLAG"][0, 0].tolist() == [False, False, True, True]  # not applied -> flagged (calonly keeps 1)
    np.testing.assert_allclose(cols["SNR"][0, 0], [400.0, 300.0, 200.0, 0.0])
    chk = am.write_checks(j, ok, ant, cols["CPARAM"], cols["FLAG"], amp, good, valid, cols["FLAG"])
    assert chk["pass"] and chk["unmatched_rows"] == 1 and chk["applied_solutions_missing"] == 0
    bad = cols["CPARAM"].copy()
    bad[0, 0, 0] *= np.exp(1j * 1e-3)                                # a phase written by mistake
    assert not am.write_checks(j, ok, ant, bad, cols["FLAG"], amp, good, valid, cols["FLAG"])["pass"]
    # an applied solution without an unflagged row
    assert not am.write_checks(j[1:], ok[1:], ant[1:], cols["CPARAM"][..., 1:], cols["FLAG"][..., 1:], amp, good,
                               valid, cols["FLAG"][..., 1:])["pass"]


def test_an_amplitude_solution_of_a_left_observation_needs_no_row():
    amp, good = np.array([[1.02, 0.97], [1.01, 0.99]]), np.ones((2, 2), bool)
    j, ok, ant = np.array([0, 0]), np.array([True, True]), np.array([0, 1])
    cols = am.table_columns(j, ok, ant, amp, good, good, np.full((2, 2), 300.0), (1, 1, 2))
    args = (j, ok, ant, cols["CPARAM"], cols["FLAG"], amp, good, good, cols["FLAG"])
    assert am.write_checks(*args)["applied_solutions_missing"] == 2 and not am.write_checks(*args)["pass"]
    chk = am.write_checks(*args, left=np.array([False, True]))
    assert chk["pass"] and chk["applied_solutions_missing"] == 0
    assert not am.write_checks(*args, left=np.array([True, False]))["pass"]


def test_g3_of_the_stage_sees_an_absorbed_short_baseline_excess():
    # static gains only: the short-baseline flux does not move beyond max(3 sigma, 1 %)
    vs, _, geom, s_rows = _setup(n_ant=16, n_scans=3, n_int=8, sigma_amp=0.02, r=30.0, seed=2)
    sol = am.solve_amplitudes(vs, geom, am.eb_candidate(geom), "all", {0: 0.02}, s_rows)
    g3 = am.g3_stage(vs, sol, s_rows, {0: "X1"})
    assert not g3["exceeds"] and set(g3["per_eb"]) == {"X1"}
    # solutions that raise the inner antennas by 3 % (structure absorbed by the gains): the short baselines move
    pos = sim.simulate(n_ant=16, n_scans=3, n_int=8, r=30.0, seed=2)[1]["pos"]
    inner = np.hypot(*pos.T) < np.median(np.hypot(*pos.T))
    sol2 = dict(sol, amplitude=np.where(inner[None, :], 1.03, 1.0) * np.ones_like(sol["amplitude"]))
    sol2["good"] = np.ones_like(sol["good"])
    assert am.g3_stage(vs, sol2, s_rows)["exceeds"]


def test_dr_limits_and_the_combined_limit_are_the_qa_rule():
    assert am.dr_limits(43, 0.03) == {"coherent": pytest.approx(math.sqrt(43) / 0.03),
                                      "incoherent": pytest.approx(43 / 0.03)}
    assert am.dr_limits(43, 0.0)["unlimited"] and am.dr_limits(43, None)["coherent"] is None
    # Example weights 0.95 (sigma_a = 0) and 0.05 (N = 43, sigma_a = 0.03) -> 4372
    per = {0: {"dr_limit": am.dr_limits(40, 0.0)}, 1: {"dr_limit": am.dr_limits(43, 0.03)}}
    comb = am.combined_dr_limit(per, {0: 0.95, 1: 0.05})
    assert comb["coherent"] == pytest.approx(math.sqrt(43) / 0.03 / 0.05, rel=1e-12)   # 4372
    assert comb["coherent_ebs"] == [0, 1] and comb["coherent_left_out"] == []


def test_precondition_2_peak_snr_against_the_combined_limit():
    sc = {0: {"sigma_a": 0.02, "snr_eb": 500.0, "significant": True}}
    lim = math.sqrt(20) / 0.02                                        # 224
    assert am.precondition_effect(sc, {0: 20}, {0: 1.0}, 300.0)["pass"]
    low = am.precondition_effect(sc, {0: 20}, {0: 1.0}, 200.0)
    assert not low["pass"] and "do not limit" in low["reason"] and low["dr_lim_coherent"] == pytest.approx(lim)
    none = am.precondition_effect({0: {"sigma_a": 0.001, "snr_eb": 500.0, "significant": False}}, {0: 20},
                                  {0: 1.0}, 1e5)
    assert not none["pass"] and "sigma_a x snr_eb" in none["reason"]
    unk = am.precondition_effect(sc, {0: 20}, {0: 1.0}, None)
    assert unk["pass"] and unk["checked"] is False


def test_stage_record_has_the_keys_of_asebis_schema():
    vs, _, geom, _ = _setup(n_ant=24, n_scans=3, n_int=8, r=30.0, sigma_amp=0.02, seed=2)
    rec = am.evaluate_stage(vs, geom, eb_names={0: "X1"})
    out = am.stage_record("apply", rec["reason"], {"peak_snr": 1e3, "extra": 1}, rec, None, {"g3": {}}, {})
    assert tuple(out) == am.RECORD_KEYS and tuple(out["preconditions"]) == am.PRECONDITION_KEYS
    assert out["attempted"] and out["per_eb"]["X1"]["common_mode_rms"] == rec["per_eb"]["X1"]["common_mode"]["rms"]
    json.dumps(out)
    assert not am.stage_record("not_attempted", "why", {})["attempted"]
    with pytest.raises(ValueError):
        am.stage_record("maybe", "why", {})
    w = am.eb_weight_fractions(sim.simulate(n_obs=2, n_ant=8, n_scans=2, n_int=4, r=10.0, seed=1)[0])
    assert set(w) == {0, 1} and sum(w.values()) == pytest.approx(1.0)
