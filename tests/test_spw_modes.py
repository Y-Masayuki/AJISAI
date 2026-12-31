"""Spectral-window modes of the data-driven self-calibration.

Synthetic reduced rows (numpy only): antenna phases phi_{i,s}(t) = f_s Phi_i(t) + delta_{i,s} + J_{i,b(s)}(t)
with f_s = nu_s / nu0 (the tropospheric term scales with frequency), delta a constant per spw and J an optional
spw-specific (per-baseband) time variation. Tests: the frequency-scaled combined solve, the per-baseband units,
the alternative-mode decision of evaluate_stage, the constants stage, and the spwmap of a per-baseband table.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ajisai import solint as so
from tests import solint_sim as sim

NUS = (216.0e9, 218.0e9, 232.0e9, 234.0e9)
BB = {0: 1, 1: 1, 2: 2, 3: 2}


def _screen(times, n_ant, tau0, beta, rng):
    t = np.asarray(times, dtype=float) - float(times[0]) + 1.0
    D = lambda x: (np.abs(x) / tau0) ** beta  # noqa: E731
    cov = 0.5 * (D(t)[:, None] + D(t)[None, :] - D(t[:, None] - t[None, :]))
    return np.linalg.cholesky(cov + 1e-10 * np.eye(t.size)) @ rng.standard_normal((t.size, n_ant))


def simulate(n_ant=16, n_scans=4, n_int=20, it=6.0, gap=60.0, r=3.0, tau0=240.0, beta=5 / 3, phi_scale=0.6,
             delta_rms=0.4, jump=0.0, frac_ant=0.3, seed=1, scaled=True, with_freq=True, with_bb=True):
    """``n_int``: integrations per scan, or one count per scan (a sequence; ``n_scans`` is then its length)."""
    rng = np.random.default_rng(seed)
    nus = np.array(NUS)
    n_ints = [int(k) for k in n_int] if np.ndim(n_int) else [int(n_int)] * n_scans
    times, scans = [], []
    t = 0.0
    for k, nk in enumerate(n_ints):
        for j in range(nk):
            times.append(t); scans.append(k + 1); t += it
        t += gap - it
    times = np.array(times); scans = np.array(scans)
    Phi = _screen(times, n_ant, tau0, beta, rng) * phi_scale
    f = nus / nus.mean() if scaled else np.ones(nus.size)
    delta = rng.normal(0.0, delta_rms, (n_ant, nus.size))
    J = np.zeros((times.size, n_ant, nus.size))
    if jump > 0:
        for a in rng.choice(n_ant, max(1, int(round(frac_ant * n_ant))), replace=False):
            tj = rng.uniform(times[0] + 0.2 * times[-1], times[0] + 0.8 * times[-1])
            J[times >= tj, a, :] += np.where(np.array([BB[s] for s in range(nus.size)]) == 2, jump, 0.0)[None, :]
    phases = Phi[:, :, None] * f[None, None, :] + delta[None, :, :] + J
    a1, a2 = np.triu_indices(n_ant, 1)
    nbl = a1.size
    p_row = r ** 2 * it / (n_ant - 1) / nus.size
    ti = np.repeat(np.arange(times.size), nus.size * nbl)
    sp = np.tile(np.repeat(np.arange(nus.size), nbl), times.size)
    A1 = np.tile(a1, times.size * nus.size); A2 = np.tile(a2, times.size * nus.size)
    n = ti.size
    P = np.full(n, p_row)
    true_bl = phases[ti, A1, sp] - phases[ti, A2, sp]
    y = P * np.exp(1j * true_bl) + np.sqrt(P) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    order = np.lexsort((times[ti], A2, A1, sp, np.zeros(n, int)))
    vs = so.VisSummary(time=times[ti][order], obs=np.zeros(n, int), scan=scans[ti][order], spw=sp[order],
                       a1=A1[order], a2=A2[order], y=y[order], P=P[order],
                       antenna_names=["A%02d" % k for k in range(n_ant)], S=y[order].copy(),
                       uvdist_m=np.tile(rng.uniform(10, 1000, nbl), times.size * nus.size)[order],
                       interval=np.full(n, float(it)),
                       spw_freq_hz={k: float(v) for k, v in enumerate(nus)} if with_freq else None,
                       spw_baseband=dict(BB) if with_bb else None)
    return vs, true_bl[order]


def true_coherence(vs, true_bl, applied):
    return float(abs(np.sum(vs.P * np.exp(1j * (true_bl - applied)))) / np.sum(vs.P))


def _corrected(vs0, vs, d):
    """The next state: ``d`` applied to the data of ``vs``, phi0 tracked to state 0 as production does."""
    new = dataclasses.replace(vs, y=vs.y * np.exp(-1j * d), S=vs.S * np.exp(-1j * d))
    new.track_phase(vs0)
    return new


def _stage1(vs, geom, s_rows):
    eb = [c for c in so.geometry_candidates(geom) if c["kind"] == "eb"][0]
    d1, _ = so.full_solution(vs, geom, eb, "spw", s_rows)
    return eb, d1, _corrected(vs, vs, d1)


def test_spw_mode_names_and_group_codes():
    assert so.spw_mode(False) == "spw" and so.spw_mode(True) == "all" and so.spw_mode("bb") == "bb"
    with pytest.raises(ValueError):
        so.spw_mode("polarisation")
    vs, _ = simulate(n_scans=1, n_int=4)
    assert np.array_equal(vs.group_codes("spw"), vs.spw) and np.all(vs.group_codes("all") == -1)
    codes = vs.group_codes("bb")
    assert set(codes.tolist()) == {1, 2} and np.all((codes == 1) == np.isin(vs.spw, [0, 1]))
    assert vs.baseband_known()
    f = vs.freq_factor()
    assert f[vs.spw == 0] == pytest.approx(216.0 / 225.0) and f[vs.spw == 3] == pytest.approx(234.0 / 225.0)
    plain, _ = simulate(n_scans=1, n_int=4, with_freq=False, with_bb=False)
    assert plain.freq_factor() is None and not plain.baseband_known()
    with pytest.raises(ValueError):
        plain.group_codes("bb")


def test_scaled_combined_solve_recovers_frequency_scaled_phases():
    """With phases proportional to nu_s, the scaled combined solve leaves no spw-dependent residual, the unscaled
    one leaves Phi (f_s - 1); Band 6 (+-4 %) with a 1.5 rad baseline phase: 0.06 rad. The antenna phases stay
    within (-pi, pi] of the reference antenna: a wrapped solution scaled by f_s is ambiguous by 2 pi (f_s - 1),
    the known condition of applycal 'linearPD', met by the short stages that follow stage 1."""
    vs, true_bl = simulate(n_scans=1, n_int=8, r=60.0, tau0=30.0, phi_scale=0.7, delta_rms=0.0, seed=3)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    # the shortest candidate (one solution per integration): the time variation of Phi is then not a residual
    cand = min((c for c in so.geometry_candidates(geom) if c.get("n_int")), key=lambda c: c["n_int"])
    d_scaled, _ = so.full_solution(vs, geom, cand, "all", s_rows)
    plain = dataclasses.replace(vs, spw_freq_hz=None)
    d_plain, _ = so.full_solution(plain, so.geometry(plain), cand, "all", s_rows)
    res_s = np.angle(np.exp(1j * (true_bl - d_scaled)))
    res_p = np.angle(np.exp(1j * (true_bl - d_plain)))
    rms_s = [float(np.sqrt(np.mean(res_s[vs.spw == k] ** 2))) for k in range(4)]
    rms_p = [float(np.sqrt(np.mean(res_p[vs.spw == k] ** 2))) for k in range(4)]
    assert max(rms_s) < 0.03 and max(rms_p) > 2 * max(rms_s)      # the unscaled solve leaves the edge spws worse
    assert true_coherence(vs, true_bl, d_scaled) > true_coherence(vs, true_bl, d_plain)


def test_scaled_combined_solve_refines_each_unit_on_its_own_rows():
    """Each refinement of the scaled combined solve removes the row's own unit's solution (``units.of_row``), so a
    unit is solved from its own rows alone, as gaincal solves each interval: the solve restricted to one unit's rows
    gives that unit the same solution. Scans of 8, 9 and 8 integrations (median 8) and the 4-integration candidate:
    the 9-integration scan ends in a 1-integration chunk whose solution time (48 s into the scan) is nearer to the
    scan's integration at 42 s than that integration's own unit (33 s), so applycal 'nearest' gives the row the
    neighbour's solution. Refining with that nearest solution shifts the unit before the short chunk by
    0.11 rad rms (0.21 rad at most), with no change to the other units."""
    vs, _ = simulate(n_ant=10, n_int=(8, 9, 8), r=8.0, tau0=60.0, phi_scale=1.0, delta_rms=0.0, seed=2)
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c.get("n_int") == 4][0]
    units = so.solution_units(vs, geom, cand, "all")
    assert units.n_times.tolist() == [4, 4, 4, 4, 1, 4, 4]
    lo, _, _ = so._row_nearest(units, vs.time, vs.obs, units.group[units.of_row])
    other = lo != units.of_row
    assert set(units.of_row[other].tolist()) == {3} and set(lo[other].tolist()) == {4}
    assert set((vs.time[other] - vs.time[vs.scan == 2].min()).tolist()) == {42.0}
    f = so._scaled_apply(vs, "all")
    ph, valid = so._solve_units_scaled(vs, units, vs.y, vs.P, np.ones(vs.n_rows, bool), None, 4, f)
    for u in range(units.time.size):
        ph_u, valid_u = so._solve_units_scaled(vs, units, vs.y, vs.P, units.of_row == u, None, 4, f)
        assert np.array_equal(valid_u[u], valid[u]) and valid[u].all()
        assert np.max(np.abs(np.angle(np.exp(1j * (ph_u[u] - ph[u]))))) < 1e-8


def _solve_units_scaled_nearest(vs, units, y, P, rows, refant, minblperant, f_row, n_iter=3):
    """Counterfactual refinement: remove the nearest unit's solution (applycal 'nearest', ``apply_units``)
    in place of the row's own unit's solution."""
    ph, valid = so._solve_units(vs, units, y, P, rows, refant, minblperant)
    for _ in range(n_iter):
        d, _ = so.apply_units(vs, units, ph, valid, "nearest")
        res = y * np.exp(-1j * f_row * d)
        res = np.abs(res) * np.exp(1j * np.angle(res) / f_row)
        dph, v2 = so._solve_units(vs, units, res, P, rows, refant, minblperant)
        ph = np.angle(np.exp(1j * (ph + np.where(valid & v2, dph, 0.0))))
    return ph, valid


def test_spws_in_separate_scans_combined_solution_as_coherent_as_per_spw(monkeypatch):
    """Two spws (230 and 232 GHz, two basebands) observed in separate scans at the same times, the layout of the CASA
    simulation (``tests/casa_sim.simulate_ms``, one scan per spw), 12 antennas, 3 scans of 20 integrations, seeds 1-3
    (r = 3, 2, 4): with the own-unit refinement  the true coherence of stage 2's combined
    solution is 0.993-0.997, within 0.001 of the per-spw solution; with the nearest-unit refinement it was
    0.971-0.977, G2 chose a mode without the combination every time (and for some seeds another interval, which depends on
    the numpy version and is not pinned). With the spws in shared scans (the ALMA layout) the two refinements give
    the same decision and solution."""
    monkeypatch.setitem(globals(), "NUS", (230.0e9, 232.0e9))
    monkeypatch.setitem(globals(), "BB", {0: 1, 1: 2})
    own = so._solve_units_scaled

    def run(separate, refine, seed, r):
        monkeypatch.setattr(so, "_solve_units_scaled", refine)
        vs, true_bl = simulate(n_ant=12, n_scans=3, n_int=20, r=r, seed=seed, delta_rms=0.0)
        if separate:
            vs = dataclasses.replace(vs, scan=vs.scan * 10 + vs.spw)
        rec, geom, s_rows, d1, vs1 = _stage2_record(vs, true_bl)
        cand = rec["_"]["chosen"]
        c = {m: true_coherence(vs, true_bl, d1 + so.full_solution(vs1, geom, cand, m, s_rows)[0])
             for m in ("all", "spw")}
        return rec["chosen"], rec["spw_mode"]["chosen"], c

    for seed, r in ((1, 3.0), (2, 2.0), (3, 4.0)):
        ch_new, mode_new, c_new = run(True, own, seed, r)
        ch_old, mode_old, c_old = run(True, _solve_units_scaled_nearest, seed, r)
        assert 0.992 < c_new["all"] < 0.997 and abs(c_new["all"] - c_new["spw"]) < 0.001
        assert 0.970 < c_old["all"] < 0.978 and c_old["all"] < c_old["spw"] - 0.015
        # the interval itself is a marginal choice that differs between numpy versions (seed 3: another interval under
        # numpy 1.23 and 2.1, the same under 2.3, CASA 6.7.4): only that the spws are not combined is pinned
        # (per baseband and per spw are the same solutions here)
        assert mode_old in ("bb", "spw")
        assert run(False, own, seed, r) == run(False, _solve_units_scaled_nearest, seed, r)


def test_per_baseband_units_and_gate_table():
    vs, _ = simulate(n_scans=2, n_int=6)
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c.get("n_int") == 2][0]
    u_spw = so.solution_units(vs, geom, cand, "spw")
    u_bb = so.solution_units(vs, geom, cand, "bb")
    u_all = so.solution_units(vs, geom, cand, "all")
    assert u_spw.time.size == 2 * u_bb.time.size == 4 * u_all.time.size
    assert set(u_bb.group.tolist()) == {1, 2}
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    snr = {m: np.median(so.unit_snr(vs, so.solution_units(vs, geom, cand, m), s_rows)) for m in ("spw", "bb", "all")}
    assert snr["bb"] == pytest.approx(snr["spw"] * np.sqrt(2), rel=0.05)
    assert snr["all"] == pytest.approx(snr["spw"] * 2, rel=0.05)
    gt = so.gate_table(vs, geom, cand, s_rows, "bb")
    # a per-baseband table: rows labelled with spw 0 (baseband 1) and spw 2 (baseband 2)
    t = gt.time[np.isfinite(gt.time)]
    res = so.caltable_gate(gt, np.concatenate([t, t]), np.zeros(2 * t.size, int),
                           np.concatenate([np.zeros(t.size, int), np.full(t.size, 2)]), np.zeros(2 * t.size, int),
                           spw_baseband=vs.spw_baseband)
    assert res["unmatched"] == 0


def test_spwmap_from_baseband_labels():
    m = so.spwmap_from_baseband_labels({0: [0, 2], 1: [5, 7]}, {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]},
                                       {0: 1, 1: 1, 2: 2, 3: 2, 4: 1, 5: 1, 6: 2, 7: 2}, 8)
    assert m["global"] == [0, 0, 2, 2, 5, 5, 7, 7] and m["per_observation"][1] == [0, 1, 2, 3, 5, 5, 7, 7]
    assert m["missing"] == {}
    m2 = so.spwmap_from_baseband_labels({0: [0]}, {0: [0, 1, 2, 3]}, {0: 1, 1: 1, 2: 2, 3: 2}, 4)
    assert m2["global"] == [0, 0, 2, 3] and m2["missing"] == {0: [2]} and m2["relabel"] == {}
    # the lowest spw of baseband 1 without rows in some interval: gaincal labelled those solutions spw 1 ->
    # relabelled to 0 (as spwmap_from_labels does per observation), so that the map reaches every solution
    m3 = so.spwmap_from_baseband_labels({0: [0, 1, 2]}, {0: [0, 1, 2, 3]}, {0: 1, 1: 1, 2: 2, 3: 2}, 4)
    assert m3["global"] == [0, 0, 2, 2] and m3["relabel"] == {"0:1": ([1], 0)}


def test_frequency_factor_per_baseband():
    vs, _ = simulate(n_scans=1, n_int=2)
    f_all = vs.freq_factor()
    f_bb = vs.freq_factor(vs.group_codes("bb"))
    assert f_all[vs.spw == 0] == pytest.approx(216.0 / 225.0)
    assert f_bb[vs.spw == 0] == pytest.approx(216.0 / 217.0) and f_bb[vs.spw == 3] == pytest.approx(234.0 / 233.0)
    assert so._scaled_apply(vs, "bb") is not None and so._scaled_apply(vs, "spw") is None


def _stage2_record(vs, true_bl, seed_note="", **kw):
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    eb, d1, vs1 = _stage1(vs, geom, s_rows)
    chain = [so.StageSolve(1, eb, vs, s_rows, 0.0, combine_spw="spw")]
    rec = so.evaluate_stage(2, vs1, chain, geom, combine_spw="all", spw_modes=("bb", "spw"), **kw)
    return rec, geom, s_rows, d1, vs1


def test_combined_default_is_kept_without_window_specific_variation():
    vs, true_bl = simulate(seed=5)
    rec, geom, s_rows, d1, vs1 = _stage2_record(vs, true_bl)
    sm = rec["spw_mode"]
    assert sm["default"] == "all" and sm["chosen"] == "all" and rec["chosen_combine_spw"] == "all"
    for alt in ("bb", "spw"):
        e = sm["alternatives"][alt]
        assert e["scored"] and not e["adopt"] and e["delta_corr"] < so.SPW_MODE_FLOOR
    assert rec["decision"] == "apply"


def test_per_baseband_solve_is_adopted_for_a_baseband_phase_step():
    vs, true_bl = simulate(seed=5, jump=1.2)
    rec, geom, s_rows, d1, vs1 = _stage2_record(vs, true_bl)
    sm = rec["spw_mode"]
    assert sm["alternatives"]["bb"]["adopt"] and sm["chosen"] == "bb" and rec["chosen_combine_spw"] == "bb"
    assert "per baseband" in rec["chosen_reason"]
    cand_rec = rec["candidates"][[c["label"] for c in rec["candidates"]].index(rec["chosen"])]
    assert cand_rec["g2"]["spw_mode"] == "bb" and cand_rec["g2_default_mode"]["spw_mode"] == "all"
    assert cand_rec["g2"]["C_held"] == sm["alternatives"]["bb"]["C_held"]
    cand = rec["_"]["chosen"]
    c_bb = true_coherence(vs, true_bl, d1 + so.full_solution(vs1, geom, cand, "bb", s_rows)[0])
    c_all = true_coherence(vs, true_bl, d1 + so.full_solution(vs1, geom, cand, "all", s_rows)[0])
    assert c_bb > c_all + 0.005                                   # the truth agrees with the decision


def test_alternatives_need_the_information_they_use():
    vs, true_bl = simulate(seed=5, with_bb=False)
    rec, *_ = _stage2_record(vs, true_bl)
    assert rec["spw_mode"]["alternatives"]["bb"] == {"scored": False, "reason": "no baseband information, or one baseband"}
    assert rec["spw_mode"]["alternatives"]["spw"]["scored"]


def test_constants_stage_recovers_an_incoherent_stage_1():
    """A strong atmosphere makes the EB-long per-spw stage 1 incoherent, so its per-spw constants are wrong and
    the combined short stage inherits them; the per-spw constants re-measured afterwards (only_eb) recover."""
    vs, true_bl = simulate(seed=7, phi_scale=2.0, r=2.5)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    eb, d1, vs1 = _stage1(vs, geom, s_rows)
    cand = [c for c in so.geometry_candidates(geom) if c.get("n_int") == 5][0]
    d2, _ = so.full_solution(vs1, geom, cand, "all", s_rows)
    vs2 = _corrected(vs, vs1, d2)
    chain = [so.StageSolve(1, eb, vs, s_rows, 0.0, combine_spw="spw"),
             so.StageSolve(2, cand, vs1, s_rows, 0.0, combine_spw="all")]
    rec = so.evaluate_stage(3, vs2, chain, geom, combine_spw="spw", only_eb=True)
    assert [c["kind"] for c in rec["candidates"]] == ["eb"] and rec["decision"] == "apply"
    d3, _ = so.full_solution(vs2, geom, eb, "spw", s_rows)
    before = true_coherence(vs, true_bl, d1 + d2)
    after = true_coherence(vs, true_bl, d1 + d2 + d3)
    assert before < 0.95 and after > before + 0.02 and after > 0.97


def test_constants_stage_after_a_sound_stage_1_is_adopted_only_on_its_held_out_gain():
    """The constants stage finds +0.00084 (5.2 sigma) on held-out data after stage 1 at phi_scale 0.4.
    Phase-stage acceptance depends on significance."""
    vs, true_bl = simulate(seed=9, phi_scale=0.4, r=4.0)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    eb, d1, vs1 = _stage1(vs, geom, s_rows)
    cand = [c for c in so.geometry_candidates(geom) if c.get("n_int") == 5][0]
    d2, _ = so.full_solution(vs1, geom, cand, "all", s_rows)
    vs2 = _corrected(vs, vs1, d2)
    chain = [so.StageSolve(1, eb, vs, s_rows, 0.0, combine_spw="spw"),
             so.StageSolve(2, cand, vs1, s_rows, 0.0, combine_spw="all")]
    rec = so.evaluate_stage(3, vs2, chain, geom, combine_spw="spw", only_eb=True)
    g2 = rec["candidates"][0]["g2"]
    assert abs(g2["improvement_corr"]) < 0.01                      # small: the constants were sound
    assert rec["decision"] == ("apply" if g2["improvement_corr"] > g2["sigma"] else "stop")


# ---------------------------------------------------------------------------
# The reference frequency of a combined-spw solve
# ---------------------------------------------------------------------------
# Two simulated EBs with different spw centres and bandwidths.
EB_SPW_CENTRES = {0: 224.875e9, 1: 226.046875e9, 2: 240.9375e9, 3: 215.75e9, 4: 217.21875e9, 5: 231.375e9}
EB_SPW_BANDWIDTHS = {0: 2.0e9, 1: 0.125e9, 2: 2.0e9, 3: 2.0e9, 4: 0.5e9, 5: 1.0e9}


def _bw_mean(spws):
    return sum(EB_SPW_CENTRES[s] * EB_SPW_BANDWIDTHS[s] for s in spws) / sum(EB_SPW_BANDWIDTHS[s] for s in spws)


def test_bandwidth_weighted_frequency_is_what_gaincal_writes_for_one_eb():
    """nu_ref = sum nu_s B_s / sum B_s: gaincal(combine='spw') wrote 232.69839 and 220.42411 GHz into the label of
    each EB solved alone (CASA 6.5.6 and 6.7.4). The arithmetic means of the centres are
    230.620 and 221.448 GHz. Without bandwidths the weights are equal."""
    assert so.bandwidth_weighted_frequency([0, 1, 2], EB_SPW_CENTRES, EB_SPW_BANDWIDTHS) == pytest.approx(232.69839e9, abs=5e3)
    assert so.bandwidth_weighted_frequency([5, 3, 4, 3], EB_SPW_CENTRES, EB_SPW_BANDWIDTHS) == pytest.approx(220.42411e9, abs=5e3)
    arith = float(np.mean([EB_SPW_CENTRES[s] for s in (0, 1, 2)]))
    assert so.bandwidth_weighted_frequency([0, 1, 2], EB_SPW_CENTRES) == pytest.approx(arith)
    assert so.bandwidth_weighted_frequency([0, 1, 2], EB_SPW_CENTRES, {0: 2e9}) == pytest.approx(arith)   # one missing
    assert abs(arith - 232.69839e9) > 2e9
    with pytest.raises(ValueError):
        so.bandwidth_weighted_frequency([], EB_SPW_CENTRES, EB_SPW_BANDWIDTHS)


def test_label_reference_frequencies_one_value_per_eb_and_baseband():
    """Every label gets the bandwidth-weighted mean of the spws mapped to it in its own observation: per EB for a
    combined table (gaincal itself wrote the mean of all six spws into label 0 and left label 3 at 215.75 GHz),
    per EB and baseband for a per-baseband table; a baseband without a label in an observation is left out."""
    labels = {0: [0], 1: [3]}
    spws = {0: [0, 1, 2], 1: [3, 4, 5]}
    rec = so.spwmap_from_labels(labels, spws, 6)
    ref = so.label_reference_frequencies(rec["per_observation"], labels, spws, EB_SPW_CENTRES, EB_SPW_BANDWIDTHS)
    assert set(ref["labels"]) == {0, 3} and ref["conflicts"] == {}
    assert ref["labels"][0]["nu_ref_hz"] == pytest.approx(_bw_mean([0, 1, 2]))
    assert ref["labels"][3]["nu_ref_hz"] == pytest.approx(_bw_mean([3, 4, 5]))
    assert ref["labels"][3]["observations"] == [1] and ref["labels"][3]["spws"] == [3, 4, 5]
    assert abs(ref["labels"][0]["nu_ref_hz"] - _bw_mean(range(6))) > 5e9
    bb = {0: 1, 1: 1, 2: 2, 3: 1, 4: 1, 5: 2}
    labels_bb = {0: [0, 2], 1: [3, 5]}
    m = so.spwmap_from_baseband_labels(labels_bb, spws, bb, 6)
    ref = so.label_reference_frequencies(m["per_observation"], labels_bb, spws, EB_SPW_CENTRES, EB_SPW_BANDWIDTHS)
    assert {k: v["spws"] for k, v in ref["labels"].items()} == {0: [0, 1], 2: [2], 3: [3, 4], 5: [5]}
    assert ref["labels"][0]["nu_ref_hz"] == pytest.approx(_bw_mean([0, 1]))
    assert ref["labels"][5]["nu_ref_hz"] == pytest.approx(EB_SPW_CENTRES[5])
    # observation 1 without a solution in baseband 2: spw 5 maps to itself and gets no value
    m = so.spwmap_from_baseband_labels({0: [0, 2], 1: [3]}, spws, bb, 6)
    ref = so.label_reference_frequencies(m["per_observation"], {0: [0, 2], 1: [3]}, spws, EB_SPW_CENTRES, EB_SPW_BANDWIDTHS)
    assert set(ref["labels"]) == {0, 2, 3}


def test_label_reference_frequencies_shared_label_of_merged_setups():
    """concat merged the spws of three EBs of one setup (labels 0, 1, 1): the label shared by observations 1 and 2
    gets one value; when spw 0 has no data in observation 2 their values differ, the union's value is written and
    the conflict is listed with each observation's own value."""
    freq = {0: 230.0e9, 1: 232.0e9}
    bw = {0: 2.0e9, 1: 0.5e9}
    labels = {0: [0], 1: [1], 2: [1]}
    same = {0: [0, 1], 1: [0, 1], 2: [0, 1]}
    rec = so.spwmap_from_labels(labels, same, 2)
    ref = so.label_reference_frequencies(rec["per_observation"], labels, same, freq, bw)
    want = (230.0 * 2.0 + 232.0 * 0.5) / 2.5 * 1e9
    assert ref["conflicts"] == {}
    assert ref["labels"][1]["observations"] == [1, 2] and ref["labels"][1]["nu_ref_hz"] == pytest.approx(want)
    assert ref["labels"][0]["nu_ref_hz"] == pytest.approx(want)
    part = {0: [0, 1], 1: [0, 1], 2: [1]}
    ref = so.label_reference_frequencies(rec["per_observation"], labels, part, freq, bw)
    assert ref["conflicts"] == {1: {1: pytest.approx(want), 2: pytest.approx(232.0e9)}}
    assert ref["labels"][1]["nu_ref_hz"] == pytest.approx(want) and ref["labels"][1]["spws"] == [0, 1]


# a wide continuum spw (0) shared by three EBs (concat merged it) and each EB's own narrow spw (ASEBI's
# test_casa_lines setup): gaincal labels every EB's combined solution with spw 0
SHARED_FREQ = {0: 232.0e9, 1: 216.0e9, 2: 245.0e9, 3: 228.0e9}
SHARED_BW = {0: 2.0e9, 1: 0.5e9, 2: 1.0e9, 3: 0.5e9}


def test_shared_label_of_different_reference_frequencies_is_separated():
    """When EBs with different reference frequencies share an spw label, the lowest observation
    keeps it. Every other EB's solutions move to one of its own unused spws. After the
    relabel every label serves one value (no conflict, nothing to warn), equal to G2's per-EB nu_ref, and applycal
    runs per observation (no single map)."""
    spws = {0: [0, 1], 1: [0, 2], 2: [0, 3]}
    labels = {0: [0], 1: [0], 2: [0]}
    rec = so.spwmap_from_labels(labels, spws, 4)
    assert set(so.label_reference_frequencies(rec["per_observation"], labels, spws, SHARED_FREQ,
                                              SHARED_BW)["conflicts"][0]) == {0, 1, 2}
    sep = so.separate_shared_labels(rec["per_observation"], labels, spws, SHARED_FREQ, SHARED_BW, range(4))
    nu = {o: so.bandwidth_weighted_frequency(sp, SHARED_FREQ, SHARED_BW) for o, sp in spws.items()}
    assert [(m["observation"], m["from"], m["to"]) for m in sep["moves"]] == [(1, 0, 2), (2, 0, 3)]
    assert [m["nu_ref_hz"] for m in sep["moves"]] == [pytest.approx(nu[1]), pytest.approx(nu[2])]
    after = {0: [0], 1: [2], 2: [3]}
    rec2 = so.spwmap_from_labels(after, spws, 4)
    assert rec2["global"] is None and rec2["per_observation"] == {0: [0, 0, 2, 3], 1: [2, 1, 2, 3], 2: [3, 1, 2, 3]}
    ref = so.label_reference_frequencies(rec2["per_observation"], after, spws, SHARED_FREQ, SHARED_BW)
    assert ref["conflicts"] == {}
    assert {k: (v["observations"], v["nu_ref_hz"]) for k, v in ref["labels"].items()} == {
        0: ([0], pytest.approx(nu[0])), 2: ([1], pytest.approx(nu[1])), 3: ([2], pytest.approx(nu[2]))}
    # equal values keep sharing (merged identical setups, labels 0, 1, 1)
    same = {o: [0, 1] for o in range(3)}
    r = so.spwmap_from_labels({0: [0], 1: [1], 2: [1]}, same, 2)
    assert so.separate_shared_labels(r["per_observation"], {0: [0], 1: [1], 2: [1]}, same, SHARED_FREQ,
                                     SHARED_BW)["moves"] == []


def test_shared_label_separation_choice_of_the_new_label():
    """The new label: one of the moved EB's own spws mapped to the label, data of no other observation first, lowest
    first, within ``free``; the lowest observation keeps the label unless another cannot move; a cluster without a
    free spw stays (the union's value and a warned conflict); equal values move together; per baseband the new
    label is a spw of the same baseband."""
    spws = {0: [0, 1, 2], 1: [0, 1, 2, 5]}
    f, bw = {**SHARED_FREQ, 2: 233.0e9, 5: 250.0e9}, {**SHARED_BW, 2: 2.0e9, 5: 2.0e9}
    r = so.spwmap_from_labels({0: [0], 1: [0]}, spws, 6)
    assert [(m["observation"], m["to"]) for m in so.separate_shared_labels(
        r["per_observation"], {0: [0], 1: [0]}, spws, f, bw)["moves"]] == [(1, 5)]
    assert [(m["observation"], m["to"]) for m in so.separate_shared_labels(
        r["per_observation"], {0: [0], 1: [0]}, spws, f, bw, free=[0, 1, 2, 3, 4])["moves"]] == [(1, 1)]
    spws = {0: [0, 3], 1: [0]}
    r = so.spwmap_from_labels({0: [0], 1: [0]}, spws, 4)
    assert [(m["observation"], m["to"]) for m in so.separate_shared_labels(
        r["per_observation"], {0: [0], 1: [0]}, spws, SHARED_FREQ, SHARED_BW)["moves"]] == [(0, 3)]
    labels = {0: [0], 1: [1], 2: [1]}
    part = {0: [0, 1], 1: [0, 1], 2: [1]}
    r = so.spwmap_from_labels(labels, {o: [0, 1] for o in range(3)}, 2)
    assert so.separate_shared_labels(r["per_observation"], labels, part, SHARED_FREQ, SHARED_BW)["moves"] == []
    assert set(so.label_reference_frequencies(r["per_observation"], labels, part, SHARED_FREQ,
                                              SHARED_BW)["conflicts"]) == {1}
    spws = {0: [0, 1], 1: [0, 2], 2: [0, 2]}
    r = so.spwmap_from_labels({o: [0] for o in range(3)}, spws, 4)
    assert [(m["observation"], m["to"]) for m in so.separate_shared_labels(
        r["per_observation"], {o: [0] for o in range(3)}, spws, SHARED_FREQ, SHARED_BW)["moves"]] == [(1, 2), (2, 2)]
    # Two identical tunings have different spw IDs because concat did not merge them. The new label
    # must be a spw of every EB it serves, so the cluster is split by its EBs' spws and each part moves to its own
    f, bw = {**SHARED_FREQ, 3: SHARED_FREQ[2]}, {**SHARED_BW, 3: SHARED_BW[2]}
    spws = {0: [0, 1], 1: [0, 2], 2: [0, 3]}
    r = so.spwmap_from_labels({o: [0] for o in range(3)}, spws, 4)
    assert so.bandwidth_weighted_frequency(spws[1], f, bw) == so.bandwidth_weighted_frequency(spws[2], f, bw)
    mv = so.separate_shared_labels(r["per_observation"], {o: [0] for o in range(3)}, spws, f, bw)["moves"]
    assert [(m["observation"], m["to"]) for m in mv] == [(1, 2), (2, 3)]
    assert all(m["to"] in spws[m["observation"]] for m in mv)
    bb = {0: 1, 1: 1, 2: 2, 3: 1, 4: 2}
    spws = {0: [0, 1, 2], 1: [0, 3, 4]}
    labels = {0: [0, 2], 1: [0, 4]}
    f = {0: 232.0e9, 1: 216.0e9, 2: 218.0e9, 3: 245.0e9, 4: 247.0e9}
    b = {0: 2.0e9, 1: 0.5e9, 2: 2.0e9, 3: 1.0e9, 4: 2.0e9}
    m = so.spwmap_from_baseband_labels(labels, spws, bb, 5)
    mv = so.separate_shared_labels(m["per_observation"], labels, spws, f, b)["moves"]
    assert [(x["observation"], x["from"], x["to"]) for x in mv] == [(1, 0, 3)]
    m2 = so.spwmap_from_baseband_labels({0: [0, 2], 1: [3, 4]}, spws, bb, 5)
    assert m2["per_observation"][1] == [3, 1, 2, 3, 4] and not m2["missing"]
    ref = so.label_reference_frequencies(m2["per_observation"], {0: [0, 2], 1: [3, 4]}, spws, f, b)
    assert ref["conflicts"] == {} and ref["labels"][3]["nu_ref_hz"] == pytest.approx(
        so.bandwidth_weighted_frequency([0, 3], f, b))


def test_freq_factor_uses_the_bandwidth_weighted_reference_of_the_table():
    """G2's scaling nu_s / nu_ref uses the same nu_ref as the label of the table (bandwidth-weighted; per
    baseband for the per-baseband mode), so G2 predicts the application of the table it scores."""
    vs, _ = simulate(n_scans=1, n_int=4)
    bw = {0: 2.0e9, 1: 0.5e9, 2: 2.0e9, 3: 1.0e9}
    vb = dataclasses.replace(vs, spw_bandwidth_hz=bw)
    nus = dict(enumerate(NUS))
    ref_all = sum(nus[s] * bw[s] for s in range(4)) / sum(bw.values())
    f = vb.freq_factor()
    for s in range(4):
        assert f[vb.spw == s] == pytest.approx(NUS[s] / ref_all)
    f_bb = vb.freq_factor(vb.group_codes("bb"))
    ref_bb2 = (nus[2] * 2.0 + nus[3] * 1.0) / 3.0
    assert f_bb[vb.spw == 3] == pytest.approx(NUS[3] / ref_bb2)
    # the table's label value is the same number
    ref = so.label_reference_frequencies({0: [0, 0, 0, 0]}, {0: [0]}, {0: [0, 1, 2, 3]}, nus, bw)
    assert ref["labels"][0]["nu_ref_hz"] == pytest.approx(NUS[1] / float(f[vb.spw == 1][0]))
    # Without bandwidths, use the arithmetic mean.
    assert vs.freq_factor()[vs.spw == 0] == pytest.approx(NUS[0] / np.mean(NUS))


def test_combined_solve_reference_frequencies_of_the_fixed_schedule():
    """The fixed schedule with spw in a user combine: one gaincal combined every spw with data of each observation,
    so every label of that observation (including a second label of some intervals) gets the bandwidth-weighted
    mean of all its spws with data, whatever spwmap applies it; an observation without data gives no value; a label
    shared by observations with different values gets the union's value and is listed (warned: the fixed schedule
    applies the user's spwmap, so the label is not separated)."""
    ref = so.combined_solve_reference_frequencies({0: [0], 1: [3, 4]}, {0: [0, 1, 2], 1: [3, 4, 5]}, EB_SPW_CENTRES, EB_SPW_BANDWIDTHS)
    assert ref["conflicts"] == {} and set(ref["labels"]) == {0, 3, 4}
    assert ref["labels"][0]["nu_ref_hz"] == pytest.approx(_bw_mean([0, 1, 2]))
    assert ref["labels"][3]["nu_ref_hz"] == ref["labels"][4]["nu_ref_hz"] == pytest.approx(_bw_mean([3, 4, 5]))
    assert ref["labels"][4]["spws"] == [3, 4, 5] and ref["labels"][4]["observations"] == [1]
    ref = so.combined_solve_reference_frequencies({0: [0], 1: [3]}, {0: [0, 1, 2]}, EB_SPW_CENTRES, EB_SPW_BANDWIDTHS)
    assert set(ref["labels"]) == {0}
    freq, bw = {0: 230.0e9, 1: 232.0e9}, {0: 2.0e9, 1: 0.5e9}
    want = (230.0 * 2.0 + 232.0 * 0.5) / 2.5 * 1e9
    ref = so.combined_solve_reference_frequencies({0: [0], 1: [0]}, {0: [0, 1], 1: [1]}, freq, bw)
    assert ref["conflicts"] == {0: {0: pytest.approx(want), 1: pytest.approx(232.0e9)}}
    assert ref["labels"][0]["nu_ref_hz"] == pytest.approx(want) and ref["labels"][0]["observations"] == [0, 1]


# ---- stage 1 with the spws combined when per spw fails G1 ----

def test_stage1_falls_back_to_the_combined_solve_when_per_spw_fails_g1():
    """Per spw the EB solution is below G1 (4 spws share the SNR), combined it passes: stage 1 is evaluated and
    solved combined, and the record keeps both G1 medians."""
    vs, _ = simulate(seed=3, r=0.4)
    geom = so.geometry(vs)
    rec = so.evaluate_stage(1, vs, [], geom, combine_spw="spw")
    fb = rec["stage1_spw_fallback"]
    assert fb["used"] and not fb["per_spw"]["pass"] and fb["combined"]["pass"]
    assert fb["per_spw"]["snr_median"] < so.G1_SNR_MIN <= fb["combined"]["snr_median"]
    assert rec["decision"] != "stop" and rec["_"]["chosen_mode"] == "all" and rec["chosen_combine_spw"] == "all"
    assert rec["measured"]["combine_spw"] == "all"
    # the same candidates and numbers as a stage 1 asked combined from the start
    direct = so.evaluate_stage(1, vs, [], geom, combine_spw="all")
    assert "stage1_spw_fallback" not in direct
    assert rec["candidates"][-1]["g1"]["snr_median"] == pytest.approx(direct["candidates"][-1]["g1"]["snr_median"])
    assert fb["combined"]["snr_median"] == pytest.approx(direct["candidates"][-1]["g1"]["snr_median"])
    assert rec["decision"] == direct["decision"]
    assert "spws combined" in rec["reason"]


def test_stage1_per_spw_that_passes_g1_is_unchanged():
    vs, _ = simulate(seed=3, r=0.8)
    geom = so.geometry(vs)
    rec = so.evaluate_stage(1, vs, [], geom, combine_spw="spw")
    assert "stage1_spw_fallback" not in rec
    assert rec["_"]["chosen_mode"] == "spw" and rec["candidates"][-1]["g1"]["pass"]


def test_stage1_stops_when_the_combined_solve_also_fails_g1():
    vs, _ = simulate(seed=3, r=0.2)
    geom = so.geometry(vs)
    rec = so.evaluate_stage(1, vs, [], geom, combine_spw="spw")
    fb = rec["stage1_spw_fallback"]
    assert not fb["used"] and not fb["combined"]["pass"] and fb["combined"]["snr_median"] < so.G1_SNR_MIN
    assert rec["decision"] == "stop" and rec["chosen"] is None
    assert "per spw" in rec["reason"] and "spws combined" in rec["reason"]
    assert rec["measured"]["combine_spw"] == "spw"


def test_no_fallback_for_the_constants_stage_one_spw_a_combined_or_a_forced_per_spw_stage_1():
    vs, _ = simulate(seed=3, r=0.4)
    geom = so.geometry(vs)
    assert "stage1_spw_fallback" not in so.evaluate_stage(1, vs, [], geom, combine_spw="spw", only_eb=True)
    assert "stage1_spw_fallback" not in so.evaluate_stage(1, vs, [], geom, combine_spw="all")
    assert "stage1_spw_fallback" not in so.evaluate_stage(2, vs, [], geom, combine_spw="spw")
    forced = so.evaluate_stage(1, vs, [], geom, combine_spw="spw", spw_fallback=False)
    assert forced["decision"] == "stop" and "stage1_spw_fallback" not in forced
    one = sim.simulate(n_spw=1, r=0.08, seed=3)[0]
    rec = so.evaluate_stage(1, one, [], so.geometry(one), combine_spw="spw")
    assert rec["decision"] == "stop" and "stage1_spw_fallback" not in rec
