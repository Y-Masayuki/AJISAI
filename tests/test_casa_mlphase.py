"""
ML phase tables written into gaincal tables and applied by applycal.

Marked ``casa``. On a simulated MS whose MODEL_DATA is the noise-free, phase-free simulation of the same sky:

* a gaincal skeleton (same solint and combine, minsnr 0) holds the ML solution after
  ``core.write_ml_caltable``: every row matched, phases read back within 1e-6 rad, flags = the gate, SNR = z_cv,
  each row's TIME inside its solution's time coverage;
* applycal (calonly, linearPD, the label spwmap) applies exactly the phases the numpy model of the table predicts
  (``solint`` interpolation, frequency scaling nu_s / nu_ref);
* two per-antenna tables (each antenna unflagged in one table) applied together in one applycal
  (``AJISAI._applycal_tables``) correct each antenna's end of a baseline with its own table;
* the data-mode pipeline run with the defaults records the ML solver, the window walk and the per-antenna decision of
  every later stage; ``phase_solver="casa"`` brings back gaincal's tables.
"""
from __future__ import annotations

import dataclasses
import itertools
import os
import shutil
import types

import numpy as np
import pytest

pytestmark = pytest.mark.casa


def _copy_model(true_ms: str, obs_ms: str) -> None:
    import casatasks
    import casatools
    casatasks.clearcal(vis=obs_ms, addmodel=True)
    tb = casatools.table()
    tb.open(true_ms)
    try:
        d = tb.getcol("DATA")
        keys = [tb.getcol(c) for c in ("TIME", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID")]
    finally:
        tb.close()
    tb.open(obs_ms, nomodify=False)
    try:
        for c, v in zip(("TIME", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID"), keys):
            assert np.array_equal(tb.getcol(c), v)
        tb.putcol("MODEL_DATA", d)
    finally:
        tb.close()


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    from tests.casa_sim import simulate_ms
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary

    work = tmp_path_factory.mktemp("ajisai_mlphase")
    # narrow channels: CASA 6.5.6's linearPD scales spw s from the frequency of its middle channel (index nchan/2),
    # 6.7.4 and AJISAI from the mean channel frequency; with 250 MHz channels that is a 5e-4 relative difference
    # With 62.5 MHz channels the discrepancy stays below 1.4e-4 rad (test tolerance 5e-4 rad).
    kw = dict(nchan=(8, 8), chan_mhz=(62.5, 62.5), freq_ghz=(230.0, 245.0), scans=2, scan_s=96.0, int_s=6.0,
              seed=4, shared_scans=True)
    true_ms = simulate_ms(str(work / "true.ms"), noise="1e-6Jy", phase_rms_deg=0.0, **kw)
    obs_ms = simulate_ms(str(work / "obs.ms"), noise="10mJy", phase_rms_deg=60.0, **kw)
    _copy_model(true_ms, obs_ms)
    vs = read_vis_summary(obs_ms, None, band_halves=True)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    return {"work": work, "ms": obs_ms, "vs": vs, "geom": geom, "s_rows": s_rows}


def _gaincal(ms, tab, cand, refant, vs=None):
    """The skeleton (minsnr 0), with the reference frequency G2 scales with written into its label spw as the data
    mode does. The value written by gaincal differs between CASA versions."""
    import casatasks
    from ajisai import core
    from ajisai import solint as so
    if os.path.exists(tab):
        shutil.rmtree(tab)
    combine = ",".join(x for x in (cand["time_combine"], "spw") if x)
    casatasks.gaincal(vis=ms, caltable=tab, solint=cand["gaincal_solint"], combine=combine, refant=refant,
                      minsnr=0.0, minblperant=4, gaintype="T", calmode="p")
    if vs is not None:
        spws = sorted(int(x) for x in np.unique(vs.spw))
        ref = so.label_reference_frequencies({0: [0] * (max(spws) + 1)}, {0: [0]}, {0: spws}, vs.spw_freq_hz,
                                             vs.spw_bandwidth_hz)
        core.AJISAI._put_reference_frequencies(tab, ref)
    return tab


def _cand(geom, n):
    from ajisai import solint as so
    return [c for c in so.geometry_candidates(geom) if c["kind"] == "int" and c["n_int"] == n][0]


def _ms_rows(ms):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        cols = {c: tb.getcol(c) for c in ("TIME", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID", "DATA",
                                          "CORRECTED_DATA")}
    finally:
        tb.close()
    tb.open(ms + "/DATA_DESCRIPTION")
    try:
        dd_spw = tb.getcol("SPECTRAL_WINDOW_ID")
    finally:
        tb.close()
    cols["SPW"] = dd_spw[cols["DATA_DESC_ID"]]
    return cols


def _applied_phase(cols):
    """Per MS row the phase applycal applied, -arg(CORRECTED DATA*) averaged over channels and polarisations."""
    c = cols["CORRECTED_DATA"]
    d = cols["DATA"]
    return -np.angle(np.sum(c * np.conj(d) / np.maximum(np.abs(d) ** 2, 1e-30), axis=(0, 1)))


def _expected(vs, geom, sols_by_ant, unwrap=False):
    """The phase per summary row of applycal 'calonly' with each antenna's own table (antenna rule). Two forms of
    linearPD's interpolation: the wrapped difference of the bracketing solutions scaled by nu_s / nu_ref
    (``unwrap=False``: CASA 6.5.x, AJISAI's model) and the antenna's good solutions unwrapped in time first
    (``unwrap=True``: CASA 6.7.4 shifts a row by 2 pi (1 - nu_s / nu_ref) when the phase crosses +-pi)."""
    from ajisai import solint as so
    f = vs.freq_factor()
    th = [np.zeros(vs.n_rows), np.zeros(vs.n_rows)]
    for sol, ants in sols_by_ant:
        units = sol["units"]
        lo, hi, fr = so._row_weights(vs, units, "linear")
        member = np.zeros(vs.n_ant, bool)
        member[list(ants)] = True
        ph = sol["ph"]
        if unwrap:
            ph = ph.copy()
            for o in np.unique(units.obs):
                order = np.flatnonzero(units.obs == o)
                order = order[np.argsort(units.time[order])]
                for a in range(vs.n_ant):
                    g = order[sol["good"][order, a]]
                    if g.size > 1:
                        ph[g, a] = np.unwrap(sol["ph"][g, a])
        for k, a in enumerate((vs.a1, vs.a2)):
            p, ok = so._row_values(ph, sol["good"], lo, hi, fr, a, phase=True)
            if unwrap:
                has = lo >= 0
                lo_, hi_ = np.where(has, lo, 0), np.where(has, hi, 0)
                p = np.where(ok, ph[lo_, a] + fr * (ph[hi_, a] - ph[lo_, a]), 0.0)
            th[k] = np.where(member[a], np.where(ok, p, 0.0), th[k])
    return f * (th[0] - th[1])


def _diff_either(ms, vs, geom, sols_by_ant):
    d0 = _compare(ms, vs, _expected(vs, geom, sols_by_ant))
    d1 = _compare(ms, vs, _expected(vs, geom, sols_by_ant, unwrap=True))
    return np.minimum(np.abs(d0), np.abs(d1))


def _compare(ms, vs, expected):
    cols = _ms_rows(ms)
    got = _applied_phase(cols)
    key = {(int(s), int(a), int(b), round(float(t), 3)): i
           for i, (s, a, b, t) in enumerate(zip(vs.spw, vs.a1, vs.a2, vs.time))}
    idx = np.array([key.get((int(s), int(a), int(b), round(float(t), 3)), -1)
                    for s, a, b, t in zip(cols["SPW"], cols["ANTENNA1"], cols["ANTENNA2"], cols["TIME"])])
    m = idx >= 0
    assert m.sum() == vs.n_rows
    diff = np.angle(np.exp(1j * (got[m] - expected[idx[m]])))
    return diff


def test_ml_table_write_and_apply(sim):
    import casatasks
    import casatools
    from ajisai import core
    from ajisai import mlphase as ml

    vs, geom = sim["vs"], sim["geom"]
    cand = _cand(geom, 2)
    sol = ml.solve_candidate(vs, geom, cand, "all", sim["s_rows"], 0, 4)
    assert sol["good"].sum() > 0.8 * sol["valid"].sum()
    tab = _gaincal(sim["ms"], str(sim["work"] / "ml_n2.T"), cand, vs.antenna_names[0], vs)
    chk = core.write_ml_caltable(tab, vs, sol, "all", geom.int_time, 0)
    assert chk["pass"], chk
    assert chk["unmatched_rows"] == 0 and chk["units_without_row"] == 0
    assert chk["roundtrip_max_rad"] <= 1e-6 and chk["rows_outside_unit_coverage"] == 0
    # SNR = z_cv on the solution rows
    tb = casatools.table()
    tb.open(tab)
    try:
        snr = tb.getcol("SNR")
        ant = tb.getcol("ANTENNA1")
        t = tb.getcol("TIME")
        labels = sorted(set(int(x) for x in tb.getcol("SPECTRAL_WINDOW_ID")))
    finally:
        tb.close()
    j, ok, _ = ml.match_rows(sol["units"], geom.int_time, t, np.zeros(t.size, int), np.zeros(t.size, int), ant,
                             vs.n_ant)
    s_ = ok & sol["valid"][np.where(ok, j, 0), ant]
    np.testing.assert_allclose(snr[0, 0, s_], sol["z"][j[s_], ant[s_]], rtol=1e-6)
    assert labels == [0]
    ms = str(sim["work"] / "apply1.ms")
    if os.path.exists(ms):
        shutil.rmtree(ms)
    shutil.copytree(sim["ms"], ms)
    casatasks.applycal(vis=ms, gaintable=[tab], spwmap=[[0, 0]], interp=["linearPD"], applymode="calonly",
                       calwt=[False], flagbackup=False)
    diff = _diff_either(ms, vs, geom, [(sol, range(vs.n_ant))])
    assert np.max(diff) < 2e-3, np.max(diff)
    shutil.rmtree(ms)


def test_applycal_and_the_held_out_test_use_the_same_phase_on_a_baseline_with_one_solved_end(sim):
    """Flagged solutions of some antennas: calonly applies the solution of the other end alone, and
    ``solint.apply_units`` (the held-out test) gives the same phase on every row, both without the common phase."""
    import casatasks
    from ajisai import core
    from ajisai.commonphase import centered, remove_common_phase
    from ajisai import mlphase as ml
    from ajisai import solint as so

    vs, geom = sim["vs"], sim["geom"]
    cand = _cand(geom, 4)
    sol = dict(ml.solve_candidate(vs, geom, cand, "all", sim["s_rows"], 0, 4))
    units = sol["units"]
    rng = np.random.default_rng(5)
    sol["ph"] = rng.uniform(-1.2, 1.2, sol["ph"].shape)
    good = np.ones(sol["ph"].shape, bool)
    good[:, 3] = False                                    # one antenna without any solution,
    good[units.time.size // 2, 6] = False                 # one without a single solution,
    good &= (rng.uniform(size=good.shape) > 0.1)          # and some at random
    sol["good"] = good & sol["valid"]
    tab = _gaincal(sim["ms"], str(sim["work"] / "one_end.T"), cand, vs.antenna_names[0], vs)
    chk = core.write_ml_caltable(tab, vs, sol, "all", geom.int_time, 0)
    assert chk["roundtrip_max_rad"] <= 1e-6
    remove_common_phase([tab], sim["ms"])
    d, ok = so.apply_units(vs, units, centered(sol["ph"], sol["good"]), sol["good"])
    e1, e2 = (so.apply_units(dataclasses.replace(vs, a1=a, a2=np.full(vs.n_rows, 3)), units, sol["ph"], sol["good"])[1]
              for a in (vs.a1, vs.a2))
    assert (e1 ^ e2).sum() > 100 and np.array_equal(ok, e1 | e2)
    ms = str(sim["work"] / "apply_one_end.ms")
    shutil.copytree(sim["ms"], ms)
    casatasks.applycal(vis=ms, gaintable=[tab], spwmap=[[0, 0]], interp=["linearPD"], applymode="calonly",
                       calwt=[False], flagbackup=False)
    assert np.max(np.abs(_compare(ms, vs, vs.freq_factor() * d))) < 2e-3
    shutil.rmtree(ms)


def test_per_antenna_tables_in_one_applycal(sim):
    from ajisai import core
    from ajisai import mlphase as ml

    vs, geom = sim["vs"], sim["geom"]
    ca, cb = _cand(geom, 2), _cand(geom, 4)
    grp_a, grp_b = list(range(0, 8)), list(range(8, vs.n_ant))
    tables, sols = [], []
    for c, grp, name in ((ca, grp_a, "pa_a.T"), (cb, grp_b, "pa_b.T")):
        sol = ml.solve_candidate(vs, geom, c, "all", sim["s_rows"], 0, 4)
        tab = _gaincal(sim["ms"], str(sim["work"] / name), c, vs.antenna_names[0], vs)
        chk = core.write_ml_caltable(tab, vs, sol, "all", geom.int_time, 0, keep=grp)
        assert chk["pass"], chk
        assert chk["keep_antennas"] == [vs.antenna_names[a] for a in grp]
        tables.append((tab, {"global": [0, 0], "per_observation": {"0": [0, 0]}}))
        sols.append((sol, grp))
    ms = str(sim["work"] / "apply2.ms")
    if os.path.exists(ms):
        shutil.rmtree(ms)
    shutil.copytree(sim["ms"], ms)
    ns = types.SimpleNamespace(cfg=core.AJISAIConfig(vis=ms), _derived={})
    core.AJISAI._applycal_tables(ns, ms, tables, interp="linearPD")
    diff = _diff_either(ms, vs, geom, sols)
    assert np.max(diff) < 2e-3, np.max(diff)
    # the same with one map per observation (the path of a table that needs per-observation maps)
    tables_po = [(t, {"global": None, "per_observation": {"0": [0, 0]}}) for t, _ in tables]
    shutil.rmtree(ms)
    shutil.copytree(sim["ms"], ms)
    core.AJISAI._applycal_tables(ns, ms, tables_po, interp="linearPD")
    diff = _diff_either(ms, vs, geom, sols)
    assert np.max(diff) < 2e-3
    shutil.rmtree(ms)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from tests.casa_sim import simulate_ms
    from ajisai import GainCalConfig, ImagingConfig, selfcal_measurement

    work = tmp_path_factory.mktemp("ajisai_ml_run")
    ms = simulate_ms(str(work / "input.ms"), nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=3,
                     scan_s=120.0, int_s=6.0, noise="60mJy", phase_rms_deg=40.0, seed=3)
    crtf = work / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n")
    img = ImagingConfig(mask_mode="user", user_mask=str(crtf), niter=1000, final_depth=())
    out = {}
    for name, gc in (("ml", None),
                     ("casa", GainCalConfig(phase_solver="casa", h3_rule="ajisai", per_antenna="off"))):
        out[name] = selfcal_measurement(ms, results_dir=str(work / name), imaging=img, gaincal=gc)
    return out


def _later(aj):
    return [st for st in aj.stages if st["stage"] >= 2 and st.get("selection")
            and not st["selection"].get("constants_stage")]


def test_pipeline_records_the_ml_package(runs):
    aj = runs["ml"]
    rules = aj.justification["selfcal"]["rules"]
    assert rules["phase_solver"] == "ml" and rules["h3_rule"] == "walk_ab" and rules["per_antenna"] == "on"
    later = _later(aj)
    assert later, "the simulation evaluates at least one later stage"
    for st in later:
        sel = st["selection"]
        assert sel["phase_solver"]["loss_table"] == "ml"
        assert sel["h3"]["rule"] == "walk_ab"
        if st.get("solve"):
            assert sel["phase_solver"]["solver"] == "ml" and st["solve"]["phase_solver"] == "ml"
            assert sel["ml_table"]["write_check"]["pass"]
            assert "per_antenna" in sel and "applicable" in sel["per_antenna"]
            assert st["solve"]["tables"][0]["table"] == st["solve"]["table"]
            assert st["solve"]["tables"][0]["applycal"]["spwmap"] == st["solve"]["applycal"]["spwmap"]
            # gaincal's SNR of the applied solutions from the skeleton (the table's SNR column is z_cv)
            sc_ = st["solve"]["snr_casa"]
            assert sc_["n"] > 0 and sc_["median"] > 0 and sc_["per_observation"]
            assert st["solve"]["tables"][0]["snr_casa"]["n"] == sc_["n"]
            assert sel["ml_table"]["write_check"]["snr_casa"]["n"] == sc_["n"]
            assert st["solve"]["tables"][0]["solint"] == st["solve"]["solint"]
            assert st["solve"]["tables"][0]["combine"] == st["solve"]["combine"]
            gate = sel["g1_gate_applied"]
            assert gate["unmatched"] == 0 and gate["n_rows"] > 0


def test_casa_solver_is_reachable(runs):
    aj = runs["casa"]
    for st in _later(aj):
        sel = st["selection"]
        assert sel["phase_solver"]["solver"] == "casa" and sel["h3"]["rule"] == "ajisai"
        if st.get("solve"):
            assert st["solve"]["phase_solver"] == "casa"
            assert sel["per_antenna"]["applicable"] is False


def _check_the_common_phase(tables, combined):
    """The condition the applied tables must meet, without the fit. Per window group and polarisation, take the antennas
    that a table corrects in half or more of its solutions. With their own means over all solutions of all tables taken
    off, their mean phase is 0 in every solution, and the mean of these means is 0."""
    import casatools
    tb, read = casatools.table(), []
    for path in tables:
        tb.open(str(path))
        try:
            read.append({k: tb.getcol(k) for k in ("CPARAM", "FLAG", "SNR", "ANTENNA1", "TIME", "SPECTRAL_WINDOW_ID")})
        finally:
            tb.close()
    n_ant = max(c["ANTENNA1"].max() for c in read) + 1
    groups = [None] if combined else np.unique(np.concatenate([c["SPECTRAL_WINDOW_ID"] for c in read]))
    for p, group in itertools.product(range(read[0]["CPARAM"].shape[0]), groups):
        phasor, share = [], []
        for c in read:
            r = np.flatnonzero(np.ones(c["TIME"].size, bool) if group is None else c["SPECTRAL_WINDOW_ID"] == group)
            # two solutions of combined windows can share a time and differ in their label
            ids, u = np.unique(np.stack([c["TIME"][r], c["SPECTRAL_WINDOW_ID"][r]]), axis=1, return_inverse=True)
            u = np.ravel(u)
            z, good = np.zeros((ids.shape[1], n_ant), complex), np.zeros((ids.shape[1], n_ant), bool)
            # a flagged entry holds a solution when its SNR is finite and not 0
            snr = np.nan_to_num(c["SNR"][p, 0, r], nan=0.0, posinf=0.0)
            z[u, c["ANTENNA1"][r]] = np.where(~c["FLAG"][p, 0, r] | (snr != 0), c["CPARAM"][p, 0, r], 0)
            good[u, c["ANTENNA1"][r]] = ~c["FLAG"][p, 0, r]
            phasor.append(z)
            share.append(good.mean(axis=0))
        keep = np.max(share, axis=0) >= 0.5
        assert keep.sum() > 2
        m = np.concatenate(phasor)[:, keep].sum(axis=0)
        m /= np.abs(m)
        for z in phasor:
            mean = z[:, keep] @ m.conj()
            np.testing.assert_allclose(np.angle(mean[np.abs(mean) > 0]), 0.0, atol=2e-5)
        assert abs(np.angle(m.sum())) < 2e-5


def test_pipeline_applies_per_antenna_tables(tmp_path, monkeypatch):
    """Per-antenna tables in data mode with the decision forced (the assignment: the second half of the antennas
    one candidate longer; the held-out test accepts): one ML table per interval group, each unflagged only for its
    antennas, applied in one applycal; the chain re-solves the stage per antenna for the next stage's G2."""
    import casatools
    from tests.casa_sim import simulate_ms
    from ajisai import ImagingConfig, core, perant, selfcal_measurement

    def assign(values, cand_order, thr, refant, n_ant):
        a = [cand_order[0]] * n_ant
        for i in range(n_ant // 2, n_ant):
            if i != refant:
                a[i] = cand_order[1]
        return a, {i: "forced (test)" for i in range(n_ant)}

    def accept(delta, sigma):
        return {"accept": True, "undecidable": False, "threshold": 0.0, "reason": "forced (test)"}
    monkeypatch.setattr(perant, "assign_first_pass", assign)
    monkeypatch.setattr(perant, "accept", accept)
    # A fit with an iteration limit need not be idempotent. Check the recorded
    # rotation against the actual ML gains before the window labels change.
    remove, checked = core.remove_common_phase, []

    def gains(path):
        tb = casatools.table()
        tb.open(str(path))
        try:
            return tb.getcol("CPARAM")
        finally:
            tb.close()

    def check_rotation(tables, vis=None, **kw):
        before = [gains(t) for t in tables]
        rec = remove(tables, vis, **kw)
        for t, g, row in zip(tables, before, rec["tables"]):
            if row["n_intervals"]:
                actual = np.abs(np.angle(g * gains(t).conj())).max()
                assert row["moved_max_rad"] == pytest.approx(actual, abs=2e-6)
        if len(tables) > 1:
            assert rec["fit"]["converged"] and rec["cross_hands"] is False
            _check_the_common_phase(tables, bool(kw.get("combined_spw")))
        checked.append(len(tables))
        return rec
    monkeypatch.setattr(core, "remove_common_phase", check_rotation)
    ms = simulate_ms(str(tmp_path / "input.ms"), nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=3,
                     scan_s=120.0, int_s=6.0, noise="60mJy", phase_rms_deg=40.0, seed=3)
    crtf = tmp_path / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n")
    aj = selfcal_measurement(ms, results_dir=str(tmp_path / "out"),
                             imaging=ImagingConfig(mask_mode="user", user_mask=str(crtf), niter=1000,
                                                   final_depth=()))
    applied = [st for st in _later(aj) if st.get("solve") and st["selection"]["per_antenna"].get("accepted")]
    assert applied, [st["selection"].get("per_antenna", {}).get("reason") for st in _later(aj)]
    st = applied[0]
    tabs = st["solve"]["tables"]
    assert len(tabs) == 2 and tabs[0]["table"] == st["solve"]["table"]
    names = aj._sc["chain"][0].state.antenna_names
    tb = casatools.table()
    for t in tabs:
        assert os.path.isdir(t["table"])
        keep = t["antenna_ids"]
        assert [names[a] for a in keep] == t["antennas"]   # names alone are ambiguous in a concatenated MS
        tb.open(t["table"])
        try:
            fl = tb.getcol("FLAG")
            ant = tb.getcol("ANTENNA1")
        finally:
            tb.close()
        assert fl[..., ~np.isin(ant, keep)].all()
        assert (~fl[..., np.isin(ant, keep)]).any()
    assert all(c["pass"] for c in st["selection"]["per_antenna"]["write_checks"])
    for t in tabs:                       # each table carries the applycal arguments a caller repeats
        assert t["applycal"]["applymode"] == "calonly" and "spwmap" in t["applycal"]
    # per table and per stage gaincal's SNR of the applied solutions (the skeletons, read before the write);
    # each table's antennas only, and each table's own gaincal arguments
    assert sum(t["snr_casa"]["n"] for t in tabs) == st["solve"]["snr_casa"]["n"] > 0
    assert all(t["snr_casa"]["per_observation"]["0"]["n_ant"] <= len(t["antennas"]) for t in tabs)
    assert tabs[1]["solint"] != tabs[0]["solint"] and tabs[0]["solint"] == st["solve"]["solint"]
    assert all(c.get("snr_casa") for c in st["selection"]["per_antenna"]["write_checks"])
    assert [t.get("snr_casa") for t in st["selection"]["per_antenna"]["tables"]] == [t["snr_casa"] for t in tabs]
    # The set for the fit depends on the share of accepted solutions in each table.
    rec = st["selection"]["common_phase"]
    assert [t["table"] for t in rec["tables"]] == [t["table"] for t in tabs]
    assert all(t["moved_rms_rad"] > 1e-3 and 0 < t["n_antennas_median"] <= len(names) for t in rec["tables"])
    assert 2 in checked
    chain = [c for c in aj._sc["chain"] if c.stage == st["stage"]][0]
    assert chain.per_antenna is not None and len(chain.per_antenna) == len(names)
    # the next stage was evaluated on top of the per-antenna stage (its G2 reference re-solves it per antenna)
    assert any(x["stage"] == st["stage"] + 1 for x in aj.stages)


@pytest.fixture
def repeated_name_ms(sim, tmp_path):
    import casatools
    ms = str(tmp_path / "pair.ms")
    shutil.copytree(sim["ms"], ms)
    tb = casatools.table()
    tb.open(ms + "/ANTENNA", nomodify=False)
    try:
        for a in (0, 1):
            tb.putcell("NAME", a, "X")
            tb.putcell("STATION", a, f"P{a}")
    finally:
        tb.close()
    return ms


def test_gaincal_numeric_reference_selects_second_row_of_repeated_name(sim, tmp_path, repeated_name_ms):
    import casatools
    tb = casatools.table()
    from ajisai import solint
    names = ["X", "X"] + list(sim["vs"].antenna_names[2:])
    for requested in (0, 1):
        selector = solint.gaincal_refant("X", requested, names)
        tab = _gaincal(repeated_name_ms, str(tmp_path / f"pair{requested}.cal"), _cand(sim["geom"], 2), selector)

        tb.open(tab)
        try:
            ids = tb.getcol("ANTENNA1")
            phase = np.angle(tb.getcol("CPARAM")[0, 0])
            valid = ~tb.getcol("FLAG")[0, 0]
            audit = solint.casa_references(tb, names, requested)
            assert audit["counts_by_id"][requested] == valid.sum() and not audit["fallbacks"]
        finally:
            tb.close()
        ref = phase[valid & (ids == requested)]
        other = phase[valid & (ids == 1 - requested)]
        assert ref.size and np.all(np.abs(ref) < 1e-6)
        assert other.size and np.any(np.abs(other) > 1e-4)


def test_repeated_name_tables_apply_distinct_intervals(sim, tmp_path, repeated_name_ms):
    import dataclasses
    import casatools
    from ajisai import core, mlphase as ml, solint
    ms, geom = repeated_name_ms, sim["geom"]
    vs = dataclasses.replace(sim["vs"], antenna_names=["X", "X"] + list(sim["vs"].antenna_names[2:]))
    tables, solutions, assigned = [], [], set()
    for width, group in [(2, list(range(1, vs.n_ant))), (4, [0])]:
        cand = _cand(geom, width)
        sol = ml.solve_candidate(vs, geom, cand, "all", sim["s_rows"], 1, 4)
        selector = solint.gaincal_refant(vs.antenna_names[1], 1, vs.antenna_names)
        tab = _gaincal(ms, str(tmp_path / f"width{width}.cal"), cand, selector, vs)
        chk = core.write_ml_caltable(tab, vs, sol, "all", geom.int_time, 1, keep=group)
        assert chk["pass"] and chk["keep_antenna_ids"] == group
        tb = casatools.table()
        tb.open(tab)
        try:
            audit = ml.check_membership(tb.getcol("ANTENNA1"), tb.getcol("FLAG"), group, vs.n_ant, assigned)
        finally:
            tb.close()
        assert audit["unflagged_by_id"][group[0]] > 0
        tables.append((tab, {"global": [0, 0], "per_observation": {"0": [0, 0]}}))
        solutions.append((sol, group))
    ns = types.SimpleNamespace(cfg=core.AJISAIConfig(vis=ms), _derived={})
    core.AJISAI._applycal_tables(ns, ms, tables, interp="linearPD")
    assert np.max(_diff_either(ms, vs, geom, solutions)) < 2e-3
    cols = _ms_rows(ms)
    np.testing.assert_allclose(np.abs(cols["CORRECTED_DATA"]), np.abs(cols["DATA"]), rtol=2e-6, atol=1e-7)
