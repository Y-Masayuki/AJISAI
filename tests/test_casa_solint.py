"""
The data-driven self-calibration (``schedule.mode="data"``) on a simulated MS.

Marked ``casa``: skipped automatically when casatools/casatasks are absent.
Checks, with real gaincal/applycal/split/tclean:

* the measurement entry point runs the adaptive loop (stage 1 = one solution
  per EB, then data-driven stages) and leaves the input MS untouched;
* the numpy model of gaincal's solution intervals matches the tables
  gaincal writes (every table row is matched to a predicted solution, and
  the solution times agree: gaincal weights them by 1/SIGMA**2, the model by
  WEIGHT, equal here), so the G1 gate flags the right solutions;
* the phase tracking between stage MSs works (state 0 is recovered);
* the stage records hold the measured quantities, candidates and decisions;
* every combined-spw stage's table carries in its label spws the reference
  frequency G2 scaled with;
* applycal does not interpolate across a flagged solution (calonly,
  linearPD): the open interval between the neighbouring good solutions is
  left uncorrected, as ``ajisai.solint`` assumes;
* applycal accepts the nearest form of the configured interpolation
  ('nearestPDperobs'), takes the nearest
  solution time (ties to the earlier one, i.e. each row's own interval) and
  leaves a row uncorrected when that solution is flagged, as
  ``solint._row_nearest`` assumes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa


def _digest(path: str) -> str:
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            if name == "table.lock":
                continue
            full = os.path.join(root, name)
            h.update(os.path.relpath(full, path).encode())
            with open(full, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def _columns(ms):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        return sorted(c for c in tb.colnames() if c.endswith("DATA"))
    finally:
        tb.close()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from tests.casa_sim import simulate_ms
    from ajisai import ImagingConfig, selfcal_measurement

    work = tmp_path_factory.mktemp("ajisai_solint")
    ms = simulate_ms(str(work / "input.ms"), nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=3,
                     scan_s=120.0, int_s=6.0, noise="60mJy", phase_rms_deg=40.0, seed=3)
    crtf = work / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n")
    before = _digest(ms)
    aj = selfcal_measurement(
        ms, results_dir=str(work / "out"),
        imaging=ImagingConfig(mask_mode="user", user_mask=str(crtf), niter=1000,
                              final_depth=()))
    return {"aj": aj, "ms": ms, "before": before}


def test_input_untouched_and_products(run):
    aj = run["aj"]
    assert _digest(run["ms"]) == run["before"]
    accepted = aj.justification["selfcal"]["accepted_stages"]
    assert accepted and accepted[0] == 1
    for k in accepted:
        assert _columns(aj._stage(k)["stage_ms"]) == ["DATA", "MODEL_DATA"]
    assert _columns(aj.final_ms) == ["DATA"]
    assert aj.justification["final_ms"]["stage"] == accepted[-1]
    interm = os.path.dirname(aj._stage(1)["stage_ms"])
    assert [p for p in os.listdir(interm) if ".tmp.ms" in p] == []
    # A rejected short stage can precede the accepted constants stage, as here with no 0.001 floor.
    # Find the last accepted iteration by status, since its index can differ from the count minus one.
    assert aj.justification["best"]["iteration"] == max(
        m["iteration"] for m in aj.metrics if m["status"] in ("ok", "anomaly"))


def test_stage_one_is_one_solution_per_eb(run):
    aj = run["aj"]
    st = aj._stage(1)
    assert st["selection"]["chosen"] == "EB"
    assert st["solve"]["solint"] == "inf" and st["solve"]["combine"] == "scan"
    assert [c["kind"] for c in st["selection"]["candidates"]] == ["eb"]


def test_predicted_solution_intervals_match_the_gaincal_tables(run):
    """Every gaincal row is matched to a predicted solution at the same time."""
    import casatools
    from ajisai import solint as so

    aj = run["aj"]
    geom = aj._sc["geom"]
    tb = casatools.table()
    for k, solve in enumerate(aj._sc["chain"], 1):
        stage = aj._stage(solve.stage)
        gate = stage["selection"]["g1_gate_applied"]
        assert gate["unmatched"] == 0 and gate["n_rows"] > 0
        # The first short stage can choose a different grouping from the later stages.
        mode = so.spw_mode(solve.combine_spw)
        units = so.solution_units(solve.state, geom, solve.cand, combine_spw=mode)
        tb.open(stage["solve"]["table"])
        try:
            t = tb.getcol("TIME")
            spw = tb.getcol("SPECTRAL_WINDOW_ID")
            ant = tb.getcol("ANTENNA1")
        finally:
            tb.close()
        # MJD seconds (~5e9): the default rtol would allow ~500 s, so absolute tolerances only.
        # Chunks inside a scan agree to 1e-4 s (CASA 6.5.1). A solution over several scans
        # ("scan" across a gap, "EB") is also weighted by the coherent amplitude of each scan's
        # phase-only solve, which the model leaves out: 0.047 s here, far below the half
        # integration (3 s) that a wrong chunk would show.
        atol = 1e-3 if solve.cand["kind"] == "int" else 0.1 * geom.it_ref
        if mode != "spw":
            # one solution per unit for the combined spws (or per baseband), written under the first spw of the
            # group: every table row of antenna 1 against every unit, both sorted
            got = np.sort(t[ant == 1])
            want = np.sort(units.time)
            assert got.size == want.size
            np.testing.assert_allclose(got, want, rtol=0, atol=atol)
            continue
        for sp in np.unique(spw):
            got = np.unique(t[(spw == sp) & (ant == 1)])
            want = np.sort(units.time[units.group == sp])
            np.testing.assert_allclose(got, want, rtol=0, atol=atol)


def test_phase_tracking_between_stage_mss(run):
    aj = run["aj"]
    chain = aj._sc["chain"]
    state0 = aj._sc["state0"]
    assert np.all(chain[0].state.phi0 == 0)
    if len(chain) > 1:
        # DATA of selfcal_1.ms is DATA_0 times the stage-1 correction, one per polarisation: phi0 is not zero, and
        # the hands add up to another amplitude than before the correction
        st1 = chain[1].state
        assert np.std(st1.phi0) > 1e-3
        assert not np.allclose(np.abs(st1.y0()), np.abs(st1.y), rtol=1e-4)
        assert st1.n_rows == state0.n_rows


def test_held_out_data_are_those_before_any_correction(run, tmp_path):
    """The sums a stage is tested on equal those of the first state's DATA against the stage's model."""
    import casatools
    from ajisai.ms_utils import read_vis_summary

    aj = run["aj"]
    first = aj._stage(1)["selection"]
    assert first["gaintype"] == "G" and "phase_tracking" not in first
    later = [c for c in aj._sc["chain"] if c.stage > 1]
    assert later
    tb = casatools.table()
    tb.open(aj._derived["working_vis"])
    data0 = tb.getcol("DATA")
    tb.close()
    for solve in later:
        assert aj._stage(solve.stage)["selection"]["phase_tracking"] == "per_hand"
        copy = str(tmp_path / f"stage{solve.stage}.ms")
        shutil.copytree(solve.state.source, copy)
        tb.open(copy, nomodify=False)
        tb.putcol("DATA", data0)
        tb.close()
        want = read_vis_summary(copy, aj._derived["resolved_field_id"], band_halves=True)
        one_phase = solve.state.y_half * np.exp(1j * solve.state.phi0)
        err, before = (np.abs(x - want.y_half) / np.abs(want.y_half)
                       for x in (np.stack([solve.state.y0(h) for h in (0, 1)]), one_phase))
        print(f"\n[held-out data] stage {solve.stage}: median error {np.median(err):.1e}, "
              f"with one phase per row {np.median(before):.1e}")
        assert np.median(err) < 0.1 * np.median(before)
        assert np.median(err) < 2e-3          # the phase slope of linearPD over a spw


def test_records_and_justification_file(run):
    aj = run["aj"]
    path = os.path.join(aj._derived["workdir"], "justification.json")
    with open(path) as fh:
        js = json.load(fh)
    assert js["selfcal"]["mode"] == "data"
    stages = [s for s in js["stages"] if s["stage"] > 0]
    assert stages
    for s in stages:
        sel = s["selection"]
        assert {"measured", "candidates", "decision", "reason"} <= set(sel)
        assert {"s", "r", "D_eff", "D_fit", "g2_split"} <= set(sel["measured"])
        for c in sel["candidates"]:
            assert {"label", "T_s", "g1", "evaluated"} <= set(c)
    summary = aj.selfcal_summary()
    assert summary["best_stage"] == js["selfcal"]["best_stage"]
    assert summary["best_model"]
    imaged = evaluated = 0
    for st in js["stages"]:
        if st.get("image"):
            imaged += 1
            track = st["peak_tracking"]
            metric = next(m for m in aj.metrics if m["iteration"] == st["stage"])
            assert track["peak_jy_beam"].hex() == metric["peak_jy_beam"].hex()
            if track["change"] == "undetermined":
                assert track["reason"]
            else:
                assert track["previous_xy_pix"] is not None and track["at_previous_jy_beam"] is not None
        for candidate in (st.get("selection") or {}).get("candidates", []):
            if candidate.get("evaluated"):
                evaluated += 1
                assert {"weighted_cross_sum", "weighted_prediction_square_sum", "best_fraction"} <= set(
                    candidate["g2"]["phase_sums"])
    assert imaged and evaluated


def test_combined_stage_tables_carry_the_reference_frequency_g2_scales_with(run):
    """In a full data-mode run, every applied stage solved
    with combined spws (or per baseband) records ``solve.applycal.reference_frequency``; each label spw's CHAN_FREQ
    in the stage's table is the bandwidth-weighted mean centre frequency of the spws it serves, and G2's
    ``freq_factor`` on the stage's summary scales with the same value. A per-spw stage records None (f = 1)."""
    import casatools
    from ajisai import solint as so

    aj = run["aj"]
    tb = casatools.table()
    n_combined = 0
    for solve in aj._sc["chain"]:
        rec = aj._stage(solve.stage)["solve"]
        nr = rec["applycal"]["reference_frequency"]
        mode = so.spw_mode(solve.combine_spw)
        if mode == "spw":
            assert nr is None
            continue
        n_combined += 1
        vs = solve.state
        assert nr["conflicts"] == {} and nr["skipped"] == {} and nr["labels"]
        f = vs.freq_factor(vs.group_codes("bb") if mode == "bb" else None)
        tb.open(rec["table"] + "/SPECTRAL_WINDOW")
        try:
            for lab, r in nr["labels"].items():
                want = so.bandwidth_weighted_frequency(r["spws"], vs.spw_freq_hz, vs.spw_bandwidth_hz)
                assert r["nu_ref_hz"] == pytest.approx(want, rel=1e-12)
                assert float(np.atleast_1d(tb.getcell("CHAN_FREQ", int(lab)))[0]) == pytest.approx(want, rel=1e-12)
                for o in r["observations"]:
                    for s in r["spws"]:
                        sel = (vs.obs == o) & (vs.spw == s)
                        assert sel.any() and np.allclose(f[sel], vs.spw_freq_hz[s] / want, rtol=1e-12, atol=0)
        finally:
            tb.close()
    print(f"\n[reference frequency] combined-spw stages checked: {n_combined}")
    assert n_combined >= 1, "the fixture must give at least one combined-spw stage, else nothing was checked"


def test_flagged_solution_is_not_interpolated(tmp_path):
    """applycal calonly/linearPD: a flagged solution leaves the open interval uncorrected."""
    import casatasks
    import casatools
    from tests.casa_sim import simulate_ms
    from ajisai import solint as so

    ms = simulate_ms(str(tmp_path / "oi.ms"), nant=8, nchan=(2, 2), chan_mhz=(500.0, 500.0),
                     scans=1, scan_s=60.0, int_s=6.0, noise="1mJy", phase_rms_deg=30.0, seed=2)
    tb = casatools.table()
    tb.open(ms + "/FIELD")
    d = tb.getcol("PHASE_DIR")
    tb.close()
    cl = casatools.componentlist()
    cl.addcomponent(dir=f"J2000 {d[0, 0, 0]}rad {d[1, 0, 0]}rad", flux=0.085, fluxunit="Jy",
                    freq="230GHz", shape="point")
    cl.rename(str(tmp_path / "pt.cl"))
    cl.done()
    casatasks.ft(vis=ms, complist=str(tmp_path / "pt.cl"), usescratch=True)
    ct = str(tmp_path / "g.pcal")
    casatasks.gaincal(vis=ms, caltable=ct, solint="11.000s", combine="", calmode="p", gaintype="T",
                      refant="0", minsnr=0.0, minblperant=4)
    tb.open(ct, nomodify=False)
    try:
        t = tb.getcol("TIME")
        ant = tb.getcol("ANTENNA1")
        spw = tb.getcol("SPECTRAL_WINDOW_ID")
        flag = tb.getcol("FLAG")
        sol_t = np.unique(t[spw == 0])
        assert sol_t.size == 5                    # 2 integrations per solution, 10 per scan
        bad = (ant == 2) & (spw == 0) & (np.abs(t - sol_t[2]) < 1e-3)
        flag[:, :, bad] = True
        tb.putcol("FLAG", flag)
    finally:
        tb.close()
    casatasks.applycal(vis=ms, gaintable=[ct], interp="linearPD", applymode="calonly",
                       calwt=False)
    tb.open(ms)
    try:
        q = tb.query("ANTENNA1==0 && ANTENNA2==2 && DATA_DESC_ID==0")
        try:
            dt = q.getcol("TIME")
            data = q.getcol("DATA")[0, 0]
            corr = q.getcol("CORRECTED_DATA")[0, 0]
        finally:
            q.close()
    finally:
        tb.close()
    corrected = np.abs(corr / data - 1.0) > 1e-6
    units = so.Units(of_row=np.zeros(1, int), time=sol_t, obs=np.zeros(5, int),
                     group=np.zeros(5, int), n_times=np.full(5, 2))
    good = np.ones((5, 8), bool)
    good[2, 2] = False
    lo, hi, f = so._row_brackets(units, dt, np.zeros(dt.size, int), np.zeros(dt.size, int))
    _, ok0 = so._row_values(np.zeros((5, 8)), good, lo, hi, f, np.zeros(dt.size, int), True)
    _, ok2 = so._row_values(np.zeros((5, 8)), good, lo, hi, f, np.full(dt.size, 2), True)
    assert corrected.tolist() == (ok0 & ok2).tolist()
    assert (~corrected).sum() == 4                 # the open interval holds 4 integrations


def test_nearest_interpolation_string_and_flagged_solution(tmp_path):
    """applycal 'nearestPDperobs' (calonly): own interval, ties earlier, flagged solution not skipped."""
    import casatasks
    import casatools
    from tests.casa_sim import simulate_ms
    from ajisai import solint as so

    interp = so.applycal_interp_string("linearPDperobs", "nearest")
    assert interp == "nearestPDperobs"
    ms = simulate_ms(str(tmp_path / "nn.ms"), nant=8, nchan=(2, 2), chan_mhz=(500.0, 500.0),
                     scans=1, scan_s=60.0, int_s=6.0, noise="1mJy", phase_rms_deg=30.0, seed=2)
    tb = casatools.table()
    tb.open(ms + "/FIELD")
    d = tb.getcol("PHASE_DIR")
    tb.close()
    cl = casatools.componentlist()
    cl.addcomponent(dir=f"J2000 {d[0, 0, 0]}rad {d[1, 0, 0]}rad", flux=0.085, fluxunit="Jy",
                    freq="230GHz", shape="point")
    cl.rename(str(tmp_path / "pt.cl"))
    cl.done()
    casatasks.ft(vis=ms, complist=str(tmp_path / "pt.cl"), usescratch=True)
    ct = str(tmp_path / "g.pcal")
    # 17 s on 6 s integrations: chunks of 3, 3, 3 and 1 integrations
    casatasks.gaincal(vis=ms, caltable=ct, solint="17.000s", combine="", calmode="p", gaintype="T",
                      refant="0", minsnr=0.0, minblperant=4)
    tb.open(ct, nomodify=False)
    try:
        t = tb.getcol("TIME")
        ant = tb.getcol("ANTENNA1")
        spw = tb.getcol("SPECTRAL_WINDOW_ID")
        flag = tb.getcol("FLAG")
        sol_t = np.unique(t[spw == 0])
        assert sol_t.size == 4
        bad = (ant == 2) & (spw == 0) & (np.abs(t - sol_t[1]) < 1e-3)
        flag[:, :, bad] = True
        tb.putcol("FLAG", flag)
        cp = tb.getcol("CPARAM")
    finally:
        tb.close()
    casatasks.applycal(vis=ms, gaintable=[ct], interp=interp, applymode="calonly", calwt=False)
    tb.open(ms)
    try:
        out = {}
        for b in (2, 3):
            q = tb.query(f"ANTENNA1==0 && ANTENNA2=={b} && DATA_DESC_ID==0")
            try:
                out[b] = (q.getcol("TIME"), q.getcol("DATA")[0, 0], q.getcol("CORRECTED_DATA")[0, 0])
            finally:
                q.close()
    finally:
        tb.close()
    dt, data2, corr2 = out[2]
    chunk = np.floor((dt - dt[0]) / 17.0).astype(int)
    units = so.Units(of_row=chunk, time=sol_t, obs=np.zeros(4, int), group=np.zeros(4, int),
                     n_times=np.bincount(chunk))
    zero = np.zeros(dt.size, int)
    lo, hi, f = so._row_nearest(units, dt, zero, zero)
    # CASA's nearest solution time is the row's own interval here (the tie at the last
    # integration of the third interval goes to the earlier solution, its own)
    assert lo.tolist() == chunk.tolist()
    assert so.nearest_weights(dt, sol_t)[0].tolist() == chunk.tolist()
    good = np.ones((4, 8), bool)
    good[1, 2] = False
    _, ok0 = so._row_values(np.zeros((4, 8)), good, lo, hi, f, zero, True)
    _, ok2 = so._row_values(np.zeros((4, 8)), good, lo, hi, f, np.full(dt.size, 2), True)
    corrected = np.abs(corr2 / data2 - 1.0) > 1e-6
    assert corrected.tolist() == (ok0 & ok2).tolist()
    assert (~corrected).sum() == 3                # the flagged solution's own 3 integrations
    # baseline 0-3 (refant 0): the applied phase is antenna 3's solution of the row's interval
    dt3, data3, corr3 = out[3]
    ph3 = np.angle(cp[0, 0, (ant == 3) & (spw == 0)])
    np.testing.assert_allclose(np.angle(corr3 / data3), ph3[chunk], atol=0.01)


@pytest.mark.casa
def test_stage_flag_totals_and_weight_fractions(run):
    from ajisai import core

    own_fractions = []
    for stage in run["aj"].stages[1:]:
        selection = stage["selection"]
        reasons = selection["flag_reasons"]
        reach = selection["correction_reach"]
        json.dumps([reasons, reach], allow_nan=False)
        solve = stage["solve"]
        if solve is None:
            assert reasons == [] and reach is None
            continue
        assert [r["table"] for r in reasons] == [t["table"] for t in solve["tables"]]
        for r in reasons:
            stats = core.AJISAI._caltable_solution_stats(r["table"])
            assert r["n_flagged"] == sum(v["n_flagged"] for v in stats) == sum(r["counts"].values())
            assert r["no_data"]["count"] == sum(v["n_no_data"] for v in stats)
        first = reasons[0].get("before_expansion", reasons[0])
        assert first["n_flagged"] == sum(v["n_flagged"] for v in solve["flagged_solution_fraction"])
        assert reach["source"] == "summary"
        assert reach["interp"] == solve["tables"][0]["applycal"]["interp"]
        assert reach["total"]["weight"] > 0
        own_fractions.append(reach["total"]["fractions"]["own"])
        assert sum(reach["total"]["fractions"].values()) == pytest.approx(1)
        assert sum(v["weight"] for v in reach["by_spw"].values()) == pytest.approx(reach["total"]["weight"])
        assert sum(v["weight"] for v in reach["by_antenna"].values()) == pytest.approx(2 * reach["total"]["weight"])
        assert sum(b["weight"] for b in reach["by_uv"]["bins"]) == pytest.approx(reach["total"]["weight"], rel=1e-9)
    assert any(fraction > 0 for fraction in own_fractions)


@pytest.mark.casa
@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_time_interpolation_reach_on_each_baseline(tmp_path, method):
    """Compare every selected visibility with a known nonzero phase correction."""
    import casatasks
    import casatools
    from ajisai import core, solint
    from ajisai.diagnostics import INTERPOLATED, OWN, PREVIOUS, classify_rows, correction_reach
    from tests.casa_sim import simulate_ms

    ms = simulate_ms(str(tmp_path / "data.ms"), nant=8, freq_ghz=(230.,), nchan=(2,), chan_mhz=(500.,),
                     scans=2, scan_s=60., int_s=6., noise="1mJy", phase_rms_deg=5.)
    casatasks.clearcal(vis=ms, addmodel=True)
    tb = casatools.table()
    tb.open(os.path.join(ms, "OBSERVATION"), nomodify=False)
    try:
        if tb.nrows() == 1:
            tb.addrows(1)
            for col in tb.colnames():
                if tb.iscelldefined(col, 0):
                    tb.putcell(col, 1, tb.getcell(col, 0))
    finally:
        tb.close()
    tb.open(ms, nomodify=False)
    try:
        scans = tb.getcol("SCAN_NUMBER")
        assert np.unique(scans).size == 2
        flags = tb.getcol("FLAG")
        np.testing.assert_array_equal(flags[0], flags[1])
        tb.putcol("OBSERVATION_ID", (scans != scans.min()).astype(np.int32))
    finally:
        tb.close()
    table = str(tmp_path / "gains")
    # Two integrations per solution put the data on either side of the slot centre.
    casatasks.gaincal(vis=ms, caltable=table, solint="11.000s", calmode="p", gaintype="G", minsnr=0.,
                      refant="0", minblperant=4)
    interp = solint.applycal_interp_string(core.GainCalConfig().applycal_interp, method)
    reasons, index = core._gain_diagnostics(table, None, None)
    assert reasons["n_flagged"] == 0
    reach = correction_reach([index], interp, core.visibility_weight_blocks(ms))
    assert reach["total"]["fractions"] == dict(own=1., interpolated=0., previous=0.)

    tb.open(table, nomodify=False)
    try:
        t = tb.getcol("TIME")
        o = tb.getcol("OBSERVATION_ID")
        a = tb.getcol("ANTENNA1")
        rows = np.flatnonzero((o == 0) & (a == 2))
        assert rows.size == 5 and np.any(o == 1)
        rows = rows[np.argsort(t[rows])]
        flagged, removed = rows[1], rows[3]
        cp = tb.getcol("CPARAM")
        cp[:] = np.exp(0.13j * a)
        flag = tb.getcol("FLAG")
        flag[..., flagged] = True
        flag[..., (a == 2) & (o == 1)] = True
        tb.putcol("CPARAM", cp)
        tb.putcol("FLAG", flag)
        tb.removerows([int(removed)])
    finally:
        tb.close()
    # Compare both weight sources on the same rows before applying the edited gains.
    _, index = core._gain_diagnostics(table, None, None)
    assert index.shared_flags
    blocks = list(core.visibility_weight_blocks(ms))
    for _, _, _, _, _, hands, _, _ in blocks:
        (_, first), (_, second) = hands
        np.testing.assert_array_equal(first, second)
    measured = correction_reach([index], interp, blocks)
    reduced = correction_reach([index], interp, summary=core.read_vis_summary(ms))
    assert measured["source"] == "measurement set" and reduced["source"] == "summary"
    assert all(f > 0 for f in measured["total"]["fractions"].values())
    assert reduced["total"]["fractions"] == pytest.approx(measured["total"]["fractions"], rel=0, abs=1e-9)
    for split in ("by_spw", "by_antenna"):
        assert reduced[split].keys() == measured[split].keys()
        for key, part in measured[split].items():
            assert reduced[split][key]["fractions"] == pytest.approx(part["fractions"], rel=0, abs=1e-9)
    for record in (measured, reduced):
        uv = record["by_uv"]
        assert len(uv["edges_klambda"]) == 13 and len(uv["bins"]) == 12
        assert sum(b["weight"] for b in uv["bins"]) == pytest.approx(record["total"]["weight"], rel=0, abs=1e-9)
        assert sum(b["weight_fraction"] for b in uv["bins"]) == pytest.approx(1., rel=0, abs=1e-9)
    assert reduced["by_uv"]["edges_klambda"] == pytest.approx(measured["by_uv"]["edges_klambda"], rel=0, abs=1e-9)
    for a, b in zip(reduced["by_uv"]["bins"], measured["by_uv"]["bins"]):
        for key in ("weight", "weight_fraction"):
            assert a[key] == pytest.approx(b[key], rel=0, abs=1e-9)
        if b["weight"]:
            assert a["fractions"] == pytest.approx(b["fractions"], rel=0, abs=1e-9)
        else:
            assert a["fractions"] == b["fractions"] == dict(own=None, interpolated=None, previous=None)

    # The other end has unit gain, so a missing correction is directly observable.
    casatasks.applycal(vis=ms, antenna="0&*", gaintable=[table], interp=interp, applymode="calonly", calwt=False)
    tb.open(ms)
    try:
        q = tb.query("ANTENNA1 == 0 && ANTENNA2 != 0")
        try:
            time, obs, a1, a2 = (q.getcol(k) for k in ("TIME", "OBSERVATION_ID", "ANTENNA1", "ANTENNA2"))
            interval = q.getcol("INTERVAL")
            data, corrected = q.getcol("DATA"), q.getcol("CORRECTED_DATA")
            good = ~q.getcol("FLAG") & ~q.getcol("FLAG_ROW")
        finally:
            q.close()
    finally:
        tb.close()
    affected = (obs == 0) & (a2 == 2)
    missing = (obs == 1) & (a2 == 2)
    gap = affected & (np.abs(time - t[removed]) < interval)
    width = 2 * interval if method == "linear" else interval
    blocked = affected & (np.abs(time - t[flagged]) < width)
    assert missing.any() and gap.sum() == 2 and blocked.sum() == (4 if method == "linear" else 2)
    expected = np.where(missing | blocked, PREVIOUS, np.where(gap, INTERPOLATED, OWN))
    for hand in range(2):
        status = classify_rows([index], interp, time, obs, 0, a1, a2, hand, interval)
        np.testing.assert_array_equal(status, expected)
        assert good[hand][:, gap].any(axis=0).all()
        assert set(status[good[hand].any(axis=0)]) == {OWN, INTERPOLATED, PREVIOUS}
        unchanged = good[hand] & (status == PREVIOUS)
        changed = good[hand] & (status != PREVIOUS)
        np.testing.assert_array_equal(corrected[hand][unchanged], data[hand][unchanged])
        assert np.all(np.abs(corrected[hand][changed] / data[hand][changed] - 1) > 1e-5)
