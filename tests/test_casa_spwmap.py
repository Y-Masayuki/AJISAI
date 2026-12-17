"""
The applycal spwmap of a combined-spw gain table (CASA tests, simulated MSs).

Marked ``casa``: skipped automatically when casatools/casatasks are absent.
gaincal(combine='scan,spw') writes each
solution under one spw label, which is not always the lowest spw of the
observation:

* the lowest spw fully flagged (rows kept): the label is still spw 0; the map
  AJISAI built from the spws with valid data was [0, 1] and left every spw-1
  row uncorrected;
* three EBs of one setup concatenated (concat merges their spws): labels
  0, 1, 1 per observation; the "lowest spw of the observation" map [0, 0]
  left observations 1 and 2 uncorrected. No single map serves all three, so
  applycal runs per observation;
* the lowest spw without rows in part of a scan: some solutions of the
  observation are labelled spw 1; they are relabelled to the observation's
  lowest label so that one map applies all of them.
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa

POINT = ((0.5, 0.0, 0.0, 0.05, 0.05, 0.0),)
KW = dict(nant=8, freq_ghz=(230.0, 232.0), nchan=(4, 4), chan_mhz=(250.0, 250.0), scans=2,
          scan_s=60.0, int_s=6.0, noise="1mJy", source=POINT, shared_scans=True)


def _aj(vis):
    from ajisai import AJISAI, AJISAIConfig, GainCalConfig
    return AJISAI(AJISAIConfig(vis=str(vis), gaincal=GainCalConfig(combine="scan,spw"),
                               verbose=False))


def _gaincal(vis, ct, solint="inf", combine="scan,spw"):
    import casatasks
    shutil.rmtree(ct, ignore_errors=True)
    casatasks.gaincal(vis=vis, caltable=ct, solint=solint, combine=combine, calmode="p",
                      gaintype="T", refant="0", minsnr=0.0, minblperant=4)
    return ct


def _corrected_fraction(ms):
    """Fraction of the cross-correlation rows of each (observation, spw) with CORRECTED != DATA."""
    import casatools
    tb = casatools.table()
    tb.open(ms + "/DATA_DESCRIPTION")
    dd_spw = tb.getcol("SPECTRAL_WINDOW_ID")
    tb.close()
    tb.open(ms)
    out = {}
    try:
        for dd in np.unique(tb.getcol("DATA_DESC_ID")):
            q = tb.query(f"DATA_DESC_ID=={int(dd)} && ANTENNA1!=ANTENNA2 && ANTENNA2==5")
            try:
                o = q.getcol("OBSERVATION_ID")
                ratio = q.getcol("CORRECTED_DATA")[0, 0] / q.getcol("DATA")[0, 0]
            finally:
                q.close()
            for x in np.unique(o):
                out[(int(x), int(dd_spw[dd]))] = float(np.mean(np.abs(ratio[o == x] - 1) > 1e-6))
    finally:
        tb.close()
    return out


def _derive(vis, ct):
    """The core's derivation: labels from the table, spws with valid data from the summary."""
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary
    vs = read_vis_summary(vis)
    labels = _aj(vis)._caltable_spw_labels(ct)
    spws = {int(o): sorted(int(x) for x in np.unique(vs.spw[vs.obs == o])) for o in np.unique(vs.obs)}
    return labels, spws, so.spwmap_from_labels(labels, spws, int(vs.spw.max()) + 1)


def test_fully_flagged_lowest_spw_still_labels_the_solutions(tmp_path):
    import casatasks
    import casatools
    from ajisai import solint as so
    from tests.casa_sim import simulate_ms
    ms = simulate_ms(str(tmp_path / "a.ms"), seed=1, phase_rms_deg=30.0, **KW)
    tb = casatools.table()
    tb.open(ms, nomodify=False)
    try:
        sub = tb.selectrows(np.flatnonzero(tb.getcol("DATA_DESC_ID") == 0).tolist())
        f = sub.getcol("FLAG")
        f[:] = True
        sub.putcol("FLAG", f)
        fr = sub.getcol("FLAG_ROW")
        fr[:] = True
        sub.putcol("FLAG_ROW", fr)
        sub.close()
    finally:
        tb.close()
    casatasks.clearcal(vis=ms, addmodel=True)
    ct = _gaincal(ms, str(tmp_path / "a.G"))
    labels, spws, rec = _derive(ms, ct)
    assert labels == {0: [0]} and spws == {0: [1]}
    old = so.spwmap_for_combined_spw(spws, 2)          # the map from the spws with valid data
    assert old == [0, 1] and rec["global"] == [0, 0]
    fracs = {}
    for name, m in (("old", old), ("new", rec["global"])):
        cp = str(tmp_path / f"a_{name}.ms")
        shutil.copytree(ms, cp)
        _aj(cp)._applycal(cp, ct, spwmap=m, interp="linearPDperobs")
        fracs[name] = _corrected_fraction(cp)[(0, 1)]
    print(f"\n[spwmap] fully flagged spw 0: spw-1 rows corrected with {old}: {fracs['old']:.0%}, "
          f"with {rec['global']}: {fracs['new']:.0%}")
    assert fracs["old"] == 0.0 and fracs["new"] == 1.0


def test_concat_merged_setups_need_applycal_per_observation(tmp_path):
    import casatasks
    from ajisai import solint as so
    from tests.casa_sim import simulate_ms
    ebs = [simulate_ms(str(tmp_path / f"b{k}.ms"), seed=10 + k, date=f"{2017 + k}/05/01/00:00:00",
                       phase_rms_deg=40.0, **KW) for k in range(3)]
    cat = str(tmp_path / "b.ms")
    casatasks.concat(vis=ebs, concatvis=cat, dirtol="0.01arcsec", copypointing=False)
    casatasks.clearcal(vis=cat, addmodel=True)
    ct = _gaincal(cat, str(tmp_path / "b.G"))
    labels, spws, rec = _derive(cat, ct)
    print(f"\n[spwmap] merged setups: spws per observation {spws}, labels {labels}")
    assert spws == {0: [0, 1], 1: [0, 1], 2: [0, 1]}
    assert labels == {0: [0], 1: [1], 2: [1]}
    old = so.spwmap_for_combined_spw(spws, 2)
    assert old == [0, 0] and rec["global"] is None
    assert rec["per_observation"] == {0: [0, 0], 1: [1, 1], 2: [1, 1]}
    fracs = {}
    for name in ("old", "new"):
        cp = str(tmp_path / f"b_{name}.ms")
        shutil.copytree(cat, cp)
        if name == "old":
            _aj(cp)._applycal(cp, ct, spwmap=old, interp="linearPDperobs")
        else:
            _aj(cp)._applycal(cp, ct, interp="linearPDperobs", per_observation=rec["per_observation"])
        fracs[name] = _corrected_fraction(cp)
    print(f"[spwmap] rows corrected per (observation, spw): with {old}: {fracs['old']}; "
          f"per observation: {fracs['new']}")
    assert all(fracs["old"][(o, s)] == 0.0 for o in (1, 2) for s in (0, 1))
    assert all(v == 1.0 for v in fracs["new"].values()) and len(fracs["new"]) == 6


def test_several_labels_in_one_observation_are_relabelled(tmp_path):
    """spw 0 lacks rows in the first 4 integrations of scan 2: two solutions labelled spw 1."""
    import casatasks
    import casatools
    from tests.casa_sim import simulate_ms
    ms0 = simulate_ms(str(tmp_path / "c0.ms"), seed=3, phase_rms_deg=30.0, **KW)
    tb = casatools.table()
    tb.open(ms0)
    t = tb.getcol("TIME")
    sc = tb.getcol("SCAN_NUMBER")
    tb.close()
    s2 = np.unique(t[sc == 2])
    ms = str(tmp_path / "c.ms")
    casatasks.mstransform(vis=ms0, outputvis=ms, datacolumn="all",
                          taql=(f"!(DATA_DESC_ID==0 && TIME>{float(s2[0]) - 0.5!r} "
                                f"&& TIME<{float(s2[3]) + 0.5!r})"))
    casatasks.clearcal(vis=ms, addmodel=True)
    ct = _gaincal(ms, str(tmp_path / "c.G"), solint="11.7500s", combine="spw")
    labels, spws, rec = _derive(ms, ct)
    assert labels == {0: [0, 1]} and rec["relabel"] == {0: ([0, 1], 0)}
    assert rec["global"] == [0, 0]
    # with [0, 0] and the labels as written, spw-0 data skip the spw-1-labelled solutions
    plain = str(tmp_path / "c_plain.ms")
    shutil.copytree(ms, plain)
    _aj(plain)._applycal(plain, ct, spwmap=[0, 0], interp="linearPDperobs")
    n = _aj(ms)._relabel_caltable_spws(ct, rec["relabel"])
    assert n == {"0": 16} and _aj(ms)._caltable_spw_labels(ct) == {0: [0]}
    fixed = str(tmp_path / "c_fixed.ms")
    shutil.copytree(ms, fixed)
    _aj(fixed)._applycal(fixed, ct, spwmap=rec["global"], interp="linearPDperobs")
    # the relabelled table, rewritten in gaincal's row order (spw, time, antenna)
    tb.open(ct)
    try:
        sp = tb.getcol("SPECTRAL_WINDOW_ID")
        tt_tab = tb.getcol("TIME")
        an = tb.getcol("ANTENNA1")
        ph = np.angle(tb.getcol("CPARAM")[0, 0])
    finally:
        tb.close()
    rows = list(zip(sp.tolist(), tt_tab.tolist(), an.tolist()))
    assert rows == sorted(rows)
    m5 = an == 5
    sol_t, sol_p = tt_tab[m5], np.unwrap(ph[m5])

    def applied(path):
        tb.open(path)
        try:
            q = tb.query("ANTENNA1==0 && ANTENNA2==5 && DATA_DESC_ID==1")
            try:
                return q.getcol("TIME"), np.angle(q.getcol("CORRECTED_DATA")[0, 0]
                                                  / q.getcol("DATA")[0, 0])
            finally:
                q.close()
        finally:
            tb.close()
    tt, a_plain = applied(plain)
    _, a_fixed = applied(fixed)
    # refant 0: the phase applied to baseline 0-5 is antenna 5's solution, linearly interpolated
    # (linearPD scales it by nu_spw1/nu_spw0 = 1.009, within the tolerance)
    want = np.interp(tt, sol_t, sol_p)
    err_fixed = np.abs(np.angle(np.exp(1j * (a_fixed - want))))
    err_plain = np.abs(np.angle(np.exp(1j * (a_plain - want))))
    early = (tt > s2[0] - 1) & (tt < s2[0] + 25)
    print(f"\n[spwmap] relabelled {n}; |applied - solutions| on spw 1: relabelled table max "
          f"{err_fixed.max():.3f} rad; labels as written, first 25 s of scan 2 max "
          f"{err_plain[early].max():.3f} rad")
    assert err_fixed.max() < 0.02
    assert err_plain[early].max() > 0.5


def test_data_mode_corrects_every_observation_of_merged_setups(tmp_path, monkeypatch):
    """End to end (selfcal_measurement, combine='scan,spw'): two EBs of one setup with static
    antenna phase errors, concatenated (spws merged, labels 0 and 1). Stage 1 (one solution per
    EB) must correct both observations: applycal runs per observation with the table's maps.
    Limit the run to stage 1 with a short CLEAN to exercise the spw mapping."""
    import casatasks
    import casatools
    from ajisai import GainCalConfig, ImagingConfig, selfcal_measurement
    from ajisai import solint as so
    from tests.casa_sim import simulate_ms
    monkeypatch.setattr(so, "MAX_PHASE_STAGES", 1)
    kw = dict(KW, source=((0.06, 0.0, 0.0, 0.3, 0.3, 0.0),), noise="5mJy", scans=3, scan_s=90.0)
    ebs = []
    for k in range(2):
        ms = simulate_ms(str(tmp_path / f"e{k}.ms"), seed=20 + k, date=f"{2017 + k}/05/01/00:00:00",
                         phase_rms_deg=0.0, **kw)
        rng = np.random.default_rng(30 + k)
        tb = casatools.table()
        tb.open(ms, nomodify=False)
        try:
            a1 = tb.getcol("ANTENNA1")
            a2 = tb.getcol("ANTENNA2")
            ph = rng.uniform(-1.5, 1.5, int(max(a1.max(), a2.max())) + 1)
            for d in np.unique(tb.getcol("DATA_DESC_ID")):
                sub = tb.selectrows(np.flatnonzero(tb.getcol("DATA_DESC_ID") == d).tolist())
                s1, s2 = sub.getcol("ANTENNA1"), sub.getcol("ANTENNA2")
                sub.putcol("DATA", sub.getcol("DATA") * np.exp(1j * (ph[s1] - ph[s2]))[None, None, :])
                sub.close()
        finally:
            tb.close()
        ebs.append(ms)
    cat = str(tmp_path / "cat.ms")
    casatasks.concat(vis=ebs, concatvis=cat, dirtol="0.01arcsec", copypointing=False)
    crtf = tmp_path / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n")
    aj = selfcal_measurement(cat, results_dir=str(tmp_path / "out"),
                             gaincal=GainCalConfig(combine="scan,spw"),
                             imaging=ImagingConfig(mask_mode="user", user_mask=str(crtf), niter=100,
                                                   final_depth=()))
    st1 = aj._stage(1)
    assert st1["status"] in ("ok", "anomaly")
    applied = st1["solve"]["applycal"]
    rec = st1["selection"]["spwmap"]
    print(f"\n[spwmap] end to end: labels {rec['labels_by_observation']}, spwmap {applied['spwmap']}, "
          f"per observation {applied['spwmap_per_observation']}")
    assert rec["labels_by_observation"] == {"0": [0], "1": [1]}
    assert applied["spwmap"] == [] and applied["spwmap_per_observation"] == {"0": [0, 0],
                                                                             "1": [1, 1]}

    def scatter(ms):
        """rms phase (rad) of the cross-correlation data per observation (a resolved source at
        the phase centre: zero phase when calibrated)."""
        tb = casatools.table()
        tb.open(ms)
        out = {}
        try:
            for d in np.unique(tb.getcol("DATA_DESC_ID")):
                q = tb.query(f"DATA_DESC_ID=={int(d)} && ANTENNA1!=ANTENNA2")
                try:
                    o = q.getcol("OBSERVATION_ID")
                    ph = np.angle(q.getcol("DATA").mean(axis=(0, 1)))
                finally:
                    q.close()
                for x in np.unique(o):
                    out.setdefault(int(x), []).append(ph[o == x])
        finally:
            tb.close()
        return {x: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for x, v in out.items()}
    before, after = scatter(cat), scatter(st1["stage_ms"])
    print(f"[spwmap] rms phase per observation: input {before}, stage 1 {after}")
    assert all(after[o] < 0.3 * before[o] for o in (0, 1))


# ---------------------------------------------------------------------------
# Per-baseband tables
# ---------------------------------------------------------------------------
def _name_basebands(ms, bb_of_spw):
    """Give the spws ALMA-like names carrying their baseband (``X#BB_k#SW-01#FULL_RES``)."""
    import casatools
    tb = casatools.table()
    tb.open(ms + "/SPECTRAL_WINDOW", nomodify=False)
    try:
        names = [f"X0000#ALMA_RB_06#BB_{bb_of_spw[i]}#SW-01#FULL_RES" for i in range(tb.nrows())]
        tb.putcol("NAME", np.array(names))
    finally:
        tb.close()


def test_per_baseband_solve_appends_one_table_and_its_spwmap_reaches_every_spw(tmp_path):
    """A stage solved per baseband is one gaincal call per baseband (its spws selected, combine='spw')
    appended to one table: the table carries one label per baseband and observation, read by
    ``spectral_window_info`` + ``spwmap_from_baseband_labels``; applycal with that map corrects every spw.
    The frequency and the baseband of every spw are read from the MS."""
    import casatasks
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary, spectral_window_info
    from tests.casa_sim import simulate_ms
    kw = dict(KW, freq_ghz=(230.0, 232.0, 244.0, 246.0), nchan=(4, 4, 4, 4), chan_mhz=(250.0,) * 4)
    ms = simulate_ms(str(tmp_path / "bb.ms"), seed=41, **kw)
    bb = {0: 1, 1: 1, 2: 2, 3: 2}
    _name_basebands(ms, bb)
    casatasks.clearcal(vis=ms, addmodel=True)                   # MODEL_DATA (unity) for the summary and the gate
    freq, basebands = spectral_window_info(ms)
    # the simulated spws start at the given frequency (4 x 250 MHz channels: centre + 375 MHz)
    assert basebands == bb and freq[0] == pytest.approx(230.375e9, rel=1e-4) and freq[3] == pytest.approx(246.375e9, rel=1e-4)
    vs = read_vis_summary(ms)
    assert vs.spw_baseband == bb and vs.baseband_known()
    assert set(vs.group_codes("bb").tolist()) == {1, 2}
    f = vs.freq_factor()
    assert f[vs.spw == 0] == pytest.approx(freq[0] / np.mean(list(freq.values())), rel=1e-6)
    f_bb = vs.freq_factor(vs.group_codes("bb"))
    assert f_bb[vs.spw == 0] == pytest.approx(freq[0] / (0.5 * (freq[0] + freq[1])), rel=1e-6)
    ct = str(tmp_path / "bb.pcal")
    shutil.rmtree(ct, ignore_errors=True)
    for i, (b, spws) in enumerate(sorted({1: [0, 1], 2: [2, 3]}.items())):
        casatasks.gaincal(vis=ms, caltable=ct, spw=",".join(str(x) for x in spws), solint="inf",
                          combine="scan,spw", calmode="p", gaintype="T", refant="0", minsnr=0.0,
                          minblperant=4, append=(i > 0))
    labels = _aj(ms)._caltable_spw_labels(ct)
    print(f"\n[per-bb] labels {labels}")
    assert labels == {0: [0, 2]}
    # the frequency gaincal wrote for each label (what linearPD scales from): the mean of the baseband's spws,
    # for the first baseband too after the appended second call
    import casatools
    tb = casatools.table()
    tb.open(ct + "/SPECTRAL_WINDOW")
    try:
        ct_freq = {i: float(np.mean(tb.getcell("CHAN_FREQ", i))) for i in range(tb.nrows())}
    finally:
        tb.close()
    print(f"[per-bb] caltable spw frequencies (GHz) { {k: v / 1e9 for k, v in ct_freq.items()} }")
    assert ct_freq[0] == pytest.approx(0.5 * (freq[0] + freq[1]), rel=1e-6)
    assert ct_freq[2] == pytest.approx(0.5 * (freq[2] + freq[3]), rel=1e-6)
    spws = {int(o): sorted(int(x) for x in np.unique(vs.spw[vs.obs == o])) for o in np.unique(vs.obs)}
    m = so.spwmap_from_baseband_labels(labels, spws, bb, 4)
    assert m["global"] == [0, 0, 2, 2] and m["missing"] == {}
    casatasks.applycal(vis=ms, gaintable=[ct], spwmap=[m["global"]], interp=["linearPD"], calwt=[False],
                       applymode="calonly", flagbackup=False)
    frac = _corrected_fraction(ms)
    print(f"[per-bb] corrected fraction per (observation, spw) {frac}")
    assert all(v > 0.9 for v in frac.values()) and len(frac) == 4
    # the gate reads a per-baseband table through the baseband of each label
    geom = so.geometry(vs)
    cand = [c for c in so.geometry_candidates(geom) if c["kind"] == "eb"][0]
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    gt = so.gate_table(vs, geom, cand, s_rows, "bb")
    import casatools
    tb = casatools.table()
    tb.open(ct)
    try:
        res = so.caltable_gate(gt, tb.getcol("TIME"), tb.getcol("OBSERVATION_ID"), tb.getcol("SPECTRAL_WINDOW_ID"),
                               tb.getcol("ANTENNA1"), spw_baseband=bb)
    finally:
        tb.close()
    assert res["unmatched"] == 0


# ---------------------------------------------------------------------------
# The reference frequency of each EB in a combined-spw table
# ---------------------------------------------------------------------------
# Two EBs of different tunings and spw bandwidths; odd channel counts, so that the spw centre is a channel (CASA
# 6.5.6 scales with the frequency of channel nchan/2, 6.7.4 with the mean of the channels: the same for odd nchan)
SIMULATED_EB_SPWS = (dict(freq_ghz=(224.0, 226.0, 240.0), nchan=(7, 5, 15), chan_mhz=(250.0, 31.25, 125.0)),
           dict(freq_ghz=(215.0, 217.0, 231.0), nchan=(5, 9, 5), chan_mhz=(400.0, 62.5, 250.0)))
SIMULATED_BASEBANDS = {0: 1, 1: 1, 2: 2, 3: 1, 4: 1, 5: 2}


def _concat_unequal_bandwidth_ebs(tmp_path):
    import casatasks
    from tests.casa_sim import simulate_ms
    kw = dict(nant=8, scans=2, scan_s=60.0, int_s=6.0, noise="0.2mJy", source=((1.0, 0.0, 0.0, 0.05, 0.05, 0.0),),
              shared_scans=True, phase_rms_deg=20.0)
    ebs = [simulate_ms(str(tmp_path / f"n{k}.ms"), seed=60 + k, date=f"{2017 + k}/05/01/00:00:00", **kw,
                       **SIMULATED_EB_SPWS[k]) for k in range(2)]
    cat = str(tmp_path / "n.ms")
    casatasks.concat(vis=ebs, concatvis=cat, dirtol="0.01arcsec", copypointing=False)
    _name_basebands(cat, SIMULATED_BASEBANDS)
    casatasks.clearcal(vis=cat, addmodel=True)
    return cat


def _caltable_chan_freq(ct):
    import casatools
    tb = casatools.table()
    tb.open(ct + "/SPECTRAL_WINDOW")
    try:
        return {i: np.atleast_1d(tb.getcell("CHAN_FREQ", i)).astype(float) for i in range(tb.nrows())}
    finally:
        tb.close()


def _applied_factor(vis, ct, per_observation):
    """Per (observation, spw), every observation of a merged spw apart: applied phase / solution phase (antenna
    j's minus antenna 0's, of the label spw the spw maps to in ``per_observation``) on the baselines to the
    reference antenna 0, at the solution times of a solint='int' table (no time interpolation), the median over
    rows and the spread over channels. The callers keep the solution phases away from +-pi (below 2.0 rad in the
    two-EB tests and below 2.5 rad in the three-EB shared-label test),
    so the version difference of linearPD's phase tracking  cannot enter."""
    import casatools
    tb = casatools.table()
    tb.open(ct)
    try:
        sol = {(int(o), int(s), round(float(t), 3), int(a)): float(p) for o, s, t, a, p, f in
               zip(tb.getcol("OBSERVATION_ID"), tb.getcol("SPECTRAL_WINDOW_ID"), tb.getcol("TIME"),
                   tb.getcol("ANTENNA1"), np.angle(tb.getcol("CPARAM")[0, 0]), tb.getcol("FLAG")[0, 0]) if not f}
    finally:
        tb.close()
    tb.open(vis + "/DATA_DESCRIPTION")
    dd_spw = tb.getcol("SPECTRAL_WINDOW_ID")
    tb.close()
    out = {}
    tb.open(vis)
    try:
        for dd in range(len(dd_spw)):
            q = tb.query(f"DATA_DESC_ID=={dd} && ANTENNA1==0 && ANTENNA2>0")
            try:
                t, a2, ob = q.getcol("TIME"), q.getcol("ANTENNA2"), q.getcol("OBSERVATION_ID")
                ph = np.angle(q.getcol("CORRECTED_DATA")[0] / q.getcol("DATA")[0])
            finally:
                q.close()
            for obs in np.unique(ob):          # a spw merged by concat holds several observations
                sel = ob == obs
                lab = int(per_observation[int(obs)][int(dd_spw[dd])])
                # the solution of baseline 0-j in the spw's label: antenna j's minus the reference antenna's
                psi = np.array([sol.get((int(obs), lab, round(float(x), 3), int(a)), np.nan)
                                - sol.get((int(obs), lab, round(float(x), 3), 0), np.nan)
                                for x, a in zip(t[sel], a2[sel])])
                ok = np.isfinite(psi) & (np.abs(psi) > 0.2)
                r = ph[:, sel][:, ok] / psi[ok][None, :]
                out[(int(obs), int(dd_spw[dd]))] = (float(np.median(r)), float(np.ptp(np.median(r, axis=1))),
                                                    int(ok.sum()), float(np.abs(ph[:, sel]).max()))
    finally:
        tb.close()
    return out


@pytest.mark.parametrize("mode", ["all", "bb"])
def test_two_eb_table_scales_each_eb_from_its_own_reference_frequency(tmp_path, mode):
    """gaincal writes the bandwidth-weighted mean of all selected spws of both EBs
    into the first label of each call and leaves the other labels at their own spw centre; the core writes each
    EB's (per baseband: each EB's baseband's) bandwidth-weighted mean into its label, the value G2's
    ``freq_factor`` uses, and applycal linearPD then applies phi * nu_s / nu_ref(EB) to every spw of each EB."""
    import casatasks
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary
    cat = _concat_unequal_bandwidth_ebs(tmp_path)
    vs = read_vis_summary(cat)
    freq, bw = vs.spw_freq_hz, vs.spw_bandwidth_hz
    assert bw[0] == pytest.approx(7 * 250e6) and bw[1] == pytest.approx(5 * 31.25e6)
    spws = {0: [0, 1, 2], 1: [3, 4, 5]}
    groups = ({1: [0, 1, 3, 4], 2: [2, 5]} if mode == "bb" else {None: list(range(6))})
    ct = str(tmp_path / f"n_{mode}.G")
    shutil.rmtree(ct, ignore_errors=True)
    for i, sel in enumerate(groups.values()):
        casatasks.gaincal(vis=cat, caltable=ct, spw=",".join(str(x) for x in sel), solint="int", combine="spw",
                          calmode="p", gaintype="T", refant="0", minsnr=0.0, minblperant=4, append=(i > 0))
    written = _caltable_chan_freq(ct)
    labels = _aj(cat)._caltable_spw_labels(ct)
    print(f"\n[reference frequency {mode}] labels {labels}, as written (GHz) "
          f"{ {k: round(float(v[0]) / 1e9, 6) for k, v in written.items()} }")
    # gaincal's own values: the first label of each call carries the mean of all its selected spws (both EBs)
    firsts = [min(sel) for sel in groups.values()]
    for lab, sel in zip(firsts, groups.values()):
        assert written[lab][0] == pytest.approx(so.bandwidth_weighted_frequency(sel, freq, bw), rel=1e-9)
    rec = _aj(cat)._data_spwmap(vs, ct, mode)
    nr = rec["reference_frequency"]
    assert nr["conflicts"] == {} and nr["skipped"] == {}
    after = _caltable_chan_freq(ct)
    f_g2 = vs.freq_factor(vs.group_codes("bb") if mode == "bb" else None)
    want = {}
    for o, sp in spws.items():
        for s in sp:
            grp = [x for x in sp if mode != "bb" or SIMULATED_BASEBANDS[x] == SIMULATED_BASEBANDS[s]]
            nu_ref = so.bandwidth_weighted_frequency(grp, freq, bw)
            lab = (rec["per_observation"][o][s])
            assert after[lab].size == 1 and after[lab][0] == pytest.approx(nu_ref, rel=1e-12)
            assert nr["labels"][str(lab)]["nu_ref_hz"] == pytest.approx(nu_ref, rel=1e-12)
            # G2 scales with the same nu_ref
            assert f_g2[(vs.obs == o) & (vs.spw == s)][0] == pytest.approx(freq[s] / nu_ref, rel=1e-12)
            want[(o, s)] = freq[s] / nu_ref
    # gaincal left at least one EB's label at its own centre: the rewrite changed it
    assert any(abs(written[int(k)][0] - v["nu_ref_hz"]) > 1e8 for k, v in nr["labels"].items())
    vis = str(tmp_path / f"n_{mode}_apply.ms")
    shutil.copytree(cat, vis)
    if rec["global"] is not None:
        _aj(vis)._applycal(vis, ct, spwmap=rec["global"], interp="linearPDperobs")
    else:
        _aj(vis)._applycal(vis, ct, interp="linearPDperobs", per_observation=rec["per_observation"])
    got = _applied_factor(vis, ct, rec["per_observation"])
    print(f"[reference frequency {mode}] applied / solution phase per (observation, spw): measured, wanted "
          f"{ {k: (round(v[0], 6), round(want[k], 6), v[2]) for k, v in got.items()} }")
    assert set(got) == set(want)
    for k, (f, spread, n, mx) in got.items():
        assert n > 40 and mx < 2.0
        assert f == pytest.approx(want[k], abs=5e-6)
        assert spread < 1e-5                      # one factor for all channels of the spw


def test_fixed_schedule_table_with_spw_combined_gets_each_eb_reference_frequency(tmp_path):
    """The fixed schedule with spw in the user's ``GainCalConfig.combine`` (one
    gaincal over all spws, applied with the configured spwmap): the core writes each EB's bandwidth-weighted mean
    of its spws with data into the EB's label (``spws_with_data`` reads them from the MS), and applycal linearPD then
    applies phi * nu_s / nu_ref(EB) to every spw with the user's spwmap [0, 0, 0, 3, 3, 3]."""
    import casatasks
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary, spws_with_data
    cat = _concat_unequal_bandwidth_ebs(tmp_path)
    vs = read_vis_summary(cat)
    freq, bw = vs.spw_freq_hz, vs.spw_bandwidth_hz
    assert spws_with_data(cat) == {0: [0, 1, 2], 1: [3, 4, 5]} == spws_with_data(cat, "0")
    ct = str(tmp_path / "n_fixed.G")
    shutil.rmtree(ct, ignore_errors=True)
    casatasks.gaincal(vis=cat, caltable=ct, solint="int", combine="spw", calmode="p", gaintype="T", refant="0",
                      minsnr=0.0, minblperant=4)
    written = _caltable_chan_freq(ct)
    nr = _aj(cat)._write_fixed_reference_frequencies(cat, ct, "0")
    assert nr["conflicts"] == {} and nr["skipped"] == {} and set(nr["labels"]) == {"0", "3"}
    after = _caltable_chan_freq(ct)
    nu = {0: so.bandwidth_weighted_frequency([0, 1, 2], freq, bw),
          1: so.bandwidth_weighted_frequency([3, 4, 5], freq, bw)}
    assert after[0][0] == pytest.approx(nu[0], rel=1e-12) and after[3][0] == pytest.approx(nu[1], rel=1e-12)
    assert nr["labels"]["3"]["gaincal_hz"] == pytest.approx(written[3][0]) and abs(written[3][0] - nu[1]) > 1e8
    user_map = [0, 0, 0, 3, 3, 3]
    vis = str(tmp_path / "n_fixed_apply.ms")
    shutil.copytree(cat, vis)
    _aj(vis)._applycal(vis, ct, spwmap=user_map, interp="linearPDperobs")
    got = _applied_factor(vis, ct, {0: user_map, 1: user_map})
    print(f"\n[fixed schedule] applied / solution phase per (observation, spw): measured, wanted "
          f"{ {k: (round(v[0], 6), round(freq[k[1]] / nu[k[0]], 6), v[2]) for k, v in got.items()} }")
    assert set(got) == {(0, 0), (0, 1), (0, 2), (1, 3), (1, 4), (1, 5)}
    for (o, s), (f, spread, n, mx) in got.items():
        assert n > 40 and mx < 2.0
        assert f == pytest.approx(freq[s] / nu[o], abs=5e-6)
        assert spread < 1e-5


# Shared-label mapping. Three EBs share one
# wide continuum spw (concat merges it, as in ASEBI's test_casa_lines) and each has its own spws; gaincal labels the
# combined solution of every EB with the shared spw although their reference frequencies differ by percent. Odd
# channel counts. Per EB: wide (BB_1), narrow (BB_1), another (BB_2).
SHARED_EBS = (dict(freq_ghz=(231.0, 216.0, 218.0), nchan=(15, 5, 7), chan_mhz=(125.0, 100.0, 250.0)),
              dict(freq_ghz=(231.0, 245.0, 247.0), nchan=(15, 9, 5), chan_mhz=(125.0, 62.5, 400.0)),
              dict(freq_ghz=(231.0, 228.0, 221.0), nchan=(15, 5, 9), chan_mhz=(125.0, 125.0, 125.0)))
SHARED_BB = {0: 1, 1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 2}


@pytest.mark.parametrize("mode", ["all", "bb"])
def test_shared_label_is_separated_and_each_eb_scaled_from_its_own_reference_frequency(tmp_path, mode):
    """When three EBs share an spw label, the data mode keeps one EB
    on the shared label and relabels the others to one of their own spws (a direct edit, recorded in ``separated``),
    the map record is that of the relabelled table (applycal per observation), each label carries its EB's
    bandwidth-weighted mean -- the value of G2's ``freq_factor`` -- with no conflict and no warning, and applycal
    linearPD applies phi * nu_s / nu_ref(EB) to every spw of every EB (5e-6)."""
    import warnings as _w
    import casatasks
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary
    from tests.casa_sim import simulate_ms
    kw = dict(nant=8, scans=2, scan_s=60.0, int_s=6.0, noise="0.2mJy", source=((1.0, 0.0, 0.0, 0.05, 0.05, 0.0),),
              shared_scans=True, phase_rms_deg=20.0)
    ebs = [simulate_ms(str(tmp_path / f"s{k}.ms"), seed=70 + k, date=f"{2017 + k}/05/01/00:00:00", **kw,
                       **SHARED_EBS[k]) for k in range(3)]
    cat = str(tmp_path / "s.ms")
    casatasks.concat(vis=ebs, concatvis=cat, dirtol="0.01arcsec", copypointing=False)
    _name_basebands(cat, SHARED_BB)
    casatasks.clearcal(vis=cat, addmodel=True)
    vs = read_vis_summary(cat)
    freq, bw = vs.spw_freq_hz, vs.spw_bandwidth_hz
    spws = {int(o): sorted(int(x) for x in np.unique(vs.spw[vs.obs == o])) for o in np.unique(vs.obs)}
    assert spws == {0: [0, 1, 2], 1: [0, 3, 4], 2: [0, 5, 6]}, spws      # the wide spw merged, the others not
    groups = [[0, 1, 3, 5], [2, 4, 6]] if mode == "bb" else [list(range(7))]
    ct = str(tmp_path / f"s_{mode}.G")
    shutil.rmtree(ct, ignore_errors=True)
    for i, sel in enumerate(groups):
        casatasks.gaincal(vis=cat, caltable=ct, spw=",".join(str(x) for x in sel), solint="int", combine="spw",
                          calmode="p", gaintype="T", refant="0", minsnr=0.0, minblperant=4, append=(i > 0))
    labels0 = _aj(cat)._caltable_spw_labels(ct)
    print(f"\n[shared spw label {mode}] labels as written {labels0}")
    m0 = (so.spwmap_from_baseband_labels(labels0, spws, SHARED_BB, 7) if mode == "bb"
          else so.spwmap_from_labels(labels0, spws, 7))
    old = so.label_reference_frequencies(m0["per_observation"], labels0, spws, freq, bw)
    assert old["conflicts"], "the shared label of different reference frequencies must occur"
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        rec = _aj(cat)._data_spwmap(vs, ct, mode)
    assert not [w for w in caught if "reference frequenc" in str(w.message)], [str(w.message) for w in caught]
    nr = rec["reference_frequency"]
    assert nr["conflicts"] == {} and nr["skipped"] == {} and rec["separated"]
    assert [(m["observation"], m["from"], m["to"]) for m in nr["separated"]] == \
        [(m["observation"], m["from"], m["to"]) for m in rec["separated"]]
    assert rec["global"] is None
    labels1 = _aj(cat)._caltable_spw_labels(ct)
    for m in rec["separated"]:
        o = m["observation"]
        assert m["to"] in spws[o] and m["to"] in labels1[o] and m["from"] not in labels1[o] and m["rows"] > 0
        assert mode != "bb" or SHARED_BB[m["to"]] == SHARED_BB[m["from"]]
    after = _caltable_chan_freq(ct)
    f_g2 = vs.freq_factor(vs.group_codes("bb") if mode == "bb" else None)
    want = {}
    for o, sp in spws.items():
        for s in sp:
            grp = [x for x in sp if mode != "bb" or SHARED_BB[x] == SHARED_BB[s]]
            nu_ref = so.bandwidth_weighted_frequency(grp, freq, bw)
            lab = int(rec["per_observation"][o][s])
            assert after[lab].size == 1 and after[lab][0] == pytest.approx(nu_ref, rel=1e-12), (o, s, lab)
            assert f_g2[(vs.obs == o) & (vs.spw == s)][0] == pytest.approx(freq[s] / nu_ref, rel=1e-12)
            want[(o, s)] = freq[s] / nu_ref
    for k, per in old["conflicts"].items():           # the union's value was off by more than the tolerance
        assert max(abs(float(x) / old["labels"][k]["nu_ref_hz"] - 1.0) for x in per.values()) > 1e-3
    vis = str(tmp_path / f"s_{mode}_apply.ms")
    shutil.copytree(cat, vis)
    _aj(vis)._applycal(vis, ct, interp="linearPDperobs", per_observation=rec["per_observation"])
    got = _applied_factor(vis, ct, rec["per_observation"])
    print(f"[shared spw label {mode}] separated {[(m['observation'], m['from'], m['to']) for m in rec['separated']]}; "
          f"applied / solution phase per (observation, spw): measured, wanted "
          f"{ {k: (round(v[0], 6), round(want[k], 6), v[2]) for k, v in got.items()} }")
    assert set(got) == set(want)
    for k, (f, spread, n, mx) in got.items():
        # enough rows with |psi| > 0.2 per (observation, spw) and phases far from +-pi; the three
        # EBs' antenna phases differ, so these bounds are looser than the two-EB test's
        assert n > 30 and mx < 2.5
        assert f == pytest.approx(want[k], abs=5e-6)
        assert spread < 1e-5
