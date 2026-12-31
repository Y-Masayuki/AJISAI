"""
Write the amplitude solution to a gaincal skeleton and apply it with applycal.

Marked ``casa``. Two simulated execution blocks (different days) with static antenna amplitude errors (3 % rms) in
DATA, concatenated, with the noise-free simulation of the same sky in MODEL_DATA. The solution of
``ampstage.solve_amplitudes`` (one per EB, spws combined), with two antennas of the first EB not applied, goes through
``core.write_amplitude_caltable`` (gaincal skeleton 'ap', minsnr 0), ``core._amplitude_spwmap``,
``core._apply_amplitude_table`` (calonly, calwt False, 'linearperobs') and split of CORRECTED:

* every row is divided by exactly the correction the numpy model of the table predicts (``ampstage.row_amplitudes``);
* the normalisation of each observation survives the concatenation: the P-weighted mean of the log correction of
  each EB is 0 (CASA's solnorm would normalise across both EBs);
* WEIGHT and SIGMA do not change (calwt False);
* the baseline between the two antennas not applied keeps its data exactly; a baseline from one of them to an applied
  antenna is divided by that antenna's amplitude only.
"""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa

SIGMA_TRUE = 0.03


def _scale_data(ms: str, ln_a: np.ndarray) -> None:
    """DATA *= a_1 a_2 with ln a per (observation, antenna)."""
    import casatools
    tb = casatools.table()
    tb.open(ms, nomodify=False)
    try:
        a1 = tb.getcol("ANTENNA1")
        a2 = tb.getcol("ANTENNA2")
        obs = tb.getcol("OBSERVATION_ID")
        d = tb.getcol("DATA")
        f = np.exp(ln_a[obs, a1] + ln_a[obs, a2])
        tb.putcol("DATA", d * f[None, None, :])
    finally:
        tb.close()


def _model_from(true_ms: str, obs_ms: str) -> None:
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


def _columns(ms: str, cols):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        return {c: tb.getcol(c) for c in cols}
    finally:
        tb.close()


@pytest.fixture(scope="module")
def stage(tmp_path_factory):
    import casatasks
    from ajisai import ampstage as am
    from ajisai import core
    from ajisai import solint as so
    from ajisai.ms_utils import read_vis_summary
    from tests.casa_sim import simulate_ms

    work = tmp_path_factory.mktemp("ajisai_ampstage")
    kw = dict(nchan=(8, 8), chan_mhz=(62.5, 62.5), freq_ghz=(230.0, 245.0), scans=2, scan_s=96.0, int_s=6.0,
              phase_rms_deg=0.0, shared_scans=True)
    true_ebs, obs_ebs = [], []
    for k, date in enumerate(("2017/05/01/00:00:00", "2017/05/02/00:00:00")):
        true_ebs.append(simulate_ms(str(work / f"true{k}.ms"), noise="1e-6Jy", seed=10 + k, date=date, **kw))
        obs_ebs.append(simulate_ms(str(work / f"obs{k}.ms"), noise="2mJy", seed=10 + k, date=date, **kw))
    true_cat, obs_cat = str(work / "true.ms"), str(work / "obs.ms")
    for ebs, cat in ((true_ebs, true_cat), (obs_ebs, obs_cat)):
        casatasks.concat(vis=ebs, concatvis=cat, dirtol="0.01arcsec", copypointing=False)
    n_ant = int(_columns(obs_cat, ["ANTENNA2"])["ANTENNA2"].max()) + 1
    ln_a = np.random.default_rng(5).normal(0.0, SIGMA_TRUE, (2, n_ant))
    _scale_data(obs_cat, ln_a)
    _model_from(true_cat, obs_cat)

    vs = read_vis_summary(obs_cat, None, band_halves=True)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    cand = am.eb_candidate(geom)
    sol = am.solve_amplitudes(vs, geom, cand, "all", {0: 0.05, 1: 0.05}, s_rows)
    u0 = int(np.flatnonzero(sol["units"].obs == 0)[0])
    dropped = (2, 5)
    good = sol["good"].copy()
    good[u0, list(dropped)] = False                       # e.g. failed G1a: amplitude 1, calonly
    values, _, _ = am.normalise(sol["amp"], good, sol["W"], sol["units"])
    sol = dict(sol, good=good, amplitude=values)

    recv = str(work / "receiving.ms")
    shutil.copytree(obs_cat, recv)
    table = str(work / "amplitude.acal")
    casatasks.gaincal(vis=recv, caltable=table, solint="inf", combine="scan,spw", refant="", minblperant=4,
                      minsnr=0.0, gaintype="T", calmode="ap", solnorm=False)
    chk = core.write_amplitude_caltable(table, vs, sol, geom.int_time)
    maps = core._amplitude_spwmap(table, vs, "all")
    applied = core._apply_amplitude_table(recv, table, maps)
    out = str(work / "stage.ms")
    casatasks.split(vis=recv, outputvis=out, datacolumn="corrected")
    expect, _ = am.row_amplitudes(vs, sol["units"], sol["amplitude"], sol["good"])
    return {"in": obs_cat, "out": out, "vs": vs, "sol": sol, "chk": chk, "maps": maps, "applied": applied,
            "expect": expect, "dropped": dropped, "u0": u0, "table": table, "work": work}


def _keyed(ms: str, cols):
    """Columns of an MS with each row's key (observation, spw, antenna1, antenna2, time to 1 ms)."""
    keycols = ("TIME", "ANTENNA1", "ANTENNA2", "OBSERVATION_ID", "DATA_DESC_ID")
    c = _columns(ms, tuple(cols) + keycols)
    dd_spw = _columns(ms + "/DATA_DESCRIPTION", ["SPECTRAL_WINDOW_ID"])["SPECTRAL_WINDOW_ID"]
    keys = list(zip(c["OBSERVATION_ID"].tolist(), dd_spw[c["DATA_DESC_ID"]].tolist(), c["ANTENNA1"].tolist(),
                    c["ANTENNA2"].tolist(), np.round(c["TIME"], 3).tolist()))
    return c, keys


def _row_ratio(st):
    """Per row of the input MS: |DATA_out| / |DATA_in| (unflagged samples) and the row's key. The rows of the stage MS
    are joined on the key because split can reorder rows across spws for the same baseline and time."""
    a, keys = _keyed(st["in"], ("DATA", "FLAG"))
    b, keys_out = _keyed(st["out"], ("DATA",))
    where = {k: i for i, k in enumerate(keys_out)}
    assert len(where) == len(keys_out) and set(where) == set(keys)
    idx = np.array([where[k] for k in keys])
    out = b["DATA"][..., idx]
    ok = ~a["FLAG"] & (np.abs(a["DATA"]) > 0)
    r = np.where(ok, np.abs(out) / np.where(ok, np.abs(a["DATA"]), 1.0), np.nan)
    ratio = np.nanmean(r.reshape(-1, r.shape[-1]), axis=0)
    return ratio, keys


def test_the_written_table_reads_back(stage):
    chk = stage["chk"]
    assert chk["pass"], chk
    assert chk["max_phase_rad"] <= 1e-6 and chk["max_amplitude_relative_error"] <= 1e-6
    assert stage["applied"]["spwmap"] is not None or stage["applied"]["spwmap_per_observation"]


def test_applycal_divides_by_the_predicted_correction_and_keeps_each_eb_normalised(stage):
    vs = stage["vs"]
    ratio, keys = _row_ratio(stage)
    want = {(int(o), int(s), int(i), int(j), round(float(t), 3)): float(g)
            for o, s, i, j, t, g in zip(vs.obs, vs.spw, vs.a1, vs.a2, vs.time, stage["expect"])}
    pw = {(int(o), int(s), int(i), int(j), round(float(t), 3)): float(p)
          for o, s, i, j, t, p in zip(vs.obs, vs.spw, vs.a1, vs.a2, vs.time, vs.P)}
    got = np.array([1.0 / x for x in ratio])
    exp = np.array([want.get(k, np.nan) for k in keys])
    p = np.array([pw.get(k, 0.0) for k in keys])
    use = np.isfinite(got) & np.isfinite(exp) & (p > 0)
    assert use.sum() > 0.9 * len(keys)
    np.testing.assert_allclose(got[use], exp[use], rtol=1e-5)
    obs = np.array([k[0] for k in keys])
    for o in (0, 1):
        sel = use & (obs == o)
        mean_ln = float(np.sum(p[sel] * np.log(got[sel])) / np.sum(p[sel]))
        assert abs(mean_ln) < 1e-5, (o, mean_ln)     # per-observation normalisation, not one over both EBs


def test_weights_do_not_change(stage):
    a = _columns(stage["in"], ("WEIGHT", "SIGMA"))
    b = _columns(stage["out"], ("WEIGHT", "SIGMA"))
    np.testing.assert_array_equal(a["WEIGHT"], b["WEIGHT"])
    np.testing.assert_array_equal(a["SIGMA"], b["SIGMA"])


def test_solutions_not_applied_leave_their_data(stage):
    ratio, keys = _row_ratio(stage)
    k, m = stage["dropped"]
    vals = stage["sol"]["amplitude"][stage["u0"]]
    both = [r for r, key in zip(ratio, keys) if key[0] == 0 and {key[2], key[3]} == {k, m}]
    assert both and np.allclose(both, 1.0, atol=1e-6)            # neither end corrected: the data are unchanged
    other = [(r, key) for r, key in zip(ratio, keys) if key[0] == 0 and key[2] == k and key[3] not in (k, m)]
    assert other
    for r, key in other:                                         # only the applied antenna's amplitude divides
        assert r == pytest.approx(1.0 / vals[key[3]], rel=1e-5)


def test_the_receiving_copy_is_never_the_input(stage):
    # applycal writes into the copy. The input's CORRECTED_DATA remains equal to DATA as initialized by clearcal.
    c = _columns(stage["in"], ("DATA", "CORRECTED_DATA"))
    np.testing.assert_array_equal(c["CORRECTED_DATA"], c["DATA"])
    assert os.path.isdir(stage["out"])


def test_an_observation_without_rows_is_left_and_the_other_gets_its_amplitudes(stage):
    """gaincal gave no row for the second observation: its data stay, those of the first are as with a full table."""
    import casatasks
    import casatools
    from ajisai import core
    from ajisai import solint as so

    vs, sol, work = stage["vs"], stage["sol"], stage["work"]
    table, recv, out = (str(work / f"gap{x}") for x in (".acal", "_receiving.ms", "_stage.ms"))
    shutil.copytree(stage["table"], table)
    tb = casatools.table()
    tb.open(table, nomodify=False)
    try:
        tb.removerows(np.flatnonzero(tb.getcol("OBSERVATION_ID") == 1))
    finally:
        tb.close()
    int_time = so.geometry(vs).int_time
    assert not core.write_amplitude_caltable(table, vs, sol, int_time)["pass"]
    chk = core.write_amplitude_caltable(table, vs, sol, int_time, gaps=True)
    assert chk["pass"] and chk["applied_solutions_missing"] == 0
    left = core._missing_solutions(stage["in"], [table], lambda o, w: None, lambda w: "all", None, 4)
    assert set(left) == {(1, 0), (1, 1)}
    shutil.copytree(stage["in"], recv)
    core._apply_amplitude_table(recv, table, core._amplitude_spwmap(table, vs, "all"), leave=left)
    casatasks.split(vis=recv, outputvis=out, datacolumn="corrected")
    full, keys = _keyed(stage["out"], ("DATA",))
    here, keys_here = _keyed(out, ("DATA",))
    was, keys_was = _keyed(stage["in"], ("DATA",))
    where = {k: i for i, k in enumerate(keys_here)}
    for k, c, ks in ((0, full, keys), (1, was, keys_was)):
        i = [n for n, key in enumerate(ks) if key[0] == k]
        assert i and np.array_equal(here["DATA"][..., [where[ks[n]] for n in i]], c["DATA"][..., i]), k
    second = [n for n, key in enumerate(keys) if key[0] == 1]                # the full table does change them
    assert not np.array_equal(full["DATA"][..., second], here["DATA"][..., [where[keys[n]] for n in second]])
