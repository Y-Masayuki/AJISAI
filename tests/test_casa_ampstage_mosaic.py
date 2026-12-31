"""
The amplitude stage's model prediction on a mosaic.

Marked ``casa``. A three-pointing mosaic of 12 m antennas (primary beam about 25" at 230 GHz, pointings 12" apart, one
pointing per scan, two passes) simulated with the voltage pattern applied; the sky is one Gaussian 10" from the
mosaic centre. The flat-sky model is that component added to the (empty) ``.model`` image of a ``niter=0`` tclean on
the product's grid:

* ``core.predict_model_column(gridder="mosaic")`` (a fresh tclean from the model as startmodel) writes into a copy
  exactly the MODEL_DATA of the restart route AJISAI and ASEBI already use for mosaics (tclean niter 0, calcpsf and
  calcres False, from the image set the model belongs to), and applies each pointing's primary beam: the data/model
  ratio per pointing stays within the band the mosaic gridder reaches against CASA's simulator (0.87, 0.94, 0.95 in
  CASA 6.5.6 and 6.7.4; a CLEANed model gives 0.93, 0.99, 0.91 by both routes), while ``ft`` (no primary
  beam) misses the attenuation of the pointing 22" from the source by a factor of ten (0.096);
* the MS the prediction reads from is never written: only the copies get MODEL_DATA;
* ``core.selfcal_amplitude(gridder="mosaic", field=None)`` takes the stage on the mosaic with a 3 % antenna
  amplitude error and predicts with tclean, never ft, when the model is complete: the observation is the model as
  the mosaic gridder predicts it (``core.predict_model_column``), times the antenna amplitudes, plus 2 mJy of noise,
  E3b passes (D = 6.1 <= 24.5; all 16 antennas applied), and the amplitudes the stage applied, read back from its
  data, are the injected ones within their noise (``_check_gains``). The gaincal skeleton combines the fields
  (``core._amplitude_combine``), including in the line re-solve, so each correction reaches every integration.
  The check also detects a table with inverted amplitudes;
* E3b refuses a baseline-length trend put into that observation under the test's control (D = 463 for 3 % at the
  longest baseline). In a simulation with a component model, CASA applies the primary beam at the component centre
  while the mosaic gridder applies it across the source. The noise-free data/model ratio over 13 to 100 klambda is
  0.95 to 0.92 in the pointing 2" from the source and 0.89 to 0.50 in the one 22" away; simulating from the model
  image also leaves a detectable trend (D = 3835);
* a model whose flux scale is wrong in one pointing, one pointing per scan: E3 and E3b cannot see it; at 5 % the
  scan candidate's common-mode test refuses it and the EB candidate applies the antenna errors, at 0.3 % the scan
  gains absorb it (pinned as a known limit);
* the stage as it is used, with a model CLEANed from CASA's simulator's data: E3b refuses it at this S/N, on the
  mosaic and on one pointing alike (D = 22776 and 13183), and with E3b off the stage would remove most of the
  antenna error with amplitudes biased far beyond their noise.

The reference values agree to 1e-6 between CASA 6.7.4 and 6.5.6. CASA 6.7.6 on macOS produces different simulator noise
in the last case (D = 22518 and 12475).
The S/N dependence of the last item is in docs/configuration.md (``SelfcalSchedule.amplitude``).
"""
from __future__ import annotations

import math
import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa

CENTRE = ("16h00m00.0s", "-30d00m00.0s")
POINTINGS = ((-12.0, 0.0), (0.0, 0.0), (12.0, 0.0))      # arcsec from the centre
SOURCE = (0.5, 10.0, 0.0, 3.0)                           # flux (Jy), dx ("), dy ("), FWHM (")
CELL, IMSIZE = "0.2arcsec", [400, 400]


def _simulate_mosaic(msname: str, *, noise: str, seed: int, nant: int = 16, ln_a=None, pointings=POINTINGS) -> str:
    """CASA's simulator: the SOURCE component observed at ``pointings`` (arcsec from CENTRE), one pointing per scan,
    two passes, the default voltage pattern applied; ``noise`` per visibility, WEIGHT 1/noise^2; DATA times
    ``exp(ln_a_i + ln_a_j)`` when ``ln_a`` is given."""
    import casatasks
    import casatools
    from casatasks.private import simutil
    from tests.casa_sim import ARCSEC, _offset_dir

    raw = msname.rstrip("/") + ".sim"
    for p in (msname, raw):
        if os.path.exists(p):
            shutil.rmtree(p)
    sm = casatools.simulator()
    me = casatools.measures()
    cl = casatools.componentlist()
    u = simutil.simutil()
    xx, yy, zz, diam, pads, _ants, _tel, _pos = u.readantenna(casatools.ctsys.resolve("alma/simmos/alma.cycle7.3.cfg"))
    xx, yy, zz, diam, pads = xx[:nant], yy[:nant], zz[:nant], diam[:nant], pads[:nant]
    sm.open(raw)
    sm.setconfig(telescopename="ALMA", x=list(xx), y=list(yy), z=list(zz), dishdiameter=list(map(float, diam)),
                 mount=["alt-az"], antname=list(pads), padname=list(pads), coordsystem="global",
                 referencelocation=me.observatory("ALMA"))
    sm.setspwindow(spwname="spw0", freq="230GHz", deltafreq="125MHz", freqresolution="125MHz", nchannels=4,
                   stokes="XX YY")
    sm.setfeed("perfect X Y")
    pc = me.direction("J2000", *CENTRE)
    ra0, dec0 = pc["m0"]["value"], pc["m1"]["value"]
    for k, (dx, dy) in enumerate(pointings):
        a, d = _offset_dir(ra0, dec0, dx * ARCSEC, dy * ARCSEC)
        sm.setfield(sourcename=f"SIM_{k}", sourcedirection=me.direction("J2000", f"{a}rad", f"{d}rad"))
    sm.setlimits(shadowlimit=0.001, elevationlimit="8deg")
    sm.setauto(autocorrwt=0.0)
    sm.settimes(integrationtime="6s", usehourangle=True, referencetime=me.epoch("UTC", "2017/05/01/00:00:00"))
    t0 = -600.0
    for scan in range(2):
        for k in range(len(pointings)):
            sm.observe(f"SIM_{k}", "spw0", starttime=f"{t0}s", stoptime=f"{t0 + 48.0}s",
                       state_obs_mode="OBSERVE_TARGET#ON_SOURCE")
            t0 += 60.0
    sm.setvp(dovp=True, usedefaultvp=True)
    clname = raw + ".cl"
    flux, dx, dy, fwhm = SOURCE
    a, d = _offset_dir(ra0, dec0, dx * ARCSEC, dy * ARCSEC)
    cl.addcomponent(dir=f"J2000 {a}rad {d}rad", flux=flux, fluxunit="Jy", freq="230GHz", shape="Gaussian",
                    majoraxis=f"{fwhm}arcsec", minoraxis=f"{fwhm}arcsec", positionangle="0deg")
    cl.rename(clname)
    cl.done()
    sm.predict(complist=clname)
    sm.close()
    shutil.rmtree(clname)
    sm.openfromms(raw)
    sm.setseed(seed)
    sm.setnoise(mode="simplenoise", simplenoise=noise)
    sm.corrupt()
    sm.close()
    tb = casatools.table()
    tb.open(raw, nomodify=False)
    try:
        sig = float(casatools.quanta().convert(noise, "Jy")["value"])
        w = tb.getcol("WEIGHT")
        tb.putcol("WEIGHT", np.full(w.shape, 1.0 / sig ** 2))
        tb.putcol("SIGMA", np.full(w.shape, sig))
        if ln_a is not None:
            a1, a2 = tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2")
            dat = tb.getcol("DATA")
            tb.putcol("DATA", dat * np.exp(ln_a[a1] + ln_a[a2])[None, None, :])
    finally:
        tb.close()
    casatasks.split(vis=raw, outputvis=msname, datacolumn="data")
    shutil.rmtree(raw)
    me.done()
    return msname


def _flat_sky_model(work, truth_ms: str) -> str:
    """The true component on the product's grid: the empty .model image of a niter=0 tclean with the component
    added."""
    import casatasks
    import casatools
    from tests.casa_sim import ARCSEC, _offset_dir
    base = str(work / "grid")
    casatasks.tclean(vis=truth_ms, imagename=base, field="", specmode="mfs", gridder="mosaic", cell=CELL,
                     imsize=IMSIZE, phasecenter=f"J2000 {CENTRE[0]} {CENTRE[1]}", deconvolver="hogbom", niter=0,
                     savemodel="none", interactive=False)
    me = casatools.measures()
    pc = me.direction("J2000", *CENTRE)
    flux, dx, dy, fwhm = SOURCE
    a, d = _offset_dir(pc["m0"]["value"], pc["m1"]["value"], dx * ARCSEC, dy * ARCSEC)
    me.done()
    cl = casatools.componentlist()
    cl.addcomponent(dir=f"J2000 {a}rad {d}rad", flux=flux, fluxunit="Jy", freq="230GHz", shape="Gaussian",
                    majoraxis=f"{fwhm}arcsec", minoraxis=f"{fwhm}arcsec", positionangle="0deg")
    ia = casatools.image()
    ia.open(base + ".model")
    try:
        ia.modify(cl.torecord(), subtract=False)
        assert float(ia.statistics()["sum"][0]) == pytest.approx(flux, rel=0.02)
    finally:
        ia.close()
        cl.done()
    return base + ".model"


def _per_field_ratio(ms: str):
    """Per FIELD_ID: Re sum DATA MODEL* / sum |MODEL|^2 (DATA the noise-free simulation)."""
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        f = tb.getcol("FIELD_ID")
        d = tb.getcol("DATA")
        m = tb.getcol("MODEL_DATA")
    finally:
        tb.close()
    out = {}
    for k in np.unique(f):
        s = f == k
        out[int(k)] = float(np.real(np.sum(d[..., s] * np.conj(m[..., s]))) / np.sum(np.abs(m[..., s]) ** 2))
    return out


def _engine_observation(work, truth_ms: str, model: str, name: str, *, noise_jy: float, seed: int, ln_a,
                        field_scale=None, decor: float = 0.0) -> str:
    """An observation whose sky is exactly the model as the engine predicts it on the mosaic: the MODEL_DATA of
    ``core.predict_model_column(gridder="mosaic")`` on a copy of the simulation, times the antenna amplitudes
    ``exp(ln_a_i + ln_a_j)``, plus complex Gaussian noise of ``noise_jy`` per real and imaginary part (WEIGHT
    ``1/noise_jy^2``); DATA only. ``field_scale`` {FIELD_ID: factor} multiplies each pointing's rows (a model whose
    flux scale is wrong by a different factor in each pointing); ``decor`` multiplies every row by
    ``exp(-decor (|uv| / |uv|_max)^(5/3))`` (a baseline-length decorrelation no antenna gain can represent, the form of
    ``tests.ampstage_sim``)."""
    import casatasks
    import casatools
    from ajisai import core
    raw, out = str(work / f"{name}.pred"), str(work / name)
    for p in (raw, out):
        if os.path.exists(p):
            shutil.rmtree(p)
    shutil.copytree(truth_ms, raw)
    core.predict_model_column(raw, None, [model], 1, None, gridder="mosaic", cell=CELL, imsize=IMSIZE,
                              phasecenter=f"J2000 {CENTRE[0]} {CENTRE[1]}", workdir=str(work))
    rng = np.random.default_rng(seed)
    tb = casatools.table()
    tb.open(raw, nomodify=False)
    try:
        m = tb.getcol("MODEL_DATA")
        a1, a2 = tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2")
        noise = noise_jy * (rng.standard_normal(m.shape) + 1j * rng.standard_normal(m.shape))
        f = np.exp(ln_a[a1] + ln_a[a2])
        if field_scale is not None:
            fid = tb.getcol("FIELD_ID")
            f = f * np.array([float(field_scale[int(k)]) for k in fid])
        if decor:
            uvw = tb.getcol("UVW")
            b = np.hypot(uvw[0], uvw[1])
            f = f * np.exp(-float(decor) * (b / b[a1 != a2].max()) ** (5.0 / 3.0))
        tb.putcol("DATA", m * f[None, None, :] + noise)
        w = tb.getcol("WEIGHT")
        tb.putcol("WEIGHT", np.full(w.shape, 1.0 / noise_jy ** 2))
        tb.putcol("SIGMA", np.full(w.shape, noise_jy))
    finally:
        tb.close()
    casatasks.split(vis=raw, outputvis=out, datacolumn="data")
    shutil.rmtree(raw)
    return out


def _applied_ln_a(before: str, after: str, n_ant: int):
    """ln of the amplitude correction the stage applied to each antenna, per integration, read from the data: the
    stage MS is the input divided by ``a_i a_j`` (calonly; ``linearperobs`` interpolates between the table's rows in
    time), so ``ln(|DATA_in| / |DATA_out|) = ln a_i + ln a_j`` on every row, solved per integration by least squares.
    Rows are joined on (time, antennas, data description): split does not keep the row order. Returns (ln a of shape
    (n_times, n_ant), the SCAN_NUMBER of each time, the largest row residual of the solves)."""
    import casatools
    cols = ("TIME", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID", "SCAN_NUMBER", "DATA", "FLAG")
    tb = casatools.table()

    def read(ms):
        tb.open(ms)
        try:
            c = {k: tb.getcol(k) for k in cols}
        finally:
            tb.close()
        c["key"] = list(zip(np.round(c["TIME"], 3).tolist(), c["ANTENNA1"].tolist(), c["ANTENNA2"].tolist(),
                            c["DATA_DESC_ID"].tolist()))
        return c
    a, b = read(before), read(after)
    where = {k: i for i, k in enumerate(b["key"])}
    assert len(where) == len(b["key"]) and set(where) == set(a["key"])
    out_data = b["DATA"][..., np.array([where[k] for k in a["key"]])]
    ok = ~a["FLAG"] & (np.abs(a["DATA"]) > 0) & (np.abs(out_data) > 0)
    r = np.where(ok, np.abs(a["DATA"]) / np.where(ok, np.abs(out_data), 1.0), np.nan)
    lnr = np.log(np.nanmedian(r.reshape(-1, r.shape[-1]), axis=0))
    cross = (a["ANTENNA1"] != a["ANTENNA2"]) & np.isfinite(lnr)
    t = np.round(a["TIME"], 3)
    times = np.unique(t[cross])
    x = np.zeros((times.size, n_ant))
    scans = np.zeros(times.size, np.int64)
    worst = 0.0
    for k, tv in enumerate(times):
        m = np.flatnonzero(cross & (t == tv))
        A = np.zeros((m.size, n_ant))
        A[np.arange(m.size), a["ANTENNA1"][m]] += 1.0
        A[np.arange(m.size), a["ANTENNA2"][m]] += 1.0
        x[k] = np.linalg.lstsq(A, lnr[m], rcond=None)[0]
        worst = max(worst, float(np.max(np.abs(A @ x[k] - lnr[m]))))
        scans[k] = int(a["SCAN_NUMBER"][m[0]])
    return x, scans, worst


def _table_antennas(table: str, n_ant: int):
    """Per antenna of the stage's table: applied (some row not flagged), the predicted fractional amplitude error
    1/SNR of its solution (the SNR column; ``ampstage.gate_solutions``), the largest over its rows, and
    {SCAN_NUMBER: applied per antenna} of the rows (one solution per scan: the scan candidate)."""
    import casatools
    tb = casatools.table()
    tb.open(table)
    try:
        ant, scan = tb.getcol("ANTENNA1"), tb.getcol("SCAN_NUMBER")
        flag, snr = tb.getcol("FLAG"), tb.getcol("SNR")
    finally:
        tb.close()
    on = ~flag.all(axis=(0, 1))
    applied = np.zeros(n_ant, bool)
    sigma = np.full(n_ant, np.nan)
    for i in range(n_ant):
        rows = np.flatnonzero((ant == i) & on)
        if rows.size:
            applied[i] = True
            sigma[i] = float(np.max(1.0 / snr[..., rows][~flag[..., rows]]))
    by_scan = {int(s): np.isin(np.arange(n_ant), ant[on & (scan == s)]) for s in np.unique(scan)}
    return applied, sigma, by_scan


def _gain_error(x, applied, ln_a) -> float:
    """rms over the integrations and the applied antennas of the applied ``ln a`` (``_applied_ln_a``) minus the
    injected ``ln_a``, less their common mean (the stage normalises each EB: one constant per EB is free)."""
    d = np.asarray(x)[:, applied] - ln_a[applied][None, :]
    return float(np.sqrt(np.mean((d - d.mean()) ** 2)))


def _source_direction() -> str:
    import casatools
    from tests.casa_sim import ARCSEC, _offset_dir
    me = casatools.measures()
    pc = me.direction("J2000", *CENTRE)
    _flux, dx, dy, _fwhm = SOURCE
    a, d = _offset_dir(pc["m0"]["value"], pc["m1"]["value"], dx * ARCSEC, dy * ARCSEC)
    me.done()
    return f"J2000 {a}rad {d}rad"


def _cleaned_model(work, vis: str, name: str, gridder: str = "mosaic") -> str:
    """A model CLEANed from ``vis`` as the stage is used after the final image: tclean with the product's gridder
    (``mosaic`` on the mosaic's grid; ``standard`` centred on the source for one pointing), multiscale with the
    scales 0, 10 and 30 pixels (0, 0.9 and 2.6 beams), a circular mask of 6" around the source, ``nsigma`` 2 (2 times
    tclean's robust rms of the residual). Returns the ``.model``."""
    import casatasks
    base = str(work / name)
    for ext in (".model", ".image", ".psf", ".pb", ".residual", ".sumwt", ".weight", ".mask"):
        if os.path.exists(base + ext):
            shutil.rmtree(base + ext)
    src = _source_direction()
    centre = f"J2000 {CENTRE[0]} {CENTRE[1]}" if gridder == "mosaic" else src
    _j, ra, dec = src.split()
    casatasks.tclean(vis=vis, imagename=base, field="", specmode="mfs", gridder=gridder, cell=CELL, imsize=IMSIZE,
                     phasecenter=centre, deconvolver="multiscale", scales=[0, 10, 30], niter=100000, nsigma=2.0,
                     mask=f"circle[[{ra}, {dec}], 6arcsec]", savemodel="none", interactive=False)
    return base + ".model"


def _stage(obs: str, model: str, results: str, gridder: str = "mosaic") -> dict:
    """``core.selfcal_amplitude`` on every pointing with ``model``, the product's grid (mosaic) and peak S/N 1e5."""
    from ajisai import core
    centre = f"J2000 {CENTRE[0]} {CENTRE[1]}" if gridder == "mosaic" else _source_direction()
    return core.selfcal_amplitude(obs, model_images=[model], results_dir=results, field=None, peak_snr=1e5,
                                  gridder=gridder, cell=CELL, imsize=IMSIZE, phasecenter=centre)


def _scan_fields(ms: str):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        return {int(s): int(f) for s, f in zip(tb.getcol("SCAN_NUMBER"), tb.getcol("FIELD_ID"))}
    finally:
        tb.close()


@pytest.fixture(scope="module")
def mosaic(tmp_path_factory):
    work = tmp_path_factory.mktemp("ajisai_ampstage_mosaic")
    truth = _simulate_mosaic(str(work / "truth.ms"), noise="1e-6Jy", seed=3)
    model = _flat_sky_model(work, truth)
    return {"work": work, "truth": truth, "model": model}


def test_mosaic_prediction_applies_each_pointings_primary_beam(mosaic):
    import casatools
    from ajisai import core
    import casatasks
    work = mosaic["work"]
    centre = f"J2000 {CENTRE[0]} {CENTRE[1]}"
    pred = {}
    for name, gridder in (("mosaic", "mosaic"), ("ft", "standard"), ("restart", None)):
        copy = str(work / f"pred_{name}.ms")
        if os.path.exists(copy):
            shutil.rmtree(copy)
        shutil.copytree(mosaic["truth"], copy)
        if gridder is None:
            # the route AJISAI (_predict_model) and ASEBI already use for mosaics: a restart of the model's image set
            casatasks.tclean(vis=copy, imagename=mosaic["model"][:-len(".model")], field="", specmode="mfs",
                             gridder="mosaic", cell=CELL, imsize=IMSIZE, phasecenter=centre, deconvolver="hogbom",
                             niter=0, calcpsf=False, calcres=False, savemodel="modelcolumn", interactive=False)
        else:
            rec = core.predict_model_column(copy, None, [mosaic["model"]], 1, None, gridder=gridder, cell=CELL,
                                            imsize=IMSIZE, phasecenter=centre, workdir=str(work))
            if gridder == "mosaic":
                assert rec["gridder"] == "mosaic"
                assert not any(p.name.startswith("amplitude_predict") for p in work.iterdir())
        assert core.model_column_problems(copy, None) == []
        pred[name] = _per_field_ratio(copy)
    msg = f"mosaic {pred['mosaic']}, restart {pred['restart']}, ft {pred['ft']}"
    # the fresh startmodel route predicts what the restart route predicts
    for k in pred["mosaic"]:
        assert pred["mosaic"][k] == pytest.approx(pred["restart"][k], abs=1e-3), msg
    # each pointing's primary beam applied: within the band the mosaic gridder reaches against CASA's simulator
    for k, r in pred["mosaic"].items():
        assert 0.80 < r < 1.05, msg
    # ft applies no primary beam: the pointing 22" from the source (field 0) is predicted ten times too bright, far
    # further from the data than the mosaic gridder's prediction
    assert pred["ft"][0] < 0.2 and abs(math.log(pred["ft"][0])) > 3 * abs(math.log(pred["mosaic"][0])), msg
    # the MS the predictions came from was never written
    tb = casatools.table()
    tb.open(mosaic["truth"])
    try:
        assert "MODEL_DATA" not in tb.colnames()
    finally:
        tb.close()


N_ANT = 16
LN_A = np.random.default_rng(7).normal(0.0, 0.03, N_ANT)     # 3 % antenna amplitude errors (rms 0.019 as drawn)


def _check_gains(obs: str, out: dict):
    """The amplitudes the stage applied (read from its data and table) against the injected LN_A: (error rms of
    ``_gain_error``, its tolerance 3 x the rms of the solutions' 1/SNR, applied antennas, ln a per integration, the
    scan of each integration, {scan: applied antennas} of the table)."""
    x, scans, worst = _applied_ln_a(obs, out["stage_ms"], N_ANT)
    assert worst < 1e-5, worst                 # every row is divided by a_i a_j: antenna-based in each integration
    applied, sigma, by_scan = _table_antennas(out["table"], N_ANT)
    tol = 3.0 * float(np.sqrt(np.mean(sigma[applied] ** 2)))
    return _gain_error(x, applied, LN_A), tol, applied, x, scans, by_scan


def test_amplitude_stage_on_a_mosaic(mosaic, monkeypatch):
    from ajisai import core
    work = mosaic["work"]
    obs = _engine_observation(work, mosaic["truth"], mosaic["model"], "obs.ms", noise_jy=2e-3, seed=3, ln_a=LN_A)
    used = []
    real_ft = core._ft_model

    def ft_spy(*a, **k):
        used.append("ft")
        return real_ft(*a, **k)
    monkeypatch.setattr(core, "_ft_model", ft_spy)
    out = _stage(obs, mosaic["model"], str(work / "amp"))
    assert used == [] and out["engine"]["model"]["gridder"] == "mosaic"
    rec = out["record"]
    assert rec["decision"] == "apply", rec["reason"]
    assert rec["preconditions"]["uv_trend"]["applied"] and rec["preconditions"]["uv_trend"]["pass"]
    assert os.path.isdir(out["stage_ms"]) and not os.path.exists(str(work / "amp" / core.AMP_FILES["receiving"]))
    (eb,) = rec["per_eb"].values()                       # one EB, every pointing in it
    assert eb["n_applied"] >= 12 and eb["closure"]["pass"]
    assert math.isfinite(rec["preconditions"]["dr_lim_coherent"])
    # The field-combined EB solution reaches every scan. The RMS error of the recovered normalised amplitudes
    # is 2.5e-4 at 1/SNR of 2.3e-4.
    assert out["applycal"]["combine"] == "scan,spw,field"
    err, tol, applied, x, _, _ = _check_gains(obs, out)
    assert applied.sum() == eb["n_applied"]
    assert float(np.max(np.abs(x - x.mean(axis=0)))) < 1e-6
    assert err < tol, (err, tol)
    # and the check would see wrong gains: none applied, inverted, or given to the wrong antennas
    spread = float(np.std(LN_A[applied]))
    assert tol < 0.1 * spread, (tol, spread)
    ia = np.flatnonzero(applied)
    rolled = x.copy()
    rolled[:, ia] = np.roll(x[:, ia], 1, axis=1)
    for wrong in (np.zeros_like(x), -x, rolled):
        assert _gain_error(wrong, applied, LN_A) > 10 * tol


def test_line_resolve_on_a_mosaic(mosaic):
    """``core.amplitude_resolve`` on the mosaic (the same data as the stage: the resolved table is the engine's): the
    engine table's rows all match the units, and the resolved skeleton combines the fields too (one row per
    antenna; without 'field', one per scan and pointing, the first and last left flagged)."""
    import casatools
    from ajisai import core
    work = mosaic["work"]
    obs = _engine_observation(work, mosaic["truth"], mosaic["model"], "obs_resolve.ms", noise_jy=2e-3, seed=3,
                              ln_a=LN_A)
    out = _stage(obs, mosaic["model"], str(work / "amp_resolve_engine"))
    assert out["record"]["decision"] == "apply"
    res = core.amplitude_resolve(obs, engine_table=out["table"], candidate="EB", model_images=[mosaic["model"]],
                                 results_dir=str(work / "amp_resolve"), field=None, gridder="mosaic", cell=CELL,
                                 imsize=IMSIZE, phasecenter=f"J2000 {CENTRE[0]} {CENTRE[1]}")
    assert res["table"] and res["write_check"]["pass"], res["write_check"]
    assert res["applycal"]["combine"] == "scan,spw,field"
    g = res["record"]["gate_rows"]
    assert g["n_matched"] == g["n_rows"] == N_ANT and g["n_applied_unmatched"] == 0, g

    def table(path):
        tb = casatools.table()
        tb.open(path)
        try:
            return (tb.getcol("ANTENNA1"), np.abs(tb.getcol("CPARAM")[0, 0]),
                    np.asarray(tb.getcol("FLAG"), bool).all(axis=(0, 1)))
        finally:
            tb.close()
    (ae, ve, fe), (ar, vr, fr) = table(out["table"]), table(res["table"])
    assert ar.size == N_ANT and np.array_equal(ae, ar) and np.array_equal(fe, fr)
    np.testing.assert_allclose(vr, ve, rtol=1e-6)


def test_the_gain_check_sees_a_wrong_table(mosaic, monkeypatch):
    """The check of ``test_amplitude_stage_on_a_mosaic`` on the stage's own products: the table's amplitudes inverted
    after the stage wrote and checked it (applycal then multiplies by a_i a_j)."""
    import casatools
    from ajisai import core
    work = mosaic["work"]
    obs = _engine_observation(work, mosaic["truth"], mosaic["model"], "obs_wrong.ms", noise_jy=2e-3, seed=3,
                              ln_a=LN_A)
    real = core.write_amplitude_caltable

    def inverted(table, state, sol, int_time, history=None, **kw):
        chk = real(table, state, sol, int_time, history, **kw)
        tb = casatools.table()
        tb.open(str(table), nomodify=False)
        try:
            c = tb.getcol("CPARAM")
            tb.putcol("CPARAM", np.where(np.abs(c) > 0, 1.0 / np.where(np.abs(c) > 0, c, 1.0), c))
        finally:
            tb.close()
        return chk
    monkeypatch.setattr(core, "write_amplitude_caltable", inverted)
    out = _stage(obs, mosaic["model"], str(work / "amp_wrong"))
    assert out["record"]["decision"] == "apply"
    err, tol, _, _, _, _ = _check_gains(obs, out)
    assert err > 10 * tol, (err, tol)  # Reference error: 0.037 against 6.8e-4


def test_e3b_refuses_a_baseline_length_trend_on_a_mosaic(mosaic):
    """E3b on the mosaic with a trend under the test's control: the observation of
    ``test_amplitude_stage_on_a_mosaic`` (D = 6.05 there) times ``exp(-0.03 (|uv| / |uv|_max)^(5/3))``, a
    baseline-length decorrelation of 3 % at the longest baseline (``tests.ampstage_sim``'s form). Independent of how
    CASA's simulator applies the primary beam (the test this one replaces observed the simulator's component sky)."""
    work = mosaic["work"]
    obs = _engine_observation(work, mosaic["truth"], mosaic["model"], "obs_decor.ms", noise_jy=2e-3, seed=3,
                              ln_a=LN_A, decor=0.03)
    out = _stage(obs, mosaic["model"], str(work / "amp_decor"))
    rec = out["record"]
    assert rec["decision"] == "not_attempted" and rec["reason"].startswith("E3b: "), rec["reason"]
    assert out["stage_ms"] is None and out["table"] is None
    (t,) = rec["preconditions"]["uv_trend"]["per_eb"].values()
    assert not t["pass"] and t["D"] > 10 * t["threshold"], t["reason"]  # Simulated example: 463 > 10 x 24.5
    # the part antenna gains cannot represent: the longest bin loses amplitude against the shortest (closure space)
    assert t["bins"][0]["closure_factor"] == 1.0 and t["bins"][-1]["closure_factor"] < 0.997, t["bins"]


@pytest.mark.parametrize("excess, outcome", [(0.05, "refused"), (0.003, "absorbed")])
def test_a_pointings_model_scale_error_with_one_pointing_per_scan(mosaic, excess, outcome):
    """The model's flux scale wrong in one pointing (the pointing 2" from the source, 0.75 of the information) and one
    pointing per scan: per-scan antenna gains can absorb it and neither E3 nor E3b sees it (both fit per-scan gains).
    The scan candidate's common-mode test (``ampstage.common_mode_excess``) refuses it at 5 % (common mode 0.0147 >
    3 x 0.00074), and the EB candidate applies the antenna errors. At 0.3 % the scan candidate wins
    G2a and the common mode (0.0014, 1.9 x its noise) passes: the scan gains absorb the error into the data of that
    pointing (a known limit, docs/configuration.md; pinned so that a change is seen)."""
    work = mosaic["work"]
    obs = _engine_observation(work, mosaic["truth"], mosaic["model"], f"obs_scale_{excess}.ms", noise_jy=2e-3, seed=3,
                              ln_a=LN_A, field_scale={0: 1.0, 1: 1.0, 2: 1.0 + excess})
    out = _stage(obs, mosaic["model"], str(work / f"amp_scale_{excess}"))
    rec = out["record"]
    st = out["engine"]["stage"]
    sel = st["selection"]
    assert rec["decision"] == "apply", rec["reason"]
    assert rec["preconditions"]["uv_trend"]["pass"]                  # E3b: per-scan gains in both of its fits
    (eb,) = rec["per_eb"].values()
    assert eb["closure"]["pass"]                                     # E3 likewise
    (cm,) = sel["common_mode_scan"].values()                         # the scan candidate won G2a
    err, tol, applied, x, scans, by_scan = _check_gains(obs, out)
    if outcome == "refused":
        assert "scan" in sel["refused"] and cm["refuse"] and cm["rms"] > 3 * cm["expected"], cm
        assert st["chosen"]["label"] == "EB"
        assert err < tol, (err, tol)                                 # the antenna errors, not the pointing's scale
    else:
        assert "refused" not in sel and not cm["refuse"] and st["chosen"]["label"] == "scan", sel
        field = _scan_fields(obs)
        off = {}
        for f in (1, 2):
            d = [float(np.mean(x[k][by_scan[s]] - LN_A[by_scan[s]])) for k, s in enumerate(scans) if field[s] == f]
            off[f] = float(np.mean(d))
        # the scans of the pointing with the excess are corrected by about excess/2 more per antenna than the
        # pointing next to it (0.0013 for 0.0015).
        assert excess / 4 < off[2] - off[1] < excess, off


@pytest.mark.parametrize("layout", ["mosaic", "single"])
def test_e3b_refuses_a_cleaned_model_at_a_high_snr(mosaic, layout, monkeypatch):
    """The stage as it is used: CASA's simulator's data of the sky (the 3" Gaussian, 3 % antenna errors, 2 mJy) and a
    model CLEANed from them (``_cleaned_model``), on the mosaic (mosaic gridder) and, as the control, on one pointing
    at the source (standard gridder, ``ft``). E3b refuses both (CASA 6.7.4 and 6.5.6 give D = 22776 on the
    mosaic, 13183 on one pointing, against 24.5; peak/sigma_th 10209 and 9483): the CLEAN model's structure differs
    from the data at long baselines (the data/model ratio of the longest bin 0.28 and 0.31) far beyond the thermal
    noise E3b's variance holds, mosaic or not. With E3b off (evaluation only) the stage applies and its amplitudes
    remove most of the antenna error (rms 0.0047 and 0.0051 left of 0.019) but are biased far beyond their noise
    (3 x 1/SNR = 0.0007 and 0.0008). docs/configuration.md gives the S/N dependence."""
    from ajisai import ampstage
    work = mosaic["work"]
    gridder = "mosaic" if layout == "mosaic" else "standard"
    pointings = POINTINGS if layout == "mosaic" else ((SOURCE[1], SOURCE[2]),)
    obs = _simulate_mosaic(str(work / f"obs_clean_{layout}.ms"), noise="2mJy", seed=3, ln_a=LN_A, pointings=pointings)
    model = _cleaned_model(work, obs, f"clean_{layout}", gridder)
    out = _stage(obs, model, str(work / f"amp_clean_{layout}"), gridder)
    rec = out["record"]
    assert rec["decision"] == "not_attempted" and rec["reason"].startswith("E3b: "), rec["reason"]
    assert out["stage_ms"] is None and out["table"] is None
    (t,) = rec["preconditions"]["uv_trend"]["per_eb"].values()
    assert t["D"] > 100 * t["threshold"], t["reason"]
    monkeypatch.setattr(ampstage, "UV_TREND_TEST", False)
    off = _stage(obs, model, str(work / f"amp_clean_{layout}_e3b_off"), gridder)
    assert off["record"]["decision"] == "apply", off["record"]["reason"]
    err, tol, applied, _, _, _ = _check_gains(obs, off)
    assert 3 * tol < err < 0.5 * float(np.std(LN_A[applied])), (err, tol)
