"""Phase self-calibration of a multi-field mosaic.

Marked ``casa``. A three-pointing mosaic of 12 m antennas (pointings 12" apart, primary beam about 25" at 230 GHz),
simulated with the voltage pattern applied, ALMA-like: every scan visits the three pointings twice (two 6 s
integrations each), so a scan holds every field. The sky: a 0.5 Jy Gaussian (FWHM 2") at the mosaic centre and a
0.25 Jy point 14" east, near the third pointing. An antenna-based phase random walk (40 deg rms) corrupts the data.
AJISAI in the data mode with ``field="*"``, the mosaic gridder and the mosaic's centre:

* the run selects the three fields, records three pointings, and every solve combines the fields;
* the self-calibration is accepted and the field-combined solutions reach every pointing: the phase error of the
  data against the noise-free truth falls in each field (applycal with the default gainfield applies a table solved
  with combine 'field' to every field);
* the candidates carry G1 per field.
"""
from __future__ import annotations

import math
import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa

ARCSEC = math.pi / 180.0 / 3600.0
CENTRE = ("16h00m00.0s", "-30d00m00.0s")
POINTINGS = ((-12.0, 0.0), (0.0, 0.0), (12.0, 0.0))      # arcsec from the centre (east, north)


def _offset(ra0, dec0, dx, dy):
    return ra0 + dx / math.cos(dec0), dec0 + dy


def _simulate(msname: str, *, seed: int = 3, nant: int = 16, phase_rms_deg: float = 40.0) -> str:
    import casatasks
    import casatools
    from casatasks.private import simutil

    raw = msname.rstrip("/") + ".sim"
    for p in (msname, raw, msname + ".truth.npz"):
        if os.path.exists(p):
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    sm = casatools.simulator(); me = casatools.measures(); cl = casatools.componentlist(); tb = casatools.table()
    u = simutil.simutil()
    xx, yy, zz, diam, pads, _a, _t, _p = u.readantenna(casatools.ctsys.resolve("alma/simmos/alma.cycle7.3.cfg"))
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
    for k, (dx, dy) in enumerate(POINTINGS):
        a, d = _offset(ra0, dec0, dx * ARCSEC, dy * ARCSEC)
        sm.setfield(sourcename=f"SIM_{k}", sourcedirection=me.direction("J2000", f"{a}rad", f"{d}rad"))
    sm.setlimits(shadowlimit=0.001, elevationlimit="8deg")
    sm.setauto(autocorrwt=0.0)
    sm.settimes(integrationtime="6s", usehourangle=True, referencetime=me.epoch("UTC", "2017/05/01/00:00:00"))
    t0 = -1500.0
    block = []
    for scan in range(6):                       # 6 scans of 72 s, 60 s apart
        for visit in range(2):
            for k in range(len(POINTINGS)):
                sm.observe(f"SIM_{k}", "spw0", starttime=f"{t0}s", stoptime=f"{t0 + 12.0}s",
                           state_obs_mode="OBSERVE_TARGET#ON_SOURCE")
                block.append(scan)
                t0 += 12.0
        t0 += 60.0
    sm.setvp(dovp=True, usedefaultvp=True)
    clname = raw + ".cl"
    for flux, dx, dy, fwhm in ((0.5, 0.0, 0.0, 2.0), (0.25, 14.0, 0.0, 0.0)):
        a, d = _offset(ra0, dec0, dx * ARCSEC, dy * ARCSEC)
        if fwhm > 0:
            cl.addcomponent(dir=f"J2000 {a}rad {d}rad", flux=flux, fluxunit="Jy", freq="230GHz", shape="Gaussian",
                            majoraxis=f"{fwhm}arcsec", minoraxis=f"{fwhm}arcsec", positionangle="0deg")
        else:
            cl.addcomponent(dir=f"J2000 {a}rad {d}rad", flux=flux, fluxunit="Jy", freq="230GHz", shape="point")
    cl.rename(clname)
    cl.done()
    sm.predict(complist=clname)
    sm.close()
    shutil.rmtree(clname)
    # the noise-free truth of every row, then the noise and the antenna phases
    tb.open(raw, nomodify=False)
    try:
        truth = tb.getcol("DATA").copy()
        keys = np.stack([tb.getcol("TIME"), tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2"), tb.getcol("FIELD_ID")])
        # one scan per cycle through the pointings (ALMA: a scan holds every field of the mosaic)
        sn = tb.getcol("SCAN_NUMBER")
        tb.putcol("SCAN_NUMBER", (np.asarray(block)[sn - 1] + 1).astype(np.int32))
    finally:
        tb.close()
    sm = casatools.simulator()
    sm.openfromms(raw)
    sm.setseed(seed)
    sm.setnoise(mode="simplenoise", simplenoise="25mJy")
    sm.corrupt()
    sm.close()
    rng = np.random.default_rng(seed)
    tb.open(raw, nomodify=False)
    try:
        time = tb.getcol("TIME"); a1 = tb.getcol("ANTENNA1"); a2 = tb.getcol("ANTENNA2")
        ut = np.unique(time)
        walk = np.cumsum(rng.normal(0.0, 1.0, (ut.size, nant)), axis=0)
        walk -= walk.mean(axis=0)
        walk *= math.radians(phase_rms_deg) / max(float(walk.std()), 1e-12)
        ti = np.searchsorted(ut, time)
        data = tb.getcol("DATA") * np.exp(1j * (walk[ti, a1] - walk[ti, a2]))[None, None, :]
        tb.putcol("DATA", data)
        sig = 0.025
        tb.putcol("WEIGHT", np.full(tb.getcol("WEIGHT").shape, 1.0 / sig ** 2))
        tb.putcol("SIGMA", np.full(tb.getcol("SIGMA").shape, sig))
    finally:
        tb.close()
    casatasks.split(vis=raw, outputvis=msname, datacolumn="data")
    shutil.rmtree(raw)
    np.savez(msname + ".truth.npz", truth=truth, keys=keys)
    return msname


def _phase_error_per_field(ms: str, truth_file: str):
    """Per field: the flux-weighted rms phase (deg) of DATA against the noise-free truth, rows matched by
    (time, antennas, field)."""
    import casatools
    t = np.load(truth_file)
    k = t["keys"]
    index = {(round(float(k[0, i]), 3), int(k[1, i]), int(k[2, i]), int(k[3, i])): i for i in range(k.shape[1])}
    tb = casatools.table()
    tb.open(ms)
    try:
        d = tb.getcol("DATA"); fl = tb.getcol("FLAG")
        time = tb.getcol("TIME"); a1 = tb.getcol("ANTENNA1"); a2 = tb.getcol("ANTENNA2"); f = tb.getcol("FIELD_ID")
    finally:
        tb.close()
    rows = np.array([index[(round(float(time[i]), 3), int(a1[i]), int(a2[i]), int(f[i]))] for i in range(time.size)])
    tr = t["truth"][..., rows]
    ok = ~fl & (np.abs(tr) > 0)
    out = {}
    for fid in np.unique(f):
        m = ok & (f == fid)[None, None, :]
        dphi = np.angle(d[m] * np.conj(tr[m]))
        w = np.abs(tr[m]) ** 2
        out[int(fid)] = math.degrees(math.sqrt(float(np.sum(w * dphi ** 2) / np.sum(w))))
    return out


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from ajisai import AJISAI, AJISAIConfig, GainCalConfig, ImagingConfig, SelfcalSchedule

    work = tmp_path_factory.mktemp("ajisai_mosaic")
    ms = _simulate(str(work / "mosaic.ms"))
    crtf = work / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n"
                    "circle[[16h00m01.078s, -30d00m00.0s], 2arcsec]\n")       # 14" east at dec -30
    cfg = AJISAIConfig(
        vis=ms, field="*", results_dir=str(work / "out"),
        imaging=ImagingConfig(gridder="mosaic", phasecenter="J2000 16h00m00.0s -30d00m00.0s", cell="0.1arcsec",
                              imsize=(512, 512), nterms=1, mask_mode="user", user_mask=str(crtf), niter=3000,
                              final_depth=()),
        gaincal=GainCalConfig(minsnr=3.0, calwt=False, applymode="calonly"),
        schedule=SelfcalSchedule(mode="data", amplitude="never"),
        relabel_j2000_to_icrs=False, phase_shift=False, show_banner=False, verbose=False)
    aj = AJISAI(cfg).run()
    return {"aj": aj, "ms": ms, "truth": ms + ".truth.npz", "work": work}


def test_the_fields_and_pointings_are_recorded(run):
    aj = run["aj"]
    m = aj.justification["derived"]["mosaic"]
    assert m["fields"] == [0, 1, 2] and m["pointings"] == 3
    assert aj._derived["resolved_field_id"] == ""


def test_every_solve_combines_the_fields_and_g1_is_per_field(run):
    aj = run["aj"]
    stages = [s for s in aj.justification["stages"] if s.get("solve")]
    assert stages, "no self-cal stage was solved"
    for s in stages:
        assert "field" in [c.strip() for c in str(s["solve"]["combine"]).split(",")]
    sel = [s.get("selection") or {} for s in aj.justification["stages"]]
    cands = [c for x in sel for c in (x.get("candidates") or [])]
    assert cands and all("per_field" in c["g1"] for c in cands)
    assert all(set(c["g1"]["per_field"]) == {"0", "1", "2"} for c in cands)


def test_the_phase_error_falls_in_every_pointing(run):
    aj = run["aj"]
    before = _phase_error_per_field(run["ms"], run["truth"])
    after = _phase_error_per_field(str(aj.final_ms), run["truth"])
    assert set(before) == set(after) == {0, 1, 2}
    for f in before:
        assert after[f] < 0.6 * before[f], (f, before[f], after[f])
