"""ImagingConfig.mask_growth="sfg" on a simulated MS (CASA required; ajisai.stage_growth).

The source is a compact core and a fainter extension attached to it; the user CRTF covers the core only. Checks,
with the real tclean and the real stage images:

* every tclean that takes the user mask reads the run's copy of the CRTF, never the user's file;
* the accepted stages run the SFG rule on their own residual (1 and 3 beams); the extension is found at
  both accepted stages (the persistence gate passes at stage 2), and is held back there because the calibration has
  not settled (the image peak still changes by more than 2 %); this simulation has only two accepted stages, so
  nothing is grown (a growth needs two more accepted stages to be confirmed: the growth and its confirmation are
  tested on CASA images in test_stage_growth.py and on the grower's events there and in test_sfg_mask.py); every version is kept and the records reach justification.json and progress.jsonl;
* the final image restarts from the selected stage's CLEAN without its mask image, and its mask is the current
  copy rasterised on its grid (which holds the user region).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.casa

SOURCE = (
    # flux (Jy), dx ("), dy ("), major ("), minor ("), pa (deg)
    (0.060, 0.00, 0.00, 0.30, 0.30, 0.0),       # the core, inside the user CRTF
    (0.030, 1.00, 0.10, 0.80, 0.60, 70.0),      # the extension, attached to the core, outside the CRTF
)
CRTF = "#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 0.5arcsec]\n"


def _raster(crtf, template, out):
    import casatasks
    casatasks.makemask(mode="copy", inpimage=template, inpmask=crtf, output=out, overwrite=True)
    return _plane(out) > 0.5


def _plane(path):
    import casatools
    ia = casatools.image()
    ia.open(path)
    try:
        a = np.asarray(ia.getchunk(dropdeg=True), float)
    finally:
        ia.close()
    while a.ndim > 2:
        a = a[..., 0]
    return a


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from tests.casa_sim import simulate_ms
    from ajisai import AJISAI, AJISAIConfig, ImagingConfig, SelfcalSchedule

    work = tmp_path_factory.mktemp("ajisai_sfg")
    ms = simulate_ms(str(work / "input.ms"), nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=6, scan_s=120.0,
                     int_s=6.0, noise="60mJy", phase_rms_deg=20.0, seed=5, source=SOURCE)
    crtf = work / "region.crtf"
    crtf.write_text(CRTF)
    cfg = AJISAIConfig(vis=ms, results_dir=str(work / "out"),
                       imaging=ImagingConfig(mask_mode="user", user_mask=str(crtf), mask_growth="sfg", niter=1000),
                       schedule=SelfcalSchedule(mode="data"), show_banner=False, verbose=False)
    aj = AJISAI(cfg)
    calls = []
    tclean = aj._tclean

    def spy(vis, imagename, **kw):
        calls.append((str(imagename), (kw.get("mask_kwargs") or {}).get("mask")))
        return tclean(vis, imagename, **kw)
    aj._tclean = spy
    aj.run()
    return {"aj": aj, "crtf": str(crtf), "calls": calls}


def test_every_masked_tclean_reads_the_copy(run):
    aj, calls = run["aj"], run["calls"]
    copy = aj._sfg.crtf_path
    assert copy == str(aj.workdir / "intermediate" / "user_mask_sfg.crtf")
    masks = [m for _, m in calls if m is not None]
    assert masks and run["crtf"] not in masks
    assert set(masks) <= {copy, ""}                     # "" only on a restart that reuses its own .mask
    loop = [b for b, m in calls if os.path.basename(b).startswith(("clean_iter0", "clean_sc"))]
    assert loop and all(m == copy for b, m in calls if b in loop)


def test_stages_run_the_rule_and_the_extension_is_added(run):
    aj = run["aj"]
    mg = aj.justification["mask_growth"]
    print("\n[sfg] " + json.dumps({k: mg[k] for k in ("n_grown", "n_reverted", "n_errors", "added_beams_kept",
                                                         "stopped", "versions")}))
    for row in mg["stages"]:
        print("[sfg]   " + json.dumps(row))
    assert mg["mode"] == "sfg" and mg["rule"]["version"] == 8 and mg["n_errors"] == 0
    accepted = [st for st in aj.stages if st["stage"] >= 1 and st["status"] == "ok"]
    assert accepted, [(st["stage"], st["status"]) for st in aj.stages]
    for st in aj.stages:
        rec = st["mask_growth"]
        assert rec["stage"] == st["stage"] and rec["status"] == st["status"]
    ran = [st for st in accepted if "growth" in st["mask_growth"]]
    assert ran and all([s["factor"] for s in st["mask_growth"]["growth"]["scales"]] == [1, 3] for st in ran)
    assert all(st["mask_growth"]["residual"].endswith(".residual") for st in ran)
    # stage 2 found the extension again (it passed the persistence gate) but the calibration had not settled; with
    # no later accepted stage nothing is grown and the copy is the user's CRTF
    st2 = [st for st in accepted if st["stage"] == 2]
    assert st2, [(st["stage"], st["status"]) for st in aj.stages]
    r2 = st2[0]["mask_growth"]
    assert r2["taken_beams"] > 0 and r2["would_add_beams"] > 0 and r2["action"] == "held"
    assert r2["settled"] is False and r2["peak_change_frac"] > 0.02 and "not settled" in r2["reason"]
    assert mg["n_grown"] == 0 and mg["versions"] == [] and open(aj._sfg.crtf_path).read() == CRTF
    assert open(mg["original"]).read() == CRTF
    # the progress events carry the compact record of every stage
    with open(aj.workdir / "progress.jsonl") as f:
        events = [json.loads(line) for line in f if line.strip()]
    stage_events = [e for e in events if e["event"] == "stage"]
    assert len(stage_events) == len(aj.stages) and all("mask_growth" in e for e in stage_events)
    # justification.json holds the same
    with open(aj.workdir / "justification.json") as f:
        js = json.load(f)
    assert js["mask_growth"]["n_grown"] == mg["n_grown"]
    assert all("mask_growth" in st for st in js["stages"])


def test_the_final_image_uses_the_current_copy(run, tmp_path):
    aj = run["aj"]
    fi = aj.justification["final_image"]
    assert fi["made"]
    sf = fi["started_from"]
    assert sf["restarted"] and "final_clean.mask" not in sf["copied"] and "mask_growth" in sf["mask"]
    base = fi["image_base"]
    assert os.path.isdir(base + ".mask")
    from ajisai.core import _image_name
    image = _image_name(base, fi["nterms"], "image")
    copy = _raster(aj._sfg.crtf_path, image, str(tmp_path / "copy.mask"))
    user = _raster(run["crtf"], image, str(tmp_path / "user.mask"))
    final = _plane(base + ".mask") > 0.5
    assert np.array_equal(final, copy)
    assert user.any() and not (user & ~copy).any()
    if aj.justification["mask_growth"]["added_beams_kept"] > 0:
        assert copy.sum() > user.sum()
