"""
End-to-end run of AJISAI on a tiny simulated MS (CASA required).

Marked ``casa``: skipped automatically when casatools/casatasks are absent.
Run with ``python -m pytest -m casa`` in a CASA Python (e.g. CASA 6.5.1).
Checks the data hygiene and products (with a one-step ``mode="fixed"``
schedule; the data-driven stages are tested in ``test_casa_solint.py``):

* the input MS is byte-for-byte unchanged after the run;
* each stage MS holds DATA + MODEL only (no CORRECTED), the final
  ``final_selfcal.ms`` DATA only, and no temporary copy is left behind;
* mtmfs products are named ``.image.tt0`` and statistics are taken on them;
* every tclean and model prediction passed its consistency check;
* the per-stage solve information has the documented keys;
* the final image went through the depth rule.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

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


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from tests.casa_sim import simulate_ms
    from ajisai import (AJISAI, AJISAIConfig, ImagingConfig, SelfcalSchedule,
                        SelfcalStep)

    work = tmp_path_factory.mktemp("ajisai_casa")
    ms = simulate_ms(str(work / "input.ms"), nchan=(2, 4), chan_mhz=(500.0, 250.0),
                     scans=2, phase_rms_deg=20.0)
    crtf = work / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 4arcsec]\n")
    before = _digest(ms)
    cfg = AJISAIConfig(
        vis=ms,
        results_dir=str(work / "out"),
        imaging=ImagingConfig(nterms=2, mask_mode="user", user_mask=str(crtf), niter=2000),
        schedule=SelfcalSchedule(mode="fixed", steps=(SelfcalStep("p", "inf", label="p_inf"),)),
        # Read the input directly (no relabelled copy), so that the dirty,
        # noise and initial images and the first copy all touch the input MS.
        relabel_j2000_to_icrs=False,
        show_banner=False,
        verbose=False,
    )
    aj = AJISAI(cfg).run()
    return {"aj": aj, "ms": ms, "before": before}


def _data_columns(ms: str):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        return sorted(c for c in tb.colnames() if c.endswith("DATA"))
    finally:
        tb.close()


def test_input_ms_is_not_modified(run):
    aj = run["aj"]
    assert aj.justification["derived"]["working_vis"]["working_vis"] == run["ms"]
    assert aj.stages[0]["data_ms"] == run["ms"]
    assert _digest(run["ms"]) == run["before"]


def test_relabelling_works_on_a_copy(tmp_path):
    """ALMA data observed before Cycle 3 with J2000 codes (ICRS numbers, ALMA knowledgebase): the relabelled copy
    is used, label only, and the input is untouched."""
    import casatools
    from ajisai import AJISAI, AJISAIConfig
    from tests.casa_sim import simulate_ms

    ms = simulate_ms(str(tmp_path / "c2.ms"), freq_ghz=(230.0,), nchan=(2,), chan_mhz=(500.0,),
                     date="2015/06/01/00:00:00")
    before = _digest(ms)
    work = tmp_path / "work"
    aj = AJISAI(AJISAIConfig(vis=ms, results_dir=str(work), verbose=False))
    aj.workdir = work
    (work / "intermediate").mkdir(parents=True)
    aj._prepare_working_vis()
    copy = aj._derived["working_vis"]
    assert copy == str(work / "intermediate" / "input_icrs.ms")
    assert "relabel_caveat" not in aj.justification["derived"]["working_vis"]
    tb = casatools.table()
    tb.open(copy + "/SOURCE")
    try:
        assert tb.getcolkeywords("DIRECTION")["MEASINFO"]["Ref"] == "ICRS"
    finally:
        tb.close()
    tb.open(ms + "/FIELD")
    a = tb.getcol("PHASE_DIR")
    tb.close()
    tb.open(copy + "/FIELD")
    b = tb.getcol("PHASE_DIR")
    tb.close()
    assert (a == b).all()                                              # numbers unchanged
    assert _digest(ms) == before


def test_genuine_j2000_label_is_kept(run, tmp_path):
    """J2000 codes on data observed from Cycle 3 on (the 2017 simulation): genuine J2000, kept; the input is read
    directly and the reason is recorded and warned about."""
    import warnings
    from ajisai import AJISAI, AJISAIConfig

    ms = run["ms"]
    aj = AJISAI(AJISAIConfig(vis=ms, results_dir=str(tmp_path), verbose=False))
    aj.workdir = tmp_path
    (tmp_path / "intermediate").mkdir()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aj._prepare_working_vis()
    assert aj._derived["working_vis"] == ms
    caveat = aj.justification["derived"]["working_vis"]["relabel_caveat"]
    assert "kept" in caveat and "Cycle 3" in caveat
    assert any("Cycle 3" in str(w.message) for w in caught)
    assert _digest(ms) == run["before"]


def test_stage_and_final_ms_columns(run):
    aj = run["aj"]
    stage = aj.stages[1]
    assert stage["status"] in ("ok", "anomaly")
    assert _data_columns(stage["stage_ms"]) == ["DATA", "MODEL_DATA"]
    assert _data_columns(aj.final_ms) == ["DATA"]
    leftovers = [p for p in os.listdir(os.path.dirname(stage["stage_ms"])) if ".tmp.ms" in p]
    assert leftovers == []


def test_mtmfs_names_and_checks(run):
    aj = run["aj"]
    assert all(st["image"].endswith(".image.tt0") for st in aj.stages)
    assert all(os.path.isdir(st["image"]) for st in aj.stages)
    checks = aj.justification["checks"]
    assert {c["kind"] for c in checks} == {"tclean", "clean_model", "model_prediction",
                                           "reference", "clean_watch"}
    assert all(c["ok"] for c in checks)
    # The natural-weighted reference image without reffreq grids the full Stokes I weight.
    # Every image's axis is checked exactly.
    ref = [c for c in checks if c["kind"] == "reference"]
    assert len(ref) == 1 and abs(ref[0]["sumwt_ratio"] - 1.0) < 1e-5
    assert all(c["axis_check"].startswith("exact") for c in checks if c["kind"] == "tclean")
    # the initial CLEAN (mtmfs) left a model: checked once, on its Taylor terms
    model_check = [c for c in checks if c["kind"] == "clean_model"]
    assert len(model_check) == 1 and model_check[0]["n_model_pixels"] > 0


def test_solve_information(run):
    from ajisai import SOLVE_INFO_KEYS
    stage = run["aj"].stages[1]
    solve = stage["solve"]
    assert tuple(solve) == SOLVE_INFO_KEYS
    ref = run["aj"].justification["derived"]["refant"]
    assert solve["refant_id"] == ref["refant_id"]
    assert solve["gaincal_refant"] == stage["selection"]["casa_references"][0]["gaincal_refant"]
    assert solve["applycal"]["interp"] == "linearPDperobs"
    assert solve["applycal"]["calwt"] is False
    assert solve["minsnr"] == 3.0
    assert solve["model_nterms"] == 2 and solve["model_reffreq_hz"] > 0
    assert solve["flagged_solution_fraction"]


def test_final_image_and_geometry(run):
    aj = run["aj"]
    fi = aj.justification["final_image"]
    assert fi["made"] and fi["steps"]
    assert os.path.isdir(aj.final_image)
    # the final image continues the selected stage's CLEAN, and is the same
    # image as a CLEAN from scratch to the same depth (within the noise)
    sf = fi["started_from"]
    assert sf["restarted"] and sf["stage"] == fi["stage"] and "final_clean.model.tt0" in sf["copied"]
    import numpy as np
    from ajisai.core import _image_name, _read_image_plane
    scratch = str(Path(aj.final_image).parent / "scratch_final")
    aj._tclean(aj.final_ms, scratch, niter=aj.cfg.imaging.niter, threshold_jy=fi["steps"][-1]["threshold_jy"],
               mask_kwargs=aj._build_usemask_kwargs(existing_mask=aj._derived.get("initial_mask_path")), on_stall="stop")
    a = _read_image_plane(_image_name(fi["image_base"], fi["nterms"], "image"))
    b = _read_image_plane(_image_name(scratch, fi["nterms"], "image"))
    r = _read_image_plane(_image_name(scratch, fi["nterms"], "residual"))
    rms = float(np.nanstd(r))
    diff = float(np.nanmax(np.abs(a - b)))
    print(f"\n[final restart] max |restart - scratch| = {diff:.3e} Jy/beam, residual rms {rms:.3e}, "
          f"peak {float(np.nanmax(b)):.3e}")
    assert diff < 3 * rms
    derived = aj.justification["derived"]
    assert derived["cellsize"]["rule"] == "umax"
    assert derived["dish_diameter"]["source"] == "ANTENNA/DISH_DIAMETER"
    assert derived["sigma_th"]["stokes"] == "Q"
    assert derived["scales"]["value"][0] == 0


def test_image_only_run_starts_from_a_given_model(run, tmp_path):
    """An image-only run (fixed schedule without steps, as ASEBI's flux
    update uses) starts its first CLEAN from the given model images; the result equals the run's final image
    within the noise, and a model of the wrong size is ignored with the reason recorded."""
    import numpy as np
    from ajisai import AJISAI, AJISAIConfig, ImagingConfig, SelfcalSchedule
    from ajisai.core import _image_name, _read_image_plane
    aj0 = run["aj"]
    fi = aj0.justification["final_image"]
    models = [fi["products"]["model"]] + [fi["products"][f"model_tt{t}"] for t in range(1, fi["nterms"])]
    base_cfg = dict(vis=aj0.final_ms, schedule=SelfcalSchedule(mode="fixed", steps=()), relabel_j2000_to_icrs=False,
                    show_banner=False, verbose=False)
    img = ImagingConfig(nterms=2, mask_mode="user", user_mask=aj0.cfg.imaging.user_mask, niter=2000,
                        startmodel=tuple(models))
    aj = AJISAI(AJISAIConfig(results_dir=str(tmp_path / "from_model"), imaging=img, **base_cfg)).run()
    sm = aj.justification["derived"]["startmodel"]
    assert sm["used"] and sm["requested"] == models
    a = _read_image_plane(_image_name(fi["image_base"], fi["nterms"], "image"))
    b = _read_image_plane(aj.final_image)
    r = _read_image_plane(_image_name(aj.justification["final_image"]["image_base"], 2, "residual"))
    rms = float(np.nanstd(r)); diff = float(np.nanmax(np.abs(a - b)))
    print(f"\n[startmodel] max |from model - run| = {diff:.3e} Jy/beam, residual rms {rms:.3e}")
    assert diff < 3 * rms
    # a model with the wrong image size is ignored, with the reason
    bad = ImagingConfig(nterms=2, mask_mode="user", user_mask=aj0.cfg.imaging.user_mask, niter=50,
                        startmodel=tuple(models), imsize=(64, 64))
    aj2 = AJISAI(AJISAIConfig(results_dir=str(tmp_path / "bad_model"), imaging=bad, **base_cfg)).run()
    sm2 = aj2.justification["derived"]["startmodel"]
    assert not sm2["used"] and "image size" in sm2["reason"]
