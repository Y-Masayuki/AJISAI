"""The convergence watch on a real CLEAN: with a tiny chunk every CLEAN of
the run restarts many times (calcpsf/calcres False, the mask reused), the run completes as before, every watch
records its major cycles with no stall, and the final image carries ``stall: None``."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.casa


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from ajisai import AJISAI, AJISAIConfig, ImagingConfig, SelfcalSchedule, SelfcalStep
    from tests.casa_sim import simulate_ms
    work = tmp_path_factory.mktemp("ajisai_watch")
    ms = simulate_ms(str(work / "input.ms"), nchan=(2, 4), chan_mhz=(500.0, 250.0), scans=2, phase_rms_deg=20.0)
    crtf = work / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 4arcsec]\n")
    cfg = AJISAIConfig(
        vis=ms, results_dir=str(work / "out"),
        imaging=ImagingConfig(nterms=2, mask_mode="user", user_mask=str(crtf), niter=2000,
                              stall_chunk_niter=25, stall_window=4),
        schedule=SelfcalSchedule(mode="fixed", steps=(SelfcalStep("p", "inf", label="p_inf"),)),
        relabel_j2000_to_icrs=False, show_banner=False, verbose=False)
    return AJISAI(cfg).run()


def test_every_clean_is_watched_in_chunks_and_none_stalls(run):
    checks = [c for c in run.justification["checks"] if c.get("kind") == "clean_watch"]
    assert len(checks) >= 3                       # the initial CLEAN, the stage image, the final image
    assert all(c["ok"] and not c["problems"] for c in checks)
    assert all(c["major_cycles"] >= 1 and c["iterations"] > 0 for c in checks)
    assert any(c["major_cycles"] >= 3 for c in checks)       # the 25-iteration chunks restarted the CLEAN
    assert not any(c.get("kind") == "clean_stall" for c in run.justification["checks"])


def test_final_image_records_no_stall_and_converged_as_before(run):
    fi = run.justification["final_image"]
    assert fi["made"] and fi["stall"] is None
    assert all(s.get("stall") is None for s in fi["steps"])
    assert fi["steps"] and fi["steps"][0]["f_model_jy"] > 0


def test_every_clean_records_the_residual_it_left_and_the_stop_code(run):
    """The clean_watch record holds the stop code of the last tclean call and the
    residual the CLEAN left, read from tclean's log line after its last major cycle (the residual image when the log
    does not give it). On a real CASA log the line is read, its value is the residual image's peak inside the mask,
    and no CLEAN of a run that converges comes near the runaway factor; mtmfs logs the Taylor-term fluxes."""
    import math
    from ajisai import convergence as C
    checks = [c for c in run.justification["checks"] if c.get("kind") == "clean_watch"]
    cleaned = [c for c in checks if c["iterations"] > 0]
    assert cleaned and all(c["stopcode"] is not None and c["tclean_calls"] >= 1 for c in checks)
    for c in cleaned:
        assert c["final_peak_read"] and c["final_peak_source"] in ("log", "residual_image")
        assert c["first_start_peak_jy"] > 0 and c["dirty_peak_jy"] > 0
        assert c["final_peak_over_dirty_peak"] < 1.0                     # the runaway factor is 10
        assert c["final_peak_over_first_start_peak"] < 2.0 < C.RUNAWAY_PEAK_FACTOR
        assert all(math.isfinite(v) for v in c.get("taylor_flux_jy", []))
    assert any(c["final_peak_source"] == "log" for c in cleaned)         # the log line exists in this CASA version
    assert any("taylor_flux_jy" in c for c in cleaned)                   # nterms = 2: mtmfs logs the term fluxes
    # the last CLEAN of the final image: the residual left on disk is the one the record holds
    fi = run.justification["final_image"]
    last = [c for c in checks if c["image_base"] == fi["image_base"]][-1]
    peak = run._residual_peak_in_mask(fi["image_base"], fi["nterms"])
    assert peak is not None and peak == pytest.approx(last["final_peak_jy"], rel=1e-4)
    assert fi["image_runaway"] is None and all(not s["flux_runaway"] for s in fi["steps"])
