"""stage1_rule="common_first" on CASA: the merged stage-1 table applies what the common EB table
('linearPD', label map) and the residual table (solved with the common one pre-applied) apply together, and a data-mode
run with the rule records it. Run under CASA 6.5.6 and 6.7.4."""
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.casa


def _col(ms, col):
    import casatools
    tb = casatools.table()
    tb.open(ms)
    try:
        return tb.getcol(col)
    finally:
        tb.close()


def test_merged_table_applies_common_plus_residual(tmp_path):
    import casatasks
    from tests.casa_sim import simulate_ms
    from ajisai import core
    ms = simulate_ms(str(tmp_path / "cf.ms"), nant=8, freq_ghz=(220.0, 240.0), nchan=(2, 2), chan_mhz=(500.0, 500.0),
                     scans=2, scan_s=120.0, int_s=6.0, phase_rms_deg=30.0, shared_scans=True, seed=4)
    common = str(tmp_path / "common.pcal")
    resid = str(tmp_path / "resid.pcal")
    casatasks.gaincal(vis=ms, caltable=common, solint="inf", combine="scan,spw", gaintype="T", calmode="p",
                      refant="0", minsnr=0.0)
    casatasks.gaincal(vis=ms, caltable=resid, solint="inf", combine="scan", gaintype="G", calmode="p", refant="0",
                      minsnr=0.0, gaintable=[common], spwmap=[[0, 0]], interp=["linearPD"])
    a, b = str(tmp_path / "A.ms"), str(tmp_path / "B.ms")
    shutil.copytree(ms, a)
    shutil.copytree(ms, b)
    casatasks.applycal(vis=a, gaintable=[common, resid], spwmap=[[0, 0], []], interp=["linearPD", "linear"],
                       calwt=[False, False], applymode="calonly")
    merged = str(tmp_path / "merged.pcal")
    shutil.copytree(resid, merged)
    rec = core.write_common_first_table(merged, common, b, {"global": [0, 0], "per_observation": None})
    assert rec["n_sum"] > 0
    casatasks.applycal(vis=b, gaintable=[merged], interp=["linear"], calwt=[False], applymode="calonly")
    ca, cb = _col(a, "CORRECTED_DATA"), _col(b, "CORRECTED_DATA")
    ok = np.isfinite(ca) & np.isfinite(cb) & (np.abs(ca) > 0)
    d = np.abs(np.angle(cb[ok] / ca[ok]))
    # 6.7.4 scales by the spw centre as the merge does; 6.5.6 by each channel (+-250 MHz: a few 1e-3 rad here)
    assert np.percentile(d, 99) < 0.01, float(np.percentile(d, 99))
    assert np.allclose(np.abs(cb[ok]), np.abs(ca[ok]), rtol=1e-5)


def test_data_mode_run_records_common_first(tmp_path):
    from tests.casa_sim import simulate_ms
    from ajisai import GainCalConfig, ImagingConfig, selfcal_measurement
    ms = simulate_ms(str(tmp_path / "in.ms"), nant=10, nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=2,
                     scan_s=120.0, int_s=6.0, noise="40mJy", phase_rms_deg=40.0, shared_scans=True, seed=6)
    crtf = tmp_path / "region.crtf"
    crtf.write_text("#CRTFv0\ncircle[[16h00m00.0s, -30d00m00.0s], 3arcsec]\n")
    aj = selfcal_measurement(ms, results_dir=str(tmp_path / "out"),
                             imaging=ImagingConfig(mask_mode="user", user_mask=str(crtf), niter=500, final_depth=()),
                             gaincal=GainCalConfig(stage1_rule="common_first"))
    st = aj._stage(1)
    rule = st["selection"]["stage1_rule"]
    assert rule["rule"] == "common_first"
    if rule.get("applied"):
        assert os.path.isdir(rule["common"]["table"]) and rule["merge"]["n_sum"] >= 0
        assert st["solve"]["table"] == rule["merge"]["table"]
    else:
        assert rule.get("reason")
