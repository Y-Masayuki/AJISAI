"""Stage-wise floor-gated growth of the user mask.

Synthetic residuals exercise the noise floor, smoothing, persistence and coverage rules. With image I/O replaced,
the tests check growth after accepted stages, confirmation after the grown model is used, and rollback when a later
stage or CLEAN stops. The CASA test checks that the written CRTF rasterises to the original mask plus the growth.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

from ajisai import stage_growth as sg
from ajisai.stage_growth import (ACCEPTED_STATUS, STAGE_GROWTH_CLIP_FINER_SIGMA, STAGE_GROWTH_FACTORS,
                                 STAGE_GROWTH_FLOOR_BAND_BEAMS, STAGE_GROWTH_GROW_LARGE, STAGE_GROWTH_PERSIST,
                                 STAGE_GROWTH_SETTLED_PEAK_FRAC, StageMaskGrower, stage_mask_growth)

ARCSEC = math.pi / 180.0 / 3600.0
N = 128
CELL = 0.01 * ARCSEC
BEAM = 0.04 * ARCSEC                                       # 4 px FWHM, 18.1 px per beam
YY, XX = np.mgrid[:N, :N]
CORE = ((YY - 64) ** 2 + (XX - 64) ** 2) <= 64            # the mask: a disc of radius 8 px
NOISE = 1e-3


def _blob(y, x, w):
    return np.exp(-0.5 * (((YY - y) / w) ** 2 + ((XX - x) / w) ** 2))


def _noise(seed=1):
    """Pixel noise convolved with the beam (a residual's noise is correlated over the beam), rms NOISE."""
    rng = np.random.default_rng(seed)
    n = sg.smooth_to_beam(rng.standard_normal((N, N)), BEAM / np.sqrt(2.0), BEAM / np.sqrt(2.0), 0.0, CELL,
                          np.sqrt(2.0))
    n = np.nan_to_num(n)
    return NOISE * n / n[16:-16, 16:-16].std()


def _grow(res, mask=CORE, **kw):
    return stage_mask_growth(res, mask, BEAM, BEAM, 0.0, CELL, **kw)


def _fw():
    return sg.beam_fwhm_pix_from_area(sg.beam_area_pix(BEAM, BEAM, CELL))


def test_the_defaults_are_the_design_notes():
    import inspect
    p = inspect.signature(stage_mask_growth).parameters
    assert tuple(p["factors"].default) == STAGE_GROWTH_FACTORS == (1, 3)          # Smoothing scales in beams
    assert p["floor_band_beams"].default == STAGE_GROWTH_FLOOR_BAND_BEAMS == 3.0  # Band for estimating the floor
    assert p["clip_finer_sigma"].default is STAGE_GROWTH_CLIP_FINER_SIGMA is None  # No fine-scale cut
    assert p["grow_large"].default is STAGE_GROWTH_GROW_LARGE is False            # Keep 3-beam parts as found
    assert p["sequential"].default is False                                       # Optional sequential search
    assert p["persist_with"].default is None and STAGE_GROWTH_PERSIST is True     # The grower's persistence gate
    assert STAGE_GROWTH_SETTLED_PEAK_FRAC == 0.02  # Peak-change threshold.
    assert p["nsigma"].default == sg.STAGE_GROWTH_NSIGMA == 3.0
    assert p["margin"].default == sg.STAGE_GROWTH_MARGIN_SIGMA == 1.0
    assert p["min_part_beams"].default == sg.STAGE_GROWTH_MIN_PART_BEAMS == 0.5
    assert ACCEPTED_STATUS == "ok"


FW = sg.beam_fwhm_pix_from_area(sg.beam_area_pix(BEAM, BEAM, CELL))
AREA = sg.beam_area_pix(BEAM, BEAM, CELL)


def test_a_faint_extension_attached_to_the_core_is_added():
    ext = 12 * NOISE * _blob(64, 76, 3.0)                  # attached: its 3 sigma region reaches the rim at x = 73
    res = _noise() + ext
    added, rec = _grow(res)
    assert added.any() and not (added & CORE).any()
    # the extension is covered; what lies beyond one beam of where the extension is at least 0.1 sigma ("empty sky")
    # stays under one beam (the 3-beam part grown by one beam reaches a little past the extension's edge)
    empty = ~sg.grow_region(ext >= 0.1 * NOISE, FW)
    assert added[64, 76] and float((added & empty).sum()) / AREA < 1.0
    assert float((ext * added).sum()) >= 0.95 * float(ext[~CORE].sum())
    assert rec["added_beams"] == pytest.approx(added.sum() / AREA)
    s1 = rec["scales"][0]
    assert [s["factor"] for s in rec["scales"]] == [1, 3]
    assert s1["n_parts"] == 1 and s1["level_sigma"] == max(3.0, abs(s1["min_sigma"]) + 1.0)
    # sigma_f is the robust rms outside the mask grown by one beam, on the smoothed residual itself
    sm = sg.smooth_to_beam(res, BEAM, BEAM, 0.0, CELL, 1)
    excl = sg.grow_region(CORE, FW)
    assert s1["sigma"] == pytest.approx(sg.robust_rms(sm, exclude=excl))
    # the growth holds the 1-beam scale's part grown by one beam of the image and the 3-beam part as found
    lab, _ = sg._label8(np.isfinite(sm) & (sm >= s1["level_sigma"] * s1["sigma"]) & ~CORE)
    part = lab == lab[64, 76]
    grown = sg.grow_region(part, FW)
    assert not (grown & ~CORE & ~added).any()              # the 1-beam scale's part, grown, is in the growth
    assert rec["persist"] is None and rec["taken_pix"] >= int(part.sum())


def test_a_bright_lobe_is_covered_without_a_halo_of_empty_sky():
    """A part found at 3 beams is added as found. A bright one-sided lobe attached to the core
    (16 sigma, 4 beams long, 1 beam wide) is covered; nothing is added beyond one beam of where it is at least 0.1
    sigma. Growing the 3-beam part by a further beam puts empty sky around it."""
    sx, sy = 4 * FW / 2.3548, FW / 2.3548
    lobe = 16 * NOISE * np.exp(-0.5 * (((XX - (72 + 2 * FW)) / sx) ** 2 + ((YY - 64) / sy) ** 2))
    lobe[CORE] = 0.0
    res = _noise(3) + lobe
    near = sg.grow_region(lobe >= 0.1 * NOISE, FW)
    added, _ = _grow(res)
    assert float((lobe * added).sum()) >= 0.95 * float(lobe.sum())
    assert float((added & ~near).sum()) / AREA < 0.5
    v4, _ = _grow(res, grow_large=True)
    assert float((v4 & ~near).sum()) > float((added & ~near).sum())


def test_the_persistence_gate_keeps_only_parts_found_before():
    res = _noise() + 12 * NOISE * (_blob(64, 76, 3.0) + _blob(64, 52, 3.0))   # east and west of the core
    _, rec0, taken = _grow(res, return_taken=True)
    assert taken[64, 76] and taken[64, 52]
    only_east = taken & (XX > 64)                          # the previous stage found only the eastern part
    added, rec = _grow(res, persist_with=only_east)
    assert added[64, 76] and not added[64, 52]
    assert rec["persist"]["parts"] == 2 and rec["persist"]["kept_parts"] == 1
    assert rec["persist"]["dropped_not_persistent"] == 1 and rec["persist"]["dropped_pix"] > 0
    none, rec2 = _grow(res, persist_with=np.zeros((N, N), bool))
    assert not none.any() and rec2["added_beams"] == 0.0 and rec2["taken_pix"] == rec0["taken_pix"]
    with pytest.raises(ValueError, match="persist_with"):
        _grow(res, persist_with=np.zeros((N, N - 1), bool))


def test_noise_alone_adds_nothing():
    for seed in range(1, 6):
        added, rec = _grow(_noise(seed))
        assert not added.any(), (seed, rec["scales"])


def test_symmetric_artefacts_as_strong_as_the_extension_add_nothing():
    """The negative floor: positive and negative artefacts of the same amplitude around the core (a phase error's
    pattern) set the level above the positive one; nothing is added."""
    a = 12 * NOISE
    res = _noise() + a * (_blob(64, 76, 3.0) + _blob(76, 64, 3.0) - _blob(64, 52, 3.0) - _blob(52, 64, 3.0))
    added, rec = _grow(res)
    assert not added.any() and rec["added_beams"] == 0.0
    for s in rec["scales"]:
        assert s["level_sigma"] > max(p["peak_sigma"] for p in s["parts"]) if s["parts"] else True
        assert s["level_sigma"] == pytest.approx(abs(s["min_sigma"]) + 1.0) and s["level_sigma"] > 3.0
    # the same positive artefacts without their negative counterparts are added
    added2, _ = _grow(_noise() + a * (_blob(64, 76, 3.0) + _blob(76, 64, 3.0)))
    assert added2[64, 76] and added2[76, 64]


def test_a_detached_blob_is_not_added():
    res = _noise() + 30 * NOISE * _blob(20, 20, 3.0)
    added, rec = _grow(res)
    assert not added.any()
    assert all(s["n_parts"] == 0 for s in rec["scales"])


def test_nothing_is_grown_onto_pixels_without_data():
    res = _noise() + 12 * NOISE * _blob(64, 76, 3.0)
    res[:, 80:] = np.nan                                   # beyond the primary-beam cut
    added, rec = _grow(res)
    assert added.any() and added[64, 76]
    assert not added[:, 80:].any()
    # without the cut the one-beam growth would have reached x >= 80
    full, _ = _grow(_noise() + 12 * NOISE * _blob(64, 76, 3.0))
    assert full[:, 80:].any()


def test_shapes_must_agree_and_an_empty_mask_adds_nothing():
    with pytest.raises(ValueError, match="shape"):
        _grow(_noise(), mask=CORE[:-1])
    added, rec = _grow(_noise() + 12 * NOISE * _blob(64, 76, 3.0), mask=np.zeros((N, N), bool))
    assert not added.any() and rec["mask_pix"] == 0


# --------------------------------------------------------------------------------------------------------------------
# the grower's events, the stage images replaced by a fake reader
# --------------------------------------------------------------------------------------------------------------------

HEAD = "#CRTFv0 CASA Region Text Format version 0"


class FakeGrower(StageMaskGrower):
    """Every stage's residual holds an attached extension (or nothing, when its stage is in ``quiet``; at ``where[k]``
    instead of (64, 76) when given); the image peak is ``peaks[k]`` (default 1.0: settled); the CRTF of a growth is one
    line naming the stage; ``fail`` stages raise in the reader; ``used`` gives the mask the stage's CLEAN used."""

    def __init__(self, *a, quiet=(), fail=(), peaks=None, where=None, used=None, **kw):
        super().__init__(*a, **kw)
        self.quiet, self.fail, self.read = set(quiet), set(fail), []
        self.peaks, self.where, self.used = dict(peaks or {}), dict(where or {}), used

    def read_stage(self, stage, ev=None):
        self.read.append(stage)
        if stage in self.fail:
            raise OSError(f"no residual of stage {stage}")
        y, x = self.where.get(stage, (64, 76))
        res = _noise(seed=stage) + (0.0 if stage in self.quiet else 12 * NOISE * _blob(y, x, 3.0))
        return {"residual": res, "mask": CORE, "beam": (BEAM, BEAM, 0.0), "cell_rad": CELL,
                "residual_path": f"clean_sc{stage}.residual", "peak": self.peaks.get(stage, 1.0),
                "used_mask": self.used}

    def region_crtf(self, region, data):
        return f"{HEAD}\npoly [grown {data['residual_path']} {int(region.sum())} px]\n"


def _start(tmp_path, **kw):
    p = tmp_path / "mask_selfcal.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    return FakeGrower(str(p), log=lambda msg: None, **kw), p


def _stage(g, k, status=ACCEPTED_STATUS, **kw):
    return g(dict({"event": "stage", "stage": k, "label": f"phase_{k}", "status": status}, **kw))


def _actions(g):
    return [(r.get("stage"), r["action"]) for r in g.records if r["event"] == "stage"]


def test_growth_needs_two_accepted_stages_and_is_confirmed_by_the_gains_of_the_grown_model(tmp_path):
    g, p = _start(tmp_path)
    orig = p.read_text()
    g({"event": "start"})
    g({"event": "noise", "sigma_th_jy": 1e-4})
    _stage(g, 0)                                           # the image before any gain solution: never grows
    assert g.read == [] and p.read_text() == orig
    _stage(g, 1)                                           # first accepted stage: nothing to compare with
    assert g.records[-1]["action"] == "held" and "first accepted" in g.records[-1]["reason"]
    assert g.records[-1]["taken_beams"] > 0 and p.read_text() == orig
    _stage(g, 2)                                           # the same part again, calibration settled: grown
    t2 = p.read_text()
    assert g.records[-1]["action"] == "grown" and "clean_sc2" in t2 and "circle [[core]]" in t2
    assert (tmp_path / "mask_selfcal.crtf.orig").read_text() == orig
    assert (tmp_path / "mask_selfcal.crtf.stage2").read_text() == t2
    _stage(g, 3)                                           # its CLEAN used the grown mask; its gains did not
    assert g.records[-1]["action"] == "held" and "waits" in g.records[-1]["reason"]
    assert g.records[-2]["clean_accepted_at"] == 3 and "confirmed_by" not in g.records[-2]
    _stage(g, 4)                                           # gains solved with the grown model, accepted: confirmed
    assert g.records[2]["confirmed_by"] == 4
    assert g.records[-1]["action"] == "grown"              # a new growth may follow at the confirming stage
    t4 = p.read_text()
    assert "clean_sc4" in t4 and "clean_sc2" in t4
    g({"event": "end", "ok": True})                        # stage 4's growth was never confirmed: undone at the end
    assert p.read_text() == t2 and g.records[-1]["reverted"] is True and "ended" in g.records[-1]["reason"]
    s = g.summary()
    assert s["n_grown"] == 2 and s["n_reverted"] == 1 and s["n_confirmed"] == 1 and s["stopped"] is None
    assert s["versions"] == [str(p) + ".stage2", str(p) + ".stage4"] and s["original"] == str(p) + ".orig"
    assert _actions(g) == [(0, "none"), (1, "held"), (2, "grown"), (3, "held"), (4, "grown")]
    rows = [r for r in s["stages"] if r["event"] == "stage"]
    assert [sc["factor"] for sc in rows[2]["scales"]] == [1, 3] and rows[2]["persist"]["kept_parts"] >= 1
    assert rows[2]["settled"] is True and rows[2]["peak_change_frac"] == 0.0
    assert s["added_beams_kept"] == pytest.approx(rows[2]["added_beams"])


@pytest.mark.parametrize("status", ["rejected", "anomaly", "skipped"])
@pytest.mark.parametrize("at", [3, 4])
def test_a_stage_not_accepted_while_a_growth_is_pending_undoes_it_and_stops_the_growth(tmp_path, status, at):
    """Exercise rejection during the growth's CLEAN at stage 3 and after solving gains with it at stage 4."""
    g, p = _start(tmp_path)
    orig = p.read_text()
    _stage(g, 1)
    _stage(g, 2)
    assert p.read_text() != orig
    if at == 4:
        _stage(g, 3)
    _stage(g, at, status=status, anomaly_reason="catastrophic DR drop")
    assert p.read_text() == orig                            # the version before stage 2's growth
    rec = g.records[-1]
    assert rec["reverted"] is True and rec["reverted_stage"] == 2 and status in rec["reason"]
    assert ("phase clean" if at == 3 else "phase gains") in rec["reason"]
    assert g.records[1]["reverted_by"]["stage"] == at
    _stage(g, at + 1)                                      # accepted, but after an undo: no growth
    assert p.read_text() == orig and "no growth" in g.records[-1]["reason"]
    s = g.summary()
    assert s["n_grown"] == 1 and s["n_reverted"] == 1 and f"undone at stage {at}" in s["stopped"]
    assert s["added_beams_kept"] == 0.0


@pytest.mark.parametrize("status", ["rejected", "anomaly", "skipped"])
def test_a_stage_not_accepted_without_a_growth_before_it_does_not_stop_later_growth(tmp_path, status):
    """With no growth pending, a rejected stage only skips its own growth.
    Later accepted stages, including constants and re-solves, can still grow the mask."""
    g, p = _start(tmp_path, quiet={1})
    orig = p.read_text()
    _stage(g, 1)                                           # accepted, nothing found
    _stage(g, 2, status=status, anomaly_reason="no gain")  # not accepted, nothing pending: nothing undone
    assert g.records[-1]["reverted"] is False and p.read_text() == orig
    _stage(g, 3)                                           # found, but not at the previous accepted stage (1)
    assert g.records[-1]["action"] == "nothing added" and g.records[-1]["growth"]["persist"]["kept_parts"] == 0
    _stage(g, 4)                                           # found at 3 and 4: grown
    assert g.records[-1]["action"] == "grown" and "clean_sc4" in p.read_text()
    s = g.summary()
    assert s["stopped"] is None and s["n_grown"] == 1 and s["n_reverted"] == 0


def test_a_confirmed_growth_is_not_undone_later(tmp_path):
    g, p = _start(tmp_path, quiet={4})
    for k in (1, 2, 3, 4):
        _stage(g, k)
    t = p.read_text()
    assert g.records[1]["confirmed_by"] == 4 and g.records[-1]["action"] == "nothing added"
    _stage(g, 5, status="rejected")
    g({"event": "end", "ok": True})
    assert p.read_text() == t and g.summary()["n_reverted"] == 0 and g.summary()["n_confirmed"] == 1


def test_a_stopped_run_undoes_the_pending_growth(tmp_path):
    g, p = _start(tmp_path)
    orig = p.read_text()
    _stage(g, 1)
    _stage(g, 2)
    assert p.read_text() != orig
    g({"event": "end", "ok": False, "error": "RuntimeError: CLEAN of clean_sc3 stopped after 3 calls"})
    assert p.read_text() == orig
    rec = g.records[-1]
    assert rec["event"] == "end" and rec["reverted"] is True and "stopped" in rec["reason"]
    assert g.summary()["n_reverted"] == 1


def test_the_end_of_the_stage_loop_undoes_an_unconfirmed_growth(tmp_path):
    """The stage loop is over before the final image: a pending growth is undone there."""
    g, p = _start(tmp_path)
    orig = p.read_text()
    _stage(g, 1)
    _stage(g, 2)
    _stage(g, 3)                                           # phase gains: still pending
    g({"event": "stages_done"})                           # AJISAI's core sends it after the stage loop
    assert p.read_text() == orig and g.records[-1]["event"] == "stages_done" and g.records[-1]["reverted"] is True
    g({"event": "end", "ok": True})
    assert g.summary()["n_reverted"] == 1 and g.records[-1]["reverted"] is False


def test_no_growth_until_the_calibration_has_settled(tmp_path):
    """Hold growth if the image peak changes by 2 % or more between accepted stages."""
    g, p = _start(tmp_path, peaks={1: 0.296, 2: 0.321, 3: 0.3211})
    orig = p.read_text()
    _stage(g, 1)
    _stage(g, 2)  # Observational example: +8.4 % between accepted stages.
    rec = g.records[-1]
    assert rec["action"] == "held" and "not settled" in rec["reason"] and rec["settled"] is False
    assert rec["peak_change_frac"] == pytest.approx(0.025 / 0.296) and p.read_text() == orig
    _stage(g, 3)                                           # +0.03 %: grown
    assert g.records[-1]["action"] == "grown" and g.records[-1]["settled"] is True
    # AJISAI's own peak in the event wins over the image's
    (tmp_path / "b").mkdir()
    g2, _ = _start(tmp_path / "b", peaks={1: 1.0, 2: 1.0})
    _stage(g2, 1, peak_jy_beam=0.296)
    _stage(g2, 2, peak_jy_beam=0.321)
    assert g2.records[-1]["action"] == "held" and g2.records[-1]["peak"] == 0.321


def test_a_part_that_moves_between_stages_is_not_added(tmp_path):
    """An artefact that moves fails the persistence check across two accepted stages."""
    g, p = _start(tmp_path, where={1: (64, 76), 2: (64, 52), 3: (64, 76)})   # east, west, east
    orig = p.read_text()
    for k in (1, 2, 3):
        _stage(g, k)
    assert p.read_text() == orig
    assert [r["action"] for r in g.records] == ["held", "nothing added", "nothing added"]
    assert g.records[1]["growth"]["persist"]["dropped_not_persistent"] == 1


def test_the_mask_the_clean_used_is_compared_with_the_crtf(tmp_path):
    used = CORE.copy()
    used[0, 0] = True
    g, _ = _start(tmp_path, used=used)
    _stage(g, 1)
    assert g.records[-1]["mask_check"] == {"crtf_pix": int(CORE.sum()), "used_pix": int(CORE.sum()) + 1,
                                           "crtf_not_used_pix": 0, "used_not_crtf_pix": 1}


def test_errors_other_than_a_failed_disk_are_recorded_not_raised(tmp_path):
    g, p = _start(tmp_path, fail={1})
    orig = p.read_text()
    _stage(g, 1)                                           # the reader raises: recorded, the CRTF unchanged
    assert p.read_text() == orig and g.records[-1]["action"] == "error" and "OSError" in g.records[-1]["error"]
    _stage(g, 2)                                           # the first stage read: held
    _stage(g, 3)                                           # grows
    assert "clean_sc3" in p.read_text()
    g(None)                                                # nothing a caller passes raises
    g({"event": "stage", "stage": "x", "status": "ok"})
    assert g.summary()["n_errors"] >= 2


def test_the_crtf_of_a_region_follows_its_pixel_outline():
    """The polygons of a region (pixel corners) map back, through the projection's inverse, onto the outline: every
    vertex lies on a pixel corner of the region's edge; the union keeps the header once."""
    region = np.zeros((N, N), bool)
    region[60:70, 74:80] = True
    region[64, 80] = True
    polys = sg.region_polygons(region)
    assert len(polys) == 1
    pts = polys[0]
    assert np.allclose(pts % 1.0, 0.5)                     # corners at half pixels
    assert pts[:, 0].min() == pytest.approx(73.5) and pts[:, 0].max() == pytest.approx(80.5)
    proj = sg.SinProjection((64.0, 64.0), (1.2, -0.4), (-CELL, CELL))
    text = sg.crtf_from_region(region, proj, "ICRS")
    lines = text.splitlines()
    assert lines[0] == sg.CRTF_HEAD and len(lines) == 2 and lines[1].startswith("poly [") and "coord=ICRS" in lines[1]
    u = sg.crtf_union(["#CRTFv0\ncircle[[16h00m00s, -30d00m00s], 2arcsec]\n", text])
    assert u.count("#CRTF") == 1 and "circle" in u and "poly" in u
    with pytest.raises(ValueError):
        sg.crtf_from_region(np.zeros((N, N), bool), proj)



def test_the_real_reader_needs_the_stage_images(tmp_path):
    """An accepted stage without image paths (the default reader): recorded as an error, the CRTF unchanged."""
    p = tmp_path / "m.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    g = StageMaskGrower(str(p), log=lambda m: None)
    rec = _stage(g, 1, image=None, residual=None)
    assert rec["action"] == "error" and "FileNotFoundError" in rec["error"]
    assert p.read_text() == f"{HEAD}\ncircle [[core]]\n"


def test_a_fresh_copy_replaces_the_versions_of_an_earlier_run(tmp_path):
    src = tmp_path / "user.crtf"
    src.write_text("#CRTFv0\ncircle[[16h00m00s, -30d00m00s], 1arcsec]\n")
    work = tmp_path / "work"
    work.mkdir()
    copy = work / "user_mask_sfg.crtf"
    for name in ("user_mask_sfg.crtf", "user_mask_sfg.crtf.orig", "user_mask_sfg.crtf.stage1",
                 "user_mask_sfg.crtf.stage12", "user_mask_sfg.crtf.stage1.note", "other.crtf"):
        (work / name).write_text("old\n")
    g = StageMaskGrower.from_user_crtf(str(src), str(copy), log=lambda m: None)
    assert g.crtf_path == str(copy)
    assert copy.read_text() == src.read_text() and (work / "user_mask_sfg.crtf.orig").read_text() == src.read_text()
    left = sorted(os.listdir(work))
    assert left == ["other.crtf", "user_mask_sfg.crtf", "user_mask_sfg.crtf.orig", "user_mask_sfg.crtf.stage1.note"]


def test_undo_for_redo_writes_the_mask_back_and_stops(tmp_path):
    """A stopped CLEAN restores the previous CRTF and disables growth when a growth is pending.
    With nothing pending, return None and propagate the CLEAN error."""
    g, p = _start(tmp_path)
    orig = p.read_text()
    assert g.undo_for_redo("CLEAN of x stopped") is None
    _stage(g, 1)
    _stage(g, 2)
    assert p.read_text() != orig
    rec = g.undo_for_redo("the CLEAN of clean_sc3 stopped (runaway)")
    assert rec["event"] == "redo" and rec["reverted"] is True and rec["reverted_stage"] == 2
    assert "redone in the mask before the growth" in rec["reason"] and p.read_text() == orig
    _stage(g, 3)
    _stage(g, 4)
    assert p.read_text() == orig and "no growth" in g.records[-1]["reason"]
    s = g.summary()
    assert s["n_reverted"] == 1 and "redone" in s["stopped"]


def test_a_clean_that_stops_after_a_confirmed_growth_is_redone_without_it(tmp_path):
    """Retry with the previous mask even if the growth was already confirmed."""
    g, p = _start(tmp_path, quiet={4, 5})
    orig = p.read_text()
    for k in (1, 2, 3, 4):
        _stage(g, k)
    assert g.records[1]["confirmed_by"] == 4 and p.read_text() != orig
    rec = g.undo_for_redo("the CLEAN of clean_sc5 stopped (runaway)")
    assert rec is not None and rec["reverted_stage"] == 2 and "phase confirmed" in rec["reason"]
    assert p.read_text() == orig and "redone" in g.summary()["stopped"]
    assert g.undo_for_redo("again") is None                 # nothing left to undo: the error stands


def test_with_several_growths_in_the_mask_each_stopped_clean_undoes_the_newest(tmp_path):
    """A CLEAN that stops in a mask with several growths undoes the newest one only (the
    pending one, else the last confirmed one); a later CLEAN that stops undoes the newest of those left, down to the
    mask before any growth. Every mask written back is remembered as an undone mask."""
    g, p = _start(tmp_path, where={3: (64, 52), 4: (64, 52)}, quiet={5, 6, 7, 8})
    texts = [p.read_text()]
    for k in (1, 2, 3, 4, 5, 6):
        _stage(g, k)
        texts.append(p.read_text())
    assert [(r["stage"], r["confirmed_by"]) for r in g.records if r["action"] == "grown"] == [(2, 4), (4, 6)]
    orig, one, both = texts[0], texts[2], texts[6]
    assert len({orig, one, both}) == 3
    first = g.undo_for_redo("the CLEAN of clean_sc7 stopped (runaway)")
    assert first["reverted_stage"] == 4 and "phase confirmed" in first["reason"] and p.read_text() == one
    assert g.undone(both) and not g.undone(one)
    _stage(g, 7)                                            # the stage of the redone CLEAN is accepted: nothing grows
    assert g.records[-1]["action"] == "held" and p.read_text() == one
    second = g.undo_for_redo("the CLEAN of clean_sc8 stopped (runaway)")
    assert second["reverted_stage"] == 2 and "phase confirmed" in second["reason"] and p.read_text() == orig
    assert g.undone(both) and g.undone(one) and not g.undone(orig)
    assert g.undo_for_redo("again") is None                 # no growth left in the mask: the error stands
    s = g.summary()
    assert (s["n_grown"], s["n_reverted"], s["n_confirmed"], s["added_beams_kept"]) == (2, 2, 2, 0.0)
    assert [r["reverted_by"]["event"] for r in g.records if r["action"] == "grown"] == ["redo", "redo"]
    # a third growth that is still pending goes first, then the confirmed ones, the newest first
    g, p = _start(tmp_path, where={k: (64, 52) for k in (3, 4, 5, 6)}, quiet={7, 8})
    texts = [p.read_text()]
    for k in (1, 2, 3, 4, 5, 6):
        _stage(g, k)
        texts.append(p.read_text())
    assert [(r["stage"], r.get("confirmed_by")) for r in g.records if r["action"] == "grown"] == [
        (2, 4), (4, 6), (6, None)]
    undone = [g.undo_for_redo(f"stop {i}") for i in range(4)]
    assert [u and u["reverted_stage"] for u in undone] == [6, 4, 2, None]
    assert ["phase clean" in u["reason"] for u in undone[:1]] == [True] and p.read_text() == texts[0]
    assert all(g.undone(t) for t in (texts[6], texts[4], texts[2]))


def test_an_undone_mask_is_remembered_and_a_remake_is_recorded(tmp_path):
    """The text of a grown mask that was written back is remembered, so the caller can
    tell an image CLEANed in it; the mask now, the mask before any growth and a confirmed growth are not undone
    masks. ``remade`` adds one row with the two images' statistics."""
    g, p = _start(tmp_path)
    orig = p.read_text()
    _stage(g, 1)
    _stage(g, 2)
    grown = p.read_text()
    assert grown != orig and not g.undone(grown) and not g.undone(orig) and not g.undone(None)
    _stage(g, 3)                                            # the first CLEAN in the grown mask, accepted
    _stage(g, 4, status="rejected")                         # its gains used the grown model: undone
    assert p.read_text() == orig
    assert g.undone(grown) and not g.undone(orig) and not g.undone("another text")
    rec = g.remade(3, {"peak_jy_beam": 1.0, "rms_jy_beam": 0.1}, {"peak_jy_beam": 1.0, "rms_jy_beam": 0.2})
    assert rec is g.records[-1] and rec["event"] == "remade" and rec["action"] == "remade" and rec["stage"] == 3
    assert "made again in the mask written back" in rec["reason"] and "gains and acceptance stay" in rec["reason"]
    s = g.summary()
    assert s["n_remade"] == 1 and s["n_reverted"] == 1 and s["stages"][-1]["image_after"]["rms_jy_beam"] == 0.2
    # a growth that was confirmed is not an undone mask
    g2, p2 = _start(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, quiet={4, 5})
    for k in (1, 2, 3, 4):
        _stage(g2, k)
    assert g2.records[1]["confirmed_by"] == 4 and not g2.undone(p2.read_text()) and g2.summary()["n_remade"] == 0
    # ... until a CLEAN that stops in it is redone without it
    kept = p2.read_text()
    assert g2.undo_for_redo("the CLEAN of clean_sc5 stopped (runaway)") is not None and g2.undone(kept)


def test_an_anomaly_stage_that_used_the_grown_model_says_its_gains_stay(tmp_path):
    """AJISAI applies an anomaly stage; when its gains were solved with the grown model, the undo of the
    mask does not undo them, and the record says so."""
    g, p = _start(tmp_path)
    for k in (1, 2, 3):
        _stage(g, k)
    _stage(g, 4, status="anomaly", anomaly_reason="DR fell")
    rec = g.records[-1]
    assert rec["reverted"] is True and rec["gains_with_growth_applied"] is True and "stay in the data" in rec["reason"]
    g2, _ = _start(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path)
    _stage(g2, 1)
    _stage(g2, 2)
    _stage(g2, 3, status="anomaly")                        # its CLEAN used the grown mask, its gains did not
    assert "gains_with_growth_applied" not in g2.records[-1]


@pytest.mark.parametrize("phase, status, says", [
    ("gains", "anomaly", True),          # its gains used the grown model and are applied
    ("gains", "rejected", False),        # its gains are not applied
    ("gains", ACCEPTED_STATUS, False),   # accepted on the held-out data
    ("clean", "anomaly", False),         # its gains were solved with the model before the growth
    ("confirmed", "anomaly", False),     # the growth had been confirmed: accepted gains used its model already
])
def test_a_clean_stop_undo_still_says_that_an_anomaly_stages_gains_stay(tmp_path, phase, status, says):
    """The CLEAN of a stage stops in the grown mask after that stage's gains were solved
    with the grown model and applied; the growth is undone for the redo (nothing is pending any more). When the
    stage then ends as "anomaly", its row still says that those gains stay in the data."""
    g, p = _start(tmp_path, quiet={4, 5, 6} if phase == "confirmed" else ())
    orig = p.read_text()
    _stage(g, 1)
    _stage(g, 2)                                            # grown: pending, phase "clean"
    if phase in ("gains", "confirmed"):
        _stage(g, 3)                                        # the first CLEAN in the grown mask, accepted
    if phase == "confirmed":
        _stage(g, 4)                                        # gains solved with the grown model, accepted
    k = {"clean": 3, "gains": 4, "confirmed": 5}[phase]
    redo = g.undo_for_redo(f"the CLEAN of clean_sc{k} stopped (runaway)")
    assert redo["reverted_stage"] == 2 and f"phase {phase}" in redo["reason"] and p.read_text() == orig
    _stage(g, k, status=status, **({"anomaly_reason": "DR fell"} if status == "anomaly" else {}))
    rec = g.records[-1]
    assert rec["stage"] == k and rec["reverted"] is False
    if says:
        assert rec["gains_with_growth_applied"] is True and "stay in the data" in rec["reason"]
        assert "growth of stage 2 was undone when this stage's CLEAN stopped" in rec["reason"]
        assert StageMaskGrower.row(rec)["gains_with_growth_applied"] is True
    else:
        assert "gains_with_growth_applied" not in rec
    _stage(g, k + 1, status="anomaly")                      # a later stage: solved with the model made again
    assert "gains_with_growth_applied" not in g.records[-1]


# --------------------------------------------------------------------------------------------------------------------
# CASA: the real reader and the CRTF it writes
# --------------------------------------------------------------------------------------------------------------------

def _casa_image(path, pixels, beam=True):
    from casatools import image as iatool
    ia = iatool()
    ia.fromshape(path, [N, N, 1, 1], overwrite=True)
    cs = ia.coordsys()
    cs.setunits(["rad", "rad", "", "Hz"])
    inc = cs.increment()["numeric"]
    inc[0], inc[1] = -CELL, CELL
    cs.setincrement(inc)
    cs.setreferencepixel([N / 2.0, N / 2.0, 0.0, 0.0])
    cs.setreferencevalue([1.2, -0.4, 0.0, 2.3e11])
    cs.setreferencecode("J2000", "direction", True)
    ia.setcoordsys(cs.torecord())
    ia.putchunk(np.asarray(pixels, float).T[:, :, None, None])
    if beam:
        ia.setrestoringbeam(major=f"{BEAM / ARCSEC}arcsec", minor=f"{BEAM / ARCSEC}arcsec", pa="0deg")
    cs.done()
    ia.close()


def _raster(crtf, template, out):
    import casatasks
    from casatools import image as iatool
    casatasks.makemask(mode="copy", inpimage=template, inpmask=crtf, output=out, overwrite=True)
    ia = iatool()
    ia.open(out)
    try:
        return np.asarray(ia.getchunk(dropdeg=True), float).T > 0.5
    finally:
        ia.close()


@pytest.mark.casa
def test_casa_a_stage_growth_rasterises_to_the_mask_plus_the_growth(tmp_path):
    inter = tmp_path / "intermediate"
    inter.mkdir()
    res = _noise() + 12 * NOISE * _blob(64, 76, 3.0)
    for k in (1, 2, 3):
        _casa_image(str(inter / f"clean_sc{k}.image.tt0"), res)
        _casa_image(str(inter / f"clean_sc{k}.residual.tt0"), res, beam=False)
        _casa_image(str(inter / f"clean_sc{k}.mask"), CORE.astype(float), beam=False)
    image1, resid1 = str(inter / "clean_sc1.image.tt0"), str(inter / "clean_sc1.residual.tt0")
    proj = sg.SinProjection((N / 2.0, N / 2.0), (1.2, -0.4), (-CELL, CELL))
    user = tmp_path / "user.crtf"
    user.write_text(sg.crtf_from_region(CORE, proj, "J2000"))
    g = StageMaskGrower.from_user_crtf(str(user), str(inter / "user_mask_sfg.crtf"), log=lambda m: None)
    data = g.read_stage(1, {"image": image1, "residual": resid1})
    assert np.array_equal(data["mask"], CORE)               # the CRTF on the residual's grid (makemask, copy)
    assert data["residual"].shape == (N, N) and data["cell_rad"] == pytest.approx(CELL)
    assert data["beam"][0] == pytest.approx(BEAM, rel=1e-6) and data["frame"] == "J2000"
    assert np.allclose(data["residual"], res)
    assert np.array_equal(data["used_mask"], CORE)          # the mask the stage's CLEAN used
    _stage(g, 1, image=image1, residual=resid1, peak_jy_beam=1.0)
    assert g.records[-1]["action"] == "held"               # the first accepted stage
    assert g.records[-1]["mask_check"]["crtf_not_used_pix"] == 0 == g.records[-1]["mask_check"]["used_not_crtf_pix"]
    _stage(g, 2, image=str(inter / "clean_sc2.image.tt0"), residual=str(inter / "clean_sc2.residual.tt0"),
           peak_jy_beam=1.0)
    rec = g.records[-1]
    assert rec["action"] == "grown", rec
    expect, _ = _grow(res)
    back = _raster(g.crtf_path, resid1, str(tmp_path / "check.mask"))
    assert np.array_equal(back, CORE | expect)
    assert not os.path.exists(inter / "stage_growth_raster_sc1.mask")      # the scratch raster is removed
    # stage 3's CLEAN used the grown mask (written as AJISAI's tclean would): the record says the two agree
    _casa_image(str(inter / "clean_sc3.mask"), (CORE | expect).astype(float), beam=False)
    _stage(g, 3, image=str(inter / "clean_sc3.image.tt0"), residual=str(inter / "clean_sc3.residual.tt0"),
           peak_jy_beam=1.0)
    mc = g.records[-1]["mask_check"]
    assert mc["crtf_not_used_pix"] == 0 and mc["used_not_crtf_pix"] == 0 and mc["crtf_pix"] == int((CORE | expect).sum())
    _casa_image(str(inter / "clean_sc4.image.tt0"), res)
    _casa_image(str(inter / "clean_sc4.residual.tt0"), res, beam=False)
    _stage(g, 4, status="rejected", image=str(inter / "clean_sc4.image.tt0"),
           residual=str(inter / "clean_sc4.residual.tt0"))
    back = _raster(g.crtf_path, resid1, str(tmp_path / "check2.mask"))
    assert np.array_equal(back, CORE)


# --------------------------------------------------------------------------------------------------------------------
# Candidate regions
# --------------------------------------------------------------------------------------------------------------------
LOBE = ((YY - 64) ** 2 + (XX - 92) ** 2) <= 100           # a candidate region detached from the core (radius 10 px)


def test_a_candidate_the_residual_supports_is_added_and_one_resolved_out_is_not():
    """A faint extended lobe 28 px from the core, detached from it: SFG's own rule never adds it; as a candidate it is
    supported (z = the larger variance excess of the looks at 1 and 3 beams, >= 3) when the residual holds it and not
    when the residual is noise only there."""
    lobe = 2.5 * NOISE * _blob(64, 92, 6.0)
    added, rec = _grow(_noise(4) + lobe)
    assert not (added & LOBE).any()                        # detached: never SFG's own
    sup, c = sg.candidate_growth(_noise(4) + lobe, CORE, LOBE, BEAM, BEAM, 0.0, CELL)
    p0 = c["parts"][0]
    assert c["statistic"] == "variance_excess" and p0["z"] >= 3.0 and p0["supported"] and sup.sum() == LOBE.sum()
    assert p0["z"] == max(p0["z_by_scale"].values()) and set(p0["z_by_scale"]) == {"1", "3"}
    assert set(p0["z_mean_by_scale"]) == {"1", "3"} and p0["z_mean"] is not None          # the mean: recorded only
    assert p0["passes"] == {"2": True, "2.5": True, "3": True, "4": p0["z"] >= 4.0}
    none, c0 = sg.candidate_growth(_noise(4), CORE, LOBE, BEAM, BEAM, 0.0, CELL)
    assert c0["parts"][0]["z"] < 3.0 and not c0["parts"][0]["supported"] and not none.any()


def test_the_candidates_are_left_out_of_sigma():
    """sigma at 3 beams leaves out every candidate pixel: broad faint emission over a large candidate region, which the
    clipped rms does not remove, raises SFG's sigma_f by 16 % but not the candidates' sigma (within 3 % of the noise's
    own)."""
    res = _noise(5) + 0.8 * NOISE * _blob(64, 100, 20.0)
    cand = (((YY - 64) ** 2 + (XX - 100) ** 2) <= 45 ** 2) & ~sg.grow_region(CORE, 2)
    _, c = sg.candidate_growth(res, CORE, cand, BEAM, BEAM, 0.0, CELL)
    outside = sg.grow_region(CORE, _fw())
    with_cand = sg.robust_rms(sg.smooth_to_beam(res, BEAM, BEAM, 0.0, CELL, 3), exclude=outside)
    clean = sg.robust_rms(sg.smooth_to_beam(_noise(5), BEAM, BEAM, 0.0, CELL, 3), exclude=outside)
    assert c["sigma"]["3"] < 0.9 * with_cand and c["sigma"]["3"] == pytest.approx(clean, rel=0.03)
    clean1 = sg.robust_rms(_noise(5), exclude=outside)
    assert c["sigma"]["1"] == pytest.approx(clean1, rel=0.03)
    with pytest.raises(ValueError):
        sg.candidate_growth(res, CORE, LOBE[:10], BEAM, BEAM, 0.0, CELL)


class CandidateGrower(FakeGrower):
    """FakeGrower with a candidate region (LOBE) whose residual holds a supported lobe at every stage; the lobe is
    detached from the mask, and both halves of the data hold it (a detached part is added only when
    it passes the local significance and split-data tests: the lobe of 4 noise is well above the local line)."""

    LOBE_AMP = 4.0

    def read_stage(self, stage, ev=None):
        d = super().read_stage(stage, ev)
        d["residual"] = d["residual"] + self.LOBE_AMP * NOISE * _blob(64, 92, 6.0)
        d["candidates"] = LOBE.copy()
        return d

    def stage_halves(self, stage, data):
        lobe = self.LOBE_AMP * NOISE * _blob(64, 92, 6.0)
        return tuple(np.sqrt(2.0) * _noise(seed=100 * h + stage) + lobe for h in (1, 2))


class UnsplitCandidateGrower(CandidateGrower):
    """CandidateGrower whose data cannot be split in two."""

    def stage_halves(self, stage, data):
        raise OSError("one scan only")


def test_candidates_join_the_growth_under_the_same_gates_pending_confirmed_and_undone(tmp_path):
    p = tmp_path / "mask_selfcal.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    g = CandidateGrower(str(p), log=lambda msg: None, quiet={1, 2, 3, 4, 5})   # no attached extension: only the lobe
    _stage(g, 1)                                           # first accepted stage: held, the candidates' z recorded
    r1 = g.records[-1]
    assert r1["action"] == "held" and r1["candidates"]["parts"][0]["supported"] and not r1["candidates"]["parts"][0]["added"]
    assert r1["candidates"]["parts"][0]["detached_gate"]["reason"].endswith("not imaged at a held stage")
    _stage(g, 2)                                           # may grow: the supported candidate is the growth
    r2 = g.records[-1]
    assert r2["action"] == "grown" and r2["candidates"]["parts"][0]["added"] and r2["candidates"]["added_pix"] > 0
    gate = r2["candidates"]["parts"][0]["detached_gate"]
    assert gate["accepted"] and gate["z_loc"] >= sg.DETACHED_Z_LOC_MIN and len(gate["halves"]) == 2
    assert r2["added_beams"] > 0 and r2["growth"]["added_pix"] == 0      # SFG's own rule added nothing
    _stage(g, 3)                                           # its CLEAN in the grown mask
    _stage(g, 4)                                           # gains with the grown model: confirmed
    assert r2["confirmed_by"] == 4
    row = g.row(r2)
    assert row["candidates"]["parts"][0]["added"] is True and "z" in row["candidates"]["parts"][0]
    # undone like SFG's own growth: a stage not accepted while it is pending
    q = tmp_path / "b.crtf"
    q.write_text(f"{HEAD}\ncircle [[core]]\n")
    h = CandidateGrower(str(q), log=lambda msg: None, quiet={1, 2, 3})
    _stage(h, 1)
    _stage(h, 2)
    assert h.records[-1]["action"] == "grown"
    _stage(h, 3, status="rejected")
    assert h.records[-1]["reverted"] is True and q.read_text() == f"{HEAD}\ncircle [[core]]\n"
    assert h.summary()["stopped"]
    # data that cannot be split: the detached lobe is not added, and the record says why
    u = tmp_path / "u.crtf"
    u.write_text(f"{HEAD}\ncircle [[core]]\n")
    w = UnsplitCandidateGrower(str(u), log=lambda msg: None, quiet={1, 2, 3})
    _stage(w, 1)
    _stage(w, 2)
    part = w.records[-1]["candidates"]["parts"][0]
    assert w.records[-1]["action"] == "nothing added" and part["supported"] and not part["added"]
    assert part["detached_rejected"] and part["detached_gate"]["reason"] == "split data not tested: one scan only"


def test_a_fresh_copy_keeps_the_candidates_beside_the_mask(tmp_path):
    src = tmp_path / "user.crtf"
    src.write_text(f"{HEAD}\ncircle [[core]]\n")
    cand = tmp_path / "cand.crtf"
    cand.write_text(f"{HEAD}\npoly [[lobe]]\n")
    g = StageMaskGrower.from_user_crtf(str(src), str(tmp_path / "w" / "m.crtf"), log=lambda m: None,
                                       candidates=str(cand))
    assert g.candidates == str(tmp_path / "w" / "m.crtf.candidates") and open(g.candidates).read() == cand.read_text()
    assert g.summary()["candidates"] == g.candidates
    assert StageMaskGrower.from_user_crtf(str(src), str(tmp_path / "w2" / "m.crtf"), log=lambda m: None).candidates is None


def test_a_candidate_with_structure_and_its_bowl_is_supported_although_its_mean_cancels():
    """Small-scale structure inside a candidate sits on a bowl from missing short spacings. The mean z is
    near zero because the signals cancel, while the variance excess supports the candidate."""
    rng = np.random.default_rng(9)
    blobs = sum(5.0 * NOISE * _blob(y, x, 1.5) for y, x in rng.integers(57, 71, size=(6, 2)) + [0, 28])
    bowl = -float(np.sum(blobs[LOBE])) / LOBE.sum()
    res = _noise(6) + blobs + np.where(LOBE, bowl, 0.0)
    _, c = sg.candidate_growth(res, CORE, LOBE, BEAM, BEAM, 0.0, CELL)
    p0 = c["parts"][0]
    assert abs(p0["z_mean"]) < 2.0 and p0["z"] >= 3.0 and p0["supported"]


def test_the_false_add_rate_of_the_variance_excess_on_noise():
    """Noise only, on a 256 x 256 field (sigma at the 3-beam look needs enough smoothed beams: on the 128 x 128 field of
    the other tests the same draw gave 1.3-3 %): discs of 5-15 px radius at random places outside the core as
    candidates, two looks: the fraction with z >= 3.0 is 1 % or less (measured here: printed)."""
    m = 256
    yy, xx = np.mgrid[:m, :m]
    core = ((yy - m // 2) ** 2 + (xx - m // 2) ** 2) <= 64
    rng = np.random.default_rng(2026)
    hits = n = 0
    for k in range(8):
        w = np.random.default_rng(100 + k).standard_normal((m + 64, m + 64))
        big = sg.smooth_to_beam(w, BEAM / np.sqrt(2.0), BEAM / np.sqrt(2.0), 0.0, CELL, np.sqrt(2.0))[32:-32, 32:-32]
        res = NOISE * big / big.std()
        for _ in range(60):
            cy, cx, r = rng.integers(30, m - 30), rng.integers(30, m - 30), rng.uniform(5.0, 15.0)
            cand = (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r) & ~sg.grow_region(core, 6)
            if cand.sum() < 20:
                continue
            _, c = sg.candidate_growth(res, core, cand, BEAM, BEAM, 0.0, CELL)
            for p in c["parts"]:
                n += 1
                hits += int(p["supported"])
    print(f"false-add rate at z_var >= 3.0 with two looks: {hits}/{n} = {100 * hits / n:.2f} %")
    assert n > 400 and hits / n <= 0.01


# --------------------------------------------------------------------------------------------------------------------
# Search the residual of a stage eligible for mask growth.
# --------------------------------------------------------------------------------------------------------------------
def _search_field(floor_sigma, seed=21, amp=9.0):
    """A residual with a detached extended part (peak about ``amp`` sigma at 3 beams, 28 px from the core) and a
    negative artefact next to the core whose smoothed value is about -``floor_sigma`` sigma at 3 beams; Q noise."""
    res = _noise(seed)
    q = _noise(seed + 50)
    s3 = sg.robust_rms(sg.smooth_to_beam(q, BEAM, BEAM, 0.0, CELL, 3), exclude=sg.grow_region(CORE, _fw()))
    lobe = _blob(64, 92, 8.0)
    lobe_s3 = sg.smooth_to_beam(lobe, BEAM, BEAM, 0.0, CELL, 3)
    res = res + amp * s3 * lobe / np.nanmax(lobe_s3)
    dip = _blob(64, 50, 4.0)
    dip_s3 = sg.smooth_to_beam(dip, BEAM, BEAM, 0.0, CELL, 3)
    res = res - floor_sigma * s3 * dip / np.nanmax(dip_s3)
    return res, q


def test_the_search_takes_a_detached_part_above_a_low_floor_and_not_above_a_high_one():
    res, q = _search_field(6.0)
    reg, rec = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,))
    sc = rec["scales"][0]
    assert sc["floor_sigma"] == pytest.approx(7.0, abs=1.0) and (reg & LOBE).any()
    taken = [c for c in sc["components"] if c["taken"]]
    assert taken and taken[0]["peak_sigma"] > sc["floor_sigma"] and taken[0]["peak_sigma"] >= sc["threshold_sigma"]
    res12, q12 = _search_field(12.0)
    reg12, rec12 = sg.stage_search(res12, CORE, q12, BEAM, BEAM, 0.0, CELL, (3,))
    sc12 = rec12["scales"][0]
    assert sc12["floor_sigma"] > 12.0 and not (reg12 & LOBE).any()
    assert any("floor" in c["reason"] and not c["taken"] for c in sc12["components"])


def test_the_search_on_noise_alone_finds_nothing_to_add():
    for seed in range(5):
        reg, rec = sg.stage_search(_noise(300 + seed), CORE, _noise(400 + seed), BEAM, BEAM, 0.0, CELL, (3, 9))
        assert not reg.any(), rec


class SearchGrower(FakeGrower):
    """FakeGrower whose stages carry a Q reference and, unless ``floor`` is high, a detached lobe the search finds."""

    def __init__(self, *a, floor=6.0, **kw):
        super().__init__(*a, **kw)
        self.floor = floor

    def read_stage(self, stage, ev=None):
        d = super().read_stage(stage, ev)
        res, q = _search_field(self.floor, seed=stage)
        d["residual"], d["reference"], d["reference_info"] = res, q, {"image": "noise_Q.image", "stokes": "Q"}
        return d


def test_the_search_feeds_the_candidates_and_its_growth_is_pending_confirmed_as_sfgs(tmp_path):
    p = tmp_path / "mask_selfcal.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    g = SearchGrower(str(p), log=lambda msg: None, quiet={1, 2, 3, 4, 5}, search_factors=(3, 9))
    _stage(g, 1)                                              # first accepted stage: held, no search
    assert g.records[-1]["action"] == "held" and g.records[-1]["search"]["made"] is False
    _stage(g, 2)                                              # may grow: the search finds the lobe, z_var supports it
    r2 = g.records[-1]
    assert r2["search"]["region_pix"] > 0 and r2["action"] == "grown"
    parts = r2["candidates"]["parts"]
    assert any(q["origin"] == "search" and q["added"] and q["z"] >= 3.0 for q in parts)
    _stage(g, 3)
    _stage(g, 4)
    assert r2["confirmed_by"] == 4
    row = g.row(r2)
    assert row["search"]["scales"][0]["factor"] == 3 and row["candidates"]["parts"][0]["origin"]
    # a high floor: the search takes nothing, nothing is grown
    q2 = tmp_path / "b.crtf"
    q2.write_text(f"{HEAD}\ncircle [[core]]\n")
    h = SearchGrower(str(q2), log=lambda msg: None, quiet={1, 2, 3}, search_factors=(3,), floor=12.0)
    _stage(h, 1)
    _stage(h, 2)
    assert h.records[-1]["action"] == "nothing added" and h.records[-1]["search"]["region_pix"] == 0



def test_each_origins_parts_are_judged_alone():
    """Judge candidate origins independently. An empty-sky square next to a supported region of
    another origin cannot borrow that region's variance excess."""
    lobe = 3.0 * NOISE * _blob(64, 92, 6.0)
    res = _noise(4) + lobe
    strong = LOBE
    square = np.zeros((N, N), bool)
    square[54:74, 102:112] = True                             # adjacent to the lobe region (its east side), empty sky
    square &= ~strong
    merged, cm = sg.candidate_growth(res, CORE, strong | square, BEAM, BEAM, 0.0, CELL)
    assert len(cm["parts"]) == 1 and cm["parts"][0]["supported"] and (merged & square).any()      # Joint support test
    alone, ca = sg.candidate_growth(res, CORE, strong | square, BEAM, BEAM, 0.0, CELL,
                                    origins={"search": strong, "caller": square})
    rows = {r["origin"]: r for r in ca["parts"]}
    assert set(rows) == {"search", "caller"} and rows["search"]["supported"] and not rows["caller"]["supported"]
    assert not (alone & square).any() and (alone & strong).sum() == strong.sum()


def test_small_holes_where_the_mask_and_a_growth_meet_are_filled_and_real_holes_kept():
    """Holes smaller than one beam are filled; a hole of two
    beams is kept."""
    area = sg.beam_area_pix(BEAM, BEAM, CELL)
    m = np.zeros((N, N), bool)
    m[10:30, 10:50] = True
    m[19:21, 30] = False                                     # a 2-pixel hole at a junction
    big = np.zeros((N, N), bool)
    big[60:100, 20:100] = True
    real = (((YY - 80) ** 2 + (XX - 60) ** 2) <= 4.0 ** 2)   # about 2.8 beams
    big &= ~real
    filled, n = sg.fill_small_holes(m | big, area)
    assert n == 2 and filled[19, 30] and filled[20, 30] and not (filled & real).any() and real.sum() > area


def test_a_growth_that_leaves_a_small_hole_fills_it(tmp_path, monkeypatch):
    """Fill a one-pixel hole in a supported addition. Stub the search and support test to isolate hole filling."""
    region = (LOBE | (((YY - 64) ** 2 + (XX - 80) ** 2) <= 64)) & ~CORE
    region[64, 80] = False                                     # a one-pixel hole inside the addition
    monkeypatch.setattr(sg, "stage_search", lambda *a, **k: (region.copy(), {"made": True,
                                                                             "region_pix": int(region.sum()),
                                                                             "scales": []}))

    def supported(res, mask, cand, *a, added_by_origin=None, **k):
        if added_by_origin is not None:
            added_by_origin["search"] = region.copy()
        return region.copy(), {"parts": [{"part": 1, "origin": "search", "supported": True, "z": 9.0,
                                          "n_pix": int(region.sum())}], "supported_pix": int(region.sum())}
    monkeypatch.setattr(sg, "candidate_growth", supported)
    p = tmp_path / "m.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    g = SearchGrower(str(p), log=lambda msg: None, quiet={1, 2, 3}, search_factors=(3,))
    _stage(g, 1)
    _stage(g, 2)
    r = g.records[-1]
    assert r["action"] == "grown" and r["holes_filled_pix"] == 1 and g.row(r)["holes_filled_pix"] == 1


# --------------------------------------------------------------------------------------------------------------------
# Clipping and exclusion
# --------------------------------------------------------------------------------------------------------------------
LOBE_C = (64, 98)


def _clip_field(seed=7):
    """A stage whose residual holds a lobe (5 noise, 4 px wide) 34 px east of the core, its restored image the residual
    plus the lobe's CLEAN model restored, and a Q reference of the same noise; the candidate is the region a 9-beam
    search returns there (a disc of 24 px: about 100 beams), mostly halo."""
    lobe = _blob(*LOBE_C, 4.0)
    res = _noise(seed) + 5.0 * NOISE * lobe
    img = res + 6.0 * NOISE * lobe
    q = _noise(seed + 50)
    halo = (((YY - LOBE_C[0]) ** 2 + (XX - LOBE_C[1]) ** 2) <= 24 ** 2) & ~sg.grow_region(CORE, 2)
    return res, img, q, halo, lobe


def test_the_clip_removes_a_nine_beam_halo_and_keeps_a_supported_lobe():
    """The k = 2 cut (3 beams, sigma_3 from Q): the candidate of a 9-beam search, mostly empty sky around a lobe, rides
    whole on the lobe's support without the clip; with it only the stage image's own region (>= 2 sigma_3 at 3 beams,
    grown by one beam) is judged and added: the lobe is kept and supported, the halo outside the region is not."""
    res, img, q, halo, lobe = _clip_field()
    whole, c0 = sg.candidate_growth(res, CORE, halo, BEAM, BEAM, 0.0, CELL)
    clip, crec = sg.clip_region(img, res, q, CORE, BEAM, BEAM, 0.0, CELL)
    assert crec["k"] == sg.CLIP_K == 2.0 and crec["factor"] == sg.CLIP_FACTOR == 3
    assert crec["sigma_source"].startswith("reference")
    s3 = sg.robust_rms(sg.smooth_to_beam(q, BEAM, BEAM, 0.0, CELL, 3), exclude=sg.grow_region(CORE, _fw()))
    assert crec["sigma_3"] == pytest.approx(s3)
    out_of_region = halo & ~clip
    assert c0["parts"][0]["supported"] and (whole & out_of_region).sum() == out_of_region.sum()   # the halo rides
    assert float(out_of_region.sum()) / AREA > 40.0                                               # a large halo
    kept, c = sg.candidate_growth(res, CORE, halo, BEAM, BEAM, 0.0, CELL, origins={"search": halo}, clip=clip,
                                  clip_k=crec["k"])
    rows = [r for r in c["parts"] if r["n_pix"] > 0]
    assert len(rows) == 1 and rows[0]["supported"] and rows[0]["origin"] == "search"
    assert rows[0]["n_pix_before_clip"] == int(halo.sum()) and rows[0]["n_pix"] < 0.5 * halo.sum()
    assert rows[0]["clip_k"] == 2.0 and c["clip_k"] == 2.0
    core_lobe = lobe >= 0.5
    assert (kept & core_lobe).sum() == core_lobe.sum() and not (kept & out_of_region).any()
    # noise alone: the clip of an empty stage image leaves (almost) nothing of the halo, and nothing is added
    res_n = _noise(8)
    clip_n, _ = sg.clip_region(res_n, res_n, q, CORE, BEAM, BEAM, 0.0, CELL)
    none, cn = sg.candidate_growth(res_n, CORE, halo, BEAM, BEAM, 0.0, CELL, origins={"search": halo}, clip=clip_n,
                                   clip_k=2.0)
    assert not none.any() and float((halo & clip_n).sum()) < 0.3 * halo.sum()
    # a part the clip removes entirely is recorded as clipped away
    far = np.zeros((N, N), bool)
    far[10:20, 10:20] = True
    _, cf = sg.candidate_growth(res, CORE, far, BEAM, BEAM, 0.0, CELL, origins={"caller": far},
                                clip=np.zeros((N, N), bool), clip_k=2.0)
    assert cf["parts"][0]["clipped_away"] and cf["parts"][0]["n_pix"] == 0 and not cf["parts"][0]["supported"]
    # without a reference the residual gives sigma_3 (recorded)
    _, cr = sg.clip_region(img, res, None, CORE, BEAM, BEAM, 0.0, CELL)
    assert cr["sigma_source"].startswith("residual") and cr["sigma_3"] > 0


def test_candidate_growth_takes_no_exclude():
    """ImagingConfig has no mask_growth_exclude setting. candidate_growth rejects the exclude
    argument and adds a supported part without marking any pixels as excluded."""
    res, img, q, halo, lobe = _clip_field()
    clip, _ = sg.clip_region(img, res, q, CORE, BEAM, BEAM, 0.0, CELL)
    with pytest.raises(TypeError):
        sg.candidate_growth(res, CORE, halo, BEAM, BEAM, 0.0, CELL, origins={"search": halo}, clip=clip, clip_k=2.0,
                            exclude=np.zeros((N, N), bool))
    add, c = sg.candidate_growth(res, CORE, halo, BEAM, BEAM, 0.0, CELL, origins={"search": halo}, clip=clip,
                                 clip_k=2.0)
    assert add.any() and not any(r.get("excluded") for r in c["parts"]) and "excluded_parts" not in c


def test_use_s2_runs_the_search_alone_clips_it_and_writes_its_additions(tmp_path, monkeypatch):
    """With search factors, skip stage_mask_growth and record that choice. The first accepted stage
    still waits. Clip the search regions, test their support and write the additions only to the search CRTF."""
    def must_not_run(*a, **k):
        raise AssertionError("stage_mask_growth must not run in use S2")
    monkeypatch.setattr(sg, "stage_mask_growth", must_not_run)
    p = tmp_path / "m.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    g = SearchGrower(str(p), log=lambda msg: None, quiet={1, 2, 3}, search_factors=(3, 9))
    _stage(g, 1)
    assert g.records[-1]["action"] == "held" and g.records[-1]["first_accepted"]
    _stage(g, 2)
    r = g.records[-1]
    assert r["action"] == "grown" and r["growth"]["rule"].startswith("use S2") and r["taken_beams"] == 0.0
    assert r["clip"]["k"] == 2.0 and "search" in r["added_crtfs"] and "sfg" not in r["added_crtfs"]
    assert os.path.isfile(r["added_crtfs"]["search"]) and r["added_beams_by_origin"]["search"] > 0
    s_ = g.summary()
    assert s_["use"] == "S2" and s_["sfg_version"] == 8 == sg.SFG_VERSION
    assert "exclude" not in s_ and s_["candidates_by_origin"] == {}


def test_use_s1_still_runs_the_attached_rule(tmp_path):
    """Without search factors, as in ASEBI's measurement self-cal, the attached rule runs at
    every accepted stage (its parts recorded even when held) and no search is made."""
    p = tmp_path / "m.crtf"
    p.write_text(f"{HEAD}\ncircle [[core]]\n")
    g = SearchGrower(str(p), log=lambda msg: None, quiet={1, 2, 3})
    _stage(g, 1)
    _stage(g, 2)
    r = g.records[-1]
    assert "search" not in r and r["growth"].get("scales")
    assert g.summary()["use"] == "S1"


def test_a_fresh_copy_takes_no_exclude(tmp_path):
    """from_user_crtf has no exclude argument. A fresh copy removes an earlier run's per-origin additions."""
    src = tmp_path / "user.crtf"
    src.write_text(f"{HEAD}\ncircle [[core]]\n")
    ex = tmp_path / "ex.crtf"
    ex.write_text(f"{HEAD}\npoly [[x]]\n")
    w = tmp_path / "w"
    w.mkdir()
    (w / "m.crtf.stage3.added_search.crtf").write_text("old")
    for kw in ({"exclude": str(ex)},):
        with pytest.raises(TypeError):
            StageMaskGrower.from_user_crtf(str(src), str(w / "m.crtf"), log=lambda m: None, **kw)
    g = StageMaskGrower.from_user_crtf(str(src), str(w / "m.crtf"), log=lambda m: None)
    assert not (w / "m.crtf.stage3.added_search.crtf").exists() and not hasattr(g, "exclude")


@pytest.mark.casa
def test_casa_use_s2_the_clip_and_the_search_crtf_on_casa_images(tmp_path):
    """On CASA images the reader gives the stage image and the Q
    reference on the residual's grid; the search's additions, clipped and supported, are written as the search's CRTF,
    which rasterises back to what was added (as candidate_growth gives on the same arrays)."""
    inter = tmp_path / "intermediate"
    inter.mkdir()
    res, img, q, halo, lobe = _clip_field(seed=2)
    for k in (1, 2):
        _casa_image(str(inter / f"clean_sc{k}.image.tt0"), img)
        _casa_image(str(inter / f"clean_sc{k}.residual.tt0"), res, beam=False)
    _casa_image(str(inter / "noise_Q.image.tt0"), q, beam=False)
    proj = sg.SinProjection((N / 2.0, N / 2.0), (1.2, -0.4), (-CELL, CELL))
    user = tmp_path / "user.crtf"
    user.write_text(sg.crtf_from_region(CORE, proj, "J2000"))
    g = StageMaskGrower.from_user_crtf(str(user), str(inter / "user_mask_sfg.crtf"), log=lambda m: None,
                                       search_factors=(3,), reference_dir=str(inter))
    ev = {k: {"image": str(inter / f"clean_sc{k}.image.tt0"), "residual": str(inter / f"clean_sc{k}.residual.tt0")}
          for k in (1, 2)}
    data = g.read_stage(1, ev[1])
    assert np.allclose(data["image_pixels"], img) and np.allclose(data["reference"], q)
    assert "candidates" not in data and "exclude" not in data
    # the lobe is detached from the mask: both halves of the data hold it (CASA images without an MS cannot be split)
    halves = tuple(np.sqrt(2.0) * _noise(seed=60 + h) + 5.0 * NOISE * lobe for h in (1, 2))
    g.stage_halves = lambda stage, data: halves
    _stage(g, 1, peak_jy_beam=1.0, **ev[1])
    _stage(g, 2, peak_jy_beam=1.0, **ev[2])
    rec = g.records[-1]
    assert rec["action"] == "grown" and rec["clip"]["sigma_source"].startswith("reference"), rec.get("clip")
    assert all(r["detached_gate"]["accepted"] for r in rec["candidates"]["parts"] if "detached_gate" in r)
    assert set(rec["added_crtfs"]) <= {"search", "holes"} and "search" in rec["added_crtfs"]
    # the same arrays by hand: the mask before the growth (stage 1's read), the reader's beam and cell
    m0, (bj, bn, bp), cell = data["mask"], data["beam"], data["cell_rad"]
    sreg, _ = sg.stage_search(data["residual"], m0, data["reference"], bj, bn, bp, cell, (3,))
    clip, _ = sg.clip_region(data["image_pixels"], data["residual"], data["reference"], m0, bj, bn, bp, cell)
    by = {}
    gate = sg.DetachedGate(data["residual"], m0, (bj, bn, bp, cell), halves=lambda: halves)
    sg.candidate_growth(data["residual"], m0, sreg, bj, bn, bp, cell, origins={"search": sreg}, clip=clip,
                        clip_k=2.0, added_by_origin=by, detached_gate=gate.judge)
    back = _raster(rec["added_crtfs"]["search"], ev[1]["residual"], str(tmp_path / "search.mask"))
    assert np.array_equal(back, by["search"])



def test_the_search_has_no_size_condition_on_detached_components_by_default():
    """With M = 0, a compact detached component (a point-like
    source, peak 7 sigma at 3 beams, about one smoothed beam at or above 3 sigma) is taken by default, as the extended
    lobe of _search_field is; the knob min_detached_beams (here 2 smoothed beams) refuses it, with its size in the
    reason, and still takes the lobe."""
    assert sg.SEARCH_MIN_DETACHED_BEAMS == 0.0
    q = _noise(77)
    s3 = sg.robust_rms(sg.smooth_to_beam(q, BEAM, BEAM, 0.0, CELL, 3), exclude=sg.grow_region(CORE, _fw()))
    pt = _blob(30, 30, 1.5)
    res = _noise(78) + 7.0 * s3 * pt / np.nanmax(sg.smooth_to_beam(pt, BEAM, BEAM, 0.0, CELL, 3))
    near = sg.grow_region(pt >= 0.01, 4 * _fw())
    reg, rec = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,))
    comp = [c for c in rec["scales"][0]["components"] if c["peak_sigma"] > 6.0]
    assert rec["min_detached_beams"] == 0.0 and len(comp) == 1 and comp[0]["taken"] and (reg & near).any()
    reg2, rec2 = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,), min_detached_beams=2.0)
    comp2 = [c for c in rec2["scales"][0]["components"] if c["peak_sigma"] > 6.0]
    assert not comp2[0]["taken"] and "fewer than 2" in comp2[0]["reason"] and not (reg2 & near).any()
    res_l, q_l = _search_field(6.0)
    reg_l, rec_l = sg.stage_search(res_l, CORE, q_l, BEAM, BEAM, 0.0, CELL, (3,), min_detached_beams=2.0)
    taken = [c for c in rec_l["scales"][0]["components"] if c["taken"]]
    assert (reg_l & LOBE).any() and taken and taken[0]["beams"] >= 2.0


# --------------------------------------------------------------------------------------------------------------------
# detached_at_level handles parts separated from the mask at the search threshold.
# --------------------------------------------------------------------------------------------------------------------
def _gap_field(bridge=6.0, lobe_amp=9.0, floor=7.0, seed=72):
    """A detached-looking lobe (28 px from the core, peak ``lobe_amp`` sigma at 3 beams) joined to the mask's edge by a
    faint bridge (``bridge`` sigma at 3 beams: above 3, below the level with this noise), and a negative dip near the
    core that sets the level; Q noise. With the defaults (seed 72: level 5.9 sigma) the lobe's 3-sigma component
    touches the mask (so (b) leaves it to (a)) and its part at the level does not (so (a) does not take it)."""
    res = _noise(seed)
    q = _noise(seed + 1)
    s3 = sg.robust_rms(sg.smooth_to_beam(q, BEAM, BEAM, 0.0, CELL, 3), exclude=sg.grow_region(CORE, _fw()))
    lobe = _blob(64, 96, 6.0)
    res = res + lobe_amp * s3 * lobe / np.nanmax(sg.smooth_to_beam(lobe, BEAM, BEAM, 0.0, CELL, 3))
    if bridge:
        br = (np.exp(-0.5 * ((YY - 64) / 3.0) ** 2) * ((XX >= 70) & (XX <= 90))).astype(float)
        res = res + bridge * s3 * br / np.nanmax(sg.smooth_to_beam(br, BEAM, BEAM, 0.0, CELL, 3))
    dip = _blob(64, 44, 4.0)
    res = res - floor * s3 * dip / np.nanmax(sg.smooth_to_beam(dip, BEAM, BEAM, 0.0, CELL, 3))
    return res, q


def test_a_part_at_the_level_detached_from_the_mask_is_judged_by_b_only_with_the_flag():
    """In the 12 m-only outflow example, the lobe's 3-sigma component touches the mask through the
    bridge, its part at the level does not. Without the flag neither rule takes it; with detached_at_level it is judged
    as a detached component (peak above T_f and the floor) and taken, its rule recorded."""
    res, q = _gap_field()
    lobe = _blob(64, 96, 6.0) > 0.5
    reg0, rec0 = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,))
    sc0 = rec0["scales"][0]
    assert not (reg0 & lobe).any() and rec0["detached_at_level"] is False
    assert sc0["taken_by_rule"] == {"attached": 0, "detached": 0, "detached_at_level": 0}
    assert all(c["rule"] == "detached" for c in sc0["components"]) and all(p["rule"] == "attached" for p in sc0["parts"])
    reg1, rec1 = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,), detached_at_level=True)
    sc1 = rec1["scales"][0]
    took = [c for c in sc1["components"] if c["rule"] == "detached_at_level" and c["taken"]]
    assert rec1["detached_at_level"] is True and (reg1 & lobe).any() and len(took) == 1
    assert took[0]["peak_sigma"] >= sc1["threshold_sigma"] and took[0]["peak_sigma"] > sc1["floor_sigma"] > 3.0
    assert sc1["taken_by_rule"]["detached_at_level"] > 0 and sc1["taken_by_rule"]["detached"] == 0
    # below T_f (a fainter lobe, still above the level) the flag takes nothing: (b)'s conditions are unchanged
    res_f, q_f = _gap_field(lobe_amp=6.5, floor=4.0)
    reg_f, rec_f = sg.stage_search(res_f, CORE, q_f, BEAM, BEAM, 0.0, CELL, (3,), detached_at_level=True)
    sc_f = rec_f["scales"][0]
    low = [c for c in sc_f["components"] if c["rule"] == "detached_at_level"]
    assert all((not c["taken"]) == (c["peak_sigma"] < sc_f["threshold_sigma"] or c["peak_sigma"] <= sc_f["floor_sigma"])
               for c in low)


def test_the_flag_changes_nothing_where_there_is_no_gap():
    """A lobe detached at 3 sigma ((b) takes it either way) and noise alone: the flag gives the same region."""
    res, q = _search_field(6.0)
    a, _ = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,))
    b, rb = sg.stage_search(res, CORE, q, BEAM, BEAM, 0.0, CELL, (3,), detached_at_level=True)
    assert np.array_equal(a, b) and (a & LOBE).any() and rb["scales"][0]["taken_by_rule"]["detached"] > 0
    for seed in range(3):
        n0, _ = sg.stage_search(_noise(300 + seed), CORE, _noise(400 + seed), BEAM, BEAM, 0.0, CELL, (3, 9))
        n1, _ = sg.stage_search(_noise(300 + seed), CORE, _noise(400 + seed), BEAM, BEAM, 0.0, CELL, (3, 9),
                                detached_at_level=True)
        assert not n0.any() and not n1.any()


class GapGrower(FakeGrower):
    """FakeGrower whose stages carry a Q reference and the gap field (a lobe bridged to the mask)."""

    def read_stage(self, stage, ev=None):
        d = super().read_stage(stage, ev)
        res, q = _gap_field()
        d["residual"], d["reference"], d["reference_info"] = res, q, {"image": "noise_Q.image", "stokes": "Q"}
        return d


def test_the_grower_passes_the_flag_to_the_search_and_records_it(tmp_path):
    for flag in (False, True):
        p = tmp_path / f"m{int(flag)}.crtf"
        p.write_text(f"{HEAD}\ncircle [[core]]\n")
        g = GapGrower(str(p), log=lambda msg: None, quiet={1, 2, 3}, search_factors=(3,), search_detached_at_level=flag)
        _stage(g, 1)
        _stage(g, 2)
        srch = g.records[-1]["search"]
        assert srch["detached_at_level"] is flag and g.summary()["search_detached_at_level"] is flag
        assert (srch["scales"][0]["taken_by_rule"]["detached_at_level"] > 0) is flag
        assert (srch["region_pix"] > 0) is flag
