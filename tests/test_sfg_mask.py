"""ImagingConfig.mask_growth: "off" leaves the tclean mask argument as it was; "sfg" (ajisai.stage_growth) gives
every tclean the run's copy of the user CRTF and grows it from the stage records (no CASA: the stage images are
replaced by a fake reader)."""
from __future__ import annotations

import json

from dataclasses import fields

import pytest

from ajisai import AJISAI, AJISAIConfig, ImagingConfig, SelfcalSchedule
from ajisai.core import MASK_GROWTH_MODES, SFG_MASK_NAME

from tests.test_stage_growth import BEAM, CELL, CORE, NOISE, _blob, _noise

CRTF = "#CRTFv0\ncircle[[16h00m00s, -30d00m00s], 2arcsec]\n"


@pytest.fixture
def vis(tmp_path):
    p = tmp_path / "fake.ms"
    p.mkdir()
    return str(p)


@pytest.fixture
def crtf(tmp_path):
    p = tmp_path / "region.crtf"
    p.write_text(CRTF)
    return str(p)


def _aj(vis, tmp_path, progress=None, **imaging):
    aj = AJISAI(AJISAIConfig(vis=vis, results_dir=str(tmp_path / "out"), verbose=False, show_banner=False,
                             imaging=ImagingConfig(**imaging)), progress=progress)
    aj.workdir = tmp_path / "out"
    (aj.workdir / "intermediate").mkdir(parents=True)
    return aj


def test_default_is_off():
    assert ImagingConfig().mask_growth == "off" and MASK_GROWTH_MODES == ("off", "sfg")


def test_off_leaves_the_tclean_mask_argument_as_before(vis, crtf, tmp_path):
    """mask_growth="off" (default): the user CRTF itself, the same dict as before the option; no copy is made and the
    stage records and progress events carry nothing new."""
    events = []
    aj = _aj(vis, tmp_path, progress=events.append, mask_mode="user", user_mask=crtf)
    aj._validate_inputs()
    assert aj._build_usemask_kwargs() == {"mask": crtf, "usemask": "user", "interactive": False}
    assert aj._build_usemask_kwargs(existing_mask=str(tmp_path / "x.mask")) == \
        {"mask": crtf, "usemask": "user", "interactive": False}
    stage = {"stage": 1, "label": "phase_EB", "status": "ok", "image_base": None}
    aj._add_stage(stage)
    assert "mask_growth" not in stage and "mask_growth" not in events[-1]
    assert "mask_growth" not in aj.justification and aj._sfg is None
    assert not (aj.workdir / "intermediate" / SFG_MASK_NAME).exists()
    # auto-multithresh is untouched by the option too
    aj2 = _aj(vis, tmp_path / "amt", mask_mode="auto-multithresh")
    assert aj2._build_usemask_kwargs()["usemask"] == "auto-multithresh" and "mask" not in aj2._build_usemask_kwargs()


def test_sfg_passes_the_run_copy_of_the_crtf(vis, crtf, tmp_path):
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    aj._validate_inputs()
    kw = aj._build_usemask_kwargs()
    copy = aj.workdir / "intermediate" / SFG_MASK_NAME
    assert kw == {"mask": str(copy), "usemask": "user", "interactive": False}
    assert copy.read_text() == CRTF and (aj.workdir / "intermediate" / (SFG_MASK_NAME + ".orig")).read_text() == CRTF
    assert aj._build_usemask_kwargs()["mask"] == str(copy)          # one copy per run
    mg = aj.justification["mask_growth"]
    assert mg["mode"] == "sfg" and mg["rule"]["version"] == 8 and mg["user_mask"] == crtf and mg["crtf"] == str(copy)


@pytest.mark.parametrize("imaging, schedule, match", [
    (dict(mask_mode="auto-multithresh", mask_growth="sfg"), None, "needs mask_mode='user'"),
    (dict(mask_mode="none", mask_growth="sfg"), None, "needs mask_mode='user'"),
    (dict(mask_mode="user", user_mask="MASKDIR", mask_growth="sfg"), None, "not a file"),
    (dict(mask_mode="user", user_mask="CRTF", mask_growth="sfg"), SelfcalSchedule(mode="fixed"), "schedule.mode"),
    (dict(mask_mode="user", user_mask="CRTF", mask_growth="grow"), None, "mask_growth must be one of"),
])
def test_sfg_is_refused_outside_a_user_crtf_and_mode_data(vis, crtf, tmp_path, imaging, schedule, match):
    mask_dir = tmp_path / "user.mask"
    mask_dir.mkdir()
    imaging = {k: (crtf if v == "CRTF" else str(mask_dir) if v == "MASKDIR" else v) for k, v in imaging.items()}
    kw = {"schedule": schedule} if schedule is not None else {}
    cfg = AJISAIConfig(vis=vis, imaging=ImagingConfig(**imaging), **kw)
    with pytest.raises(ValueError, match=match):
        AJISAI(cfg)._validate_inputs()


def test_sfg_candidates_are_copied_and_recorded(vis, crtf, tmp_path):
    """mask_growth_candidates reaches the grower as a copy beside the run's CRTF and is
    named in justification["mask_growth"]; without it nothing changes."""
    cand = tmp_path / "cand.crtf"
    cand.write_text("#CRTFv0\ncircle[[16h00m01s, -30d00m00s], 2arcsec]\n")
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg", mask_growth_candidates=str(cand))
    aj._validate_inputs()
    aj._build_usemask_kwargs()
    mg = aj.justification["mask_growth"]
    copy = aj.workdir / "intermediate" / (SFG_MASK_NAME + ".candidates")
    assert mg["user_candidates"] == str(cand) and mg["candidates"] == str(copy) and copy.read_text() == cand.read_text()
    assert ImagingConfig().mask_growth_candidates is None


@pytest.mark.parametrize("imaging, match", [
    (dict(mask_mode="user", user_mask="CRTF", mask_growth="off", mask_growth_candidates="CAND"), "needs mask_growth"),
    (dict(mask_mode="user", user_mask="CRTF", mask_growth="sfg", mask_growth_candidates="MISSING"), "not a file"),
    (dict(mask_mode="user", user_mask="CRTF", mask_growth="sfg", mask_growth_candidates="NOTCRTF"), "not a CRTF"),
])
def test_sfg_candidates_are_refused_without_sfg_or_a_crtf(vis, crtf, tmp_path, imaging, match):
    cand = tmp_path / "cand.crtf"
    cand.write_text("#CRTFv0\n")
    bad = tmp_path / "bad.txt"
    bad.write_text("box\n")
    sub = {"CRTF": crtf, "CAND": str(cand), "MISSING": str(tmp_path / "none.crtf"), "NOTCRTF": str(bad)}
    imaging = {k: sub.get(v, v) for k, v in imaging.items()}
    with pytest.raises(ValueError, match=match):
        AJISAI(AJISAIConfig(vis=vis, imaging=ImagingConfig(**imaging)))._validate_inputs()


def test_sfg_candidates_by_origin_are_copied_apart(vis, crtf, tmp_path):
    """With mask_growth_candidates set to {origin: CRTF}, copy each file beside the run's CRTF and judge it separately."""
    a = tmp_path / "a.crtf"
    a.write_text("#CRTFv0\ncircle[[16h00m01s, -30d00m00s], 2arcsec]\n")
    b = tmp_path / "b.crtf"
    b.write_text("#CRTFv0\ncircle[[16h00m02s, -30d00m00s], 2arcsec]\n")
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg",
             mask_growth_candidates={"cr_a": str(a), "gate": str(b)})
    aj._validate_inputs()
    aj._build_usemask_kwargs()
    by = aj._sfg.candidates_by_origin
    assert set(by) == {"cr_a", "gate"} and open(by["gate"]).read() == b.read_text()
    assert by["cr_a"].endswith(SFG_MASK_NAME + ".candidates.cr_a")
    with pytest.raises(ValueError, match="not a file"):
        AJISAI(AJISAIConfig(vis=vis, imaging=ImagingConfig(mask_mode="user", user_mask=crtf, mask_growth="sfg",
                                                            mask_growth_candidates={"x": str(tmp_path / "no.crtf")})))._validate_inputs()


def test_sfg_has_no_exclude(vis, crtf, tmp_path):
    """ImagingConfig has no mask_growth_exclude setting. The grower records the rule version and mode."""
    assert "mask_growth_exclude" not in {f.name for f in fields(ImagingConfig)}
    with pytest.raises(TypeError):
        ImagingConfig(mask_mode="user", user_mask=crtf, mask_growth="sfg", mask_growth_exclude="x.crtf")
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    aj._validate_inputs()
    aj._build_usemask_kwargs()
    mg = aj.justification["mask_growth"]
    assert mg["sfg_version"] == 8 and mg["use"] == "S1" and mg["rule"]["version"] == 8
    assert not {"exclude", "user_exclude"} & set(mg)


class _FakeReader:
    """Stage k's residual: noise, plus an extension attached to the mask unless k is in ``quiet``."""

    def __init__(self, quiet=()):
        self.quiet, self.read = set(quiet), []

    def read_stage(self, stage, ev):
        self.read.append((stage, ev["image"], ev["residual"]))
        res = _noise(seed=stage) + (0.0 if stage in self.quiet else 12 * NOISE * _blob(64, 76, 3.0))
        return {"residual": res, "mask": CORE, "beam": (BEAM, BEAM, 0.0), "cell_rad": CELL,
                "residual_path": ev["residual"], "peak": 1.0, "used_mask": None}

    @staticmethod
    def region_crtf(region, data):
        return f"#CRTFv0\npoly [grown after {data['residual_path']}: {int(region.sum())} px]\n"


def test_sfg_stage_records_events_and_revert(vis, crtf, tmp_path):
    """Stage 1 (the first accepted) is held, stage 2 grows (found at 1 and 2, settled), stage 3 is not
    applied (the DR veto) while the growth is pending: undone, and the growth stops."""
    events = []
    aj = _aj(vis, tmp_path, progress=events.append, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    g = aj._sfg_grower()
    fake = _FakeReader()
    g.read_stage, g.region_crtf = fake.read_stage, fake.region_crtf
    copy = aj.workdir / "intermediate" / SFG_MASK_NAME
    interm = aj.workdir / "intermediate"
    aj._add_stage({"stage": 0, "label": "no_selfcal", "status": "ok", "image_base": str(interm / "clean_iter0")})
    st1 = {"stage": 1, "label": "phase_EB", "status": "ok", "image_base": str(interm / "clean_sc1"), "nterms": 2}
    aj._add_stage(st1)
    # the stage's own Taylor-0 images were read; nothing added at the first accepted stage
    assert fake.read == [(1, str(interm / "clean_sc1.image.tt0"), str(interm / "clean_sc1.residual.tt0"))]
    assert copy.read_text() == CRTF and st1["mask_growth"]["action"] == "held"
    assert st1["mask_growth"]["taken_beams"] > 0
    st2 = {"stage": 2, "label": "phase_12s", "status": "ok", "image_base": str(interm / "clean_sc2"), "nterms": 1}
    aj._add_stage(st2)
    assert fake.read[-1][2] == str(interm / "clean_sc2.residual")
    t2 = copy.read_text()
    assert "clean_sc2.residual" in t2 and "circle" in t2
    assert (interm / (SFG_MASK_NAME + ".stage2")).read_text() == t2
    rec2 = st2["mask_growth"]
    assert rec2["action"] == "grown" and rec2["added_beams"] > 0
    assert [s["factor"] for s in rec2["growth"]["scales"]] == [1, 3]
    assert {"sigma", "min_sigma", "level_sigma", "parts"} <= set(rec2["growth"]["scales"][0])
    ev2 = events[-1]
    assert ev2["event"] == "stage" and ev2["stage"] == 2
    assert ev2["mask_growth"]["action"] == "grown" and ev2["mask_growth"]["scales"][0]["factor"] == 1
    assert ev2["mask_growth"]["mask_beams_after"] > ev2["mask_growth"]["mask_beams_before"]
    st3 = {"stage": 3, "label": "phase_6s", "status": "rejected", "image_base": str(interm / "clean_sc3"),
           "nterms": 1}
    aj._add_stage(st3)
    assert copy.read_text() == CRTF
    assert st3["mask_growth"]["reverted"] is True and st3["mask_growth"]["reverted_stage"] == 2
    assert st2["mask_growth"]["reverted_by"]["stage"] == 3
    assert events[-1]["mask_growth"]["reverted"] is True and "rejected" in events[-1]["mask_growth"]["reason"]
    st4 = {"stage": 4, "label": "constants", "status": "ok", "image_base": str(interm / "clean_sc4"), "nterms": 1}
    aj._add_stage(st4)
    assert len(fake.read) == 2 and copy.read_text() == CRTF and "no growth" in st4["mask_growth"]["reason"]
    mg = aj.justification["mask_growth"]
    assert mg["n_grown"] == 1 and mg["n_reverted"] == 1 and "undone at stage 3" in mg["stopped"]
    assert mg["versions"] == [str(copy) + ".stage2"] and mg["rule"]["version"] == 8
    assert [r["stage"] for r in mg["stages"]] == [0, 1, 2, 3, 4]
    # the records are plain JSON (justification.json and progress.jsonl)
    json.dumps(aj.justification["stages"])
    json.dumps(events)
    aj._sfg({"event": "end", "ok": False, "error": "RuntimeError: x"})
    assert copy.read_text() == CRTF


def test_sfg_a_stopped_run_undoes_the_last_growth(vis, crtf, tmp_path):
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    g = aj._sfg_grower()
    fake = _FakeReader()
    g.read_stage, g.region_crtf = fake.read_stage, fake.region_crtf
    interm = aj.workdir / "intermediate"
    for k in (1, 2):
        aj._add_stage({"stage": k, "label": f"phase_{k}", "status": "ok", "image_base": str(interm / f"clean_sc{k}")})
    assert g.crtf_path and open(g.crtf_path).read() != CRTF
    aj._sfg({"event": "end", "ok": False, "error": "RuntimeError: CLEAN stopped"})
    assert open(g.crtf_path).read() == CRTF
    assert aj._sfg_summary()["n_reverted"] == 1


def test_sfg_a_clean_that_stops_after_a_growth_is_redone_in_the_previous_mask(vis, crtf, tmp_path, monkeypatch):
    """The stage CLEAN stops (the watch's RuntimeError) while a growth is pending: the copy goes back, the
    stopped CLEAN's products are removed, the CLEAN is redone once and the run goes on; without a pending growth (or
    on any other error) the error stands."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    g = aj._sfg_grower()
    fake = _FakeReader()
    g.read_stage, g.region_crtf = fake.read_stage, fake.region_crtf
    interm = aj.workdir / "intermediate"
    base = interm / "clean_sc3"
    calls, masks_read = [], []

    def tclean(vis_, imagename, **kw):
        calls.append(imagename)
        masks_read.append(open(g.crtf_path).read())
        (interm / "clean_sc3.image").mkdir(exist_ok=True)
        if len(calls) == 1:
            raise RuntimeError(f"[AJISAI] CLEAN of {imagename} stopped after 4 major cycles: runaway")
        return 1

    monkeypatch.setattr(aj, "_tclean", tclean)
    monkeypatch.setattr(aj, "_predict_model", lambda v, b, n: "model")
    monkeypatch.setattr(aj, "_export_and_stats", lambda b, n, f: {"peak": 1.0})
    monkeypatch.setattr(aj, "_refuse_runaway_image", lambda b, st: None)
    # without a pending growth the stop stands
    with pytest.raises(RuntimeError, match="stopped"):
        aj._stage_clean("v.ms", base, interm / "f.fits", 1e-3, {})
    calls.clear(), masks_read.clear()
    for k in (1, 2):
        aj._add_stage({"stage": k, "label": f"phase_{k}", "status": "ok", "image_base": str(interm / f"clean_sc{k}")})
    grown = open(g.crtf_path).read()
    assert grown != CRTF
    n, model, stats = aj._stage_clean("v.ms", base, interm / "f.fits", 1e-3, {})
    assert (n, model, stats) == (1, "model", {"peak": 1.0}) and len(calls) == 2
    assert masks_read == [grown, CRTF]                    # the redo read the mask before the growth
    assert open(g.crtf_path).read() == CRTF
    redo = [c for c in aj.justification["checks"] if c["kind"] == "sfg_redo"]
    assert len(redo) == 1 and "redone in the mask before the growth" in redo[0]["reason"]
    mg = aj.justification["mask_growth"]
    assert mg["n_reverted"] == 1 and "redone" in mg["stopped"]
    # a second stop is not redone
    calls.clear()

    def stop_always(vis_, imagename, **kw):
        calls.append(imagename)
        raise RuntimeError(f"[AJISAI] CLEAN of {imagename} stopped after 2 major cycles: runaway")

    monkeypatch.setattr(aj, "_tclean", stop_always)
    with pytest.raises(RuntimeError, match="stopped"):
        aj._stage_clean("v.ms", base, interm / "f.fits", 1e-3, {})
    assert len(calls) == 1


def _remake_setup(aj, monkeypatch, interm):
    """The stage CLEAN replaced by a fake that notes the mask each call read and writes one product."""
    g = aj._sfg_grower()
    fake = _FakeReader()
    g.read_stage, g.region_crtf = fake.read_stage, fake.region_crtf
    cleans = []

    def tclean(vis_, imagename, **kw):
        cleans.append((str(vis_), str(imagename), open(g.crtf_path).read(), kw.get("threshold_jy")))
        (interm / (imagename.name + ".image")).mkdir(exist_ok=True)
        return 1

    def stats(base, n, fits):
        n_made = sum(1 for c in cleans if c[1] == str(base))
        return {"peak_jy_beam": 1.0, "rms_jy_beam": 0.1 * n_made, "snr": 10.0 / n_made,
                "dynamic_range": 10.0 / n_made, "bmaj_arcsec": 1.0, "bmin_arcsec": 1.0}

    monkeypatch.setattr(aj, "_tclean", tclean)
    monkeypatch.setattr(aj, "_predict_model", lambda v, b, n: {"model_image": f"{b}.model#{len(cleans)}",
                                                               "reffreq_hz": 1e11 + len(cleans)})
    monkeypatch.setattr(aj, "_export_and_stats", stats)
    monkeypatch.setattr(aj, "_refuse_runaway_image", lambda b, st: None)

    def applied(k, status="ok"):
        """Stage k as _data_stage records an applied stage: its CLEAN, its record, then the chain's state."""
        base = interm / f"clean_sc{k}"
        n, model, st = aj._stage_clean(f"selfcal_{k}.ms", base, interm / f"clean_sc{k}.fits", 1e-3 * k, {})
        aj.metrics.append(dict(st, iteration=k, image_base=str(base), image_path=str(base) + ".image",
                               fits_path=str(interm / f"clean_sc{k}.fits"), threshold_jy=1e-3 * k))
        stage = {"stage": k, "label": f"phase_{k}", "status": status, "data_ms": f"selfcal_{k}.ms",
                 "image_base": str(base), "image": str(base) + ".image", "nterms": n,
                 "model_image": model["model_image"], "threshold_jy": 1e-3 * k}
        aj._add_stage(stage)
        aj._derived.update(good_vis=f"selfcal_{k}.ms", good_vis_model_from=str(base), last_image_base=str(base),
                           last_nterms=n, last_dr=st["dynamic_range"], last_rms=st["rms_jy_beam"],
                           last_peak=st["peak_jy_beam"], good_vis_model_reffreq_hz=model["reffreq_hz"])
        return stage

    def rejected(k):
        """Stage k not applied (the held-out test): no image of its own in the chain."""
        aj._add_stage({"stage": k, "label": f"phase_{k}", "status": "rejected", "data_ms": None, "image_base": None})

    return g, cleans, applied, rejected


def test_sfg_the_image_of_the_last_applied_stage_is_remade_after_an_undone_growth(vis, crtf, tmp_path, monkeypatch):
    """Stage 2 grows the mask, stage 3 CLEANs in the grown mask and is accepted, stage 4
    is not: the growth is undone. Stage 3 stays the last applied stage, with gains solved before the growth; its
    image, CLEANed in the undone growth, is made again once in the mask written back before it is read again, with
    the stage's own threshold and data. The model, the statistics the next stage compares with and the stage record
    are the new image's; the gains and the acceptance are not touched."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    interm = aj.workdir / "intermediate"
    g, cleans, applied, rejected = _remake_setup(aj, monkeypatch, interm)
    applied(1)
    applied(2)                                            # grows after its own CLEAN (made in the first mask)
    grown = open(g.crtf_path).read()
    assert grown != CRTF
    st3 = applied(3)                                      # the first CLEAN in the grown mask
    assert cleans[-1][2] == grown and aj._sfg_remake_after_undo(st3) is None        # pending: nothing to remake
    st3["peak_tracking"] = {"peak_xy_pix": [2, 3]}
    rejected(4)
    st4 = aj._stage(4)
    st4.update(image="four.image", peak_tracking={"previous_stage": 3, "previous_xy_pix": [2, 3],
                                                "at_previous_jy_beam": .5, "peak_xy_pix": [4, 3],
                                                "peak_jy_beam": 1., "change": "switch", "reason": None})
    stats = aj._export_and_stats
    monkeypatch.setattr(aj, "_export_and_stats", lambda *a: dict(stats(*a), peak_tracking={"peak_xy_pix": [5, 3]}))
    assert open(g.crtf_path).read() == CRTF and len(cleans) == 3
    # stages made in a mask that was not undone are left alone
    assert aj._sfg_remake_after_undo(aj._stage(2)) is None and aj._sfg_remake_after_undo(None) is None
    assert aj._last_applied_stage() is st3
    rec = aj._sfg_remake_after_undo(aj._last_applied_stage())
    assert rec["event"] == "remade" and rec["stage"] == 3 and len(cleans) == 4
    assert st3["peak_tracking"]["peak_xy_pix"] == [5, 3]
    track = aj.selfcal_summary()["stages"][-1]["peak_tracking"]
    assert track == aj.justification["stages"][-1]["peak_tracking"]
    assert track["previous_xy_pix"] is track["at_previous_jy_beam"] is None
    assert track["change"] == "undetermined" and track["reason"] == "previous image remade"
    assert track["peak_xy_pix"] == [4, 3] and track["peak_jy_beam"] == 1.
    assert cleans[-1] == ("selfcal_3.ms", str(interm / "clean_sc3"), CRTF, 3e-3)   # same data and depth, the mask now
    assert rec["image_before"]["rms_jy_beam"] == pytest.approx(0.1) and rec["image_after"]["rms_jy_beam"] == pytest.approx(0.2)
    assert st3["model_image"].endswith(".model#4") and st3["mask_growth_remade"] is rec
    assert st3["status"] == "ok" and st3["data_ms"] == "selfcal_3.ms"              # gains and acceptance stay
    m3 = aj.metrics[-1]
    assert m3["iteration"] == 3 and m3["dynamic_range"] == pytest.approx(5.0)
    d = aj._derived
    assert (d["last_dr"], d["last_rms"], d["good_vis_model_reffreq_hz"]) == (pytest.approx(5.0), pytest.approx(0.2), 1e11 + 4)
    assert d["good_vis"] == "selfcal_3.ms" and d["good_vis_model_from"] == str(interm / "clean_sc3")
    mg = aj.justification["mask_growth"]
    assert mg["n_remade"] == 1 and mg["n_reverted"] == 1 and mg["stages"][-1]["event"] == "remade"
    # once only: the image is now one made in the mask written back
    assert aj._sfg_remake_after_undo(st3) is None and len(cleans) == 4
    json.dumps(aj.justification["stages"])


def test_sfg_the_selected_stage_is_remade_when_the_stage_loop_ends_before_the_growth_is_confirmed(
        vis, crtf, tmp_path, monkeypatch):
    """The stage loop ends while the growth waits for the gains of the grown model ("stages_done" undoes it): the
    selected stage's image is made again before the final MS and the final image read it, and the account of the
    best stage names the new image's value. A growth made at the last applied stage itself (its own image was made
    before the growth) leaves nothing to remake."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    interm = aj.workdir / "intermediate"
    g, cleans, applied, rejected = _remake_setup(aj, monkeypatch, interm)
    for k in (1, 2, 3):
        applied(k)
    aj._sc = {"best_iteration": len(aj.metrics) - 1}
    object.__setattr__(aj.cfg, "schedule", SelfcalSchedule(mode="data", amplitude="never"))
    aj._sfg({"event": "stages_done"})
    assert open(g.crtf_path).read() == CRTF
    aj._select_best()
    assert aj.best_metric_value == pytest.approx(10.0)
    rec = aj._sfg_remake_after_undo(aj._selected_stage())
    assert rec is not None and rec["stage"] == 3 and cleans[-1][1:3] == (str(interm / "clean_sc3"), CRTF)
    best = aj.justification["best"]
    assert best["value"] == pytest.approx(5.0) == aj.best_metric_value and best["image"] == aj.best_image
    # the growth of the last applied stage, undone at the end of the loop: that stage's image was made before it
    aj2 = _aj(vis, tmp_path / "b", mask_mode="user", user_mask=crtf, mask_growth="sfg")
    g2, cleans2, applied2, _ = _remake_setup(aj2, monkeypatch, aj2.workdir / "intermediate")
    applied2(1)
    st2 = applied2(2)
    assert open(g2.crtf_path).read() != CRTF
    aj2._sfg({"event": "stages_done"})
    assert open(g2.crtf_path).read() == CRTF and aj2._sfg_remake_after_undo(st2) is None and len(cleans2) == 2


def test_sfg_an_applied_anomaly_stage_is_remade_and_its_gains_are_recorded(vis, crtf, tmp_path, monkeypatch):
    """An anomaly stage is applied without being accepted. When its gains were solved
    with the grown model, the growth is undone and the record says that those gains stay in the data; the stage is
    the last applied one and its image, CLEANed in the undone growth, is made again. The earlier stage CLEANed in
    the same growth is not read again and is left as it is."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    interm = aj.workdir / "intermediate"
    g, cleans, applied, rejected = _remake_setup(aj, monkeypatch, interm)
    applied(1)
    applied(2)
    applied(3)
    st4 = applied(4, status="anomaly")
    assert open(g.crtf_path).read() == CRTF
    row = next(r for r in g.records if r.get("stage") == 4)
    assert row["reverted"] and row["gains_with_growth_applied"] is True
    assert aj._last_applied_stage() is st4
    rec = aj._sfg_remake_after_undo(aj._last_applied_stage())
    assert rec["stage"] == 4 and cleans[-1] == ("selfcal_4.ms", str(interm / "clean_sc4"), CRTF, 4e-3)
    assert [c[1] for c in cleans].count(str(interm / "clean_sc3")) == 1 and len(cleans) == 5
    assert st4["status"] == "anomaly" and aj._sfg_remake_after_undo(st4) is None


def test_sfg_a_clean_stop_in_the_grown_mask_keeps_the_record_of_an_anomaly_stages_gains(vis, crtf, tmp_path,
                                                                                         monkeypatch):
    """Stage 2 grows the mask and stage 3 CLEANs in it and is accepted, so stage 4 solves
    its gains with the grown model. Its CLEAN stops in the grown mask: the growth is undone and the CLEAN redone in
    the mask before. The stage then ends as "anomaly" and is applied: its row says that its gains stay, although no
    growth is pending any more. Its own image was made in the mask written back; stage 3's, when it is read again,
    is made again."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    interm = aj.workdir / "intermediate"
    g, cleans, applied, rejected = _remake_setup(aj, monkeypatch, interm)
    applied(1)
    applied(2)
    st3 = applied(3)
    grown = open(g.crtf_path).read()
    assert grown != CRTF and g.summary()["pending_stage"] == 2
    fake, stopped = aj._tclean, []

    def tclean(vis_, imagename, **kw):
        if imagename.name == "clean_sc4" and not stopped:
            stopped.append(open(g.crtf_path).read())
            raise RuntimeError(f"[AJISAI] CLEAN of {imagename} stopped after 4 major cycles: runaway")
        return fake(vis_, imagename, **kw)

    monkeypatch.setattr(aj, "_tclean", tclean)
    st4 = applied(4, status="anomaly")
    assert stopped == [grown] and cleans[-1][1:3] == (str(interm / "clean_sc4"), CRTF)
    assert open(g.crtf_path).read() == CRTF and g.summary()["pending_stage"] is None
    redo = next(r for r in g.records if r["event"] == "redo")
    assert redo["reverted_stage"] == 2 and "phase gains" in redo["reason"]
    row = next(r for r in g.records if r.get("stage") == 4)
    assert row["gains_with_growth_applied"] is True and row["reverted"] is False
    assert "stay in the data" in row["reason"]
    rows = aj.justification["mask_growth"]["stages"]
    assert [r.get("gains_with_growth_applied") for r in rows if r.get("stage") == 4] == [True]
    assert aj._last_applied_stage() is st4 and aj._sfg_remake_after_undo(st4) is None
    n = len(cleans)
    assert aj._sfg_remake_after_undo(st3)["stage"] == 3 and len(cleans) == n + 1 and cleans[-1][2] == CRTF


def test_sfg_off_never_remakes(vis, crtf, tmp_path, monkeypatch):
    """mask_growth="off": no grower, nothing remembered, nothing remade."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf)
    interm = aj.workdir / "intermediate"
    monkeypatch.setattr(aj, "_tclean", lambda v, b, **kw: 1)
    monkeypatch.setattr(aj, "_predict_model", lambda v, b, n: {"model_image": "m"})
    monkeypatch.setattr(aj, "_export_and_stats", lambda b, n, f: {"peak_jy_beam": 1.0})
    monkeypatch.setattr(aj, "_refuse_runaway_image", lambda b, st: None)
    aj._stage_clean("v.ms", interm / "clean_sc1", interm / "f.fits", 1e-3, {})
    stage = {"stage": 1, "status": "ok", "data_ms": "v.ms", "image_base": str(interm / "clean_sc1")}
    assert aj._sfg_mask_of == {} and aj._sfg_remake_after_undo(stage) is None and aj._sfg is None


def test_sfg_the_final_image_reads_the_current_copy(vis, crtf, tmp_path):
    """With SFG the selected stage's mask image is not copied for the final image's restart: its first tclean makes
    the mask from the current CRTF copy. Without SFG the mask is copied as before."""
    for growth, copied_mask in (("off", True), ("sfg", False)):
        aj = _aj(vis, tmp_path / growth, mask_mode="user", user_mask=crtf, mask_growth=growth)
        interm = aj.workdir / "intermediate"
        src = interm / "clean_sc1"
        for product in ("image", "model", "residual", "psf", "mask"):
            (interm / f"clean_sc1.{product}").mkdir()
        aj.metrics = [{"iteration": 1}]
        aj.stages = [{"stage": 1, "image_base": str(src), "nterms": 1}]
        aj.justification["best"] = {"iteration": 0}
        rec = aj._start_final_from_selected_stage(interm / "final_clean")
        assert rec["restarted"]
        assert ("final_clean.mask" in rec["copied"]) is copied_mask
        assert (interm / "final_clean.mask").is_dir() is copied_mask
        assert ("mask" in rec) is (not copied_mask)


def test_sfg_search_needs_sfg_and_factors(vis, crtf, tmp_path):
    """mask_growth_search is refused without mask_growth="sfg" or with factors that are
    not integers >= 1; with SFG it reaches the grower with the folder of the run's noise images."""
    for imaging, match in ((dict(mask_mode="user", user_mask=crtf, mask_growth_search=(3, 9)), "needs mask_growth"),
                           (dict(mask_mode="user", user_mask=crtf, mask_growth="sfg", mask_growth_search=(0,)), ">= 1")):
        with pytest.raises(ValueError, match=match):
            AJISAI(AJISAIConfig(vis=vis, imaging=ImagingConfig(**imaging)))._validate_inputs()
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg", mask_growth_search=(3, 9))
    aj._validate_inputs()
    aj._build_usemask_kwargs()
    assert aj._sfg.search_factors == (3, 9) and aj._sfg.reference_dir == str(aj.workdir / "intermediate")
    assert aj.justification["mask_growth"]["search_factors"] == [3, 9]
    assert ImagingConfig().mask_growth_search == ()


def test_sfg_search_detached_at_level_needs_the_search(vis, crtf, tmp_path):
    """mask_growth_search_detached_at_level is a rule of the
    stage search: refused without its factors or when not a bool; with them it reaches the grower and the record."""
    for imaging, match in ((dict(mask_mode="user", user_mask=crtf, mask_growth="sfg",
                                 mask_growth_search_detached_at_level=True), "needs mask_growth_search"),
                           (dict(mask_mode="user", user_mask=crtf, mask_growth="sfg", mask_growth_search=(3,),
                                 mask_growth_search_detached_at_level="yes"), "True or False")):
        with pytest.raises(ValueError, match=match):
            AJISAI(AJISAIConfig(vis=vis, imaging=ImagingConfig(**imaging)))._validate_inputs()
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg", mask_growth_search=(3,),
             mask_growth_search_detached_at_level=True)
    aj._validate_inputs()
    aj._build_usemask_kwargs()
    assert aj._sfg.search_detached_at_level is True
    assert aj.justification["mask_growth"]["search_detached_at_level"] is True
    assert ImagingConfig().mask_growth_search_detached_at_level is False



def test_sfg_with_two_confirmed_growths_each_stopped_stage_clean_undoes_the_newest(vis, crtf, tmp_path, monkeypatch):
    """Two growths are confirmed before the CLEAN of stage 7 stops:
    the second growth is undone and the CLEAN redone in the mask that holds the first. The CLEAN of stage 8 stops:
    the first growth is undone and the CLEAN redone in the mask before any growth. With no growth left in the mask
    a stopped CLEAN stands."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    g = aj._sfg_grower()
    fake = _FakeReader(quiet={5, 6, 7, 8, 9})

    def read_stage(stage, ev):
        out = fake.read_stage(stage, ev)
        if stage in (3, 4):                                  # a second extension, on the other side of the mask
            out["residual"] = _noise(seed=stage) + 12 * NOISE * _blob(64, 52, 3.0)
        return out

    g.read_stage, g.region_crtf = read_stage, fake.region_crtf
    interm = aj.workdir / "intermediate"

    def accept(k):
        aj._add_stage({"stage": k, "label": f"phase_{k}", "status": "ok", "image_base": str(interm / f"clean_sc{k}")})
        return open(g.crtf_path).read()

    texts = {k: accept(k) for k in (1, 2, 3, 4, 5, 6)}
    assert [(r["stage"], r.get("confirmed_by")) for r in g.records if r.get("action") == "grown"] == [(2, 4), (4, 6)]
    one, both = texts[2], texts[6]
    assert len({CRTF, one, both}) == 3
    monkeypatch.setattr(aj, "_predict_model", lambda v, b, n: "model")
    monkeypatch.setattr(aj, "_export_and_stats", lambda b, n, f: {"peak": 1.0})
    monkeypatch.setattr(aj, "_refuse_runaway_image", lambda b, st: None)

    def clean(k):
        """The stage CLEAN of stage k, whose first tclean stops; the masks its tclean calls read."""
        read = []

        def tclean(vis_, imagename, **kw):
            read.append(open(g.crtf_path).read())
            if len(read) == 1:
                raise RuntimeError(f"[AJISAI] CLEAN of {imagename} stopped after 4 major cycles: runaway")
            return 1

        monkeypatch.setattr(aj, "_tclean", tclean)
        aj._stage_clean("v.ms", interm / f"clean_sc{k}", interm / "f.fits", 1e-3, {})
        return read

    assert clean(7) == [both, one]                           # redone without the second growth only
    assert accept(7) == one
    assert clean(8) == [one, CRTF]                           # redone without the first growth as well
    assert accept(8) == CRTF
    with pytest.raises(RuntimeError, match="stopped"):       # no growth left in the mask
        clean(9)
    redo = [c for c in aj.justification["checks"] if c["kind"] == "sfg_redo"]
    assert [c["image_base"] for c in redo] == [str(interm / "clean_sc7"), str(interm / "clean_sc8")]
    assert [r["reverted_stage"] for r in g.records if r["event"] == "redo"] == [4, 2]
    mg = aj.justification["mask_growth"]
    assert (mg["n_grown"], mg["n_reverted"], mg["n_confirmed"], mg["added_beams_kept"]) == (2, 2, 2, 0.0)
    # the image of stage 7 was CLEANed in the mask that held the first growth, undone since: it is made again before
    # it is read, as the image of stage 6, CLEANed in the mask with both
    assert g.undone(aj._sfg_mask_of[str(interm / "clean_sc7")]) and g.undone(both)
    assert not g.undone(aj._sfg_mask_of[str(interm / "clean_sc8")])


def test_sfg_a_clean_that_stops_after_a_confirmed_growth_is_redone_and_the_run_goes_on(vis, crtf, tmp_path, monkeypatch):
    """Exercise the stage path after an accepted stage confirms a growth. If the next CLEAN stops, undo the growth,
    remove the stopped CLEAN's products and retry once with the previous mask. Later stages continue with further
    growth disabled and the reason recorded."""
    aj = _aj(vis, tmp_path, mask_mode="user", user_mask=crtf, mask_growth="sfg")
    g = aj._sfg_grower()
    fake = _FakeReader(quiet={4, 5, 6})
    g.read_stage, g.region_crtf = fake.read_stage, fake.region_crtf
    interm = aj.workdir / "intermediate"
    for k in (1, 2, 3, 4):
        aj._add_stage({"stage": k, "label": f"phase_{k}", "status": "ok", "image_base": str(interm / f"clean_sc{k}")})
    grown = open(g.crtf_path).read()
    assert grown != CRTF
    confirmed = [r for r in g.records if r.get("confirmed_by")]
    assert confirmed and confirmed[0]["action"] == "grown"            # the growth was confirmed by a later stage
    base = interm / "clean_sc5"
    calls, masks_read, products_before = [], [], []

    def tclean(vis_, imagename, **kw):
        calls.append(imagename)
        masks_read.append(open(g.crtf_path).read())
        products_before.append((interm / "clean_sc5.image").exists())
        (interm / "clean_sc5.image").mkdir(exist_ok=True)
        if len(calls) == 1:
            raise RuntimeError(f"[AJISAI] CLEAN of {imagename} stopped after 4 major cycles: runaway")
        return 1

    monkeypatch.setattr(aj, "_tclean", tclean)
    monkeypatch.setattr(aj, "_predict_model", lambda v, b, n: "model")
    monkeypatch.setattr(aj, "_export_and_stats", lambda b, n, f: {"peak": 1.0})
    monkeypatch.setattr(aj, "_refuse_runaway_image", lambda b, st: None)
    n, model, stats = aj._stage_clean("v.ms", base, interm / "f.fits", 1e-3, {})
    assert (n, model, stats) == (1, "model", {"peak": 1.0}) and len(calls) == 2
    assert masks_read == [grown, CRTF] and open(g.crtf_path).read() == CRTF
    assert products_before == [False, False]          # the stopped CLEAN's products were removed before the redo
    redo = [c for c in aj.justification["checks"] if c["kind"] == "sfg_redo"]
    assert len(redo) == 1 and "redone in the mask before the growth" in redo[0]["reason"]
    mg = aj.justification["mask_growth"]
    assert mg["n_reverted"] >= 1 and "redone" in mg["stopped"]
    # the run goes on: the next stages are recorded and nothing grows again
    for k in (5, 6):
        st = {"stage": k, "label": f"phase_{k}", "status": "ok", "image_base": str(interm / f"clean_sc{k}")}
        aj._add_stage(st)
        assert st["mask_growth"]["action"] != "grown"
    assert open(g.crtf_path).read() == CRTF
    aj._sfg({"event": "end", "ok": True, "error": None})
    assert open(g.crtf_path).read() == CRTF
