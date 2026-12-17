"""A CLEAN that runs away is stopped whatever tclean's stop code (no CASA: tclean and its
log are faked).

In a simulated observation of a disc with a distant companion, the first self-calibration CLEAN ran to
100000 iterations in 69 major cycles (mosaic gridder, mtmfs, CASA 6.7.4.8). Its peak grew from 0.257 to
2.59e20 Jy/beam. The final CLEAN continued for 67 tclean calls, each exhausting its iterations. The model
did not oscillate in sign, and tclean returned no divergence stop code.

The runaway check compares the residual with 10 times the larger of the dirty image's peak and the CLEAN's
first start peak. The final-image test can record a runaway without delivering the affected image, and the
record identifies where the measured residual came from.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from ajisai import ImagingConfig, core
from ajisai import convergence as C
from tests.test_selfcal_bookkeeping import _pipeline

DIRTY_PEAK = 0.25740155577659607            # derived.dirty_image.peak_jy_beam of the evidence
SIGMA_TH = 0.00022557533520739526           # derived.sigma_th of the evidence
STALL_RAISED = ("[AJISAI] CLEAN of ", " stopped after ", " major cycles ")     # what ASEBI reads as CleanStalled


def _is_stall_message(text: str) -> bool:
    i = text.find(STALL_RAISED[0])
    j = text.find(STALL_RAISED[1], i + 1) if i >= 0 else -1
    return j > i >= 0 and text.find(STALL_RAISED[2], j) > j


class _FakeTclean:
    """casatasks with a tclean that writes one minor-cycle summary per call to the CASA log and returns CASA's
    record. ``cycle(n, niter)`` gives (iterations done, model flux after, start peak, end peak, stopcode) of call
    ``n`` (from 0)."""

    def __init__(self, logpath, cycle):
        self.logpath, self.cycle, self.calls, self.model, self.iters = str(logpath), cycle, [], 0.0, 0

    def tclean(self, **kw):
        n = len(self.calls)
        self.calls.append(kw)
        done, model, p0, p1, stopcode = self.cycle(n, int(kw["niter"]))
        with open(self.logpath, "a") as fh:
            fh.write(f"2000-01-01 00:13:40\tINFO\tSDAlgorithmBase::deconvolve \t[{kw['imagename']}] "
                     f"iters={self.iters}->{self.iters + done} [{done}], model={self.model:g}->{model:g}, "
                     f"peakres={p0:g}->{p1:g}, Reached cyclethreshold.\n")
        self.model, self.iters = model, self.iters + done
        return {"iterdone": done, "stopcode": stopcode}


def _watched(tmp_path, monkeypatch, cycle, dirty_peak=DIRTY_PEAK, nterms=1):
    aj, _tasks, _events, vis = _pipeline(tmp_path, monkeypatch, imaging=ImagingConfig(niter=100000, nterms=nterms))
    aj._derived["sigma_th"] = SIGMA_TH
    if dirty_peak is not None:
        aj._derived["dirty_peak"] = dirty_peak
    log = tmp_path / "casa.log"
    log.write_text("")
    fake = _FakeTclean(log, cycle)
    monkeypatch.setattr(core, "casatasks", fake)
    monkeypatch.setattr(core, "_casa_log_path", lambda: str(log))

    def no_mask(path):                                      # no .mask image: the noise floor of one beam
        raise RuntimeError("no such image")
    monkeypatch.setattr(core, "_read_image_plane", no_mask)
    return aj, fake, vis, str(tmp_path / "out" / "intermediate" / "clean_iter0")


def _run_away(n, niter):
    """Every call one major cycle that uses all its iterations (stopcode 1). The residual falls for 8 cycles to
    12 mJy, then grows 2.4 times per cycle (to 1.3e20 Jy/beam at call 67); the model flux follows it downwards
    without a change of sign of its step."""
    p0 = DIRTY_PEAK * 0.68 ** n if n < 8 else DIRTY_PEAK * 0.68 ** 8 * 2.4 ** (n - 8)
    model = 0.25 + 0.01 * n if n < 8 else -4.0 * p0
    return niter, model, p0, p0 / 2.4, 1


# ---------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------
def test_residual_runaway_reads_the_start_peaks_against_the_reference_peak():
    cyc = [{"iters": 1500 * (i + 1), "iters_done": 1500, "model_before": 0.0, "model_after": m,
            "peak_before": p, "peak_after": p / 2} for i, (p, m) in enumerate(
                [(0.257, 0.2), (0.11, 0.3), (0.9, 0.1), (40.0, -30.0), (1.9e3, -8.0e3), (2.59e20, -1.06e21)])]
    assert C.residual_runaway(cyc[:3], DIRTY_PEAK) is None          # 0.9 Jy/beam is 3.5x the dirty peak
    d = C.residual_runaway(cyc, DIRTY_PEAK, stopcode=1)
    assert d["kind"] == "residual_runaway" and d["cycle"] == 4 and d["cycles"] == 6 and d["stopcode"] == 1
    assert d["start_peak_jy"] == 40.0 and d["minor_cycle_model_flux_jy"] == -1.06e21
    assert d["factor"] == C.RUNAWAY_PEAK_FACTOR == 10.0
    assert d["ref_peak_jy"] == DIRTY_PEAK and d["ref_from"] == "dirty_peak" and d["first_start_peak_jy"] is None
    assert "40 Jy/beam" in d["reason"] and "10x the reference peak (0.257 Jy/beam, the dirty image's peak)" \
        in d["reason"] and "stop code 1" in d["reason"] and "minor cycle's total model flux" in d["reason"]
    # the CLEAN's first start peak is the reference when it is larger, and without a dirty peak
    d = C.residual_runaway(cyc, 0.1, first_start_peak_jy=5.0)
    assert d["cycle"] == 5 and d["ref_peak_jy"] == 5.0 and d["ref_from"] == "first_start_peak"
    assert "the CLEAN's first start peak" in d["reason"]
    d = C.residual_runaway(cyc, None, first_start_peak_jy=0.257)
    assert d["cycle"] == 4 and d["ref_from"] == "first_start_peak" and d["dirty_peak_jy"] is None
    # a start peak that is not a number is a runaway too; without any reference nothing finite is judged
    bad = [dict(cyc[0], peak_before=float("inf"))]
    assert C.residual_runaway(bad, DIRTY_PEAK)["cycle"] == 1
    for ref in (None, 0.0, float("nan"), "x"):
        assert C.residual_runaway(cyc, ref) is None
        assert C.residual_runaway(cyc, ref, first_start_peak_jy=ref) is None
    assert C.IMAGE_RUNAWAY_FACTOR == 1000.0 and C.IMAGE_RUNAWAY_RMS_FACTOR == 1.0e6


def test_runaway_reference_is_the_larger_known_peak():
    assert C.runaway_reference(0.257, None) == {"ref_peak_jy": 0.257, "ref_from": "dirty_peak"}
    assert C.runaway_reference(0.257, 0.3) == {"ref_peak_jy": 0.3, "ref_from": "first_start_peak"}
    assert C.runaway_reference(-0.257, 0.2) == {"ref_peak_jy": 0.257, "ref_from": "dirty_peak"}
    assert C.runaway_reference(None, float("inf")) == {"ref_peak_jy": None, "ref_from": None}
    assert C.runaway_reference(float("nan"), 0.0) == {"ref_peak_jy": None, "ref_from": None}


# ---------------------------------------------------------------------------
# the watch: the loop CLEAN raises, the final CLEAN records
# ---------------------------------------------------------------------------
#: the first call of the evidence-like sequence whose start peak is above 10 x the dirty peak (index from 0)
FIRST_ABOVE = next(n for n in range(67) if _run_away(n, 1500)[2] > C.RUNAWAY_PEAK_FACTOR * DIRTY_PEAK)


def test_the_evidence_sequence_is_stopped_with_and_without_a_dirty_peak(tmp_path, monkeypatch):
    """Every call exhausts its iterations while the residual grows. Without a dirty peak, the first start peak
    is the reference, so the CLEAN stops at the same call as it does with the dirty peak."""
    assert FIRST_ABOVE == 15
    for dirty_peak in (DIRTY_PEAK, None):
        sub = tmp_path / str(dirty_peak)
        sub.mkdir()
        aj, fake, vis, base = _watched(sub, monkeypatch, _run_away, dirty_peak=dirty_peak)
        with pytest.warns(UserWarning, match="residual_runaway"):
            aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False, on_stall="stop")
        assert len(fake.calls) == FIRST_ABOVE + 1
        stall = aj._last_stall                  # the first start peak is the dirty peak as the fake log prints it
        assert stall["ref_peak_jy"] == pytest.approx(DIRTY_PEAK, rel=1e-5)
        assert stall["first_start_peak_jy"] == pytest.approx(DIRTY_PEAK, rel=1e-5)
        assert stall["dirty_peak_jy"] == dirty_peak and (dirty_peak or stall["ref_from"] == "first_start_peak")
        watch = aj.justification["checks"][-1]
        assert watch["kind"] == "clean_watch" and watch["ok"] is False and watch["first_start_from_data"] is True


def test_the_first_start_peak_is_a_reference_only_for_a_clean_of_the_data(tmp_path, monkeypatch):
    """A CLEAN that continues another one (calcres=False: the final image) or starts from a model starts from a
    residual, not from the data's peak: its first start peak is not a reference. One that starts at 50 times the
    dirty peak (the continuation of a runaway) is stopped at its first call on the dirty peak; a CLEAN of the data
    that starts there is its own reference (500 times the dirty peak is not reached in 67 calls)."""
    def high(n, niter):
        return niter, -1e3, 50 * DIRTY_PEAK * 1.01 ** n, 40 * DIRTY_PEAK, 1
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, high)
    with pytest.warns(UserWarning, match="residual_runaway"):
        aj._tclean(vis, base, niter=100000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop",
                   calcpsf=False, calcres=False)
    assert len(fake.calls) == 1 and aj._last_stall["ref_from"] == "dirty_peak"
    assert aj._last_stall["first_start_peak_jy"] is None
    assert aj.justification["checks"][-1]["first_start_from_data"] is False
    for extra in ({}, {"startmodel": ["m.model.tt0", "m.model.tt1"]}):
        sub = tmp_path / str(len(extra))
        sub.mkdir()
        aj, fake, vis, base = _watched(sub, monkeypatch, high)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            aj._tclean(vis, base, niter=100000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop", **extra)
        assert [("residual_runaway" in str(w.message)) for w in caught] == ([True] if extra else [])
        if extra:                                       # from a model: the dirty peak is the reference
            assert len(fake.calls) == 1 and aj._last_stall["ref_from"] == "dirty_peak"
        else:
            assert len(fake.calls) == 67 and aj._last_stall is None
            assert aj.justification["checks"][-1]["ok"] is True


def test_a_runaway_loop_clean_raises_the_stall_error_on_the_iteration_limit(tmp_path, monkeypatch):
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, _run_away)
    with pytest.raises(RuntimeError) as err:
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    msg = str(err.value)
    assert _is_stall_message(msg) and "residual_runaway" in msg and "stop code 1" in msg
    # stopped at the first cycle that starts above 10 x 0.257 Jy/beam: call 16 of the 67 it would have run (call 21
    # with the higher threshold of 1000)
    assert len(fake.calls) == FIRST_ABOVE + 1 == 16
    stall = aj._last_stall
    assert stall["kind"] == "residual_runaway" and stall["cycles"] == 16 and stall["iterations"] == 16 * 1500
    assert stall["start_peak_jy"] == pytest.approx(_run_away(FIRST_ABOVE, 1500)[2], rel=1e-5)
    assert stall["model_flux_on_disk_jy"] is None                  # the model images could not be read here
    kinds = [c["kind"] for c in aj.justification["checks"]]
    assert "clean_stall" in kinds and "clean_watch" not in kinds     # as for the two older signs


def test_a_runaway_final_clean_is_stopped_and_recorded(tmp_path, monkeypatch):
    """``on_stall='stop'`` (the final image): no error; the diagnosis is in ``_last_stall``,
    which ``_make_final_image`` writes to ``final_image.stall``; the record says what was read."""
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, _run_away)
    with pytest.warns(UserWarning, match="residual_runaway"):
        aj._tclean(vis, base, niter=100000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop")
    assert len(fake.calls) == 16 and aj._last_stall["kind"] == "residual_runaway"
    watch = aj.justification["checks"][-1]
    assert watch["kind"] == "clean_watch" and watch["ok"] is False and "run away" in watch["problems"][0]
    assert watch["stopcode"] == 1 and watch["tclean_calls"] == 16
    # no residual line in this fake log and no residual image: the final peak was not read, and the record says so
    assert watch["final_peak_jy"] is None and watch["final_peak_read"] is False and watch["final_peak_source"] is None
    assert watch["final_peak_over_dirty_peak"] is None and watch["final_peak_over_first_start_peak"] is None
    assert watch["dirty_peak_jy"] == DIRTY_PEAK and watch["first_start_peak_jy"] == pytest.approx(DIRTY_PEAK, rel=1e-5)


def test_the_model_on_disk_is_read_when_the_watch_stops_a_runaway(tmp_path, monkeypatch):
    """The minor-cycle summary's model flux is the minor cycle's own figure (in mtmfs not the model on disk): the
    model images are summed when the watch stops a runaway."""
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, _run_away, nterms=2)
    planes = {core._image_name(base, 2, "model", 0): np.full((4, 4), -1.5),
              core._image_name(base, 2, "model", 1): np.full((4, 4), 22.0)}

    def read(path, no_data_nan=False):
        if str(path) in planes:
            return planes[str(path)]
        raise RuntimeError("no such image")
    monkeypatch.setattr(core, "_read_image_plane", read)
    with pytest.warns(UserWarning, match="the model images on disk sum to -24 Jy .Taylor term 0."):
        aj._tclean(vis, base, niter=100000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop")
    assert aj._last_stall["model_flux_on_disk_jy"] == [-24.0, 352.0]
    assert aj._last_stall["minor_cycle_model_flux_jy"] == pytest.approx(-4.0 * _run_away(15, 1500)[2], rel=1e-5)


def test_a_stall_record_has_the_number_of_its_clean(tmp_path, monkeypatch):
    """Each ``clean_stall`` records ``attempt``, the CLEAN number for that image name.
    Count once per CLEAN regardless of how many tclean calls it takes, with a new number for a repeat under
    the name, none for a call that does not iterate or that continues a CLEAN (``calcres=False``), and a count of
    its own per name."""
    now = {"cycle": _converging, "first": 0}

    def cycle(n, niter):
        return now["cycle"](n - now["first"], niter)
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, cycle)
    stats = {"peak_jy_beam": 2.6e20, "rms_jy_beam": float("inf")}
    with pytest.raises(RuntimeError):                               # an image of a name that had no CLEAN
        aj._refuse_runaway_image(base, stats)
    assert aj.justification["checks"][-1]["kind"] == "clean_stall" and aj.justification["checks"][-1]["attempt"] is None
    aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)             # CLEAN 1: 15 tclean calls
    assert len(fake.calls) == 15 and aj._clean_attempt(base) == 1
    now.update(cycle=lambda n, niter: (0, 0.30, 1e-3, 1e-3, 0), first=len(fake.calls))
    aj._tclean(vis, base, niter=0, threshold_jy=0.0, check=False, dirty=True)               # no iteration: no CLEAN
    now.update(cycle=lambda n, niter: (10, 0.30, 1e-3, 5e-4, 2), first=len(fake.calls))
    aj._tclean(vis, base, niter=100000, threshold_jy=SIGMA_TH, check=False, on_stall="stop", calcpsf=False,
               calcres=False)                                       # continues CLEAN 1 (a deeper step)
    assert aj._clean_attempt(base) == 1
    assert not any(c["kind"] == "clean_stall" and c["attempt"] for c in aj.justification["checks"])
    now.update(cycle=_run_away, first=len(fake.calls))
    with pytest.raises(RuntimeError, match="residual_runaway"):     # CLEAN 2 of the name: stopped after 16 calls
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    stall = aj.justification["checks"][-1]
    assert stall["kind"] == "clean_stall" and stall["image_base"] == base and stall["attempt"] == 2
    assert stall["stall"]["iterations"] == 16 * 1500
    with pytest.raises(RuntimeError, match="image_runaway"):        # the image test names the newest CLEAN
        aj._refuse_runaway_image(base, stats)
    assert aj.justification["checks"][-1]["kind"] == "clean_stall" and aj.justification["checks"][-1]["attempt"] == 2
    other = base.replace("clean_iter0", "clean_sc1")
    now.update(first=len(fake.calls))
    with pytest.raises(RuntimeError, match="residual_runaway"):
        aj._tclean(vis, other, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    assert aj.justification["checks"][-1]["image_base"] == other and aj.justification["checks"][-1]["attempt"] == 1
    assert aj._clean_attempt(base) == 2


def test_a_clean_that_is_not_watched_is_numbered_too(tmp_path, monkeypatch):
    """``stall_check=False``: one tclean call per CLEAN, counted as one; the image test's record has its number."""
    aj, tasks, _events, vis = _pipeline(tmp_path, monkeypatch, imaging=ImagingConfig(stall_check=False))
    aj._derived["dirty_peak"] = DIRTY_PEAK
    base = str(tmp_path / "out" / "intermediate" / "clean_sc1")
    for _ in range(3):
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    with pytest.raises(RuntimeError, match="image_runaway"):
        aj._refuse_runaway_image(base, {"peak_jy_beam": 2.6e20, "rms_jy_beam": float("inf")})
    assert aj.justification["checks"][-1]["attempt"] == 3


# ---------------------------------------------------------------------------
# what must not be stopped
# ---------------------------------------------------------------------------
def _converging(n, niter):
    """The residual falls by 0.68 per major cycle; call 14 reaches the threshold before its iterations end."""
    p0 = DIRTY_PEAK * 0.68 ** n
    if n == 14:
        return 310, 0.30, p0, 3 * SIGMA_TH, 2
    return niter, 0.30 * (1 - 0.68 ** (n + 1)), p0, p0 * 0.68, 1


def _long(n, niter):
    """A CLEAN that uses every iteration (stopcode 1 in all 67 calls) without running away: the residual falls
    to 0.75 mJy, rises to 2.3 times that (the recovering mixed-array CLEAN of tests/test_convergence.py), and
    creeps down above the threshold; the model flux creeps up."""
    lead = [0.199, 0.080, 0.031, 0.0121, 0.00452, 0.00174, 0.00075, 0.00123, 0.00142, 0.00150, 0.00173, 0.00148]
    p0 = lead[n] if n < len(lead) else 0.00148 * 0.995 ** (n - len(lead))
    return niter, 0.20 + 0.0005 * n, p0, p0 / 2.5, 1


@pytest.mark.parametrize("cycle, n_calls, iterations, stopcode",
                         [(_converging, 15, 14 * 1500 + 310, 2), (_long, 67, 100000, 1)])
def test_converging_and_long_cleans_run_as_before(tmp_path, monkeypatch, cycle, n_calls, iterations, stopcode):
    runs = []
    for k, dirty_peak in enumerate((DIRTY_PEAK, None)):              # None: the first start peak is the reference
        sub = tmp_path / str(k)
        sub.mkdir()
        aj, fake, vis, base = _watched(sub, monkeypatch, cycle, dirty_peak=dirty_peak)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
        watch = aj.justification["checks"][-1]
        assert aj._last_stall is None and watch == {
            "kind": "clean_watch", "image_base": base, "ok": True, "major_cycles": n_calls, "iterations": iterations,
            "problems": [], "tclean_calls": n_calls, "stopcode": stopcode, "final_peak_jy": None,
            "final_peak_read": False, "final_peak_source": None, "dirty_peak_jy": dirty_peak,
            "first_start_peak_jy": float(f"{cycle(0, 1500)[2]:g}"), "first_start_from_data": True,
            "final_peak_over_dirty_peak": None, "final_peak_over_first_start_peak": None}
        runs.append([{a: b for a, b in c.items() if a not in ("vis", "imagename")} for c in fake.calls])
    assert len(runs[0]) == n_calls and runs[0] == runs[1]           # the same tclean calls with and without


# ---------------------------------------------------------------------------
# the image of a loop CLEAN the watch did not judge
# ---------------------------------------------------------------------------
def test_the_first_image_with_an_infinite_rms_is_refused(tmp_path, monkeypatch):
    """Iteration 0 of the evidence: peak 2.59e20 Jy/beam, rms inf, recorded with status "ok". The initial CLEAN
    now ends with the stall error before the image becomes stage 0."""
    aj, _tasks, _events, _vis = _pipeline(tmp_path, monkeypatch, imaging=ImagingConfig(niter=100000))
    aj._derived["dirty_peak"] = DIRTY_PEAK
    base = str(tmp_path / "out" / "intermediate" / "clean_iter0")
    aj.justification.setdefault("checks", []).append(
        {"kind": "clean_watch", "image_base": base, "ok": True, "major_cycles": 69, "iterations": 100000,
         "problems": []})
    stats = {"peak_jy_beam": 2.5930840008222677e+20, "rms_jy_beam": float("inf"), "snr": 0.0, "dynamic_range": 0.0,
             "bmaj_arcsec": 1.22694838047036, "bmin_arcsec": 0.81715881824496}
    monkeypatch.setattr(aj, "_tclean", lambda *a, **k: 2)
    monkeypatch.setattr(aj, "_check_clean_model", lambda *a, **k: None)
    monkeypatch.setattr(aj, "_build_usemask_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(aj, "_start_model_kwargs", lambda: {})
    monkeypatch.setattr(aj, "_export_and_stats", lambda *a, **k: dict(stats))
    with pytest.raises(RuntimeError) as err:
        aj._make_initial_clean()
    msg = str(err.value)
    assert _is_stall_message(msg) and "stopped after 69 major cycles (100000 iterations): image_runaway" in msg
    assert "rms inf" in msg and "2.59e+20" in msg and "more than 1000x the dirty image's" in msg
    assert aj.metrics == [] and aj.justification["checks"][-1]["kind"] == "clean_stall"
    # the same without a dirty peak (an infinite rms needs no reference), and a finite absurd peak with one
    aj._derived.pop("dirty_peak")
    with pytest.raises(RuntimeError, match="image_runaway"):
        aj._refuse_runaway_image(base, stats)
    aj._derived["dirty_peak"] = DIRTY_PEAK
    with pytest.raises(RuntimeError, match="image_runaway"):
        aj._refuse_runaway_image(base, dict(stats, peak_jy_beam=-3.0e3, rms_jy_beam=1e-3))
    # a finite rms of 1e6 times the dirty image's is an infinite one: the dirty rms of the pipeline
    # fixture is 2e-5 Jy/beam
    with pytest.raises(RuntimeError, match=r"its rms 40 Jy/beam is more than 1e\+06x the dirty image's"):
        aj._refuse_runaway_image(base, dict(stats, peak_jy_beam=0.3, rms_jy_beam=40.0))


def test_the_refusal_of_a_clean_that_was_not_watched_says_so(tmp_path, monkeypatch):
    """With stall_check=False there is no clean_watch record: the error said "0 major cycles (0 iterations)". It
    says that the CLEAN was not watched, in the words ASEBI reads as CleanStalled; a CLEAN whose log could not be
    read says how much was read."""
    aj, _tasks, _events, _vis = _pipeline(tmp_path, monkeypatch, imaging=ImagingConfig(stall_check=False))
    aj._derived["dirty_peak"] = DIRTY_PEAK
    base = str(tmp_path / "out" / "intermediate" / "clean_sc1")
    stats = {"peak_jy_beam": 2.6e20, "rms_jy_beam": float("inf")}
    with pytest.raises(RuntimeError) as err:
        aj._refuse_runaway_image(base, stats)
    msg = str(err.value)
    assert _is_stall_message(msg) and "0 major cycles" not in msg
    assert "stopped after an unknown number of major cycles (the CLEAN was not watched)" in msg
    assert "ImagingConfig.stall_check is False" in msg
    stall = aj.justification["checks"][-1]["stall"]
    assert stall["watched"] is False and stall["cycles"] is None and stall["iterations"] is None
    aj.justification["checks"].append({"kind": "clean_watch", "image_base": base, "ok": None, "judged": False,
                                       "major_cycles": 0, "iterations": 21310, "tclean_calls": 15,
                                       "calls_not_read": 15})
    with pytest.raises(RuntimeError) as err:
        aj._refuse_runaway_image(base, stats)
    msg = str(err.value)
    assert _is_stall_message(msg) and "could not read the minor cycles of 15 of its 15 tclean call(s)" in msg


def test_images_of_a_run_that_converges_are_not_refused(tmp_path, monkeypatch):
    aj, _tasks, _events, _vis = _pipeline(tmp_path, monkeypatch)
    base = str(tmp_path / "out" / "intermediate" / "clean_sc1")
    arm_a = [(0.2614024579524994, 0.0022620502493121203), (0.2849864959716797, 0.0006336960220386184),
             (0.2986276149749756, 0.00024477412082668266)]         # stages 0, 1 and 5 of the evidence's arm A
    for dirty_peak, dirty_rms in ((DIRTY_PEAK, 0.0043942907358649206), (None, None)):   # the evidence's dirty image
        aj._derived.update(dirty_peak=dirty_peak, dirty_rms=dirty_rms)
        for peak, rms in arm_a + [(100 * DIRTY_PEAK, 0.01),        # 100 x the dirty peak: below the factor
                                  (0.26, 1e3 * 0.0044),             # 1000 x the dirty rms: below 1e6
                                  (0.26, float("nan")), (0.26, None), (float("nan"), 0.002)]:   # not measured
            aj._refuse_runaway_image(base, {"peak_jy_beam": peak, "rms_jy_beam": rms})
    assert not any(c.get("kind") == "clean_stall" for c in aj.justification.get("checks", []))


# ---------------------------------------------------------------------------
# the watch's bookkeeping: values that are not finite, the residual after the last major cycle, a log that
# could not be read
# ---------------------------------------------------------------------------
#: lines of the evidence's CASA log (the first tclean call of the first CLEAN; image name shortened, the second
#: of its three major cycles left out)
_INIT = "2000-01-01 00:13:40\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual "
_DECONV = "2000-01-01 00:13:41\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] "
LOG_CALL_1 = [
    _INIT + "within mask : 0, over full image : 0.257402",
    _INIT + "within mask : 0.257402, over full image : 0.257402",
    _DECONV + "iters=0->18 [18], model=0->0.276539, peakres=0.257402->0.0438863, Reached cyclethreshold.",
    _INIT + "within mask : 0.00832034, over full image : 0.0165914",
    _DECONV + "iters=0->1397 [1397], model=0.38387->0.423617, peakres=0.00832034->0.00203172, Reached cycleniter.",
    _INIT + "within mask : 0.0101248, over full image : 0.0144221",
    "2000-01-01 00:14:50\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit"]


#: The first six tclean calls of the first CLEAN of the evidence's CASA log (casa_prodBG.log of the runaway case,
#: CASA 6.7.4.8; the lines the watch reads, the image path shortened to /w)
EVIDENCE_LOG = [
    '2000-01-01 00:13:32\tINFO\ttclean::::casa\t##### Begin Task: tclean             #####',
    '2000-01-01 00:13:59\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0, over full image : 0.257402',
    '2000-01-01 00:13:59\tINFO\tSynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.257402, over full image : 0.257402',
    '2000-01-01 00:14:00\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 0.276539  [1]: -0.0662878',
    '2000-01-01 00:14:00\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->18 [18], model=0->0.276539, peakres=0.257402->0.0438863, Reached cyclethreshold.',
    '2000-01-01 00:14:15\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.045366, over full image : 0.045366',
    '2000-01-01 00:14:16\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 0.384145  [1]: -0.204501',
    '2000-01-01 00:14:16\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->85 [85], model=0.276539->0.384145, peakres=0.045366->0.00812838, Reached cyclethreshold.',
    '2000-01-01 00:14:32\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.00832034, over full image : 0.0165914',
    '2000-01-01 00:14:55\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 0.42361  [1]: -0.0250172',
    '2000-01-01 00:14:55\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->1397 [1397], model=0.38387->0.423617, peakres=0.00832034->0.00203172, Reached cycleniter.',
    '2000-01-01 00:15:10\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.0101248, over full image : 0.0144221',
    '2000-01-01 00:15:10\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit',
    '2000-01-01 00:15:12\tINFO\ttclean::::casa\t##### End Task: tclean               #####',
    '2000-01-01 00:15:12\tINFO\ttclean::::casa\t##### Begin Task: tclean             #####',
    '2000-01-01 00:15:14\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.0101248, over full image : 0.0144221',
    '2000-01-01 00:15:14\tINFO\tSynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.0101248, over full image : 0.0144221',
    '2000-01-01 00:15:33\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 0.417499  [1]: -0.159989',
    '2000-01-01 00:15:33\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->1500 [1500], model=0.439555->0.417499, peakres=0.0101248->0.00299159, Reached cycleniter.',
    '2000-01-01 00:15:52\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.116764, over full image : 0.116764',
    '2000-01-01 00:15:52\tINFO\ttask_tclean::grpcInteractiveCleanManager::cleanComplete \t[WARN] Peak residual (within the mask) increased from 0.0101248 to 0.116764',
    '2000-01-01 00:15:52\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit',
    '2000-01-01 00:15:53\tINFO\ttclean::::casa\t##### End Task: tclean               #####',
    '2000-01-01 00:15:53\tINFO\ttclean::::casa\t##### Begin Task: tclean             #####',
    '2000-01-01 00:15:55\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.116764, over full image : 0.116764',
    '2000-01-01 00:15:55\tINFO\tSynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 0.116764, over full image : 0.116764',
    '2000-01-01 00:16:14\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 0.449379  [1]: 0.297475',
    '2000-01-01 00:16:14\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->1500 [1500], model=0.26465->0.449378, peakres=0.116764->0.0326675, Reached cycleniter.',
    '2000-01-01 00:16:32\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 1.49205, over full image : 1.49205',
    '2000-01-01 00:16:32\tINFO\ttask_tclean::grpcInteractiveCleanManager::cleanComplete \t[WARN] Peak residual (within the mask) increased from 0.116764 to 1.49205',
    '2000-01-01 00:16:32\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit',
    '2000-01-01 00:16:34\tINFO\ttclean::::casa\t##### End Task: tclean               #####',
    '2000-01-01 00:16:34\tINFO\ttclean::::casa\t##### Begin Task: tclean             #####',
    '2000-01-01 00:16:36\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 1.49205, over full image : 1.49205',
    '2000-01-01 00:16:36\tINFO\tSynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 1.49205, over full image : 1.49205',
    '2000-01-01 00:16:55\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 0.0916037  [1]: -0.13101',
    '2000-01-01 00:16:55\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->1500 [1500], model=2.30432->0.091531, peakres=1.49205->0.420598, Reached cycleniter.',
    '2000-01-01 00:17:13\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 20.9763, over full image : 20.9763',
    '2000-01-01 00:17:13\tINFO\ttask_tclean::grpcInteractiveCleanManager::cleanComplete \t[WARN] Peak residual (within the mask) increased from 1.49205 to 20.9763',
    '2000-01-01 00:17:13\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit',
    '2000-01-01 00:17:15\tINFO\ttclean::::casa\t##### End Task: tclean               #####',
    '2000-01-01 00:17:15\tINFO\ttclean::::casa\t##### Begin Task: tclean             #####',
    '2000-01-01 00:17:17\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 20.9763, over full image : 20.9763',
    '2000-01-01 00:17:17\tINFO\tSynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 20.9763, over full image : 20.9763',
    '2000-01-01 00:17:36\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: 5.11499  [1]: -107.454',
    '2000-01-01 00:17:36\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->1500 [1500], model=-24.2498->5.11491, peakres=20.9763->5.88985, Reached cycleniter.',
    '2000-01-01 00:17:55\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 330.028, over full image : 330.028',
    '2000-01-01 00:17:55\tINFO\ttask_tclean::grpcInteractiveCleanManager::cleanComplete \t[WARN] Peak residual (within the mask) increased from 20.9763 to 330.028',
    '2000-01-01 00:17:55\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit',
    '2000-01-01 00:17:56\tINFO\ttclean::::casa\t##### End Task: tclean               #####',
    '2000-01-01 00:17:56\tINFO\ttclean::::casa\t##### Begin Task: tclean             #####',
    '2000-01-01 00:17:59\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 330.028, over full image : 330.028',
    '2000-01-01 00:17:59\tINFO\tSynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 330.028, over full image : 330.028',
    '2000-01-01 00:18:17\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  [0]: -99.5997  [1]: 3351.91',
    '2000-01-01 00:18:17\tINFO\tSDAlgorithmBase::deconvolve \t[/w/clean_iter0] iters=0->1500 [1500], model=358.702->-99.5942, peakres=330.028->90.3522, Reached cycleniter.',
    '2000-01-01 00:18:37\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute Peak residual within mask : 5754.25, over full image : 5754.25',
    '2000-01-01 00:18:37\tINFO\ttask_tclean::grpcInteractiveCleanManager::cleanComplete \t[WARN] Peak residual (within the mask) increased from 330.028 to 5754.25',
    '2000-01-01 00:18:37\tINFO\ttclean::::casa\tReached global stopping criterion : iteration limit',
    '2000-01-01 00:18:38\tINFO\ttclean::::casa\t##### End Task: tclean               #####',
]


def _summary(model="0.2->0.3", peakres="0.01->0.002", name="/w/clean_iter0"):
    return (f"2000-01-01 00:13:40\tINFO\tSDAlgorithmBase::deconvolve \t[{name}] iters=0->1500 [1500], "
            f"model={model}, peakres={peakres}, Reached cycleniter.")


def test_the_parser_keeps_summaries_with_values_that_are_not_finite():
    import math
    # the numbers CASA prints are read as before
    cyc = C.minor_cycles(LOG_CALL_1 + [_summary("-1.1881e+21->-8.2535e+20", "1.181e+21->1.158E+21"),
                                       _summary("+.5->5.", "1e-05->0")], "/w/clean_iter0/")
    assert [(c["iters_done"], c["model_before"], c["model_after"], c["peak_before"], c["peak_after"]) for c in cyc] \
        == [(18, 0.0, 0.276539, 0.257402, 0.0438863), (1397, 0.38387, 0.423617, 0.00832034, 0.00203172),
            (1500, -1.1881e+21, -8.2535e+20, 1.181e+21, 1.158e+21), (1500, 0.5, 5.0, 1e-05, 0.0)]
    # inf and nan, which the pattern of digits dropped without a word
    bad = C.minor_cycles([_summary("0.2->inf", "0.01->nan"), _summary("-inf->-nan", "inf->-inf"),
                          _summary("NaN->Infinity", "0.01->0.002"), _summary("0.2->0.3", "0.01->0.002", "/w/other")],
                         "/w/clean_iter0")
    assert len(bad) == 3 and all(c["iters_done"] == 1500 for c in bad)
    assert bad[0]["model_after"] == math.inf and math.isnan(bad[0]["peak_after"]) and bad[0]["peak_before"] == 0.01
    assert bad[1]["model_before"] == -math.inf and math.isnan(bad[1]["model_after"])
    assert bad[1]["peak_before"] == math.inf and bad[1]["peak_after"] == -math.inf
    assert math.isnan(bad[2]["model_before"]) and bad[2]["model_after"] == math.inf
    # text that is not a number is still not a summary
    not_numbers = [_summary("0.2->abc", "0.01->0.002"), _summary("0.2->0.3", "x->0.002")]
    assert C.minor_cycles(not_numbers, "/w/clean_iter0") == []


def test_the_parser_reads_the_taylor_term_fluxes_of_mtmfs():
    """mtmfs logs the Taylor-term fluxes of the model before each summary (the lines of the evidence's log); they are
    kept with the summary that follows them, and a value that is not finite is a runaway."""
    cyc = C.minor_cycles(EVIDENCE_LOG, "/w/clean_iter0")
    assert [c["taylor_flux_jy"] for c in cyc[:4]] == [[0.276539, -0.0662878], [0.384145, -0.204501],
                                                       [0.42361, -0.0250172], [0.417499, -0.159989]]
    assert cyc[6]["taylor_flux_jy"] == [5.11499, -107.454]
    assert "taylor_flux_jy" not in C.minor_cycles(LOG_CALL_1, "/w/clean_iter0")[0]       # hogbom/multiscale logs
    taylor = "2000-01-01 00:14:00\tINFO\tMultiTermMatrixCleaner::mtclean() \tTotal flux by Taylor coefficient :  "
    other = _summary("0.2->0.3", "0.01->0.002", "/w/other")
    lines = [taylor + "[0]: 0.2  [1]: inf", _summary(), _summary(), taylor + "[0]: 0.3  [1]: 0.01", other, _summary()]
    cyc = C.minor_cycles(lines, "/w/clean_iter0")
    assert cyc[0]["taylor_flux_jy"] == [0.2, math.inf] and [("taylor_flux_jy" in c) for c in cyc[1:]] == [False, False]
    ok = dict(cyc[1])
    for ref in (DIRTY_PEAK, None):
        d = C.residual_runaway([ok, cyc[0]], ref, stopcode=1)
        assert d["where"] == "summary_not_finite" and d["not_finite"] == ["taylor_flux_jy[1]"] and d["cycle"] == 2
    assert C.residual_runaway([ok, dict(ok, taylor_flux_jy=[0.3, -50.0])], DIRTY_PEAK) is None   # finite: no bound


def test_residual_runaway_reports_a_summary_that_is_not_finite_with_or_without_a_dirty_peak():
    ok = {"iters": 1500, "iters_done": 1500, "model_before": 0.0, "model_after": 0.2, "peak_before": 0.257,
          "peak_after": 0.1}
    for ref in (DIRTY_PEAK, None, 0.0):
        assert C.residual_runaway([ok], ref) is None
        for key, value in (("model_after", float("inf")), ("model_before", float("nan")),
                           ("peak_after", float("-inf"))):
            d = C.residual_runaway([ok, dict(ok, **{key: value}), ok], ref, stopcode=1)
            assert d["kind"] == "residual_runaway" and d["cycle"] == 2 and d["cycles"] == 3
            assert d["where"] == "summary_not_finite" and d["not_finite"] == [key] and "not finite" in d["reason"]
            assert d["start_peak_jy"] == 0.257 and d["dirty_peak_jy"] == (DIRTY_PEAK if ref else None)
        # a start peak that is not finite needs no dirty peak either (as the image test: an infinite rms)
        d = C.residual_runaway([ok, dict(ok, peak_before=float("nan"))], ref)
        assert d["cycle"] == 2 and "where" not in d
        assert ("not a finite number" in d["reason"]) == (not ref)
    # a start peak comes first: the diagnosis of the test as it was
    d = C.residual_runaway([dict(ok, peak_before=1.9e3, model_after=float("inf"))], DIRTY_PEAK)
    assert d["cycle"] == 1 and "where" not in d and "more than 10x the reference peak" in d["reason"]


def test_final_peak_is_the_residual_after_the_last_major_cycle():
    assert C.final_peak(LOG_CALL_1, "/w/clean_iter0") == 0.0101248
    assert C.final_peak(LOG_CALL_1[:5], "/w/clean_iter0") is None       # no major cycle logged after the summary
    assert C.final_peak(LOG_CALL_1[:2], "/w/clean_iter0") is None       # before any minor cycle: not a final value
    assert C.final_peak(LOG_CALL_1, "/w/clean_sc1") is None             # another image
    tail = LOG_CALL_1[5].replace("0.0101248", "inf")
    assert C.final_peak(LOG_CALL_1[:5] + [tail], "/w/clean_iter0") == float("inf")
    ok = {"iters": 1500, "iters_done": 1500, "model_before": 0.0, "model_after": 0.2, "peak_before": 0.257,
          "peak_after": 0.1}
    assert C.residual_runaway([ok], DIRTY_PEAK, final_peak_jy=0.0101248) is None
    assert C.residual_runaway([ok], DIRTY_PEAK, final_peak_jy=9.9 * DIRTY_PEAK) is None
    assert C.residual_runaway([ok], None, final_peak_jy=2.6e20) is None             # no reference: not compared
    assert C.residual_runaway([ok], None, final_peak_jy=2.6e20, first_start_peak_jy=0.257)["where"] \
        == "after_last_major_cycle"
    for ref, value in ((DIRTY_PEAK, 2.6e20), (DIRTY_PEAK, float("nan")), (None, float("inf"))):
        d = C.residual_runaway([ok, ok], ref, stopcode=1, final_peak_jy=value)
        assert d["where"] == "after_last_major_cycle" and d["cycle"] == d["cycles"] == 2
        assert "after major cycle 2 (the last)" in d["reason"] and "stop code 1" in d["reason"]
    # no minor cycle read (a log that could not be read; the residual image gave the value): the image test's bound
    assert C.residual_runaway([], DIRTY_PEAK, final_peak_jy=100 * DIRTY_PEAK) is None
    assert C.residual_runaway([], None, final_peak_jy=2.6e20) is None
    assert C.residual_runaway([], DIRTY_PEAK) is None
    for ref, value in ((DIRTY_PEAK, 2.6e20), (None, float("inf"))):
        d = C.residual_runaway([], ref, stopcode=1, final_peak_jy=value)
        assert d["cycles"] == 0 and d["where"] == "after_last_major_cycle" and d["final_peak_jy"] == value
        assert d["factor"] == C.IMAGE_RUNAWAY_FACTOR and "no minor-cycle summary was read" in d["reason"]


class _FakeTcleanWithTail(_FakeTclean):
    """As _FakeTclean, and after the summary the residual CASA logs after the call's major cycle (``tail(n)``; None:
    no such line). ``silent`` calls do no iteration and log no summary."""

    def __init__(self, logpath, cycle, tail, silent=()):
        super().__init__(logpath, cycle)
        self.tail, self.silent = tail, set(silent)

    def tclean(self, **kw):
        n = len(self.calls)
        if n in self.silent:
            self.calls.append(kw)
            return {"iterdone": 0, "stopcode": 2}
        ret = super().tclean(**kw)
        value = self.tail(n)
        if value is not None:
            with open(self.logpath, "a") as fh:
                fh.write("2000-01-01 00:14:50\tINFO\ttask_tclean::SynthesisDeconvolver::initMinorCycle \t Absolute "
                         f"Peak residual within mask : {value:g}, over full image : {value:g}\n"
                         "2000-01-01 00:14:50\tINFO\ttclean::::casa\tReached global stopping criterion : x\n")
        return ret


def _with(aj, monkeypatch, fake):
    monkeypatch.setattr(core, "casatasks", fake)
    return fake


def test_the_residual_the_last_call_left_is_judged(tmp_path, monkeypatch):
    """A CLEAN of two calls whose second minor cycle starts at 31 mJy/beam and leaves 2.6e20 Jy/beam: no summary
    has that value (there is no third call). Without the line after the major cycle the CLEAN is recorded as ok."""
    def two(n, niter):
        return niter, 0.25 + 0.01 * n, DIRTY_PEAK * 0.35 ** n, DIRTY_PEAK * 0.35 ** (n + 1), 1
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, two)
    aj._tclean(vis, base, niter=3000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop")
    assert len(fake.calls) == 2 and aj._last_stall is None and aj.justification["checks"][-1]["ok"] is True
    (tmp_path / "b").mkdir()
    aj, fake, vis, base = _watched(tmp_path / "b", monkeypatch, two)
    fake = _with(aj, monkeypatch, _FakeTcleanWithTail(fake.logpath, two, lambda n: (0.09, 2.6e20)[n]))
    with pytest.warns(UserWarning, match="after major cycle 2 .the last. was 2.6e.20 Jy/beam"):
        aj._tclean(vis, base, niter=3000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop")
    assert len(fake.calls) == 2 and aj._last_stall["kind"] == "residual_runaway"
    assert aj._last_stall["where"] == "after_last_major_cycle" and aj._last_stall["final_peak_jy"] == 2.6e20
    assert aj.justification["checks"][-1]["ok"] is False
    # a loop CLEAN: the stall error, one call earlier than the next call's start peak would give it
    (tmp_path / "c").mkdir()
    aj, fake, vis, base = _watched(tmp_path / "c", monkeypatch, _run_away)
    fake = _with(aj, monkeypatch, _FakeTcleanWithTail(fake.logpath, _run_away, lambda n: _run_away(n + 1, 1500)[2]))
    with pytest.raises(RuntimeError) as err:
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    assert _is_stall_message(str(err.value)) and len(fake.calls) == FIRST_ABOVE


def test_a_summary_with_an_infinite_model_stops_the_clean(tmp_path, monkeypatch):
    """Call 4 reports a model flux of inf from a start peak that is finite; before, the line did not match the
    pattern, the call counted as one without minor cycles and the CLEAN went on."""
    def cycle(n, niter):
        p0 = DIRTY_PEAK * 0.68 ** n
        return niter, (float("inf") if n == 3 else 0.2 + 0.01 * n), p0, (float("nan") if n == 3 else p0 * 0.68), 1
    for dirty_peak in (DIRTY_PEAK, None):
        sub = tmp_path / str(dirty_peak)
        sub.mkdir()
        aj, fake, vis, base = _watched(sub, monkeypatch, cycle, dirty_peak=dirty_peak)
        with pytest.raises(RuntimeError) as err:
            aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
        msg = str(err.value)
        assert _is_stall_message(msg) and "not finite (model_after = inf, peak_after = nan)" in msg
        assert len(fake.calls) == 4 and aj._last_stall["where"] == "summary_not_finite"
        assert aj._last_stall["cycles"] == 4 and aj._last_stall["iterations"] == 6000


def test_a_converging_clean_with_the_residual_lines_records_what_was_read(tmp_path, monkeypatch):
    """A converging CLEAN records the last tclean stop code, its remaining residual and source, and the residual
    relative to the dirty image's peak and to the first start peak."""
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, _converging)
    fake = _with(aj, monkeypatch, _FakeTcleanWithTail(fake.logpath, _converging,
                                                      lambda n: _converging(n, 1500)[3] * 1.02, silent=()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    assert len(fake.calls) == 15 and aj._last_stall is None
    last = float(f"{3 * SIGMA_TH * 1.02:g}")                   # as the fake log prints it
    first = float(f"{DIRTY_PEAK:g}")
    watch = aj.justification["checks"][-1]
    assert watch == {"kind": "clean_watch", "image_base": base, "ok": True, "major_cycles": 15,
                     "iterations": 21310, "problems": [], "tclean_calls": 15, "stopcode": 2, "final_peak_jy": last,
                     "final_peak_read": True, "final_peak_source": "log", "dirty_peak_jy": DIRTY_PEAK,
                     "first_start_peak_jy": first, "first_start_from_data": True,
                     "final_peak_over_dirty_peak": last / DIRTY_PEAK, "final_peak_over_first_start_peak": last / first}
    # a call that does no iteration logs no summary: with a log that was read there is nothing to judge
    (tmp_path / "b").mkdir()
    aj, fake, vis, base = _watched(tmp_path / "b", monkeypatch, _converging)
    fake = _with(aj, monkeypatch, _FakeTcleanWithTail(fake.logpath, _converging, lambda n: None, silent=(0,)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    assert len(fake.calls) == 1 and aj.justification["checks"][-1] == {
        "kind": "clean_watch", "image_base": base, "ok": True, "major_cycles": 0, "iterations": 0, "problems": [],
        "tclean_calls": 1, "stopcode": 2, "final_peak_jy": None, "final_peak_read": False, "final_peak_source": None,
        "dirty_peak_jy": DIRTY_PEAK, "first_start_peak_jy": None, "first_start_from_data": True,
        "final_peak_over_dirty_peak": None, "final_peak_over_first_start_peak": None}


@pytest.mark.parametrize("case", ["no_log", "unreadable", "unparsed"])
def test_a_clean_whose_log_could_not_be_read_is_recorded_as_not_judged(tmp_path, monkeypatch, case):
    """The watch read no minor cycle although tclean iterated: the record said ok with 0 major cycles. It now says
    that the CLEAN was not judged; the run goes on (15 calls, to the threshold) and is warned once."""
    def twice(n, niter):                                    # two CLEANs of 15 calls each
        return _converging(n % 15, niter)
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, twice)
    if case == "no_log":
        monkeypatch.setattr(core, "_casa_log_path", lambda: None)
        why = "there is no CASA log file"
    elif case == "unreadable":
        folder = tmp_path / "casa_log_is_a_folder"
        folder.mkdir()
        monkeypatch.setattr(core, "_casa_log_path", lambda: str(folder))
        why = "the CASA log could not be read"
    else:
        class Other(_FakeTclean):                           # the summaries carry another image name
            def tclean(self, **kw):
                return super().tclean(**dict(kw, imagename=kw["imagename"] + "_x"))
        fake = _with(aj, monkeypatch, Other(fake.logpath, twice))
        why = "tclean did 1500 iterations and the CASA log has no minor-cycle summary of this image"
    with pytest.warns(UserWarning) as caught:
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
        aj._tclean(vis, base + "_b", niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    told = [str(w.message) for w in caught if "was not judged" in str(w.message)]
    assert len(told) == 1 and why in told[0] and base in told[0]                # once per run
    assert len(fake.calls) == 30 and aj._last_stall is None                     # both CLEANs ran to their end
    for watch, name in zip(aj.justification["checks"][-2:], (base, base + "_b")):
        assert watch["kind"] == "clean_watch" and watch["image_base"] == name
        assert watch["ok"] is None and watch["judged"] is False and watch["problems"] == []
        assert watch["major_cycles"] == 0 and watch["iterations"] == 14 * 1500 + 310
        assert watch["tclean_calls"] == watch["calls_not_read"] == 15
        assert why in watch["not_judged_reason"] and "was not judged" in watch["not_judged_reason"]
    assert not any(c["kind"] == "clean_stall" for c in aj.justification["checks"])


# ---------------------------------------------------------------------------
# the evidence's CASA log, call by call
# ---------------------------------------------------------------------------
def _evidence_calls():
    calls, cur = [], None
    for ln in EVIDENCE_LOG:
        if "Begin Task: tclean" in ln:
            cur = []
        elif "End Task: tclean" in ln:
            calls.append(cur)
        else:
            cur.append(ln)
    return calls


class _ReplayTclean:
    """casatasks with a tclean that writes the evidence's log of call n (the image name of the run)."""

    def __init__(self, logpath):
        self.logpath, self.calls = str(logpath), []

    def tclean(self, **kw):
        lines = _evidence_calls()[len(self.calls)]
        self.calls.append(kw)
        with open(self.logpath, "a") as fh:
            fh.write("".join(ln.replace("/w/clean_iter0", kw["imagename"]) + "\n" for ln in lines))
        done = sum(c["iters_done"] for c in C.minor_cycles(lines, "/w/clean_iter0"))
        return {"iterdone": done, "stopcode": 1}


def test_the_evidence_log_is_stopped_after_call_4_with_the_factor_of_10(tmp_path, monkeypatch):
    """Replay a CASA log. The residual after the last major cycle of calls 3, 4 and 5 was 1.49,
    21.0 and 330 Jy/beam on a dirty peak (and first start peak) of 0.257 Jy/beam. 10 times the reference stops the
    CLEAN after call 4 (1000 times stopped it after call 5); the model that call 5 read back from disk was -24.2 Jy,
    the one call 6 read 358.7 Jy, while the summaries said 0.0915 and 5.11 Jy."""
    calls = _evidence_calls()
    assert len(calls) == 6
    peaks = [C.final_peak(c, "/w/clean_iter0") for c in calls]
    assert peaks == [0.0101248, 0.116764, 1.49205, 20.9763, 330.028, 5754.25]
    on_disk = [C.minor_cycles(c, "/w/clean_iter0")[0]["model_before"] for c in calls[4:]]
    assert on_disk == [-24.2498, 358.702]
    assert [C.minor_cycles(c, "/w/clean_iter0")[-1]["model_after"] for c in calls[3:5]] == [0.091531, 5.11491]
    dirty = 0.257402                                         # 'over full image' of the first line: the dirty peak
    for factor, stop_after in ((C.RUNAWAY_PEAK_FACTOR, 4), (1000.0, 5)):
        hist = []
        for k, c in enumerate(calls):
            hist.extend(C.minor_cycles(c, "/w/clean_iter0"))
            d = C.residual_runaway(hist, dirty, factor=factor, stopcode=1, final_peak_jy=peaks[k],
                                   first_start_peak_jy=hist[0]["peak_before"])
            if d:
                break
        assert k + 1 == stop_after and d["where"] == "after_last_major_cycle" and d["final_peak_jy"] == peaks[k]
    # the watch on the replayed log: a loop CLEAN raises after call 4
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, _converging, dirty_peak=dirty, nterms=2)
    fake = _with(aj, monkeypatch, _ReplayTclean(fake.logpath))
    with pytest.raises(RuntimeError) as err:
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    msg = str(err.value)
    assert _is_stall_message(msg) and len(fake.calls) == 4 and "stopped after 6 major cycles (6000 iterations)" in msg
    assert "after major cycle 6 (the last) was 21 Jy/beam" in msg and "0.257 Jy/beam, the dirty image's peak" in msg
    stall = aj._last_stall
    assert stall["final_peak_jy"] == 20.9763 and stall["minor_cycle_model_flux_jy"] == 0.091531


# ---------------------------------------------------------------------------
# the residual the CLEAN left, read from the residual image when the log does not give it
# ---------------------------------------------------------------------------
def _images(monkeypatch, planes):
    def read(path, no_data_nan=False):
        if str(path) in planes:
            return planes[str(path)]
        raise RuntimeError("no such image")
    monkeypatch.setattr(core, "_read_image_plane", read)
    monkeypatch.setattr(core.os.path, "isdir", lambda p, _isdir=core.os.path.isdir: str(p) in planes or _isdir(p))


def _residual(base, peak_in_mask, peak_outside=1.0):
    res = np.zeros((8, 8))
    res[2, 3] = peak_in_mask
    res[7, 7] = peak_outside                                 # outside the mask: not the CLEAN's residual
    res[1, 1] = float("nan")                                 # left out
    mask = np.zeros((8, 8))
    mask[:5, :5] = 1.0
    return {core._image_name(base, 1, "residual"): res, core._image_name(base, 1, "mask"): mask}


def test_the_residual_image_gives_the_final_peak_when_the_log_does_not(tmp_path, monkeypatch):
    def two(n, niter):
        return niter, 0.25 + 0.01 * n, DIRTY_PEAK * 0.35 ** n, DIRTY_PEAK * 0.35 ** (n + 1), 1
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, two)
    assert aj._residual_peak_in_mask(base, 1) is None                       # no images
    _images(monkeypatch, _residual(base, -0.004))
    assert aj._residual_peak_in_mask(base, 1) == 0.004
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aj._tclean(vis, base, niter=3000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop")
    watch = aj.justification["checks"][-1]
    assert watch["ok"] is True and watch["final_peak_jy"] == 0.004 and watch["final_peak_source"] == "residual_image"
    assert watch["final_peak_read"] is True and watch["final_peak_over_dirty_peak"] == pytest.approx(0.004 / DIRTY_PEAK)
    # a residual image of 2.6e20 Jy/beam inside the mask stops the CLEAN that the log said nothing more of
    (tmp_path / "b").mkdir()
    aj, fake, vis, base = _watched(tmp_path / "b", monkeypatch, two)
    _images(monkeypatch, _residual(base, 2.6e20))
    with pytest.warns(UserWarning, match="residual_runaway"):
        aj._tclean(vis, base, niter=3000, threshold_jy=2 * SIGMA_TH, check=False, on_stall="stop")
    assert aj._last_stall["where"] == "after_last_major_cycle" and aj._last_stall["final_peak_source"] == "residual_image"
    assert aj.justification["checks"][-1]["ok"] is False and len(fake.calls) == 2


def test_a_clean_whose_log_was_not_read_is_judged_by_its_residual_image(tmp_path, monkeypatch):
    """No CASA log: the CLEAN is not judged by its minor cycles; the residual it left is compared with the image
    test's bound (1000 times the dirty peak): a loop CLEAN at 2.6e20 Jy/beam raises the stall error at its end, one
    at 100 times the dirty peak is recorded as not judged, with the residual it left."""
    aj, fake, vis, base = _watched(tmp_path, monkeypatch, _converging)
    monkeypatch.setattr(core, "_casa_log_path", lambda: None)
    _images(monkeypatch, _residual(base, 2.6e20))
    with pytest.raises(RuntimeError) as err:
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    assert _is_stall_message(str(err.value)) and "no minor-cycle summary was read" in str(err.value)
    (tmp_path / "b").mkdir()
    aj, fake, vis, base = _watched(tmp_path / "b", monkeypatch, _converging)
    monkeypatch.setattr(core, "_casa_log_path", lambda: None)
    _images(monkeypatch, _residual(base, 100 * DIRTY_PEAK))
    with pytest.warns(UserWarning, match="was not judged"):
        aj._tclean(vis, base, niter=100000, threshold_jy=3 * SIGMA_TH, check=False)
    watch = aj.justification["checks"][-1]
    assert watch["ok"] is None and watch["judged"] is False and watch["final_peak_source"] == "residual_image"
    assert watch["final_peak_over_dirty_peak"] == pytest.approx(100.0)
    assert "compared with 1000x the dirty image's peak" in watch["not_judged_reason"]


# ---------------------------------------------------------------------------
# the final image
# ---------------------------------------------------------------------------
#: the flux terms of the evidence's final image (2 sigma_th step): the flux rule was met (|F_unc| within 1 % of
#: F_corr) and the run delivered the image
EVIDENCE_TERMS = {"f_model_jy": -1.0590660842851454e+21, "f_unc_jy": 1.0782569380195908e+21,
                  "f_corr_jy": 1.919085373444535e+19, "sigma_f_jy": 7.374298076716544e+20, "restored_bias_jy": 0.0,
                  "aperture_npix": 9024, "omega_clean_pix": 68.53171133790319, "aperture_warnings": []}


def _final(tmp_path, monkeypatch, stall=None, stats=None, terms=None, dirty_peak=DIRTY_PEAK, stall_check=True):
    from tests.test_selfcal_bookkeeping import _fake_imaging, _with_stages
    aj, _tasks, events, _vis = _pipeline(tmp_path, monkeypatch,
                                         imaging=ImagingConfig(final_depth=(2.0, 1.0), stall_check=stall_check))
    _fake_imaging(aj, events)
    _with_stages(aj, 1)
    aj.final_ms = str(aj.workdir / "final_selfcal.ms")
    aj._derived.update(dirty_peak=dirty_peak, dirty_rms=0.0043942907358649206, sigma_th=SIGMA_TH)
    base_tclean = aj._tclean

    def tclean(vis_, imagename, **kw):
        aj._last_stall = stall
        return base_tclean(vis_, imagename, **kw)
    aj._tclean = tclean
    aj._final_flux_terms = lambda base, nterms: dict(terms or EVIDENCE_TERMS)
    if stats is not None:
        aj._export_and_stats = lambda base, nterms, fits: dict(stats)
    return aj, events


def test_a_final_image_that_ran_away_is_judged_when_the_watch_could_not(tmp_path, monkeypatch):
    """With no usable log, the final image check in record mode detects the runaway. The flux rule calls for no
    deeper step and the delivered final products fall back to the selected stage's image."""
    stats = {"peak_jy_beam": 2.4481403967055803e+20, "rms_jy_beam": float("inf"), "snr": 0.0, "dynamic_range": 0.0}
    aj, events = _final(tmp_path, monkeypatch, stats=stats, stall_check=False)
    with pytest.warns(UserWarning) as caught:
        aj._make_final_image()
    fi = aj.justification["final_image"]
    assert fi["made"] is False and fi["converged"] is False and fi["image"] is None and fi["fits"] is None
    assert aj.final_image is None and aj.final_fits is None
    assert fi["not_delivered"]["image"].endswith("final_clean.image") and "selected stage's image" in fi["reason"]
    (step,) = fi["steps"]                                   # the 1 sigma step was not made
    assert step["stop"] is False and step["flux_runaway"] is True and step["stall"] is None
    assert step["f_max_jy"] == pytest.approx(1000 * DIRTY_PEAK * 9024 / 68.53171133790319)
    stall = fi["stall"]
    assert stall is fi["image_runaway"] and stall["kind"] == "image_runaway" and stall["watched"] is False
    assert "its rms is inf" in stall["reason"] and "its aperture flux F_model = -1.06e+21 Jy" in stall["reason"]
    assert "the CLEAN was not watched" in stall["reason"]
    assert aj.justification["checks"][-1]["kind"] == "clean_stall"
    told = [str(w.message) for w in caught]
    assert any("the image of the 2 sigma_th step ran away from the data (image_runaway: the image ran away" in t
               and "the image is not delivered (made: false; final.image and final.fits are the selected stage's "
               "image" in t for t in told)
    assert not any("limit cycle" in t or "over-counts" in t for t in told)
    assert fi["warnings"] == [t.replace("[AJISAI] ", "", 1) for t in told if t.startswith("[AJISAI] final image")]


@pytest.mark.parametrize("kind, words, delivered", [
    ("model_oscillation", " in a limit cycle of the model flux", True),
    ("casa_divergence", " on tclean's own divergence stop", True),
    ("residual_runaway", ": its residual ran away from the data", False)])
def test_the_final_image_warning_names_the_kind_of_stop(tmp_path, monkeypatch, kind, words, delivered):
    stall = {"kind": kind, "cycles": 9, "reason": f"the reason of {kind}"}
    terms = {"f_model_jy": 0.30, "f_unc_jy": 0.002, "f_corr_jy": 0.302, "sigma_f_jy": 1e-3, "restored_bias_jy": 0.0,
             "aperture_npix": 9024, "omega_clean_pix": 68.5, "aperture_warnings": []}
    aj, events = _final(tmp_path, monkeypatch, stall=stall, terms=terms)
    with pytest.warns(UserWarning) as caught:
        aj._make_final_image()
    fi = aj.justification["final_image"]
    (text,) = [str(w.message) for w in caught if "stopped" in str(w.message)]
    assert f"stopped after 9 major cycles{words} ({kind}: the reason of {kind})" in text
    assert ("limit cycle" in text) == (kind == "model_oscillation")
    assert fi["made"] is delivered and fi["converged"] is False and fi["stall"] == stall
    assert fi["image_runaway"] is None
    if delivered:
        assert "not converged and its model is not trusted" in text and aj.final_image.endswith("final_clean.image")
    else:
        assert "the image is not delivered" in text and aj.final_image is None


def test_a_final_image_that_converges_is_delivered_as_before(tmp_path, monkeypatch):
    terms = {"f_model_jy": 0.30, "f_unc_jy": 0.002, "f_corr_jy": 0.302, "sigma_f_jy": 1e-3, "restored_bias_jy": 0.0,
             "aperture_npix": 9024, "omega_clean_pix": 68.5, "aperture_warnings": []}
    aj, events = _final(tmp_path, monkeypatch, terms=terms)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        aj._make_final_image()
    fi = aj.justification["final_image"]
    assert fi["made"] and fi["converged"] and fi["stall"] is None and fi["image_runaway"] is None
    assert fi["steps"][0]["flux_runaway"] is False and fi["steps"][0]["stop"] is True
    assert aj.final_image.endswith("final_clean.image") and "not_delivered" not in fi


def test_the_depth_rule_refuses_a_flux_that_is_not_finite_or_absurd():
    from ajisai.core import final_depth_decision
    f_model, f_unc, sigma_f = (EVIDENCE_TERMS[k] for k in ("f_model_jy", "f_unc_jy", "sigma_f_jy"))
    old = final_depth_decision(f_model, f_unc, sigma_f)  # The flux criterion alone is met.
    assert old["stop"] is True and old["flux_runaway"] is False and old["f_max_jy"] is None
    bound = 1000 * DIRTY_PEAK * 9024 / 68.53171133790319
    d = final_depth_decision(f_model, f_unc, sigma_f, f_max_jy=bound)
    assert d["stop"] is False and d["flux_runaway"] is True and not d["f_unc_within_width"]
    assert "exceeds the bound" in d["reason"] and "|F_model| = 1.06e+21 Jy" in d["reason"]
    for args in ((float("inf"), 0.01, 1e-3), (0.3, float("nan"), 1e-3), (float("nan"), None, None)):
        d = final_depth_decision(*args, prev_f_corr_jy=0.3)
        assert d["stop"] is False and d["flux_runaway"] is True and "not a finite number" in d["reason"]
    # a flux within the bound: the rule as before
    for args in ((215.4e-3, 9.9e-3, 1.54e-3), (221.9e-3, 4.0e-3, 1.54e-3)):
        a, b = final_depth_decision(*args), final_depth_decision(*args, f_max_jy=bound)
        assert {k: v for k, v in a.items() if k != "f_max_jy"} == {k: v for k, v in b.items() if k != "f_max_jy"}
