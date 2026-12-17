"""Progress events while the run goes on (ASEBI_API 2), without CASA.

Every event is a line of ``progress.jsonl`` in the work directory and a call of the ``progress`` callable given to
the constructor; a failing callable is warned about once and never stops the self-calibration; a stage event
carries the statistics of its iteration record and the iterations of its CLEAN.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from ajisai import AJISAI, AJISAIConfig
from ajisai import core


def make(tmp_path, cb=None):
    aj = AJISAI(AJISAIConfig(vis=str(tmp_path / "x.ms")), progress=cb)
    aj.workdir = tmp_path
    return aj


def lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / core.PROGRESS_FILE).read_text().splitlines()]


def test_events_go_to_the_file_and_the_callable(tmp_path):
    got = []
    aj = make(tmp_path, got.append)
    aj._progress("noise", sigma_th_jy=np.float64(9.1e-6))
    rec = lines(tmp_path)[0]
    assert rec["event"] == "noise" and rec["sigma_th_jy"] == pytest.approx(9.1e-6)
    assert rec["elapsed_s"] >= 0 and rec["time"].endswith("Z")
    assert got == [rec]


def test_no_callable_and_no_workdir_are_fine(tmp_path):
    aj = AJISAI(AJISAIConfig(vis=str(tmp_path / "x.ms")))
    aj._progress("start")                       # before the work directory exists: nothing written, no error
    aj.workdir = tmp_path
    aj._progress("start")
    assert [r["event"] for r in lines(tmp_path)] == ["start"]


def test_a_failing_callable_never_stops_the_run(tmp_path):
    def bad(event):
        raise RuntimeError("sink broken")
    aj = make(tmp_path, bad)
    with pytest.warns(UserWarning, match="progress callable failed"):
        aj._progress("start")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)    # warned once only
        aj._progress("noise")
    assert [r["event"] for r in lines(tmp_path)] == ["start", "noise"]


def test_stage_event_carries_the_iteration_and_the_clean(tmp_path):
    got = []
    aj = make(tmp_path, got.append)
    aj.justification["iterations"].append(
        {"iteration": 1, "label": "phase_inf", "solint": "inf", "rms_jy_beam": 2.66e-5, "peak_jy_beam": 0.02059,
         "snr": 774.0, "n_gaincal_solutions": 70, "image_path": "/w/clean_sc1.image.tt0"})
    aj.justification.setdefault("checks", []).append(
        {"kind": "clean_watch", "image_base": "/w/clean_sc1", "iterations": 5268, "major_cycles": 9})
    aj._add_stage({"stage": 1, "label": "phase_inf", "status": "ok", "image_base": "/w/clean_sc1"})
    e = got[-1]
    assert e["event"] == "stage" and e["stage"] == 1 and e["label"] == "phase_inf" and e["status"] == "ok"
    assert e["rms_jy_beam"] == 2.66e-5 and e["snr"] == 774.0 and e["n_gaincal_solutions"] == 70
    assert e["clean_iterations"] == 5268 and e["clean_major_cycles"] == 9
    assert "image_path" not in e                # only the summary keys
    assert aj.stages[-1]["stage"] == 1          # the stage record itself is unchanged


def test_stage_event_ignores_another_stages_iteration(tmp_path):
    got = []
    aj = make(tmp_path, got.append)
    aj.justification["iterations"].append({"iteration": 1, "label": "phase_inf", "rms_jy_beam": 2.66e-5})
    aj._add_stage({"stage": 2, "label": "phase_120s", "status": "rejected", "image_base": None})
    assert "rms_jy_beam" not in got[-1] and got[-1]["status"] == "rejected"


def test_scalars_keep_plain_values_only():
    assert core._scalars({"a": 1, "b": np.float32(2.5), "c": [1], "d": {"x": 1}, "e": None, "f": "s"}) == \
        {"a": 1, "b": 2.5, "e": None, "f": "s"}
    assert core._scalars(None) == {}


def test_progress_events_since_asebi_api_2():
    # ASEBI_API 2 supports progress events. ASEBI_API 3 also supports per-part final-image flux records.
    assert core.ASEBI_API >= 2 and core.PROGRESS_FILE == "progress.jsonl"
