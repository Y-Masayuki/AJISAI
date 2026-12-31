"""
Tests of ``schedule.mode="data"`` inside :class:`ajisai.AJISAI`, without CASA.

CASA tasks are recorders and the measurement-set reads return simulated
reduced visibilities (``tests/solint_sim.py``): the state read from
``selfcal_<k>.ms`` is the previous state with the chosen solution applied by
a numpy stand-in for gaincal + applycal. So the stage decisions are the real
ones of ``ajisai.solint`` and the bookkeeping around them (copies, gaincal
arguments, the G1 gate, stage records, best stage, the justification) can be
checked.
"""
from __future__ import annotations

import pytest

from ajisai import (AJISAI, AJISAIConfig, FIXED_SCHEDULE_STEPS, GainCalConfig, ImagingConfig,
                    SelfcalSchedule, SelfcalStep, core, selfcal_measurement)
from ajisai import solint as so
from tests import solint_sim as sim
from tests.test_selfcal_bookkeeping import _fake_imaging, _pipeline


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@pytest.fixture
def existing_vis(tmp_path):
    p = tmp_path / "fake.ms"
    p.mkdir()
    return str(p)


def test_default_schedule_is_data_driven():
    sch = SelfcalSchedule()
    assert sch.mode == "data" and sch.amplitude == "never"
    assert sch.steps == FIXED_SCHEDULE_STEPS          # used only by mode="fixed"


def test_fixed_mode_keeps_the_v02_ladder(existing_vis):
    sch = SelfcalSchedule(mode="fixed")
    assert [s.solint for s in sch.steps] == ["inf", "6*IT", "3*IT", "inf"]
    AJISAI(AJISAIConfig(vis=existing_vis, schedule=sch))._validate_inputs()
    custom = SelfcalSchedule(mode="fixed", steps=(SelfcalStep("p", "30s"),))
    AJISAI(AJISAIConfig(vis=existing_vis, schedule=custom))._validate_inputs()


@pytest.mark.parametrize("schedule, gaincal, match", [
    (SelfcalSchedule(steps=(SelfcalStep("p", "inf"),)), GainCalConfig(), "mode='fixed'"),
    (SelfcalSchedule(mode="adaptive"), GainCalConfig(), "schedule.mode"),
    (SelfcalSchedule(amplitude="always"), GainCalConfig(), "amplitude"),
    (SelfcalSchedule(mode="fixed", amplitude="conditional"), GainCalConfig(), "amplitude"),
    (SelfcalSchedule(), GainCalConfig(gaintype="G"), "gaintype"),
    (SelfcalSchedule(), GainCalConfig(phase_solver="gaincal"), "phase_solver"),
    (SelfcalSchedule(), GainCalConfig(h3_rule="longest"), "h3_rule"),
    (SelfcalSchedule(), GainCalConfig(per_antenna="yes"), "per_antenna"),
    (SelfcalSchedule(), GainCalConfig(combine="scan,field"), "combine"),
    (SelfcalSchedule(), GainCalConfig(applymode="calflag"), "calonly"),
    (SelfcalSchedule(), GainCalConfig(applycal_interp="nearestperobs"), "linear"),
])
def test_invalid_data_mode_options(existing_vis, schedule, gaincal, match):
    with pytest.raises(ValueError, match=match):
        AJISAI(AJISAIConfig(vis=existing_vis, schedule=schedule, gaincal=gaincal))._validate_inputs()


def test_conditional_amplitude_stage_is_valid_in_data_mode(existing_vis):
    # The amplitude stage follows the final image (ASEBI_API 5).
    AJISAI(AJISAIConfig(vis=existing_vis, schedule=SelfcalSchedule(amplitude="conditional")))._validate_inputs()
    assert core.AMPLITUDE_SCHEDULES == ("never", "conditional")


def test_fixed_mode_allows_other_gaintypes(existing_vis):
    AJISAI(AJISAIConfig(vis=existing_vis, schedule=SelfcalSchedule(mode="fixed"),
                        gaincal=GainCalConfig(gaintype="G")))._validate_inputs()


# ---------------------------------------------------------------------------
# The data-driven loop with fakes
# ---------------------------------------------------------------------------
class _FakeMS:
    """The contents of each faked stage MS, kept apart from the state the pipeline holds.

    The pipeline may thin a kept state (it drops per-row sums only phase tracking
    reads); the next faked MS is made from the full contents, as gaincal reads the MS.
    """

    def __init__(self):
        self._full = {}

    def read(self, full, returned):
        self._full[id(returned)] = (returned, full)
        return returned

    def __call__(self, state):
        kept = self._full.get(id(state))
        return kept[1] if kept is not None and kept[0] is state else state


def _data_run(tmp_path, monkeypatch, state0, gaincal=None, n_gated=2, refant_id=0):
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch, gaincal=gaincal)
    _fake_imaging(aj, events)
    aj._derived.update(refant=state0.antenna_names[refant_id], refant_id=refant_id)
    geom = so.geometry(state0)
    reads = []
    cache = {}
    ms_of = _FakeMS()

    def read(path, fid, band_halves=False, per_hand=False):
        reads.append(str(path))
        if str(path).endswith("_applycal.tmp.ms") or str(path) == vis:
            return state0
        if str(path) not in cache:
            last = aj._sc["chain"][-1]
            cache[str(path)] = sim.production(ms_of(last.state), geom, last.cand, state0,
                                              last.combine_spw)
        st = cache[str(path)]
        return ms_of.read(st, so.VisSummary(
            time=st.time, obs=st.obs, scan=st.scan, spw=st.spw, a1=st.a1, a2=st.a2, y=st.y, P=st.P,
            antenna_names=st.antenna_names, S=st.S, uvdist_m=st.uvdist_m, y_half=st.y_half,
            P_half=st.P_half))

    monkeypatch.setattr(core, "read_vis_summary", read)
    # no gain table on disk: the two steps that open one
    aj._single_channel_spw_rows = lambda caltable: sorted({int(s) for s in state0.spw})
    aj._put_reference_frequencies = lambda caltable, ref: {"labels": {}, "conflicts": {}, "skipped": {}}
    gaincal_calls = []

    def run_gaincal(**kw):
        gaincal_calls.append(kw)
        return 40, True
    aj._run_gaincal = run_gaincal
    gates = []

    def gate(caltable, state, cand, s_rows, mode=None, per_polarisation=False, history=None):
        gates.append((caltable, cand["label"]))
        return {"table": caltable, "n_rows": 40, "n_flagged": n_gated, "unmatched": 0,
                "per_antenna": {"A00": n_gated}}
    aj._gate_caltable = gate
    monkeypatch.setattr(core, "remove_common_phase", lambda *a, **kw: {})        # no tables on disk
    # stage 0 (made by _make_initial_clean in a real run)
    aj.metrics.append({"iteration": 0, "status": "ok", "dynamic_range": 50.0,
                       "image_path": "clean_iter0.image", "fits_path": "clean_iter0.fits"})
    aj._add_stage({"stage": 0, "label": "no_selfcal", "status": "ok", "data_ms": vis,
                   "stage_ms": None, "solve": None})
    aj._run_data_driven()
    aj._select_best()
    return aj, tasks, events, vis, reads, gaincal_calls, gates


# These settings use gaincal tables, rules A/B and one solution interval per stage.
# test_default_later_stage_rules and the CASA tests check the defaults.
DEV7_LATER = GainCalConfig(phase_solver="casa", h3_rule="ajisai", per_antenna="off")


def test_default_later_stage_rules(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj = _data_run(tmp_path, monkeypatch, state0)[0]
    rules = aj.justification["selfcal"]["rules"]
    assert (rules["phase_solver"], rules["h3_rule"], rules["per_antenna"]) == ("ml", "walk_ab", "on")
    sel = aj._stage(2)["selection"]
    assert sel["h3"]["rule"] == "walk_ab" and sel["chosen"] == sel["h3"]["pick"]
    # the fake summaries carry no band halves: no z_cv, so the stage falls back to gaincal and says why
    assert sel["phase_solver"]["solver"] == "casa" and "band halves" in sel["phase_solver"]["reason"]
    assert sel["per_antenna"]["applicable"] is False
    assert aj._stage(1)["selection"]["h3"]["rule"] is None


def test_bright_source_runs_eb_then_a_short_interval_then_stops(tmp_path, monkeypatch):
    # A 0.001 floor keeps this test of copying and applying gains to two stages. It stops
    # stage 3 (+0.00082). Without the floor, stage 3 is accepted, see
    # test_small_phase_steps_add_no_nearest_candidates
    monkeypatch.setattr(so, "ACCEPT_FLOOR", 0.001)
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj, tasks, events, vis, reads, calls, gates = _data_run(tmp_path, monkeypatch, state0, gaincal=DEV7_LATER)
    interm = aj.workdir / "intermediate"
    # stage 1: copy of the working MS, model predicted into it, read, one solution per EB
    assert ("copy", vis, str(interm / "selfcal_1_applycal.tmp.ms")) in events
    assert reads[0] == str(interm / "selfcal_1_applycal.tmp.ms")
    assert calls[0]["solint"] == "inf" and calls[0]["combine"] == "scan"
    # stage 2: read straight from selfcal_1.ms (it holds its model), a short interval
    assert reads[1] == str(interm / "selfcal_1.ms")
    assert calls[1]["combine"] == "" and calls[1]["solint"].endswith("s")
    assert float(calls[1]["solint"][:-1]) == pytest.approx(12.0 - 6.0 / 40)   # 2 integrations
    # stage 3 evaluated on selfcal_2.ms and not applied
    assert reads[2] == str(interm / "selfcal_2.ms") and len(calls) == 2
    # applycal / split only on the temporary copies; copies removed
    for kw in tasks.named("applycal"):
        assert kw["vis"].endswith("_applycal.tmp.ms")
    assert [kw["outputvis"] for kw in tasks.named("split")] == [
        str(interm / "selfcal_1.ms"), str(interm / "selfcal_2.ms")]
    assert ("rm", str(interm / "selfcal_2_applycal.tmp.ms")) in events
    # records
    assert [m["status"] for m in aj.metrics] == ["ok", "ok", "ok", "rejected"]
    assert aj.justification["best"]["iteration"] == 2
    assert "last accepted stage" in aj.justification["best"]["rule"]
    summary = aj.justification["selfcal"]
    assert summary["accepted_stages"] == [1, 2] and summary["best_stage"] == 2
    assert [s["decision"] for s in summary["stages"]] == ["apply", "apply", "stop"]
    st2 = aj._stage(2)
    assert st2["solve"]["solint_s"] == pytest.approx(12.0)
    assert st2["solve"]["calmode"] == "p" and st2["solve"]["combine"] == ""
    assert st2["label"] == "phase_12s"
    sel = st2["selection"]
    assert sel["decision"] == "apply" and sel["chosen"] == "12s"
    assert {"measured", "candidates", "rule_A", "rule_B", "reason", "g1_gate_applied"} <= set(sel)
    assert sel["g1_gate_applied"]["n_flagged"] == 2
    assert sel["same_data_diagnostics"]["dynamic_range"] == 1e3
    assert set(sel["candidates"][0]["g1"]["antenna_snr_median"]) == set(state0.antenna_names)
    assert "_" not in sel
    # G3 recorded for the accepted stages
    assert set(aj._stage(1)["selection"]["g3"]["per_observation"]) == {"0"}
    assert "g3" in st2["selection"]
    rej = aj._stage(3)
    assert rej["status"] == "rejected" and rej["selection"]["decision"] == "stop"
    assert gates == [(str(interm / "sc1.pcal"), "EB"), (str(interm / "sc2.pcal"), "12s")]
    # the compact summary for a calling pipeline
    cs = aj.selfcal_summary()
    assert cs["mode"] == "data" and cs["best_stage"] == 2
    assert [s["status"] for s in cs["stages"]] == ["ok", "ok", "ok", "rejected"]


def test_too_faint_source_gets_no_self_calibration(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=10, n_scans=2, n_int=10, r=0.15, tau0=None, seed=8)
    aj, tasks, events, vis, reads, calls, gates = _data_run(tmp_path, monkeypatch, state0)
    assert calls == [] and tasks.named("applycal") == []
    assert [m["status"] for m in aj.metrics] == ["ok", "rejected"]
    assert aj.justification["best"]["iteration"] == 0
    assert aj.justification["selfcal"]["accepted_stages"] == []
    assert "G1" in aj.justification["selfcal"]["stop_reason"]
    assert aj.justification["selfcal"]["amplitude_stage"]["attempted"] is False


def test_combined_spws_get_a_derived_spwmap(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=12, n_scans=3, n_int=12, n_spw=2, r=3.0, tau0=300.0, seed=4)
    aj, tasks, events, vis, reads, calls, gates = _data_run(
        tmp_path, monkeypatch, state0, gaincal=GainCalConfig(combine="scan,spw"))
    assert calls[0]["combine"] == "scan,spw"
    assert tasks.named("applycal")[0]["spwmap"] == [[0, 0]]
    assert "observation" not in tasks.named("applycal")[0]
    assert aj._stage(1)["solve"]["applycal"]["spwmap"] == [0, 0]
    assert aj._stage(1)["solve"]["applycal"]["spwmap_per_observation"] == {"0": [0, 0]}
    assert aj.justification["selfcal"]["spwmap"] == [0, 0]


def test_spwmap_comes_from_the_labels_gaincal_wrote(tmp_path, monkeypatch):
    """When concat merges two EBs of one setup, gaincal labels them
    spw 0 and spw 1 (CASA 6.5.1, tests/test_casa_spwmap.py): no single spwmap serves both, so
    applycal runs per observation; a configured spwmap that disagrees is warned about."""
    a, pa = sim.simulate(n_ant=12, n_scans=3, n_int=12, n_spw=2, r=3.0, tau0=300.0, seed=4)
    b, pb = sim.simulate(n_ant=12, n_scans=3, n_int=12, n_spw=2, r=3.0, tau0=300.0, seed=5,
                         obs_offset=1e5)
    state0, _ = sim.concat([(a, pa), (b, pb)])
    labels = {0: [0], 1: [1]}
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch,
                                       gaincal=GainCalConfig(combine="scan,spw", spwmap=(0, 0)))
    _fake_imaging(aj, events)
    aj._derived.update(refant=state0.antenna_names[0], refant_id=0)
    aj._caltable_spw_labels = lambda table: labels
    geom = so.geometry(state0)
    ms_of = _FakeMS()

    def read(path, fid, band_halves=False, per_hand=False):
        if str(path).endswith("_applycal.tmp.ms") or str(path) == vis:
            return state0
        last = aj._sc["chain"][-1]
        st = sim.production(ms_of(last.state), geom, last.cand, state0, last.combine_spw)
        return ms_of.read(st, so.VisSummary(
            time=st.time, obs=st.obs, scan=st.scan, spw=st.spw, a1=st.a1, a2=st.a2, y=st.y, P=st.P,
            antenna_names=st.antenna_names, S=st.S, uvdist_m=st.uvdist_m))
    monkeypatch.setattr(core, "read_vis_summary", read)
    def gate(caltable, state, cand, s_rows, mode=None, per_polarisation=False, history=None):
        return {"n_rows": 40, "n_flagged": 0}

    aj._gate_caltable = gate
    monkeypatch.setattr(core, "remove_common_phase", lambda *a, **kw: {})        # no tables on disk
    aj.metrics.append({"iteration": 0, "status": "ok", "dynamic_range": 50.0,
                       "image_path": "clean_iter0.image", "fits_path": "clean_iter0.fits"})
    aj._add_stage({"stage": 0, "label": "no_selfcal", "status": "ok", "data_ms": vis,
                   "stage_ms": None, "solve": None})
    with pytest.warns(UserWarning, match="does not match the spw labels"):
        aj._run_data_driven()
    first = [kw for kw in tasks.named("applycal")][:2]
    assert [(kw["observation"], kw["spwmap"]) for kw in first] == [("0", [[0, 0]]), ("1", [[1, 1]])]
    applied = aj._stage(1)["solve"]["applycal"]
    assert applied["spwmap"] == [] and applied["spwmap_per_observation"] == {"0": [0, 0],
                                                                             "1": [1, 1]}
    rec = aj._stage(1)["selection"]["spwmap"]
    assert rec["global"] is None and rec["label"] == {0: 0, 1: 1}
    assert rec["configured"] == [0, 0] and "configured_warning" in rec
    assert aj.justification["selfcal"]["spwmap"] is None


def test_all_solutions_gated_stops_the_loop(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, seed=3)
    aj, tasks, events, vis, reads, calls, gates = _data_run(tmp_path, monkeypatch, state0,
                                                            n_gated=40)
    assert len(calls) == 1 and tasks.named("applycal") == []
    assert [m["status"] for m in aj.metrics] == ["ok", "rejected"]
    assert "no usable solution" in aj.justification["selfcal"]["stop_reason"]


# ---------------------------------------------------------------------------
# Entry point for a calling pipeline's measurement self-cal
# ---------------------------------------------------------------------------
def test_selfcal_measurement_configuration(existing_vis, tmp_path, monkeypatch):
    seen = {}

    def fake_run(self):
        seen["cfg"] = self.cfg
        return self
    monkeypatch.setattr(AJISAI, "run", fake_run)
    aj = selfcal_measurement(existing_vis, results_dir=str(tmp_path / "m"), refant="DA41",
                             imaging=ImagingConfig(cell="6.2mas", imsize=(512,), final_depth=()),
                             gaincal=GainCalConfig(combine="scan,spw", spwmap=(0, 0, 0, 0)))
    cfg = seen["cfg"]
    assert isinstance(aj, AJISAI)
    assert cfg.schedule.mode == "data" and cfg.schedule.amplitude == "never"
    assert cfg.caller == "asebi" and cfg.relabel_j2000_to_icrs is False
    assert cfg.refant_strategy == "manual" and cfg.refant_manual == "DA41"
    assert cfg.gaincal.spwmap == (0, 0, 0, 0) and cfg.imaging.cell == "6.2mas"
    default = selfcal_measurement(existing_vis, results_dir=str(tmp_path / "n"))
    assert default.cfg.imaging.final_depth == ()
    AJISAI(cfg)._validate_inputs()


def test_gain_plot_failure_does_not_fail_the_run(tmp_path, monkeypatch):
    """plotms needs a DISPLAY; on a headless server it raises: warn and go on."""
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)

    class NoDisplay:
        @staticmethod
        def plotms(**kw):
            raise RuntimeError("ERROR: DISPLAY environment variable is not set!")
    monkeypatch.setattr(core, "casaplotms", NoDisplay)
    monkeypatch.setattr(core, "_display_available", lambda: True)    # a display that answers, plotms still fails
    with pytest.warns(UserWarning, match="plotms failed"):
        aj._plot_gain_table("sc1.pcal", 1, SelfcalStep("p", "inf", label="phase_EB"))
    aj._plot_gain_table("sc2.pcal", 2, SelfcalStep("p", "inf", label="phase_EB"))  # warned once


def test_gain_plots_skipped_without_an_answering_display(tmp_path, monkeypatch):
    """No display that answers: plotms is never called (it would hang), one warning."""
    aj, tasks, events, vis = _pipeline(tmp_path, monkeypatch)

    class Hangs:
        @staticmethod
        def plotms(**kw):
            raise AssertionError("plotms must not be called without a display")
    monkeypatch.setattr(core, "casaplotms", Hangs)
    monkeypatch.setattr(core, "_display_available", lambda: False)
    with pytest.warns(UserWarning, match="no X display"):
        aj._plot_gain_table("sc1.pcal", 1, SelfcalStep("p", "inf", label="phase_EB"))
    aj._plot_gain_table("sc2.pcal", 2, SelfcalStep("p", "inf", label="phase_EB"))  # warned once


def test_spw_policy_auto_stage_1_per_spw_then_combined_then_constants(tmp_path, monkeypatch):
    """With several spws, stage 1 is solved per spw (and per
    polarisation when the per-polarisation SNR passes G1), the shorter stages with the spws combined
    (combine 'spw', spwmap from the labels, the per-baseband and per-spw alternatives scored on the
    held-out rows), and the per-spw constants are re-measured once after the short stages."""
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, n_spw=2, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj, tasks, events, vis, reads, calls, gates = _data_run(tmp_path, monkeypatch, state0)
    summary = aj.justification["selfcal"]
    assert summary["spw_policy"] == "auto" and summary["spw_policy_override"] is None
    assert summary["combine_spw"] == "all" and "constants stage" in summary["spw_rule"]
    modes = [s["spw_mode"] for s in summary["stages"]]
    assert modes[0] == "spw" and modes[1] == "all"
    # stage 1: per spw, per polarisation (SNR / sqrt 2 passes G1)
    assert calls[0]["combine"] == "scan" and calls[0]["gaintype"] == "G"
    sel1 = aj._stage(1)["selection"]
    assert sel1["gaintype"] == "G" and sel1["per_polarisation"]["used"]
    assert sel1["spw_mode"]["default"] == "spw" and sel1["spw_mode"]["alternatives"] == {}
    assert aj._stage(1)["solve"]["spw_mode"] == "spw" and aj._stage(1)["solve"]["spw_groups"] is None
    assert aj._stage(1)["solve"]["applycal"]["spwmap"] == []
    # stage 2: combined, gaintype T, the alternatives scored (no baseband information: bb not scored)
    assert calls[1]["combine"] == "spw" and calls[1]["gaintype"] == "T"
    sel2 = aj._stage(2)["selection"]
    assert sel2["spw_mode"]["default"] == "all" and sel2["spw_mode"]["chosen"] == "all"
    assert sel2["spw_mode"]["alternatives"]["bb"] == {"scored": False,
                                                      "reason": "no baseband information, or one baseband"}
    assert sel2["spw_mode"]["alternatives"]["spw"]["scored"] and not sel2["spw_mode"]["alternatives"]["spw"]["adopt"]
    assert aj._stage(2)["solve"]["spw_mode"] == "all" and aj._stage(2)["solve"]["combine"] == "spw"
    assert aj._stage(2)["solve"]["applycal"]["spwmap"] == [0, 0]
    # the constants stage after the loop: one solution per EB per spw, not counted in the stage limit
    cs = summary["constants_stage"]
    # An accepted constants stage is followed by separate re-solves.
    rs = summary["resolve_stages"]
    assert summary["stages"][cs["stage"] - 1]["constants"] is True
    assert len(summary["stages"]) == cs["stage"] + len(rs["stages"])
    assert all(s["constants"] and s["resolve"] == j + 1 for j, s in enumerate(summary["stages"][cs["stage"]:]))
    assert rs["attempted"] is (cs["decision"] == "apply") and len(rs["stages"]) <= rs["max"] == 5
    last = aj._stage(cs["stage"])
    assert last["selection"]["constants_stage"] and last["selection"]["candidates"][0]["kind"] == "eb"
    assert [c["kind"] for c in last["selection"]["candidates"]] == ["eb"]
    assert modes[-1] == "spw"
    assert cs["decision"] in ("apply", "stop")


def test_spw_policy_forced_by_combine_or_spw_mode(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=12, n_scans=3, n_int=12, n_spw=2, r=3.0, tau0=300.0, seed=4)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    aj, *_ = _data_run(tmp_path / "a", monkeypatch, state0, gaincal=GainCalConfig(combine="scan,spw"))
    summary = aj.justification["selfcal"]
    assert summary["spw_policy"] == "all" and summary["spw_policy_override"] == "gaincal.combine includes 'spw'"
    assert all(s["spw_mode"] == "all" for s in summary["stages"])
    assert summary["constants_stage"] == {"attempted": False, "reason": "spw policy 'all'"}
    aj, *_ = _data_run(tmp_path / "b", monkeypatch, state0, gaincal=GainCalConfig(spw_mode="spw"))
    summary = aj.justification["selfcal"]
    assert summary["spw_policy"] == "spw" and summary["spw_policy_override"] == "gaincal.spw_mode"
    assert all(s["spw_mode"] == "spw" for s in summary["stages"])
    (tmp_path / "fake.ms").mkdir()
    with pytest.raises(ValueError, match="spw_mode"):
        AJISAI(AJISAIConfig(vis=str(tmp_path / "fake.ms"), gaincal=GainCalConfig(spw_mode="bb")))._validate_inputs()


def test_one_spw_has_nothing_to_combine(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj, *_ = _data_run(tmp_path, monkeypatch, state0)
    summary = aj.justification["selfcal"]
    assert [s["spw_mode"] for s in summary["stages"]] == ["spw", "spw", "spw"]
    assert summary["constants_stage"] == {"attempted": False, "reason": "one spectral window"}


def test_resolve_stages_repeat_while_accepted_and_stop_at_the_cap(monkeypatch):
    """Re-solve the per-EB constants against the newest model while G2
    accepts, at most RESOLVE_MAX times; not attempted when the constants stage was not applied."""
    from ajisai import solint as so

    class Fake:
        def __init__(self, decisions):
            self.decisions, self.calls, self._sc = list(decisions), [], {}

        def _data_stage(self, k, constants=False, resolve=0):
            self.calls.append((k, constants, resolve))
            return self.decisions.pop(0), f"stage {k}"

    run = core.AJISAI._resolve_stages
    f = Fake(["apply", "apply", "stop"])
    summ = {"stages": []}
    out = run(f, 4, "apply", summ)
    assert f.calls == [(5, True, 1), (6, True, 2), (7, True, 3)] and len(summ["stages"]) == 3
    assert out["attempted"] and [s["decision"] for s in out["stages"]] == ["apply", "apply", "stop"]
    assert "re-solve 3 not accepted" in out["reason"]
    f = Fake(["apply"] * 10)
    out = run(f, 4, "apply", {"stages": []})
    assert len(f.calls) == so.RESOLVE_MAX == 5 and "limit of 5" in out["reason"]
    f = Fake([])
    out = run(f, 4, "stop", {"stages": []})
    assert f.calls == [] and out["attempted"] is False and out["stages"] == []


def test_dr_veto_stops_a_held_out_accepted_stage_whose_image_dr_falls(tmp_path, monkeypatch):
    """Stage 2 passes the held-out test, but its image's dynamic range is below
    stage 1's: it is recorded as rejected (with its image statistics), not applied (its MS removed, no chain entry),
    and the loop stops; stage 1 stays the best stage. A stage whose DR does not fall is applied as before."""
    import os
    import sys
    mod = sys.modules[__name__]
    real = mod._fake_imaging
    drs = {"clean_sc1": 900.0, "clean_sc2": 899.0}

    def fake(aj, events, n_solutions=12):
        real(aj, events, n_solutions)
        def stats(base, nterms, fits):
            dr = drs.get(os.path.basename(str(base)), 1e3)
            return {"peak_jy_beam": dr * 1e-5, "rms_jy_beam": 1e-5, "snr": dr, "dynamic_range": dr,
                    "bmaj_arcsec": 0.2, "bmin_arcsec": 0.15, "rms_info": {}}
        aj._export_and_stats = stats
    monkeypatch.setattr(mod, "_fake_imaging", fake)
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj, tasks, events, vis, reads, calls, gates = _data_run(tmp_path, monkeypatch, state0, gaincal=DEV7_LATER)
    interm = aj.workdir / "intermediate"
    st2 = aj._stage(2)
    assert st2["status"] == "rejected" and st2["selection"]["decision"] == "stop"
    v = st2["selection"]["dr_veto"]
    assert v["veto"] and v["dr_before"] == 900.0 and v["dr_after"] == 899.0
    assert "corrected held-out improvement" in st2["reason"] and "DR veto" in st2["reason"]
    assert st2["image"] and st2["stage_ms"] is None and st2["solve"]["table"].endswith("sc2.pcal")
    assert ("rm", str(interm / "selfcal_2.ms")) in events
    assert [m["status"] for m in aj.metrics] == ["ok", "ok", "rejected"]
    assert aj.metrics[-1]["dynamic_range"] == 899.0 and aj.metrics[-1]["selfcal_ms"] is None
    assert [s.stage for s in aj._sc["chain"]] == [1]
    assert aj.justification["best"]["iteration"] == 1
    assert [s["decision"] for s in aj.justification["selfcal"]["stages"]] == ["apply", "stop"]
    # without a fall the same run applies stage 2 (and stage 1 is never compared)
    drs.update({"clean_sc1": 900.0, "clean_sc2": 900.0})
    (tmp_path / "b").mkdir()
    aj2 = _data_run(tmp_path / "b", monkeypatch, state0, gaincal=DEV7_LATER)[0]
    assert aj2._stage(2)["status"] == "ok" and aj2._stage(2)["selection"]["dr_veto"]["veto"] is False
    assert aj2._stage(1)["selection"]["dr_veto"]["applies"] is False


def test_dr_vetoed_stage_leaves_the_run_records_of_the_applied_stages(tmp_path, monkeypatch):
    """A stage rejected by the DR veto has its stage MS removed and is not
    applied, so (a) its solve record does not name the removed MS as its stage MS, (b) the run summary's spwmap stays
    that of the last applied stage (here stage 1, solved per spw: None) instead of the vetoed combined-spw table's
    [0, 0], and (c) the rule is listed with the other rules of the summary."""
    import os
    import sys
    mod = sys.modules[__name__]
    real = mod._fake_imaging
    drs = {"clean_sc1": 900.0, "clean_sc2": 899.0}

    def fake(aj, events, n_solutions=12):
        real(aj, events, n_solutions)

        def stats(base, nterms, fits):
            dr = drs.get(os.path.basename(str(base)), 1e3)
            return {"peak_jy_beam": dr * 1e-5, "rms_jy_beam": 1e-5, "snr": dr, "dynamic_range": dr,
                    "bmaj_arcsec": 0.2, "bmin_arcsec": 0.15, "rms_info": {}}
        aj._export_and_stats = stats
    monkeypatch.setattr(mod, "_fake_imaging", fake)
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, n_spw=2, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj = _data_run(tmp_path, monkeypatch, state0, gaincal=DEV7_LATER)[0]
    st2 = aj._stage(2)
    assert st2["status"] == "rejected" and st2["selection"]["dr_veto"]["veto"]
    assert st2["selection"]["spwmap"]["global"] == [0, 0]          # the vetoed stage solved the spws combined
    assert st2["solve"]["stage_ms"] is None
    assert st2["solve"]["stage_ms_removed"] == str(aj.workdir / "intermediate" / "selfcal_2.ms")
    summary = aj.justification["selfcal"]
    assert summary["accepted_stages"] == [1]
    assert summary["spwmap"] is None and summary["spwmap_record"] is None
    assert "dr_veto" in summary["rules"]
    assert "vetoes" in aj.justification["best"]["rule"]


# ---------------------------------------------------------------------------
# Held-out acceptance off: acceptance="same_data_snr"
# ---------------------------------------------------------------------------
def test_same_data_snr_decision_is_a_strict_rise():
    d = so.same_data_snr_decision(1, 50.0, 60.0)
    assert d["accept"] is True and d["veto"] is False and d["applies"] is True and d["change"] == pytest.approx(0.2)
    d = so.same_data_snr_decision(2, 100.0, 100.0)
    assert d["accept"] is False and d["veto"] is True and "did not rise" in d["reason"]
    assert so.same_data_snr_decision(3, 100.0, 99.0)["accept"] is False
    for b, a in ((None, 5.0), (5.0, None), (float("nan"), 5.0), (5.0, float("inf"))):
        d = so.same_data_snr_decision(1, b, a)
        assert d["accept"] is False and d["veto"] is True and "no finite" in d["reason"]
    d = so.same_data_snr_decision(1, 0.0, 5.0)
    assert d["accept"] is True and d["change"] is None


def test_acceptance_option_is_validated(existing_vis):
    assert AJISAIConfig(vis=existing_vis).acceptance == "heldout"
    AJISAI(AJISAIConfig(vis=existing_vis, acceptance="same_data_snr"))._validate_inputs()
    with pytest.raises(ValueError, match="acceptance must be one of"):
        AJISAI(AJISAIConfig(vis=existing_vis, acceptance="snr"))._validate_inputs()
    with pytest.raises(ValueError, match="schedule.mode='data' only"):
        AJISAI(AJISAIConfig(vis=existing_vis, acceptance="same_data_snr",
                            schedule=SelfcalSchedule(mode="fixed")))._validate_inputs()


def _same_data_run(tmp_path, monkeypatch, drs, state0, acceptance="same_data_snr"):
    """_data_run with the image statistics of every stage given by ``drs`` ({image base name: dynamic range})."""
    import dataclasses
    import os
    import sys
    mod = sys.modules[__name__]
    real_fake, real_pipe = mod._fake_imaging, mod._pipeline

    def fake(aj, events, n_solutions=12):
        real_fake(aj, events, n_solutions)

        def stats(base, nterms, fits):
            dr = drs.get(os.path.basename(str(base)), 1e3)
            return {"peak_jy_beam": dr * 1e-5, "rms_jy_beam": 1e-5, "snr": dr, "dynamic_range": dr,
                    "bmaj_arcsec": 0.2, "bmin_arcsec": 0.15, "rms_info": {}}
        aj._export_and_stats = stats

    def pipe(*a, **k):
        out = real_pipe(*a, **k)
        out[0].cfg = dataclasses.replace(out[0].cfg, acceptance=acceptance)
        return out
    monkeypatch.setattr(mod, "_fake_imaging", fake)
    monkeypatch.setattr(mod, "_pipeline", pipe)
    return _data_run(tmp_path, monkeypatch, state0, gaincal=DEV7_LATER)[0]


def test_same_data_acceptance_does_not_apply_a_candidate_that_cannot_be_scored(tmp_path, monkeypatch):
    """As without a candidate that passes G1: the held-out decision stands."""
    from tests.test_heldout_rules import _weak_half
    aj = _same_data_run(tmp_path, monkeypatch, {"clean_sc1": 900.0, "clean_sc2": 900.0}, _weak_half(1.0 / 2048))
    st = aj._stage(1)
    assert st["status"] == "rejected" and "cannot be scored" in st["selection"]["reason"]
    assert st["selection"]["decision"] == st["selection"]["acceptance"]["heldout_would_be"]["decision"] == "skip"


def test_same_data_acceptance_replaces_the_held_out_decision_and_records_it(tmp_path, monkeypatch):
    """With acceptance="same_data_snr" a stage is applied when the image S/N of the same data rises (stage 1 against
    the first image, later stages against the previous applied stage), whatever the held-out test says; the held-out
    decision is still measured and kept in selection.acceptance.heldout_would_be. A stage whose S/N does not rise is
    recorded as rejected (stage 1: skipped; later: stop)."""
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    # the default run (held-out): the same data and statistics, for the held-out decisions
    (tmp_path / "h").mkdir()
    held = _same_data_run(tmp_path / "h", monkeypatch, {"clean_sc1": 900.0, "clean_sc2": 900.0, "clean_sc3": 900.0},
                          state0, acceptance="heldout")
    assert held.justification["selfcal"]["rules"]["acceptance_mode"] == "heldout"
    assert "acceptance" not in held._stage(1)["selection"]
    # same-data: stage 1 rises (50 -> 900) and applies; stage 2 does not rise (900 -> 900): rejected, stop
    aj = _same_data_run(tmp_path, monkeypatch, {"clean_sc1": 900.0, "clean_sc2": 900.0}, state0)
    summ = aj.justification["selfcal"]
    assert summ["rules"]["acceptance_mode"] == "same_data_snr"
    st1, st2 = aj._stage(1), aj._stage(2)
    assert st1["status"] == "ok" and st1["selection"]["acceptance"]["mode"] == "same_data_snr"
    assert st1["selection"]["dr_veto"]["accept"] is True
    would = st1["selection"]["acceptance"]["heldout_would_be"]
    assert would["decision"] == held._stage(1)["selection"]["decision"] and would["reason"]
    assert st2["status"] == "rejected" and st2["selection"]["decision"] == "stop"
    assert st2["selection"]["dr_veto"]["accept"] is False and "same-data acceptance" in st2["reason"]
    assert [s["decision"] for s in summ["stages"]] == ["apply", "stop"] and summ["accepted_stages"] == [1]


def test_same_data_acceptance_applies_a_stage_the_held_out_test_would_stop(tmp_path, monkeypatch):
    """The 8-antenna, short-coherence data: the held-out test applies stages 1-2 and stops at stage 3. With a rising
    image S/N the same-data acceptance applies stage 3 as well (the chosen interval is solved), says so in the stage's
    reason and keeps the held-out decision in selection.acceptance.heldout_would_be."""
    state0, _ = sim.simulate(n_ant=8, n_scans=3, n_int=10, r=1.5, tau0=50.0, beta=1.0, seed=11)
    rising = {"clean_sc1": 900.0, "clean_sc2": 910.0, "clean_sc3": 920.0, "clean_sc4": 930.0}
    aj = _same_data_run(tmp_path, monkeypatch, rising, state0)
    sel = aj._stage(3)["selection"]
    would = sel["acceptance"]["heldout_would_be"]
    assert would["decision"] == "stop" and would["reason"]
    assert aj._stage(3)["status"] == "ok" and sel["decision"] == "apply"
    assert "held-out acceptance off" in sel["reason"] and "would have said stop" in sel["reason"]
    assert [aj._stage(k)["status"] for k in (1, 2, 3)] == ["ok", "ok", "ok"]
    assert [s.stage for s in aj._sc["chain"]][:3] == [1, 2, 3]


def test_same_data_acceptance_skips_stage_one_that_does_not_rise(tmp_path, monkeypatch):
    state0, _ = sim.simulate(n_ant=16, n_scans=4, n_int=20, r=3.0, tau0=200.0, beta=1.0, seed=3)
    aj = _same_data_run(tmp_path, monkeypatch, {"clean_sc1": 50.0, "clean_sc2": 60.0}, state0)
    st1 = aj._stage(1)
    assert st1["status"] == "rejected" and st1["selection"]["decision"] == "skip"
    assert aj.justification["selfcal"]["stages"][0]["decision"] == "skip"
    assert aj.justification["selfcal"]["stages"][1]["decision"] in ("apply", "stop", "skip")


def test_data_loop_preserves_second_reference_row(tmp_path, monkeypatch):
    vs, _ = sim.simulate(n_ant=8, n_scans=2, n_int=8, r=6., tau0=200., beta=1., seed=3)
    vs.antenna_names[:2] = ["X", "X"]
    aj = _data_run(tmp_path, monkeypatch, vs, gaincal=DEV7_LATER, refant_id=1)[0]
    stage = aj._stage(1)
    assert stage["solve"]["refant"] == "X" and stage["solve"]["gaincal_refant"] == "1"
    assert stage["selection"]["refant_id"] == stage["solve"]["refant_id"] == 1
    rates = stage["selection"]["measured"]["r"]
    assert rates["per_antenna_id"][1] == rates["per_antenna"]["X"]
    assert len(rates["unit_per_antenna_id"]) == vs.n_ant


def test_phase_solve_requires_the_initial_row():
    from types import SimpleNamespace
    aj = object.__new__(core.AJISAI)
    aj._derived = {"refant": "A"}
    with pytest.raises(ValueError, match="refant_id"):
        aj._refant_index(SimpleNamespace(antenna_names=["A"]))
