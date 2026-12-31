"""Stage flag counts and visibility weights on small arrays."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import core, diagnostics, ms_utils, solint
from ajisai.diagnostics import (
    INTERPOLATED, OWN, PREVIOUS, FlagHistory, GainIndex, classify_rows,
    correction_reach, flag_reasons,
)


def test_flag_origins_follow_the_first_surviving_transition():
    history = FlagHistory()
    flags = np.zeros((2, 1, 9), bool)
    flags[..., :2] = True
    flags[0, :, 2] = True
    flags[..., 6] = True
    history.snapshot("solve", flags)
    flags[..., 1:3] = True
    history.snapshot("g1", flags)
    flags[..., 2:4] = True
    history.snapshot("zcv", flags)
    flags[..., 1:5] = True
    history.snapshot("assignment", flags)
    flags[..., 5] = True
    flags[..., 6] = False
    flags[1, :, 7] = True
    snr = np.ones_like(flags, float)
    snr[..., 0] = 0
    gains = np.ones_like(flags, complex)
    obs = np.arange(9) % 2
    spw = np.arange(9) % 3
    old = core.flagged_solution_fractions(obs, spw, flags, snr, gains)
    empty = core.placeholder_rows(flags, snr, gains)
    rec = flag_reasons(history, flags, empty)
    assert rec["no_data"] == {"count": 1, "fraction": 1 / 9}
    assert rec["n_solutions"] == sum(x["n_solutions"] for x in old) == 8
    assert sum(rec["counts"].values()) == rec["n_flagged"] == sum(x["n_flagged"] for x in old)
    assert rec["counts"] == dict(solve=1, g1=1, zcv=1, assignment=1, other=1)
    assert sum(rec["fractions"].values()) == rec["fraction"] == 5 / 8
    assert json.loads(json.dumps(rec, allow_nan=False)) == rec
    order = [4, 3, 1, 4, 0]
    history.reorder(order)
    expanded = flag_reasons(history, flags[..., order], empty[order])
    assert expanded["counts"] == dict(solve=1, g1=0, zcv=1, assignment=2, other=0)


def test_only_placeholders():
    rec = flag_reasons(FlagHistory(), [True], [True])
    assert rec["no_data"]["fraction"] == 1
    assert rec["n_flagged"] == 0 and rec["fraction"] is None
    assert list(rec["fractions"].values()) == [None] * 5


def _table(maps=None):
    # A gap shared by both antennas, one flagged solution and a second observation
    # in which the second antenna has no usable solution.
    return GainIndex([0, 2, 6, 8, 0, 2, 6, 8, 16, 16],
                     [0] * 8 + [1, 1], [0] * 10, [0] * 4 + [1] * 4 + [0, 1],
                     [False] * 6 + [True, False, False, True], [2] * 10, maps)


@pytest.mark.parametrize("interp", ["linearPDperobs", "nearestPDperobs", "linearperobsflag", "nearestperobsflag"])
def test_brackets_edges_and_observations(interp):
    t = [0, 1, 2, 3, 3.5, 6, 7, 8, 16]
    a, b, obs = [0] * len(t), [1] * len(t), [0] * 8 + [1]
    actual = classify_rows([_table()], interp, t, obs, 0, a, b)
    if interp.startswith("nearest"):
        assert actual.tolist() == [OWN, OWN, OWN, OWN, OWN, PREVIOUS, PREVIOUS, OWN, PREVIOUS]
    else:
        assert actual.tolist() == [OWN, OWN, OWN, PREVIOUS, PREVIOUS, PREVIOUS, PREVIOUS, OWN, PREVIOUS]
    assert classify_rows([_table()], interp, [8], [1], 0, [1], [0])[0] == PREVIOUS
    assert classify_rows([_table()], interp.replace("perobs", ""), [8], [1], 0, [1], [0])[0] == OWN


@pytest.mark.parametrize("interp", ["linearPDperobs", "nearestperobs"])
def test_zero_gain_intervals_and_one_missing_or_flagged_solution(interp):
    time = np.repeat([0., 4., 8.], 3)
    ant = np.tile([0, 1, 2], 3)
    middle = (ant == 1) & (time == 4)
    clear = np.zeros(time.size, bool)
    # Each slot contains two integrations on all three baselines.
    t = np.repeat([-1., 1., 3., 5., 7., 9.], 3)
    a, b = np.tile([0, 0, 1], 6), np.tile([1, 2, 2], 6)
    obs = np.zeros(t.size, int)
    interval = np.full(t.size, 2.)
    block = (0, t, obs, a, b, [(0, np.ones(t.size))], interval)

    def table(keep, flags):
        zeros = np.zeros(keep.sum(), int)
        return GainIndex(time[keep], zeros, zeros, ant[keep], flags[keep], zeros)

    full = table(~clear, clear)
    reach = correction_reach([full], interp, [block])
    assert reach["total"]["fractions"] == dict(own=1., interpolated=0., previous=0.)
    affected = (a == 1) | (b == 1)
    in_slot = np.abs(t - 4) < 2
    dropped = classify_rows([table(~middle, clear)], interp, t, obs, 0, a, b, interval=interval)
    np.testing.assert_array_equal(dropped, np.where(affected & in_slot, INTERPOLATED, OWN))
    flagged = classify_rows([table(~clear, middle)], interp, t, obs, 0, a, b, interval=interval)
    required = (t > 0) & (t < 8) if interp.startswith("linear") else in_slot
    np.testing.assert_array_equal(flagged, np.where(affected & required, PREVIOUS, OWN))


@pytest.mark.parametrize("interp", ["linearperobs", "nearestperobs"])
def test_slot_tolerance_uses_each_integration_and_falls_back_to_the_smallest_spacing(interp):
    offset = 4e-5
    table = GainIndex([0., offset, 8., 8.], [0] * 4, [0] * 4, [0, 1, 0, 1], [False] * 4)
    rows = ([0.] * 5, [0] * 5, 0, [0] * 5, [1] * 5)
    intervals = [2., 2 * offset, offset, 0., -1.]
    status = classify_rows([table], interp, *rows, interval=intervals)
    assert status.tolist() == [OWN, OWN, INTERPOLATED, INTERPOLATED, INTERPOLATED]
    assert np.all(classify_rows([table], interp, *rows) == INTERPOLATED)


def test_slots_include_all_antennas_in_the_mapped_window_and_selected_observations():
    # Only a third antenna records the interior times.
    table = GainIndex([0, 16, 0, 16, 4, 12, 14], [0] * 6 + [1], [2] * 5 + [0, 2],
                      [0, 0, 1, 1, 2, 2, 2], [False] * 4 + [True] * 3, maps={"global": [2]})
    rows = ([4, 12, 14], [0] * 3, 0, [0] * 3, [1] * 3)
    assert classify_rows([table], "linearperobs", *rows).tolist() == [INTERPOLATED, OWN, OWN]
    assert classify_rows([table], "linear", *rows).tolist() == [INTERPOLATED] * 3


@pytest.mark.parametrize("interp", ["linearPDperobs", "nearestperobs"])
def test_bridged_interval_and_weight_by_baseline(interp):
    table = GainIndex([0, 4, 0, 2, 4], [0] * 5, [0] * 5, [0, 0, 3, 3, 3],
                      [False] * 5, [0] * 5, {"global": [0, 0]})
    block = (1, [0, 2, 4], [0] * 3, np.array([0, 0, 3]), np.array([3, 3, 1]), [(0, [1, 3, 4])])
    got = correction_reach([table], interp, iter([block, block]))
    total = {"weight": 16., "fractions": {"own": .125, "interpolated": .375, "previous": .5}}
    assert got["total"] == got["by_spw"]["1"] == got["by_antenna"]["3"] == total
    assert got["by_antenna"]["0"]["fractions"]["interpolated"] == .75
    assert got["by_antenna"]["1"]["fractions"]["previous"] == 1
    assert got["by_uv"] is None
    assert json.loads(json.dumps(got, allow_nan=False)) == got


@pytest.mark.parametrize("factor", [2., 10.])
def test_uv_edges_and_weighted_classes(factor):
    # Give every interior edge a different weight. The two outliers have no weight.
    edges = factor ** np.arange(13)
    lengths = np.r_[.1, 0., 1., 1.5, edges[1:], factor ** 13]
    weights = np.r_[0., 1., 2., 3., np.arange(1., 13.), 0.]
    n = lengths.size
    table = GainIndex([0, 4, 0, 2, 4], [0] * 5, [0] * 5, [0, 0, 1, 1, 1], [False] * 5)
    t, a2 = np.zeros(n), np.ones(n, int)
    t[2] = 2.  # Missing slot at the first antenna.
    a2[3] = 2  # No gain for the second antenna.
    vs = solint.VisSummary(time=t, obs=np.zeros(n), scan=np.zeros(n), spw=np.zeros(n),
                           a1=np.zeros(n), a2=a2, y=np.ones(n), P=np.ones(n), antenna_names=list("abc"),
                           interval=np.ones(n), w=weights, uvdist_m=lengths,
                           spw_freq_hz={0: 1000 * ms_utils.SPEED_OF_LIGHT_M_S})
    record = correction_reach([table], "linear", summary=vs)
    uv = record["by_uv"]
    np.testing.assert_array_equal(uv["edges_klambda"], edges)
    bins = uv["bins"]
    assert [b["weight"] for b in bins] == [6, *range(1, 11), 23]
    assert bins[0]["fractions"] == dict(own=1 / 6, interpolated=2 / 6, previous=3 / 6)
    assert all(b["fractions"]["own"] == 1 for b in bins[1:])
    assert all(b["weight_fraction"] == b["weight"] / record["total"]["weight"] for b in bins)
    assert sum(b["weight_fraction"] for b in bins) == pytest.approx(1.)
    assert json.loads(json.dumps(record, allow_nan=False)) == record


def test_uv_exact_boundary_and_adjacent_lengths():
    boundary = 32.
    uv = [1., np.nextafter(boundary, 0.), boundary, np.nextafter(boundary, np.inf), 4096.]
    block = (0, [0] * 5, [0] * 5, [0] * 5, [1] * 5, [(0, [1., 2., 4., 8., 16.])], None, uv)
    bins = correction_reach([_table()], "linear", [block])["by_uv"]["bins"]
    assert bins[4]["weight"] == 2.
    assert bins[5]["weight"] == 12.


@pytest.mark.parametrize("fail_read", [None, 1, 2])
def test_uv_large_input_uses_one_range_across_reads(monkeypatch, fail_read):
    monkeypatch.setattr(diagnostics, "_BLOCK_ROWS", 1)
    monkeypatch.setattr(core, "_gain_diagnostics", lambda *args: ({}, _table()))
    reads = []

    def blocks(vis, field):
        reads.append(1)
        for length, weight in [(2., 1.), (4., 3.), (1., 2.), (None, 0.)]:
            if length == 4. and len(reads) == fail_read:
                length = None
            yield 0, [0], [0], [0], [1], [(0, [weight])], None, None if length is None else [length]

    monkeypatch.setattr(core, "visibility_weight_blocks", blocks)
    selection = {}
    core._stage_diagnostics(selection, None, None, [(None, None)], "nearest", {})
    record = selection["correction_reach"]
    assert len(reads) == 2
    assert record["total"]["weight"] == 6.
    if fail_read:
        assert record["by_uv"] is None
    else:
        bins = record["by_uv"]["bins"]
        assert [bins[i]["weight"] for i in (0, 6, 11)] == [2., 1., 3.]


def test_uv_single_positive_length_and_empty_bins():
    block = (0, [0] * 3, [0] * 3, [0] * 3, [1] * 3, [(0, [1., 2., 3.])], None, [0., 5., 5.])
    uv = correction_reach([_table()], "nearest", [block])["by_uv"]
    assert uv["edges_klambda"] == [5.] * 13
    assert [b["weight"] for b in uv["bins"]] == [1.] + [0.] * 10 + [5.]
    for empty in uv["bins"][1:-1]:
        assert empty["weight_fraction"] == 0
        assert empty["fractions"] == dict(own=None, interpolated=None, previous=None)


@pytest.mark.parametrize("distances, frequencies", [
    (None, {0: 1., 1: 2.}), ([1., 2.], None), ([1., 2.], {0: 1.}),
    ([1., np.nan], {0: 1., 1: 2.}), ([1., 2.], {0: 1., 1: 0.}), ([0., 0.], {0: 1., 1: 2.}),
])
def test_missing_uv_range_leaves_other_splits_intact(distances, frequencies):
    vs = solint.VisSummary(time=[0, 0], obs=[0, 0], scan=[0, 0], spw=[0, 1], a1=[0, 0], a2=[1, 1],
                           y=[1, 1], P=[1, 1], antenna_names=list("ab"), interval=[2., 2.], w=[1., 2.],
                           uvdist_m=[1., 2.], spw_freq_hz={0: 1., 1: 2.})
    expected = correction_reach([_table()], "linear", summary=vs)
    assert expected["by_uv"] is not None
    vs.uvdist_m, vs.spw_freq_hz = distances, frequencies
    assert correction_reach([_table()], "linear", summary=vs) == dict(expected, by_uv=None)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -3.])
def test_a_weight_that_is_not_finite_or_is_negative_counts_as_none(bad):
    def summary(w):
        return solint.VisSummary(time=[0, 0, 0], obs=[0, 0, 0], scan=[0, 0, 0], spw=[0, 0, 1], a1=[0, 0, 0],
                                 a2=[1, 1, 1], y=[1, 1, 1], P=[1, 1, 1], antenna_names=list("ab"),
                                 interval=[2., 2., 2.], w=w, uvdist_m=[1., 2., 3.], spw_freq_hz={0: 1., 1: 2.})
    got = correction_reach([_table()], "linear", summary=summary([1., bad, 2.]))
    assert got == correction_reach([_table()], "linear", summary=summary([1., 0., 2.]))
    assert got["total"]["weight"] == 3.
    assert json.loads(json.dumps(got, allow_nan=False)) == got


def test_parallel_hands_and_disjoint_table_maps():
    first = GainIndex([0], [0], [2], [1], [[[False]], [[True]]], [4],
                      {"global": None, "per_observation": {"0": [2]}})
    second = GainIndex([0], [0], [1], [0], [False], [4], {"global": [1]})
    rows = ([0, 0], [0, 1], 0, [0, 0], [1, 1])
    assert classify_rows([first, second], "linearPDperobs", *rows).tolist() == [OWN, PREVIOUS]
    assert classify_rows([first, second], "nearestperobs", *rows, hand=1).tolist() == [PREVIOUS, PREVIOUS]
    assert classify_rows([second], "linear", *rows).tolist() == [PREVIOUS, PREVIOUS]


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("mixed_widths", [False, True])
def test_summary_matches_equal_hand_blocks(monkeypatch, shared, mixed_widths):
    # The middle slot is missing at one antenna and flagged at another.
    flags = np.zeros((2, 8), bool)
    flags[0, 6] = True
    flags[1, 6] = shared
    table = GainIndex([0, 4, 8, 0, 8, 0, 4, 8], [0] * 8, [0] * 8, [0, 0, 0, 1, 1, 2, 2, 2],
                      flags, maps={"global": [0, 0]})
    # Interleave the windows and observations. The second observation has no gains.
    t, baseline, obs, spw = np.indices((3, 3, 2, 2)).reshape(4, -1)
    a1, a2 = (a[baseline] for a in np.triu_indices(3, 1))
    interval = np.full(t.size, 2.)
    if mixed_widths:
        interval[(t == 1) & (baseline == 0)] = 8.
    hand = np.arange(1., t.size + 1)
    distance = hand + 1.
    frequency = ms_utils.SPEED_OF_LIGHT_M_S * 1000
    vs = solint.VisSummary(time=4 * t, obs=obs, scan=obs, spw=spw, a1=a1, a2=a2,
                           y=np.ones(t.size), P=np.ones(t.size), antenna_names=list("abc"),
                           interval=interval, w=2 * hand, uvdist_m=distance,
                           spw_freq_hz={0: frequency, 1: 2 * frequency})
    blocks = []
    for window in (0, 1):
        rows = spw == window
        blocks.append((window, vs.time[rows], obs[rows], a1[rows], a2[rows],
                       [(0, hand[rows]), (1, hand[rows])], interval[rows], distance[rows] * (window + 1)))
    interp = "linearperobs"
    expected = correction_reach([table], interp, blocks)
    assert expected["source"] == "measurement set"
    assert expected["by_uv"]["edges_klambda"][-1] == 2 * distance[-1]
    monkeypatch.setattr(core, "_gain_diagnostics", lambda *args: ({}, table))
    monkeypatch.setattr(core, "visibility_weight_blocks", lambda *args: pytest.fail("unexpected read"))
    selection = {}
    core._stage_diagnostics(selection, None, None, [(None, None)], interp, {}, summary=vs)
    assert selection["correction_reach"] == dict(expected, source="summary")
    np.testing.assert_array_equal(vs.w, 2 * hand)
    np.testing.assert_array_equal(vs.uvdist_m, hand + 1.)


@pytest.mark.parametrize("missing", ["w", "interval"])
def test_incomplete_summary_reads_the_selected_rows(monkeypatch, missing):
    vs = solint.VisSummary(time=[0], obs=[0], scan=[0], spw=[0], a1=[0], a2=[1],
                           y=[1], P=[1], antenna_names=list("ab"), interval=[2.], w=[6.])
    setattr(vs, missing, None)
    vis, field = object(), object()
    reads = []

    def blocks(data, selected):
        reads.append((data, selected))
        yield 0, [0], [0], [0], [1], [(0, [2.]), (1, [2.])], [2.]

    monkeypatch.setattr(core, "_gain_diagnostics", lambda *args: ({}, _table()))
    monkeypatch.setattr(core, "visibility_weight_blocks", blocks)
    selection = {}
    core._stage_diagnostics(selection, vis, field, [(None, None)], "nearest", {}, summary=vs)
    assert reads == [(str(vis), field)]
    reach = selection["correction_reach"]
    assert reach["source"] == "measurement set" and reach["total"]["weight"] == 4.


def test_summary_error_leaves_the_stage_and_flag_reasons_intact(monkeypatch):
    monkeypatch.setattr(core, "_gain_diagnostics", lambda *args: ({"n_flagged": 2}, _table()))
    vs = solint.VisSummary(time=[0], obs=[0], scan=[0], spw=[0], a1=[0], a2=[1],
                           y=[1], P=[1], antenna_names=list("ab"), interval=[2.], w=[6.])
    selection = {"decision": "apply"}
    core._stage_diagnostics(selection, None, None, [(None, None)], "unknown", {}, summary=vs)
    assert selection == {"decision": "apply", "flag_reasons": [{"n_flagged": 2}],
                         "correction_reach": {"error": "ValueError"}}


@pytest.mark.parametrize("has_interval", [True, False])
@pytest.mark.parametrize("missing", [None, "UVW", "UVW shape", "CHAN_FREQ", "WEIGHT_SPECTRUM", "WEIGHT"])
def test_weight_blocks_bound_weights_and_integration_times(monkeypatch, has_interval, missing):
    """``missing`` names a coordinate that cannot be read, or a column whose cells in the second window have
    another shape."""
    reads = []
    queries = []

    class Table:
        def open(self, path, nomodify):
            assert nomodify

        def close(self):
            pass

        def nrows(self):
            return 2

        def colnames(self):
            return ["WEIGHT", "WEIGHT_SPECTRUM", "UVW", "SPECTRAL_WINDOW_ID", "POLARIZATION_ID"] + (
                ["INTERVAL"] if has_interval else [])

        def getcell(self, name, row):
            if name == "CHAN_FREQ":
                if missing == name:
                    raise RuntimeError()
                return ms_utils.SPEED_OF_LIGHT_M_S * (row + 1) * np.array([90., 110.])
            assert name == "CORR_TYPE"
            return [9, 10, 11, 12]

        def query(self, query):
            queries.append(query)
            sub = Table()
            sub.dd = int(query.split(" == ")[1][0])
            sub.spectrum = "!ISDEFINED" not in query
            return sub

        def getcolshapestring(self, name, start, count):
            assert count == 1 and (name in ("FLAG", "UVW") or (name == "WEIGHT_SPECTRUM") == self.spectrum)
            shape = {"WEIGHT": [4], "UVW": [3]}.get(name, [4, self.dd + 2])
            if self.dd and (name == missing != "UVW" or (name, missing) == ("UVW", "UVW shape")):
                shape = [n + 1 for n in shape]
            return [str(shape)]

        def getcol(self, name, start=None, count=None):
            if name in ("SPECTRAL_WINDOW_ID", "POLARIZATION_ID"):
                return [0, 1]
            if name == "NAME":
                return ["", ""]
            assert count == 1
            reads.append((self.dd, self.spectrum, name, start))
            if name == "UVW":
                if missing == name and self.dd:
                    raise RuntimeError()
                return np.array([[3.], [4.], [100.]]) * (1 + start + self.dd)
            if name == "FLAG":
                f = np.zeros((4, self.dd + 2, 1), bool)
                f[0, 0] = True
                return f
            if name == "FLAG_ROW":
                return np.array([start == 1])
            if name == "INTERVAL":
                assert has_interval
                return np.array([2.])
            if name == "WEIGHT_SPECTRUM":
                assert self.spectrum
                return np.full((4, self.dd + 2, 1), 3.)
            if name == "WEIGHT":
                assert not self.spectrum
                return np.ones((4, 1))
            return np.array([int(name == "ANTENNA2")])

    monkeypatch.setattr(ms_utils, "_require_casa", lambda: None)
    monkeypatch.setattr(ms_utils, "casatools", SimpleNamespace(table=Table))
    monkeypatch.setattr(ms_utils, "_CHUNK_SAMPLES", 32)
    blocks = ms_utils.visibility_weight_blocks("sample", "2")
    table = GainIndex([0., 4e-5], [0, 0], [0, 0], [0, 1], [False, False])
    if missing in ("WEIGHT_SPECTRUM", "WEIGHT"):
        with pytest.raises(RuntimeError, match=f"Inconsistent {missing} shapes for DATA_DESC_ID 1"):
            correction_reach([table], "linearperobs", blocks)
        assert not any(dd and name == missing for dd, _, name, _ in reads)
        return
    result = correction_reach([table], "linearperobs", blocks)
    assert len(queries) == 4 and all("FIELD_ID == 2" in q and "ANTENNA1 != ANTENNA2" in q for q in queries)
    assert len(set(reads)) == len(reads)
    assert sum(name == "FLAG" for _, _, name, _ in reads) == 8
    assert sum(name == "INTERVAL" for _, _, name, _ in reads) == (8 if has_interval else 0)
    assert result["total"]["weight"] == 32.
    expected = "own" if has_interval else "interpolated"
    assert result["by_spw"]["0"]["fractions"][expected] == 1
    assert result["by_spw"]["1"]["fractions"]["previous"] == 1
    if missing:
        assert result["by_uv"] is None
        if missing == "UVW shape":
            assert not any(dd and name == "UVW" for dd, _, name, _ in reads)
    else:
        assert sum(name == "UVW" for _, _, name, _ in reads) == 8
        uv = result["by_uv"]
        np.testing.assert_allclose(uv["edges_klambda"], np.geomspace(.5, 2., 13))
        assert [b["weight"] for b in uv["bins"]] == [12.] + [0.] * 10 + [20.]
        vs = solint.VisSummary(time=[0, 0], obs=[0, 0], scan=[0, 0], spw=[0, 1], a1=[0, 0], a2=[1, 1],
                               y=[1, 1], P=[1, 1], antenna_names=list("ab"), interval=[2. if has_interval else 0.] * 2,
                               w=[12., 20.], uvdist_m=[5., 10.],
                               spw_freq_hz={0: 100 * ms_utils.SPEED_OF_LIGHT_M_S, 1: 200 * ms_utils.SPEED_OF_LIGHT_M_S})
        assert correction_reach([table], "linearperobs", summary=vs) == dict(result, source="summary")


@pytest.mark.parametrize("use_summary", [False, True])
def test_expansion_tracks_copies_and_uses_the_applied_window(monkeypatch, use_summary):
    original = {"TIME": np.zeros(3), "ANTENNA1": np.arange(3), "SPECTRAL_WINDOW_ID": np.zeros(3, int),
                "OBSERVATION_ID": np.zeros(3, int), "INTERVAL": np.ones(3),
                "FLAG": np.array([[[False, False, True]]])}
    rows = np.repeat(np.arange(3), 2)
    expanded = {k: v[..., rows] for k, v in original.items()}
    expanded["SPECTRAL_WINDOW_ID"] = np.tile([1, 2], 3)
    history = FlagHistory()
    history.snapshot("g1", original["FLAG"])

    class Table:
        def open(self, table, nomodify):
            assert nomodify
            self.data = {"combined": original, "expanded": expanded}[table]

        def getcol(self, column):
            assert column != "INTERVAL"
            return self.data[column]

        def colnames(self):
            return list(self.data)

        def nrows(self):
            return self.data["TIME"].size

        def isvarcol(self, column):
            return False

        def close(self):
            pass

    def blocks(vis, field):
        assert not use_summary and field == "4"
        for spw in (1, 2):
            yield spw, [0, 0], [0, 0], [0, 0], [1, 2], [(0, [1., 4.])]

    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=Table))
    monkeypatch.setattr(core, "visibility_weight_blocks", blocks)
    summary = None
    if use_summary:
        summary = solint.VisSummary(time=[0] * 4, obs=[0] * 4, scan=[0] * 4, spw=[1, 1, 2, 2],
                                    a1=[0] * 4, a2=[1, 2, 1, 2], y=[1] * 4, P=[1] * 4,
                                    antenna_names=list("abc"), interval=[2.] * 4, w=[1., 4.] * 2)
    selection = {}
    core._stage_diagnostics(selection, "sample", "4", [("combined", {"global": [0, 0, 0]})],
                            core.strip_pd("nearestPDperobs"), {"combined": history},
                            {"combined": {"table": "expanded", "rows": rows}}, summary=summary)
    rec, = selection["flag_reasons"]
    assert rec["counts"]["g1"] == 2 and rec["before_expansion"]["counts"]["g1"] == 1
    reach = selection["correction_reach"]
    assert reach["source"] == ("summary" if use_summary else "measurement set")
    assert reach["interp"] == "nearestperobs"
    assert reach["total"] == {"weight": 10., "fractions": {"own": .2, "interpolated": 0., "previous": .8}}
    assert json.loads(json.dumps(selection, allow_nan=False)) == selection


def test_table_writer_separates_both_gates_before_assignment(monkeypatch):
    from ajisai import mlphase

    ants = np.arange(5)
    state = SimpleNamespace(n_ant=5, antenna_names=list("abcde"))
    valid = np.array([[True, True, True, True, False]])
    z = np.array([[0., 0., 5., 5., 0.]])
    parts = mlphase.gate(valid, np.array([[0., 10., 10., 10., 0.]]), z)
    sol = dict(units=None, parts=parts, good=parts["good"], valid=valid, z=z, ph=np.zeros_like(z),
               cand={"label": "int"}, mode="all")
    # The replacement must discard every flag from the skeleton.
    cols = dict(CPARAM=np.ones((1, 1, 5), complex), FLAG=np.ones((1, 1, 5), bool), ANTENNA1=ants,
                TIME=np.zeros(5), OBSERVATION_ID=np.zeros(5, int), SPECTRAL_WINDOW_ID=np.zeros(5, int))
    tb = SimpleNamespace(open=lambda *a, **kw: None, close=lambda: None, getcol=cols.__getitem__,
                         putcol=cols.__setitem__)
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: tb))
    monkeypatch.setattr(mlphase, "unit_spws", lambda *a: None)
    monkeypatch.setattr(mlphase, "unit_coverage", lambda *a: (None, None, None))
    monkeypatch.setattr(mlphase, "match_rows", lambda *a, **kw: (np.zeros(5, int), np.ones(5, bool), None))
    monkeypatch.setattr(mlphase, "write_checks", lambda *a, **kw: {"pass": True})
    history = FlagHistory()
    core.write_ml_caltable("gains", state, sol, "all", {}, 3, keep=[3], history=history)
    empty = core.placeholder_rows(cols["FLAG"], cols["SNR"], cols["CPARAM"])
    rec = flag_reasons(history, cols["FLAG"], empty)
    assert rec["counts"] == dict(solve=0, g1=1, zcv=1, assignment=1, other=0)
    assert rec["no_data"]["count"] == 1 and rec["n_flagged"] == 3


def test_zero_visibility_weight_has_no_fraction():
    block = (0, [0], [0], [0], [1], [(0, [0.])])
    record = correction_reach([_table()], "nearest", [block])
    assert record["total"]["fractions"] == dict(own=None, interpolated=None, previous=None)
    assert record["total"] == record["by_antenna"]["1"] == record["by_spw"]["0"]


def test_a_failed_trace_never_raises_and_reports_unknown_reasons():
    from ajisai.diagnostics import FlagHistory, flag_reasons

    history = FlagHistory()
    history.snapshot("solve", np.array([True, False, False]))

    def broken():
        raise KeyError("missing gate")

    history.snapshot("g1", broken)                         # must not raise
    history.snapshot("zcv", np.array([True, True, True]))  # ignored after the loss
    history.reorder([0, 1, 2])
    out = flag_reasons(history, np.array([True, True, False]), np.zeros(3, bool))
    assert out["n_flagged"] == 2 and out["counts"] is None and out["error"]

    resized = FlagHistory()
    resized.snapshot("solve", np.array([True, False]))
    resized.snapshot("g1", np.array([True, False, True]))  # a different row count
    assert resized.failed and flag_reasons(resized, np.array([True, False, True]), np.zeros(3, bool))["counts"] is None
