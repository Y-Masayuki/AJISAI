"""Which data have no solutions of their own, and which applycal calls leave them out (no CASA needed)."""
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import core

ANTENNAS = range(5)


@pytest.mark.parametrize("baselines, minblperant, expected", [
    (list(itertools.combinations(ANTENNAS, 2)), 4, True),
    (list(itertools.combinations(ANTENNAS, 2)), 5, False),
    ([(0, a) for a in range(1, 9)], 4, False),                       # one antenna with eight baselines, eight with one
    (list(itertools.combinations(ANTENNAS, 2)) + [(4, 9)], 4, True),   # an antenna too many is dropped
    ([], 1, False)])
def test_baselines_enough_for_a_solution(baselines, minblperant, expected):
    assert core._solvable(baselines, minblperant) is expected


PAIRS = {(o, w) for o in (0, 1) for w in (0, 1, 2)}


@pytest.mark.parametrize("observations, leave, expected", [
    (None, (), [({}, None)]),
    ({1: [0], 0: [0]}, (), [({"observation": "0"}, 0), ({"observation": "1"}, 1)]),
    (None, [(1, 0), (1, 1), (1, 2)], [({"observation": "0"}, 0)]),
    (None, [(1, 1)], [({"observation": "0"}, 0), ({"observation": "1", "spw": "0,2"}, 1)]),
    ({0: [0]}, [(1, 1)], [({"observation": "0"}, 0)]),
    (None, sorted(PAIRS), [])])
def test_the_calls_leave_out_the_data_without_solutions(monkeypatch, observations, leave, expected):
    monkeypatch.setattr(core, "_data_pairs", lambda vis, field_id=None: PAIRS)
    assert core._applycal_selections("a.ms", observations, leave) == expected


def test_no_ids_are_read_when_every_pair_has_solutions(monkeypatch):
    def refuse(*args):
        raise AssertionError("the MS was read")
    monkeypatch.setattr(core, "_data_pairs", refuse)
    assert core._applycal_selections("a.ms", None, {}) == [({}, None)]


def _missing(monkeypatch, labels, serves, group=lambda w: w, baselines=None, minblperant=4, parallel=None):
    full = set(itertools.combinations(ANTENNAS, 2))
    monkeypatch.setattr(core, "_data_pairs", lambda vis, field_id=None: PAIRS)
    monkeypatch.setattr(core.AJISAI, "_caltable_spw_labels", staticmethod(lambda t: labels[t]))
    monkeypatch.setattr(core, "_baseline_sets",
                        lambda vis, field_id, pairs: tuple({p: (b or {}).get(p, full) for p in pairs}
                                                           for b in (baselines, parallel or baselines)))
    return core._missing_solutions("a.ms", list(labels), serves, group, 0, minblperant)


def test_a_pair_needs_a_row_of_its_own_observation(monkeypatch):
    own = {"t": {0: [0, 1, 2], 1: [0, 2]}}
    assert _missing(monkeypatch, own, lambda o, w: [w]) == {(1, 1): True}
    assert _missing(monkeypatch, own, lambda o, w: None) == {}                        # spws combined: any row serves
    assert _missing(monkeypatch, {"t": {0: [0]}}, lambda o, w: None) == {(1, w): True for w in (0, 1, 2)}
    basebands = {0: [0, 1], 1: [0, 1], 2: [2]}
    table = {"t": {0: [0, 2], 1: [1]}}
    assert _missing(monkeypatch, table, lambda o, w: basebands[w]) == {(1, 2): True}


def test_every_table_of_the_stage_must_hold_the_pair(monkeypatch):
    tables = {"a": {0: [0, 1, 2], 1: [0, 1, 2]}, "b": {0: [0, 1, 2], 1: [1, 2]}}
    assert _missing(monkeypatch, tables, lambda o, w: [w]) == {(1, 0): True}


def test_unusable_data_are_not_listed_and_few_baselines_are_told_apart(monkeypatch):
    few = {(1, 0): set(), (1, 1): {(0, 1), (0, 2)}}
    table = {"t": {0: [0, 1, 2]}}
    assert _missing(monkeypatch, table, lambda o, w: [w], baselines=few) == {(1, 1): False, (1, 2): True}
    # solved together, the spws share their baselines
    assert _missing(monkeypatch, table, lambda o, w: None, group=lambda w: "all", baselines=few) == {
        (1, 1): True, (1, 2): True}


def test_data_without_usable_parallel_hands_are_listed_and_not_solvable(monkeypatch):
    """gaincal solves from the parallel hands; the cross hands alone still must not get another observation's phases."""
    none = {(1, w): set() for w in (0, 1, 2)}
    assert _missing(monkeypatch, {"t": {0: [0, 1, 2]}}, lambda o, w: [w], parallel=none) == {
        (1, w): False for w in (0, 1, 2)}


def test_nan_is_compared_in_each_part_of_a_complex_value():
    nan = float("nan")
    a = np.array([complex(nan, 0.0), 1.0])
    assert core._same_values(a, a.copy())
    assert not core._same_values(a, np.array([complex(0.0, nan), 1.0]))
    assert not core._same_values(a, a[:1])
    assert core._same_values(np.array([1, 2]), np.array([1, 2]))


@pytest.mark.parametrize("types, parallel", [([9], {(0, 2)}), ([10], set())])
def test_the_channel_weights_decide_which_data_are_usable(monkeypatch, types, parallel):
    """The weights are those of the visibility summary: WEIGHT_SPECTRUM where its cell is defined, else WEIGHT."""
    class Table:
        n = 2

        def open(self, name):
            pass

        def close(self):
            pass

        def colnames(self):
            return ["FLAG", "WEIGHT", "WEIGHT_SPECTRUM"]

        def query(self, text):
            sel = Table()
            sel.n = 0 if "!ISDEFINED" in text else 2
            return sel

        def nrows(self):
            return self.n

        def isscalarcol(self, c):
            return False

        def getcolshapestring(self, c, start=0, n=-1):
            return ["[1, 2]"] * (self.n if n < 0 else n)

        def getcell(self, c, i):
            return np.array(types)

        def getcol(self, c, *block):
            return {"SPECTRAL_WINDOW_ID": np.array([0]), "POLARIZATION_ID": np.array([0]), "ANTENNA1": np.array([0, 1]), "ANTENNA2": np.array([2, 2]),
                    "FLAG": np.array([[[False, True], [False, False]]]), "WEIGHT": np.array([[0.0, 1.0]]),
                    "WEIGHT_SPECTRUM": np.array([[[1.0, 1.0], [1.0, 0.0]]])}[c]

    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=Table))
    # the only channel with weight of the second row is flagged
    assert core._baseline_sets("a.ms", "", [(0, 0)]) == ({(0, 0): {(0, 2)}}, {(0, 0): parallel})


@pytest.mark.parametrize("same", [True, False])
def test_the_copy_of_the_second_solve_is_compared_also_when_it_has_solutions(monkeypatch, same):
    from ajisai import AJISAI, AJISAIConfig
    aj = object.__new__(AJISAI)
    aj.cfg, aj.justification = AJISAIConfig(vis="a.ms"), {}
    monkeypatch.setattr(core, "_missing_solutions", lambda *a: {})
    monkeypatch.setattr(core, "compare_ms_copy", lambda src, dst, skip=(): {
        "same": same, "columns": [] if same else ["DATA"], "subtables": []})
    lost = {"solutions": 0, "missing": [], "comparison": {"same": False, "columns": ["SIGMA"], "subtables": []}}
    selection = {}

    def check():
        return aj._check_solutions(2, selection, {"g1": {"snr_median": 10.0}}, "T", "spw", None, ["t"], 5, False,
                                   "a.ms", "copy.ms", False, "", lost)
    if same:
        with pytest.warns(UserWarning, match="solved again"):
            assert check() == {}
        assert selection["empty_solve"]["outcome"] == "solved_again"
    else:
        with pytest.raises(core.MSCopyError, match="DATA"):
            check()


def test_a_damaged_second_copy_is_not_read(monkeypatch, tmp_path):
    """The evaluation of a damaged copy can end the stage before it is solved: compare the copy first."""
    from ajisai import AJISAI, AJISAIConfig
    aj = object.__new__(AJISAI)
    aj.cfg, aj.justification, aj.workdir = AJISAIConfig(vis="a.ms"), {}, tmp_path
    seen = []
    monkeypatch.setattr(core, "_copy_ms", lambda src, dst: seen.append("copy"))
    monkeypatch.setattr(core, "compare_ms_copy", lambda src, dst, skip=(): (seen.append("compare"), {
        "same": False, "columns": ["DATA"], "subtables": []})[1])
    with pytest.raises(core.MSCopyError, match="DATA"):
        aj._stage_copy(1, "a.ms", "copy.ms", {"solutions": 0})
    assert seen == ["copy", "compare"]
    aj._stage_copy(1, "a.ms", "copy.ms", None)                 # the first attempt compares nothing
    assert seen == ["copy", "compare", "copy"]
