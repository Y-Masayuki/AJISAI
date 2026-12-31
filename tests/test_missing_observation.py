"""Which data have no solutions of their own, and which applycal calls leave them out (no CASA needed)."""
import itertools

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


def _missing(monkeypatch, labels, serves, group=lambda w: w, baselines=None, minblperant=4):
    full = set(itertools.combinations(ANTENNAS, 2))
    monkeypatch.setattr(core, "_data_pairs", lambda vis, field_id=None: PAIRS)
    monkeypatch.setattr(core.AJISAI, "_caltable_spw_labels", staticmethod(lambda t: labels[t]))
    monkeypatch.setattr(core, "_baseline_sets",
                        lambda vis, field_id, pairs: {p: (baselines or {}).get(p, full) for p in pairs})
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


def test_nan_is_compared_in_each_part_of_a_complex_value():
    nan = float("nan")
    a = np.array([complex(nan, 0.0), 1.0])
    assert core._same_values(a, a.copy())
    assert not core._same_values(a, np.array([complex(0.0, nan), 1.0]))
    assert not core._same_values(a, a[:1])
    assert core._same_values(np.array([1, 2]), np.array([1, 2]))
