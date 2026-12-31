"""An observation that one gaincal call loses is solved on its own: the rule with a stand-in for CASA."""
from __future__ import annotations

import errno
import json
import os
import shutil
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import core, gaincal_every_observation

N_ANT = 4


class Table:
    """The columns of a gain table (rows.json) or of an MS's OBSERVATION."""

    def open(self, path, nomodify=True):
        self.path, self.nomodify = path, nomodify
        if not path.endswith("/OBSERVATION"):
            with open(os.path.join(path, "rows.json")) as f:
                self.rows = json.load(f)

    def close(self):
        pass

    def nrows(self):
        return len(self.rows)

    def removerows(self, rows):
        assert not self.nomodify
        self.rows = [r for i, r in enumerate(self.rows) if i not in set(rows)]

    def flush(self):
        with open(os.path.join(self.path, "rows.json"), "w") as f:
            json.dump(self.rows, f)

    def getcol(self, name):
        v = np.array([r[name] for r in self.rows])
        return v[None, None, :] if name in ("FLAG", "SNR") else v

    def getcell(self, name, o):
        if name == "TIME_RANGE":
            return np.array([(61055 + o) * 86400.0] * 2)       # 2026-01-15 for observation 0
        return np.array(["SchedulingBlock uid://A001/X1/X1", f"ExecBlock uid://A002/Xb/X{o}"])


class Gaincal:
    """Solutions of a data set ``{(observation, spw): snr}``, ``flagged``: one per antenna. One call keeps no solution
    of an observation in ``apart`` (no common antenna) unless it is the first with that spw number. ``labels``: the
    spw numbers under which an observation's combined solutions are written (default: the first spw). ``alone``: the
    antennas with a solution, per (observation, spw), of a call for one observation (default: as in the call for all).
    The rows of the whole table are sorted, as gaincal does with append=True."""

    def __init__(self, data, apart=(), fail_at=None, exc=None, labels=None, alone=None):
        self.data, self.apart, self.calls, self.fail_at, self.exc = data, set(apart), [], fail_at, exc
        self.labels, self.alone = labels or {}, alone or {}

    def __call__(self, **kw):
        self.calls.append(kw)
        if self.fail_at == len(self.calls):
            raise self.exc
        spws = None if kw["spw"] in ("", "*") else {int(x) for x in kw["spw"].split(",")}
        combined, one = "spw" in kw["combine"], kw.get("observation", "")
        rows, seen = [], set()
        for (o, w), snr in sorted(self.data.items()):
            if one not in ("", str(o)) or (spws is not None and w not in spws):
                continue
            for w in self.labels.get(o, [min(spws or {0})]) if combined else [w]:
                if (o, w) in {(r["OBSERVATION_ID"], r["SPECTRAL_WINDOW_ID"]) for r in rows}:
                    continue
                lost = (o in self.apart and w in seen) or snr < kw["minsnr"]
                seen.add(w)
                good = self.alone.get((o, w), N_ANT - 1) if one else N_ANT - 1
                rows += [dict(OBSERVATION_ID=o, SPECTRAL_WINDOW_ID=w, ANTENNA1=a, FLAG=bool(lost or a >= good),
                              SNR=0.0 if a == 3 else snr, CALL="one" if one else "all")
                         for a in range(N_ANT) if good is not None]                # antenna 3 has no data
        path = os.path.join(kw["caltable"], "rows.json")
        if kw["append"] and os.path.exists(path):
            with open(path) as f:
                rows = json.load(f) + rows
        rows.sort(key=lambda r: (r["SPECTRAL_WINDOW_ID"], r["OBSERVATION_ID"], r["ANTENNA1"]))
        os.makedirs(kw["caltable"], exist_ok=True)
        with open(path, "w") as f:
            json.dump(rows, f)


@pytest.fixture
def solve(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=Table))
    table = tmp_path / "sc1.pcal"

    def go(gaincal, left=False, **kw):
        monkeypatch.setattr(core, "casatasks", SimpleNamespace(gaincal=gaincal))
        kw = dict(dict(vis="x.ms", caltable=str(table), spw="*", combine="scan", minsnr=3.0, refant="DA41",
                       gaintype="G", append=False), **kw)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rec = gaincal_every_observation(**kw)
        if not left:
            assert [p.name for p in tmp_path.iterdir()] in ([table.name], [])     # nothing of its own is left
        return rec, [str(x.message) for x in w]

    def expected(gaincal, own=(), **kw):
        """The rows of one call, those of the observations ``own`` taken from a call for that observation."""
        g = Gaincal(gaincal.data, gaincal.apart, labels=gaincal.labels, alone=gaincal.alone)
        rows = []
        for o in [""] + [str(x) for x in own]:
            g(**dict(gaincal.calls[0], caltable=str(tmp_path / "expected"), observation=o, append=False))
            with open(str(tmp_path / "expected" / "rows.json")) as f:
                rows += [r for r in json.load(f) if (str(r["OBSERVATION_ID"]) == o if o else
                                                     r["OBSERVATION_ID"] not in own)]
        shutil.rmtree(str(tmp_path / "expected"))
        return sorted(rows, key=lambda r: (r["SPECTRAL_WINDOW_ID"], r["OBSERVATION_ID"], r["ANTENNA1"]))

    go.table, go.expected = table, expected
    go.rows = lambda: json.loads((table / "rows.json").read_text())
    go.kept = lambda: sorted({(r["OBSERVATION_ID"], r["SPECTRAL_WINDOW_ID"]) for r in go.rows() if not r["FLAG"]})
    return go


def test_one_call_when_every_observation_has_a_solution(solve):
    g = Gaincal({(0, 0): 50.0, (1, 0): 50.0, (1, 1): 50.0})
    rec, warned = solve(g)
    assert len(g.calls) == rec["calls"] == 1 and rec["table"] == "one call" and not warned
    assert g.calls[0] == dict(vis="x.ms", caltable=g.calls[0]["caltable"], spw="*", combine="scan", minsnr=3.0,
                              refant="DA41", gaintype="G", append=False)
    assert rec["recovered"] == rec["without_solution"] == rec["observations_without_solution"] == []


@pytest.mark.parametrize("apart", [(1,), (2,), (1, 2)])
def test_a_lost_observation_is_solved_on_its_own(solve, apart):
    data = {(o, w): 50.0 for o in range(3) for w in (0, 1)}
    g = Gaincal(data, apart=apart)
    rec, warned = solve(g)
    assert solve.kept() == sorted(data) and solve.rows() == solve.expected(g, apart)
    assert {r["OBSERVATION_ID"] for r in solve.rows() if r["CALL"] == "one"} == set(apart)
    assert rec["table"] == "per observation" and rec["calls"] == 1 + len(apart) and rec["without_solution"] == []
    assert rec["recovered"] == [{"observation": o, "spw": w} for o in apart for w in (0, 1)]
    own = ("caltable", "observation", "append")
    assert [(c.get("observation", ""), c["append"]) for c in g.calls] == [("", False)] + [(str(o), True) for o in apart]
    assert all({k: v for k, v in c.items() if k not in own} == {k: v for k, v in g.calls[0].items() if k not in own}
               for c in g.calls)
    assert len(warned) == 1 and f"observation {apart[0]} (uid://A002/Xb/X{apart[0]}, 2026-01-1" in warned[0]
    assert "spw 0,1)" in warned[0]
    assert core._DELETIONS[-1]["path"] == str(solve.table.resolve()) and core._DELETIONS[-1]["bytes"] > 0


def test_a_solve_with_fewer_solutions_anywhere_is_not_taken(solve):
    """Window 1 comes back but window 0 has one solution less."""
    data = {(0, 1): 50.0, (1, 0): 50.0, (1, 1): 50.0}
    g = Gaincal(data, apart=(1,), alone={(1, 0): 2})
    rec, warned = solve(g)
    assert rec["calls"] == 2 and solve.rows() == solve.expected(g)
    assert rec["table"] == "one call" and rec["recovered"] == [] and "observation 1" in rec["reason"]
    assert rec["without_solution"] == [{"observation": 1, "spw": 1}] and len(warned) == 1


def test_each_observation_is_decided_on_its_own(solve):
    """Observation 1 comes back, observation 2 has no row at all when it is solved on its own."""
    data = {(o, w): 50.0 for o in range(3) for w in (0, 1)}
    g = Gaincal(data, apart=(1, 2), alone={(2, 0): None, (2, 1): None})
    rec, warned = solve(g)
    assert rec["calls"] == 3 and solve.rows() == solve.expected(g, (1,))
    assert rec["table"] == "per observation" and {p["observation"] for p in rec["recovered"]} == {1}
    assert rec["without_solution"] == [{"observation": 2, "spw": 0}, {"observation": 2, "spw": 1}]
    assert [d["observation"] for d in rec["observations_without_solution"]] == [2]
    assert len(warned) == 2 and "kept no solution of observation 2" in warned[1]


def test_a_combined_solve_that_lost_one_of_two_labels(solve):
    """The combined solutions of observation 1 carry two spw numbers, and only those of number 0 are lost."""
    data = {(0, 0): 50.0, (1, 0): 50.0, (1, 1): 50.0}
    g = Gaincal(data, apart=(1,), labels={0: [0], 1: [0, 1]})
    rec, warned = solve(g, combine="scan,spw")
    assert rec["calls"] == 2 and solve.rows() == solve.expected(g, (1,))
    assert sum(not r["FLAG"] for r in solve.rows() if r["OBSERVATION_ID"] == 1) == 6
    assert rec["recovered"] == [{"observation": 1, "spw": None}] and rec["without_solution"] == []
    assert len(warned) == 1 and "lost the solutions of observation 1" in warned[0]
    # the other label takes over: as many solutions as before, so nothing is won
    g = Gaincal(data, apart=(1,), labels={0: [0], 1: [0, 1]}, alone={(1, 0): 0})
    rec, _ = solve(g, combine="scan,spw")
    assert rec["table"] == "one call" and solve.rows() == solve.expected(g) and "observation 1" in rec["reason"]


def test_a_folder_that_cannot_be_removed(solve, monkeypatch):
    data = {(0, 0): 50.0, (1, 0): 50.0}
    g = Gaincal(data, apart=(1,))
    n = len(core._DELETIONS)
    with monkeypatch.context() as m:
        m.setattr(core.shutil, "rmtree", lambda path, ignore_errors=False: None)
        rec, warned = solve(g, left=True)
    assert rec["table"] == "per observation" and os.listdir(str(solve.table)) == ["rows.json"]
    assert solve.rows() == solve.expected(g, (1,))
    assert any("could not remove the working folder" in w for w in warned) and len(core._DELETIONS) == n


@pytest.mark.parametrize("at", [1, 2])
@pytest.mark.parametrize("exc", [OSError(errno.EBUSY, "busy"), KeyboardInterrupt()])
def test_a_replacement_that_fails_puts_the_table_back(solve, monkeypatch, at, exc):
    data = {(0, 0): 50.0, (1, 0): 50.0}
    real, count = os.rename, []

    def rename(a, b):
        count.append(a)
        if len(count) == at:
            raise exc
        real(a, b)
    g = Gaincal(data, apart=(1,))
    with monkeypatch.context() as m:
        m.setattr(core.os, "rename", rename)
        with pytest.raises(type(exc)):
            solve(g)
    assert [p.name for p in solve.table.parent.iterdir()] == [solve.table.name]
    assert solve.rows() == solve.expected(g)


@pytest.mark.parametrize("exc", [OSError(errno.EBUSY, "busy"), KeyboardInterrupt()])
def test_the_only_copy_of_the_table_is_kept_when_it_cannot_be_put_back(solve, monkeypatch, exc):
    """The first rename works, nothing can be renamed after it."""
    real, count = os.rename, []

    def rename(a, b):
        count.append(a)
        if len(count) > 1:
            raise exc if len(count) == 2 else OSError(errno.EACCES, "no permission")
        real(a, b)
    g = Gaincal({(0, 0): 50.0, (1, 0): 50.0}, apart=(1,))
    with monkeypatch.context() as m, warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        m.setattr(core.os, "rename", rename)
        m.setattr(core, "casatasks", SimpleNamespace(gaincal=g))
        with pytest.raises(type(exc)) as failure:
            gaincal_every_observation(vis="x.ms", caltable=str(solve.table), spw="*", combine="scan", minsnr=3.0,
                                      append=False)
    left, = solve.table.parent.glob(".gaincal_*/replaced")
    assert not solve.table.exists() and json.loads((left / "rows.json").read_text()) == solve.expected(g)
    if isinstance(exc, OSError):
        assert isinstance(failure.value, core.TableReplaceError) and failure.value.errno == errno.EBUSY
        assert str(left) in str(failure.value)
    else:
        assert any(str(left) in str(w.message) for w in warned)


def test_what_can_fail_is_done_before_the_table_is_replaced(solve, monkeypatch):
    """The names of the observations cannot be read: the table of the first call stays."""
    def cannot(vis, observations):
        raise RuntimeError("cannot read OBSERVATION")
    g, rec = Gaincal({(0, 0): 50.0, (1, 0): 50.0}, apart=(1,)), {}
    with monkeypatch.context() as m:
        m.setattr(core, "_observation_labels", cannot)
        with pytest.raises(RuntimeError, match="cannot read OBSERVATION"):
            solve(g, record=rec)
    assert solve.rows() == solve.expected(g) and rec["recovered"] == []
    assert [p.name for p in solve.table.parent.iterdir()] == [solve.table.name]


@pytest.mark.parametrize("name", ["_safe_rmtree_path", "_warn_observations"])
def test_the_record_says_what_is_in_the_table_when_a_later_step_fails(solve, monkeypatch, name):
    g, rec, real = Gaincal({(0, 0): 50.0, (1, 0): 50.0}, apart=(1,)), {}, getattr(core, name)

    def fail(*args):
        if solve.kept() != [(0, 0)]:
            raise KeyboardInterrupt()
        real(*args)
    with monkeypatch.context() as m:
        m.setattr(core, name, fail)
        with pytest.raises(KeyboardInterrupt):
            solve(g, record=rec)
    assert solve.rows() == solve.expected(g, (1,)) and rec["table"] == "per observation" and rec["calls"] == 2
    assert rec["recovered"] == [{"observation": 1, "spw": 0}]


@pytest.mark.parametrize("faint", [False, True])
def test_at_most_three_tables_at_a_time(solve, faint):
    data = {(o, 0): 1.0 if faint and o else 50.0 for o in range(8)}
    g, most = Gaincal(data, apart=range(1, 8)), []

    def counting(**kw):
        g(**kw)
        most.append(len(list(solve.table.parent.rglob("rows.json"))))
    rec, _ = solve(counting)
    assert rec["calls"] == 8 and solve.rows() == solve.expected(g, () if faint else range(1, 8))
    assert max(most) == (2 if faint else 3)


def test_a_faint_observation_stays_without_a_solution_and_is_named(solve):
    g = Gaincal({(0, 0): 50.0, (1, 0): 1.5, (2, 0): 50.0})
    rec, warned = solve(g)
    assert solve.rows() == solve.expected(g) and rec["calls"] == 2             # the table of the one call
    assert rec["table"] == "one call" and rec["without_solution"] == [{"observation": 1, "spw": 0}]
    assert rec["observations_without_solution"] == [
        {"observation": 1, "start": "2026-01-16T00:00:00", "execblock": "uid://A002/Xb/X1"}]
    assert len(warned) == 1 and "kept no solution of observation 1 (uid://A002/Xb/X1" in warned[0]


def test_a_faint_and_a_lost_observation_together(solve):
    g = Gaincal({(0, 0): 50.0, (1, 0): 1.5, (2, 0): 50.0}, apart=(2,))
    rec, warned = solve(g)
    assert rec["calls"] == 3 and solve.rows() == solve.expected(g, (2,))
    assert solve.kept() == [(0, 0), (2, 0)] and rec["table"] == "per observation"
    assert rec["recovered"] == [{"observation": 2, "spw": 0}]
    assert [d["observation"] for d in rec["observations_without_solution"]] == [1]
    assert len(warned) == 2


def test_an_observation_with_one_solved_spw_is_not_listed_as_without_any(solve):
    rec, warned = solve(Gaincal({(0, 0): 50.0, (1, 0): 50.0, (1, 1): 1.0}))
    assert rec["without_solution"] == [{"observation": 1, "spw": 1}] and rec["observations_without_solution"] == []
    assert len(warned) == 1


def test_a_single_observation_is_not_solved_twice(solve):
    g = Gaincal({(0, 0): 1.0})
    rec, _ = solve(g)
    assert len(g.calls) == 1 and rec["without_solution"] == [{"observation": 0, "spw": 0}]


def test_append_repeats_only_its_own_part(solve):
    data = {(o, w): 50.0 for o in (0, 1) for w in (0, 1)}
    solve(Gaincal(data, apart=(1,)), spw="0", combine="scan,spw")
    part = solve.rows()
    g = Gaincal(data, apart=(1,))
    rec, _ = solve(g, spw="1", combine="scan,spw", append=True)
    assert [r for r in solve.rows() if r["SPECTRAL_WINDOW_ID"] == 0] == part and solve.kept() == sorted(data)
    assert rec["recovered"] == [{"observation": 1, "spw": None}] and all(c["append"] for c in g.calls)
    g = Gaincal(data)
    solve(Gaincal({(0, 0): 50.0, (1, 0): 1.0}), spw="0")         # a pair missing in the earlier part
    rec, warned = solve(g, spw="1", append=True)
    assert len(g.calls) == 1 and rec["without_solution"] == [] and not warned


@pytest.mark.parametrize("combine", ["", "spw"])
def test_append_of_a_pair_the_table_already_holds_is_not_checked(solve, combine):
    """Scan 1: observation 1 in window 0. Scan 2: both observations in windows 0 and 1; window 1 of observation 1 is
    lost."""
    solve(Gaincal({(1, 0): 50.0}), combine=combine)
    data = {(0, 1): 50.0, (1, 0): 50.0, (1, 1): 50.0}
    g = Gaincal(data, apart=(1,), labels={0: [1], 1: [0, 1]})
    rec, _ = solve(g, combine=combine, append=True)
    assert len(g.calls) == rec["calls"] == 1 and rec["table"] == "one call" and rec["recovered"] == []
    assert len(solve.rows()) == 4 * N_ANT                         # nothing twice
    assert rec["reason"].startswith("not checked: ") and "observation 1 spw 0" in rec["reason"]
    assert rec["without_solution"] == ([] if combine else [{"observation": 1, "spw": 1}])
    assert rec["observations_without_solution"] == []             # it can have solutions among the older rows


def test_append_whose_own_call_moves_to_an_older_label_is_not_taken(solve):
    """The table holds the label 0 of observation 1; solved on its own, the solutions of the label 1 move there."""
    solve(Gaincal({(1, 0): 50.0}), combine="spw")
    g = Gaincal({(0, 1): 50.0, (1, 1): 50.0}, apart=(1,), labels={0: [1], 1: [1]})

    def moving(**kw):
        g.labels[1] = [0] if kw.get("observation") else [1]
        g(**kw)
    rec, warned = solve(moving, combine="spw", append=True)
    assert rec["calls"] == 2 and rec["table"] == "one call" and len(solve.rows()) == 3 * N_ANT
    assert "held before this call (observation 1 spw 0)" in rec["reason"]
    assert rec["without_solution"] == [{"observation": 1, "spw": None}] and len(warned) == 1


def test_a_failure_of_the_repeated_solve_keeps_the_first_table(solve):
    data = {(0, 0): 50.0, (1, 0): 50.0}
    rec, warned = solve(Gaincal(data, apart=(1,), fail_at=2, exc=RuntimeError("no solver")))
    assert solve.kept() == [(0, 0)] and rec["table"] == "one call" and "no solver" in rec["reason"]
    assert rec["without_solution"] == [{"observation": 1, "spw": 0}] and len(warned) == 1
    with pytest.raises(OSError):
        solve(Gaincal(data, apart=(1,), fail_at=2, exc=OSError(errno.ENOSPC, "No space left on device")))
    assert solve.kept() == [(0, 0)]
    with pytest.raises(RuntimeError, match="Errno 28"):
        solve(Gaincal(data, apart=(1,), fail_at=2, exc=RuntimeError("gaincal: [Errno 28]")))
    assert solve.kept() == [(0, 0)]
    with pytest.raises(RuntimeError, match="no data"):
        solve(Gaincal(data, fail_at=1, exc=RuntimeError("no data")))


def test_the_caller_can_bring_its_own_gaincal(solve):
    g = Gaincal({(0, 0): 50.0, (1, 0): 50.0}, apart=(1,))
    rec, _ = solve(None, run=g)
    assert len(g.calls) == rec["calls"] == 2 and solve.kept() == [(0, 0), (1, 0)]


def test_every_gaincal_of_the_package_takes_this_path():
    import pathlib
    text = "".join(p.read_text() for p in pathlib.Path(core.__file__).parent.glob("*.py"))
    assert text.count("casatasks.gaincal(") == 1
