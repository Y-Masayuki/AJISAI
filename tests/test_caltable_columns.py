"""Reading the columns of a calibration table whose array cells may be undefined or differ in shape (no CASA)."""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import core


class FakeTable:
    """The table calls the column reader uses; ``getcol`` refuses mixed or undefined cells as a guard."""

    def __init__(self, columns):
        self.columns = columns            # name -> list of cells (None = undefined) or a 1-d array (scalar column)

    def colnames(self):
        return list(self.columns)

    def isscalarcol(self, c):
        return isinstance(self.columns[c], np.ndarray)

    def iscelldefined(self, c, r):
        return self.columns[c][r] is not None

    def getcolshapestring(self, c):
        return [str(list(np.shape(v))) for v in self.columns[c]]

    def getcell(self, c, r):
        return self.columns[c][r]

    def getcol(self, c):
        v = self.columns[c]
        if isinstance(v, np.ndarray):
            return v.copy()
        if any(x is None for x in v) or len({np.shape(x) for x in v}) != 1:
            raise AssertionError(f"whole-column read of {c} with undefined or mixed cells")
        return np.stack(v, axis=-1)


def table(n=3):
    flag = [np.zeros((1, 1), bool) for _ in range(n)]
    return {
        "TIME": np.arange(n, dtype=float),
        "CPARAM": [np.ones((1, 1), complex) for _ in range(n)],
        "FLAG": flag,
        "WEIGHT": [None] * n,
        "EXTRA": [np.zeros((1, 2)), np.zeros((1, 4)), None][:n],
    }


def test_uniform_columns_are_read_whole_and_mixed_ones_by_cell():
    tb = FakeTable(table())
    cols, cells = core._caltable_columns(tb, ("CPARAM",), 3)
    assert set(cols) == {"TIME", "FLAG"}
    assert cols["FLAG"].shape == (1, 1, 3)
    assert "WEIGHT" not in cols and "WEIGHT" not in cells          # no defined cell: left at its default
    assert set(cells) == {"EXTRA"} and set(cells["EXTRA"]) == {0, 1}
    assert cells["EXTRA"][1].shape == (1, 4)


def test_uniform_cells():
    tb = FakeTable(table())
    assert core._array_cells_uniform(tb, "CPARAM", 3)
    assert not core._array_cells_uniform(tb, "WEIGHT", 3)
    assert not core._array_cells_uniform(tb, "EXTRA", 3)
    tb.columns["CPARAM"][2] = np.ones((2, 1), complex)
    assert not core._array_cells_uniform(tb, "CPARAM", 3)
    assert core._array_cells_uniform(tb, "CPARAM", 0)


class QueryTable(FakeTable):
    """A variable-shape table that answers the shape query; TaQL lists the axes in reverse order."""

    def __init__(self, columns, broken=False):
        super().__init__(columns)
        self.broken, self.queries = broken, []

    def isvarcol(self, c):
        return True

    def getcolshapestring(self, c, start=0, count=None):
        cells = self.columns[c][start:None if count is None else start + count]
        return [str(list(np.shape(v))) for v in cells]

    def query(self, expression):
        self.queries.append(expression)
        if self.broken:
            raise RuntimeError("shape expressions unavailable")
        c = re.search(r"SHAPE\((\w+)\) != \[([\d, ]+)\]", expression)
        want = tuple(int(n) for n in c.group(2).split(","))
        bad = sum(v is None or np.shape(v)[::-1] != want for v in self.columns[c.group(1)])
        return SimpleNamespace(nrows=lambda: int(bad > 0), close=lambda: None)


@pytest.mark.parametrize("broken", [False, True])
def test_uniform_cells_by_query(broken):
    t = table()
    t["MIXED"] = [np.zeros((2, 1)), np.zeros((1, 2)), np.zeros((2, 1))]
    t["LATE"] = [np.zeros((2, 1)), np.zeros((2, 1)), None]
    tb = QueryTable(t, broken)
    got = {c: core._array_cells_uniform(tb, c, 3) for c in ("FLAG", "CPARAM", "WEIGHT", "EXTRA", "MIXED", "LATE")}
    assert got == dict(FLAG=True, CPARAM=True, WEIGHT=False, EXTRA=False, MIXED=False, LATE=False)
    assert all(q.endswith(" LIMIT 1") for q in tb.queries) and bool(tb.queries)


@pytest.mark.parametrize("column", ["FLAG", "SNR", "CPARAM"])
def test_gain_diagnostics_refuses_cells_of_other_shapes(monkeypatch, column):
    """A table whose cells differ in shape is recorded as an error, never read in one call."""
    n = 3
    t = {"TIME": np.arange(n, dtype=float), "OBSERVATION_ID": np.zeros(n, int),
         "SPECTRAL_WINDOW_ID": np.zeros(n, int), "ANTENNA1": np.arange(n),
         "FLAG": [np.zeros((1, 1), bool)] * n, "SNR": [np.ones((1, 1))] * n, "CPARAM": [np.ones((1, 1), complex)] * n}
    t[column] = t[column][:2] + [np.zeros((1, 2), t[column][0].dtype)]

    class Opened(QueryTable):
        def open(self, path, nomodify=True):
            pass

        def close(self):
            pass

        def nrows(self):
            return n

    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: Opened(t)))
    selection = {}
    core._stage_diagnostics(selection, None, None, [("cal.g", None)], "linear", {})
    assert selection == {"flag_reasons": [{"table": "cal.g", "error": "ValueError"}],
                         "correction_reach": {"error": "Incomplete gain tables"}}
