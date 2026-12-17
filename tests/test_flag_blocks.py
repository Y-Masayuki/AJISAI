"""Reference selection from small in-memory MAIN and ANTENNA tables."""
from itertools import product
import re
from types import SimpleNamespace

import numpy as np
import pytest

from ajisai import core, ms_utils as ms


_NAMES = ["P", "P", "Q", "R"]
_XYZ = np.array([[-1., 0., 0.], [1., 0., 0.], [0., 0., 0.], [0., 1., 0.]])


class _Table:
    def __init__(self, data):
        self.data = data

    def open(self, path):
        self.columns = self.data[path]

    def close(self):
        pass

    def nrows(self):
        return len(next(iter(self.columns.values())))

    def colnames(self):
        return list(self.columns)

    def query(self, expression):
        self.data["queries"].append(expression)
        if "SHAPE(FLAG)" in expression:
            if self.data.get("unsupported"):
                raise RuntimeError("shape expressions unavailable")
            match = re.search(r"SHAPE\(FLAG\) != \[(\d+), (\d+)\]", expression)
            axes = tuple(map(int, match.groups()))
            if self.data.get("reverse"):
                axes = axes[::-1]
            # The condition carries the selection; evaluate it on those rows.
            selected = re.match(r"\((.*)\) && \(", expression)
            cells = self.data[selected.group(1)]["FLAG"] if selected else self.columns["FLAG"]
            mismatch = any(cell.shape != axes for cell in cells)
            return SimpleNamespace(nrows=lambda: int(mismatch), close=lambda: None)
        sub = _Table(self.data)
        sub.open(expression)
        return sub

    def getcell(self, name, row):
        self.data["reads"].append((name, row, 1))
        col = self.columns[name]
        return col[row] if isinstance(col, list) else col[..., row]

    def getcolshapestring(self, name, start, count):
        self.data["shapes"].append((start, count))
        col = self.columns[name]
        if isinstance(col, list):
            return [str(list(cell.shape)) for cell in col[start:start + count]]
        return np.array([str(list(col.shape[:-1]))])

    def getcol(self, name, start=0, count=None):
        if name in ("FIELD_ID", "DATA_DESC_ID", "ANTENNA1", "ANTENNA2", "FLAG"):
            self.data["reads"].append((name, start, count))
        col = self.columns[name]
        rows = slice(start, None if count is None else start + count)
        if isinstance(col, list):
            cells = col[rows]
            assert len({cell.shape for cell in cells}) == 1, "unsafe mixed-shape read"
            return np.stack(cells, axis=-1)
        return col[..., rows].copy()


@pytest.fixture
def tables(monkeypatch):
    data = {"sample/ANTENNA": {"NAME": np.array(_NAMES)}, "sample/FIELD": {"NAME": np.array(["F"])},
            "reads": [], "queries": [], "shapes": []}
    monkeypatch.setattr(ms, "casatools", SimpleNamespace(table=lambda: _Table(data)))
    monkeypatch.setattr(ms, "_require_casa", lambda: None)
    monkeypatch.setattr(core, "_require_casa", lambda: None)
    for module in (ms, core):
        monkeypatch.setattr(module, "get_antenna_rows", lambda vis: (_NAMES, list("abcd"), _XYZ))
    monkeypatch.setattr(core, "get_antenna_ids_with_rows", lambda vis: data["present"])
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 6)
    return data


def _columns(rows, nchan):
    flags = np.ones((2, nchan, len(rows)), bool)
    flags[-1, -1] = [bad for a, b, bad in rows]
    return {"ANTENNA1": np.array([a for a, b, bad in rows], int),
            "ANTENNA2": np.array([b for a, b, bad in rows], int), "FLAG": flags}


def _whole_table(parts):
    """Concatenate both endpoints and the all-channel reduction before counting."""
    a = np.concatenate([p["ANTENNA1"] for p in parts])
    b = np.concatenate([p["ANTENNA2"] for p in parts])
    bad = np.concatenate([p["FLAG"].all(axis=(0, 1)) for p in parts])
    return ms.flag_counts_by_id(len(_NAMES), a, b, bad), ms.flag_fractions_by_name(_NAMES, a, b, bad)


def _assert_only_shape_checks(tables):
    for query in tables["queries"]:
        assert "SHAPE(FLAG)" in query and query.endswith(" LIMIT 1")
        assert "FIELD_ID" not in query


def _rank(fractions, present, distances):
    eligible = [i for i in present if fractions[i] < 0.5]
    return sorted(eligible or present, key=lambda i: (distances[i], i))


def test_all_three_row_flag_tables(tables):
    # Each slot is absent or has an ordered pair of endpoints and a final flag.
    choices = [None] + list(product(range(3), range(3), (False, True)))
    for slots in product(choices, repeat=3):
        parts = [_columns([row for row in slots[dd::2] if row is not None], nchan)
                 for dd, nchan in enumerate((3, 2))]
        rows = [row for row in slots if row is not None]
        tables["reads"].clear()
        tables["sample"] = {"DATA_DESC_ID": np.array([i % 2 for i, r in enumerate(slots) if r is not None])}
        for dd, part in enumerate(parts):
            tables[f"DATA_DESC_ID == {dd}"] = part
        expected, display = _whole_table(parts)
        # Count the union of the endpoints independently, including autocorrelations.
        incident = [[bad for a, b, bad in rows if i in (a, b)] for i in range(len(_NAMES))]
        assert expected == [(len(flags), sum(flags)) for flags in incident]
        counts = ms.get_antenna_flag_counts("sample")
        assert counts == expected
        assert all(type(n) is int for pair in counts for n in pair)
        fractions = [bad / n if n else 1.0 for n, bad in expected]
        assert ms.flag_fractions_by_id(counts) == fractions
        n = expected[0][0] + expected[1][0]
        assert display == {"P": (expected[0][1] + expected[1][1]) / n if n else 1.0,
                           "Q": fractions[2], "R": 1.0}
        assert ms.get_antenna_flag_stats("sample") == display
        present = tables["present"] = [i for i, flags in enumerate(incident) if flags]
        if not present:
            with pytest.raises(ValueError, match="no antenna row with data"):
                core.select_refant("sample")
            continue
        dist = np.linalg.norm(_XYZ - _XYZ[present].mean(axis=0), axis=1)
        rank = _rank(fractions, present, dist)
        rec = core.select_refant("sample", flag_threshold=0.5)
        assert rec["antenna_row_counts"] == expected
        assert rec["antenna_flag_frac"] == fractions
        assert _rank(rec["antenna_flag_frac"], present, rec["antenna_dist_from_center"]) == rank
        assert rec["refant_id"] == rank[0]
        assert rec["fallback_used"] == all(fractions[i] >= 0.5 for i in present)


def test_bounded_reads_include_tail_and_empty_field_selection(tables, monkeypatch):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 48)
    rows = [(2, 3, False)] * 2 + [(0, 1, True)] * 6 + [(1, 1, False)]
    fields = np.array([1] * 2 + [0] * 7)
    tables["sample"] = {"DATA_DESC_ID": fields, "FIELD_ID": fields, **_columns(rows, 10)}
    for field in ("0", "F"):
        tables["reads"].clear()
        assert ms.get_antenna_flag_counts("sample", field) == [(6, 6), (7, 6), (0, 0), (0, 0)]
        assert all(count is not None and 0 < count <= 3 for _, _, count in tables["reads"])
        for name in ("FLAG", "ANTENNA1", "ANTENNA2"):
            reads = [(start, count) for col, start, count in tables["reads"] if col == name]
            assert reads == [(2, 2), (4, 2), (6, 2), (8, 1)]
    tables["reads"].clear()
    assert ms.get_antenna_flag_counts("sample", "2") == [(0, 0)] * len(_NAMES)
    assert all(name in ("FIELD_ID", "DATA_DESC_ID") for name, _, _ in tables["reads"])


@pytest.mark.parametrize("rows", [
    [(4, 0, False), (0, 4, False)],
    [(4, 0, True), (0, 4, True)],
    [(4, 0, True), (0, 4, False)],
    [(4, 0, False), (0, 5, True)],
    [(4, 4, True), (1, 4, True)],
    [(4, 0, True), (-1, 1, False)],
    [(4, 1, False), (1, -1, True)],
    [(-1, -1, False), (4, 1, True)],
])
@pytest.mark.parametrize("separate", [False, True], ids=["blocks", "descriptions"])
def test_invalid_ids_match_whole_table(tables, rows, separate):
    parts = [_columns([r], 2) for r in rows] if separate else [_columns(rows, 2)]
    tables["sample"] = {"DATA_DESC_ID": np.array([0, int(separate)])}
    for dd, part in enumerate(parts):
        tables[f"DATA_DESC_ID == {dd}"] = part
    with pytest.raises(ValueError) as expected:
        _whole_table(parts)
    with pytest.raises(ValueError) as actual:
        ms.get_antenna_flag_counts("sample")
    assert type(actual.value) is type(expected.value)
    assert str(actual.value) == str(expected.value)
    if rows == [(4, 0, False), (0, 4, False)]:
        assert str(actual.value) == "MAIN antenna id outside ANTENNA"


def test_read_errors_precede_id_check(tables):
    del tables["sample/ANTENNA"]
    with pytest.raises(KeyError) as missing_main:
        ms.get_antenna_flag_counts("sample", "absent")
    assert missing_main.value.args == ("sample",)
    tables["sample"] = {"DATA_DESC_ID": np.array([0, 1])}
    with pytest.raises(ValueError, match="Field name 'absent' not found in sample/FIELD"):
        ms.get_antenna_flag_counts("sample", "absent")
    tables["DATA_DESC_ID == 0"] = _columns([(4, 0, True)], 2)
    tables["DATA_DESC_ID == 1"] = _columns([(0, -1, False)], 2)
    del tables["DATA_DESC_ID == 1"]["FLAG"]
    with pytest.raises(KeyError) as missing_flag:
        ms.get_antenna_flag_counts("sample")
    assert missing_flag.value.args == ("FLAG",)
    tables["DATA_DESC_ID == 1"] = _columns([(0, -1, False)], 2)
    tables["reads"].clear()
    with pytest.raises(KeyError) as missing_antenna:
        ms.get_antenna_flag_counts("sample")
    assert missing_antenna.value.args == ("sample/ANTENNA",)
    assert sum(n for name, _, n in tables["reads"] if name == "FLAG") == 2


@pytest.mark.parametrize("change", [1, 2, 3], ids=["within", "boundary", "tail"])
@pytest.mark.parametrize("shape", [(2, 4), (1, 16)], ids=["channels", "same_size"])
def test_inconsistent_flag_shapes_stop_before_mixed_read(tables, monkeypatch, change, shape):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 32)
    tables["sample"] = {"DATA_DESC_ID": np.zeros(4, int)}
    part = tables["DATA_DESC_ID == 0"] = _columns([(0, 1, False)] * 4, 8)
    part["FLAG"] = [np.zeros((2, 8) if i < change else shape, bool) for i in range(4)]
    with pytest.raises(RuntimeError, match="FLAG.*DATA_DESC_ID"):
        ms.get_antenna_flag_counts("sample")
    assert all(name != "FLAG" for name, _, _ in tables["reads"])


def test_flag_block_must_match_reported_shape(tables, monkeypatch):
    tables["sample"] = {"DATA_DESC_ID": np.zeros(2, int)}
    part = tables["DATA_DESC_ID == 0"] = _columns([(0, 1, True)] * 2, 2)
    part["FLAG"] = [np.ones((2, 2), bool), np.ones((1, 4), bool)]
    monkeypatch.setattr(_Table, "getcolshapestring", lambda *args: ["[2, 2]"])
    with pytest.raises(RuntimeError, match="FLAG.*DATA_DESC_ID"):
        ms.get_antenna_flag_counts("sample")


def test_variable_shape_column_with_uniform_descriptions(tables, monkeypatch):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 32)
    tables["sample"] = {"DATA_DESC_ID": np.repeat([0, 1], 5)}
    for dd, nchan in enumerate((4, 8)):
        part = tables[f"DATA_DESC_ID == {dd}"] = _columns([(0, 1, False)] * 4 + [(1, 1, True)], nchan)
        part["FLAG"] = list(np.moveaxis(part["FLAG"], -1, 0))
    assert ms.get_antenna_flag_counts("sample") == [(8, 0), (10, 2), (0, 0), (0, 0)]
    assert [r[1:] for r in tables["reads"] if r[0] == "FLAG"] == [(0, 2), (2, 2), (4, 1)] * 2


@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("field", [None, "F"])
def test_uniform_selection_streams_in_main_order(tables, monkeypatch, variable, field):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 32)
    rows = [(0, 1, False), (2, 2, True), (1, 0, True), (3, 2, False), (0, 0, False)]
    part = _columns(rows, 8)
    expected, _ = _whole_table([part])
    if variable:
        part["FLAG"] = list(np.moveaxis(part["FLAG"], -1, 0))
    tables["sample"] = {"DATA_DESC_ID": np.array([1, 0, 1, 0, 1]), "FIELD_ID": np.zeros(5, int), **part}
    assert ms.get_antenna_flag_counts("sample", field) == expected
    assert tables["shapes"] == [(0, 2)]
    assert len(tables["queries"]) == int(variable)
    _assert_only_shape_checks(tables)
    assert [r[1:] for r in tables["reads"] if r[0] == "DATA_DESC_ID"] == [(0, 2), (2, 2), (4, 1)]
    assert [r[1:] for r in tables["reads"] if r[0] == "FLAG"] == [(0, 2), (2, 2), (4, 1)]


def test_uniform_field_filters_partial_blocks_without_a_selection_table(tables, monkeypatch):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 64)
    rows = [(0, 1, True), (-1, 2, True), (2, 2, False), (0, 0, False), (3, 1, True)]
    fields = np.array([1, 0, 1, 0, 1])
    part = _columns(rows, 4)
    part["FLAG"] = list(np.moveaxis(part["FLAG"], -1, 0))
    tables["sample"] = {"DATA_DESC_ID": np.zeros(5, int), "FIELD_ID": fields, **part}
    expected, display = _whole_table([_columns(rows[::2], 4)])
    assert ms.get_antenna_flag_counts("sample", "1") == expected
    assert [r[1:] for r in tables["reads"] if r[0] == "FIELD_ID"] == [(0, 4), (4, 1)]
    assert ms.get_antenna_flag_stats("sample", "1") == display
    _assert_only_shape_checks(tables)


@pytest.mark.parametrize("bad_row", [1, 2])
def test_unreadable_flag_outside_the_field_falls_back_to_the_selected_rows(tables, monkeypatch, bad_row):
    """A FLAG cell that cannot be read stops the count only when it belongs to the selected field."""
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 64)
    rows = [(0, 1, True), (-1, 2, True), (2, 2, False), (0, 0, False), (3, 1, True)]
    fields = np.array([1, 0, 1, 0, 1])
    part = _columns(rows, 4)
    part["FLAG"] = list(np.moveaxis(part["FLAG"], -1, 0))
    tables["sample"] = {"DATA_DESC_ID": np.zeros(5, int), "FIELD_ID": fields, **part}
    tables["DATA_DESC_ID == 0"] = {"FLAG": part["FLAG"]}
    read = _Table.getcol

    def getcol(self, name, start=0, count=None):
        if name == "FLAG" and start <= bad_row < start + (count or 0):
            raise RuntimeError("cannot read the cell")
        return read(self, name, start, count)

    monkeypatch.setattr(_Table, "getcol", getcol)
    if fields[bad_row] == 1:
        with pytest.raises(RuntimeError, match="cannot read"):
            ms.get_antenna_flag_counts("sample", "1")
        return
    expected, _ = _whole_table([_columns(rows[::2], 4)])
    assert ms.get_antenna_flag_counts("sample", "1") == expected
    assert [r[1:] for r in tables["reads"] if r[0] == "FLAG"][-3:] == [(0, 1), (2, 1), (4, 1)]


@pytest.mark.parametrize("same_dd", [False, True])
def test_field_reads_only_selected_runs_across_shape_changes(tables, monkeypatch, same_dd):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 64)
    rows = [(0, 1, True), (1, 1, False), (3, 0, True), (2, 0, False), (2, 2, True)]
    fields = np.array([0, 0, 1, 0, 0])
    dd = np.zeros(5, int) if same_dd else fields
    part = _columns(rows, 4)
    part["FLAG"] = list(np.moveaxis(part["FLAG"], -1, 0))
    part["FLAG"][2] = np.ones((1, 8), bool)
    tables["sample"] = {"DATA_DESC_ID": dd, "FIELD_ID": fields, **part}
    tables["DATA_DESC_ID == 0"] = {"FLAG": [f for f, d in zip(part["FLAG"], dd) if d == 0]}
    expected, display = _whole_table([_columns(rows[:2] + rows[3:], 4)])
    assert ms.get_antenna_flag_counts("sample", "F") == expected
    assert [r[1:] for r in tables["reads"] if r[0] == "FLAG"] == [(0, 2), (3, 1), (4, 1)]
    assert ms.get_antenna_flag_stats("sample", "0") == display
    _assert_only_shape_checks(tables)


@pytest.mark.parametrize("unsupported", [False, True])
def test_selected_field_spans_two_descriptions(tables, monkeypatch, unsupported):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 80)
    tables["unsupported"] = unsupported
    rows = [(3, 3, True), (0, 1, False), (2, 2, True), (1, 2, False), (1, 0, True)]
    dd = np.array([0, 0, 1, 1, 0])
    part = _columns(rows, 4)
    cells = list(np.moveaxis(part["FLAG"], -1, 0))
    other = _columns(rows[2:4], 8)
    cells[2:4] = np.moveaxis(other["FLAG"], -1, 0)
    tables["sample"] = {**part, "FLAG": cells, "DATA_DESC_ID": dd, "FIELD_ID": np.array([1, 0, 0, 0, 0])}
    for d in (0, 1):
        tables[f"DATA_DESC_ID == {d}"] = {"FLAG": [f for f, i in zip(cells, dd) if i == d]}
    expected, _ = _whole_table([_columns([rows[1], rows[4]], 4), other])
    assert ms.get_antenna_flag_counts("sample", "0") == expected
    assert [r[1:] for r in tables["reads"] if r[0] == "FLAG"] == [(1, 1), (2, 2), (4, 1)]
    _assert_only_shape_checks(tables)


def test_inconsistent_selected_runs_fail_before_flag_read(tables, monkeypatch):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 48)
    cells = [np.ones((2, 4), bool)] * 3 + [np.ones((4, 2), bool)]
    tables["sample"] = {"DATA_DESC_ID": np.zeros(4, int), "FIELD_ID": np.array([0, 0, 1, 0]),
                        "FLAG": cells}
    tables["DATA_DESC_ID == 0"] = {"FLAG": cells}
    with pytest.raises(RuntimeError, match="FLAG.*DATA_DESC_ID"):
        ms.get_antenna_flag_counts("sample", "0")
    assert not any(name == "FLAG" for name, _, _ in tables["reads"])


@pytest.mark.parametrize("unsupported", [False, True])
@pytest.mark.parametrize("changed", [(8, 2), (1, 16), (2, 7), (16,)])
def test_variable_shape_after_probe_stops_before_flag_read(tables, monkeypatch, changed, unsupported):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 32)
    part = _columns([(0, 1, True)] * 5, 8)
    part["FLAG"] = [np.ones((2, 8), bool)] * 4 + [np.ones(changed, bool)]
    tables["sample"] = {"DATA_DESC_ID": np.zeros(5, int), **part}
    tables["DATA_DESC_ID == 0"] = part
    tables["unsupported"] = unsupported
    with pytest.raises(RuntimeError, match="FLAG.*DATA_DESC_ID 0"):
        ms.get_antenna_flag_counts("sample")
    assert any("SHAPE(FLAG)" in q for q in tables["queries"])
    assert not any(name == "FLAG" for name, _, _ in tables["reads"])


def test_variable_column_cannot_claim_a_single_fixed_shape(tables, monkeypatch):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 64)
    monkeypatch.setattr(_Table, "isvarcol", lambda self, name: True, raising=False)
    monkeypatch.setattr(_Table, "getcolshapestring", lambda *args: ["[2, 8]"])
    part = _columns([(0, 1, True)] * 4, 8)
    part["FLAG"] = [np.ones((2, 8), bool)] * 3 + [np.ones((1, 16), bool)]
    tables["sample"] = {"DATA_DESC_ID": np.zeros(4, int), **part}
    with pytest.raises(RuntimeError, match="FLAG.*DATA_DESC_ID 0"):
        ms.get_antenna_flag_counts("sample")
    assert not any(name == "FLAG" for name, _, _ in tables["reads"])


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_selection_checks_each_description(tables, monkeypatch, reverse):
    monkeypatch.setattr(ms, "_CHUNK_SAMPLES", 48)
    tables["reverse"] = reverse
    parts = [_columns([(0, 1, True), (2, 2, False)] * 2, nchan) for nchan in (4, 8)]
    expected, _ = _whole_table(parts)
    for dd, part in enumerate(parts):
        part["FLAG"] = list(np.moveaxis(part["FLAG"], -1, 0))
        tables[f"DATA_DESC_ID == {dd}"] = part
    tables["sample"] = {"DATA_DESC_ID": np.repeat([0, 1], 4), "FLAG": parts[0]["FLAG"] + parts[1]["FLAG"]}
    assert ms.get_antenna_flag_counts("sample") == expected
    assert tables["shapes"] == [(0, 2)] * 3
    assert [r[1:] for r in tables["reads"] if r[0] == "FLAG"] == [(0, 3), (3, 1)] * 2
