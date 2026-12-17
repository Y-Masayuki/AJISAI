"""Compare counts and fractions with a row-by-row reference on a variable-shape FLAG column.

The simulated spectral windows have different channel counts. Exercise
both unfiltered reads and a field selection spanning both shapes.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.casa


def _row_counts(vis, field_id=None):
    """Count fully flagged rows independently using one getcell per row."""
    import casatools
    tb = casatools.table()
    tb.open(vis)
    try:
        a1 = tb.getcol("ANTENNA1")
        a2 = tb.getcol("ANTENNA2")
        fid = tb.getcol("FIELD_ID")
        dd = tb.getcol("DATA_DESC_ID")
        full = np.array([bool(np.all(tb.getcell("FLAG", r))) for r in range(tb.nrows())])
    finally:
        tb.close()
    atb = casatools.table()
    atb.open(vis + "/ANTENNA")
    names = list(atb.getcol("NAME"))
    atb.close()
    keep = np.ones(a1.size, bool) if field_id is None else fid == field_id
    counts = []
    for i in range(len(names)):
        m = keep & ((a1 == i) | (a2 == i))
        counts.append((int(m.sum()), int(full[m].sum())))
    return names, counts, np.unique(dd[keep], return_counts=True)[1]


def _reference(vis, field_id=None):
    names, counts, _ = _row_counts(vis, field_id)
    return {name: bad / n if n else 1.0 for name, (n, bad) in zip(names, counts)}


@pytest.fixture(scope="module")
def flagged_ms(tmp_path_factory):
    """Two spws of 4 and 8 channels (FLAG of variable shape). Antenna 0 fully flagged in the second spw only; one
    channel of every antenna-1 row flagged in the first spw (not fully flagged); antenna 2 fully flagged in the
    first scan of both spws."""
    import casatools
    from tests.casa_sim import simulate_ms
    ms = simulate_ms(str(tmp_path_factory.mktemp("flagstats") / "v.ms"), nchan=(4, 8), chan_mhz=(250.0, 125.0),
                     nant=8, scans=2, scan_s=60.0, phase_rms_deg=0.0, seed=3)
    tb = casatools.table()
    tb.open(ms, nomodify=False)
    try:
        dd = tb.getcol("DATA_DESC_ID")
        a1 = tb.getcol("ANTENNA1")
        a2 = tb.getcol("ANTENNA2")
        scan = tb.getcol("SCAN_NUMBER")
        first = int(scan.min())
        for r in range(tb.nrows()):
            f = np.array(tb.getcell("FLAG", r))
            if (a1[r] == 0 or a2[r] == 0) and dd[r] == 1:
                f[:] = True
            elif (a1[r] == 1 or a2[r] == 1) and dd[r] == 0:
                f[:, 0] = True
            if (a1[r] == 2 or a2[r] == 2) and scan[r] == first:
                f[:] = True
            tb.putcell("FLAG", r, f)
    finally:
        tb.close()
    return ms


def test_the_flag_column_has_a_variable_shape(flagged_ms):
    import casatools
    tb = casatools.table()
    tb.open(flagged_ms)
    try:
        shapes = {tuple(np.shape(tb.getcell("FLAG", r))) for r in range(0, tb.nrows(), max(tb.nrows() // 50, 1))}
    finally:
        tb.close()
    assert len({s[1] for s in shapes}) == 2           # 4 and 8 channels


def test_shape_query_distinguishes_mixed_and_uniform_selections(flagged_ms):
    """Exercise the native check itself, so a slow fallback cannot hide a TaQL error."""
    import casatools
    from ajisai.ms_utils import _uniform_flag_shape

    tb = casatools.table()
    tb.open(flagged_ms)
    try:
        assert _uniform_flag_shape(tb, tb.nrows(), 7) is None
        for dd in np.unique(tb.getcol("DATA_DESC_ID")):
            sel = f"DATA_DESC_ID == {dd}"
            sub = tb.query(sel)
            try:
                expected = sub.getcell("FLAG", 0).shape
                assert _uniform_flag_shape(sub, sub.nrows(), 7, tb, sel) == expected
            finally:
                sub.close()
    finally:
        tb.close()


def test_fractions_equal_the_row_by_row_reference(flagged_ms):
    from ajisai.ms_utils import get_antenna_flag_stats
    got = get_antenna_flag_stats(flagged_ms)
    ref = _reference(flagged_ms)
    assert set(got) == set(ref)
    for n in ref:
        assert got[n] == pytest.approx(ref[n], abs=1e-12), n
    names = list(ref)                                  # antenna-table order
    assert 0.0 < got[names[0]] < 1.0                  # antenna 0: fully flagged in one spw of two
    assert got[names[2]] > 0.0                        # antenna 2: fully flagged in the first scan
    assert got[names[1]] < got[names[2]]              # antenna 1: one flagged channel does not count


def test_flag_counts_across_block_boundaries(flagged_ms, monkeypatch):
    from ajisai import ms_utils

    names, counts, sizes = _row_counts(flagged_ms)
    reference = {name: bad / n if n else 1.0 for name, (n, bad) in zip(names, counts)}
    table = ms_utils.casatools.table
    reads = []

    class TracedTable:
        def __init__(self, tb):
            self.tb = tb

        def __getattr__(self, name):
            return getattr(self.tb, name)

        def query(self, *args, **kwargs):
            return TracedTable(self.tb.query(*args, **kwargs))

        def getcol(self, name, startrow=0, nrow=-1, *args, **kwargs):
            if name == "FLAG":
                reads.append((startrow, nrow))
            return self.tb.getcol(name, startrow, nrow, *args, **kwargs)

        def getcell(self, name, row):
            if name == "FLAG":
                reads.append((row, 1))
            return self.tb.getcell(name, row)

    monkeypatch.setattr(ms_utils, "casatools", SimpleNamespace(table=lambda: TracedTable(table())))
    monkeypatch.setattr(ms_utils, "_CHUNK_SAMPLES", 7 * 2 * 8)
    assert all(size > 7 for size in sizes)
    expected = [(start, min(7, size - start)) for size in sizes for start in range(0, size, 7)]
    assert ms_utils.get_antenna_flag_counts(flagged_ms) == counts
    assert reads == expected
    reads.clear()
    assert ms_utils.get_antenna_flag_stats(flagged_ms) == reference
    assert reads == expected

    tb = table()
    tb.open(flagged_ms)
    try:
        fields = tb.getcol("FIELD_ID")
    finally:
        tb.close()
    fid = int(fields[0])
    _, selected, sizes = _row_counts(flagged_ms, field_id=fid)
    assert len(sizes) == 2
    reads.clear()
    assert ms_utils.get_antenna_flag_counts(flagged_ms, field=str(fid)) == selected
    assert all(0 < nr <= 7 for _, nr in reads)
    rows = [r for start, nr in reads for r in range(start, start + nr)]
    assert rows == np.flatnonzero(fields == fid).tolist()


def test_field_selection_by_id_and_by_name(flagged_ms):
    import casatools
    from ajisai.ms_utils import get_antenna_flag_stats
    ftb = casatools.table()
    ftb.open(flagged_ms + "/FIELD")
    names = list(ftb.getcol("NAME"))
    ftb.close()
    tb = casatools.table()
    tb.open(flagged_ms)
    fid = int(np.bincount(tb.getcol("FIELD_ID")).argmax())     # the field that holds the rows
    tb.close()
    ref = _reference(flagged_ms, field_id=fid)
    for sel in (str(fid), names[fid]):
        got = get_antenna_flag_stats(flagged_ms, field=sel)
        for n in ref:
            assert got[n] == pytest.approx(ref[n], abs=1e-12), (sel, n)
    with pytest.raises(ValueError):
        get_antenna_flag_stats(flagged_ms, field="no_such_field")
