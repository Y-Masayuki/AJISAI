"""
A correction reaches only the data its gains were solved on. Marked ``casa``.

The input holds two fields. Only the first is self-calibrated:

* the delivered measurement set keeps the DATA of the other field, also when the input has an old CORRECTED_DATA column
  and also when both fields belong to one observation;
* an observation without solutions keeps its DATA, not the values of an old CORRECTED_DATA column;
* a measurement set whose tables are links is copied with its tables: writing to the copy leaves the input unchanged.
"""
from __future__ import annotations

import os
import shutil
import types

import numpy as np
import pytest

from tests.test_casa_empty_solve import CRTF, _run, _table
from tests.test_casa_missing_observation import _ids

pytestmark = pytest.mark.casa


def _columns(ms, *columns):
    """FIELD_ID and the columns, ordered by time, spw and antennas (split renumbers the data descriptions)."""
    _, spw = _ids(ms)
    tb = _table(ms)
    try:
        order = np.lexsort([tb.getcol("ANTENNA2"), tb.getcol("ANTENNA1"), spw, tb.getcol("TIME")])
        return [tb.getcol(c)[..., order] for c in ("FIELD_ID",) + columns]
    finally:
        tb.close()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    import casatasks
    from tests.casa_sim import simulate_ms
    work = tmp_path_factory.mktemp("ajisai_selected")
    kw = dict(nant=10, nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=3, scan_s=120.0, int_s=6.0, noise="10mJy",
              phase_rms_deg=40.0, source=[(0.1, 0.0, 0.0, 0.5, 0.35, 0.0)])
    parts = [simulate_ms(str(work / "a.ms"), date="2026/01/15/00:00:00", seed=3, **kw),
             simulate_ms(str(work / "b.ms"), date="2026/01/17/00:00:00", seed=4, dec="-30d10m00.0s", **kw)]
    ms = str(work / "two.ms")
    casatasks.concat(vis=parts, concatvis=ms, dirtol="0.01arcsec", copypointing=False)
    field, = _columns(ms)
    assert set(field.tolist()) == {0, 1}
    (work / "region.crtf").write_text(CRTF)
    return types.SimpleNamespace(work=work, ms=ms)


def _variant(data, path, *, one_observation=False, old_column=False):
    shutil.copytree(data.ms, path)
    tb = _table(path, nomodify=False)
    try:
        if one_observation:
            tb.putcol("OBSERVATION_ID", np.zeros(tb.nrows(), np.int32))
            tb.putcol("SCAN_NUMBER", tb.getcol("SCAN_NUMBER") + 100 * tb.getcol("FIELD_ID"))
    finally:
        tb.close()
    if old_column:
        import casatasks
        casatasks.clearcal(vis=path, addmodel=False)
        tb = _table(path, nomodify=False)
        try:
            tb.putcol("CORRECTED_DATA", 7.0 * tb.getcol("DATA"))
        finally:
            tb.close()
    return path


@pytest.mark.parametrize("one_observation", [False, True])
@pytest.mark.parametrize("old_column", [False, True])
def test_the_other_field_keeps_its_data(data, tmp_path, monkeypatch, one_observation, old_column):
    ms = _variant(data, str(tmp_path / "in.ms"), one_observation=one_observation, old_column=old_column)
    shutil.copy(str(data.work / "region.crtf"), str(tmp_path / "region.crtf"))
    run = _run(tmp_path, ms, "out", monkeypatch, field="0")
    assert run.aj.justification["selfcal"]["accepted_stages"]
    f0, d0, w0 = _columns(ms, "DATA", "WEIGHT")
    f1, d1, w1 = _columns(run.aj.final_ms, "DATA", "WEIGHT")
    np.testing.assert_array_equal(f0, f1)
    assert not np.array_equal(d0[..., f0 == 0], d1[..., f0 == 0])
    np.testing.assert_array_equal(d0[..., f0 == 1], d1[..., f0 == 1])
    np.testing.assert_array_equal(w0[..., f0 == 1], w1[..., f0 == 1])


@pytest.mark.parametrize("how", ["one", "several", "amplitude"])
def test_a_missing_observation_ignores_an_old_corrected_column(data, tmp_path, how):
    import casatasks
    from ajisai import AJISAI, AJISAIConfig, core
    ms, table = str(tmp_path / "in.ms"), str(tmp_path / "t.cal")
    _variant(data, ms, old_column=True)
    casatasks.gaincal(vis=ms, caltable=table, field="0", solint="60s", combine="", refant="0", minblperant=4,
                      calmode="ap" if how == "amplitude" else "p", gaintype="T", minsnr=3.0)
    aj = AJISAI(AJISAIConfig(vis=ms, verbose=False))
    leave = {(1, 0): True, (1, 1): True}
    if how == "one":
        aj._applycal(ms, table, spwmap=[], interp="linearPDperobs", leave=leave)
    elif how == "several":
        aj._applycal_tables(ms, [(table, None)], interp="linearPDperobs", leave=leave)
    else:
        core._apply_amplitude_table(ms, table, None, leave=leave)
    f, d, c = _columns(ms, "DATA", "CORRECTED_DATA")
    np.testing.assert_array_equal(c[..., f == 1], d[..., f == 1])
    assert not np.array_equal(c[..., f == 0], d[..., f == 0])


def test_a_copy_of_a_linked_measurement_set_is_independent(data, tmp_path):
    from ajisai import core
    backing, src, dst = str(tmp_path / "store.ms"), tmp_path / "in.ms", str(tmp_path / "copy.ms")
    shutil.copytree(data.ms, backing)
    src.mkdir()
    for name in os.listdir(backing):
        os.symlink(os.path.join(backing, name), str(src / name))
    before = _columns(backing, "DATA")
    core._copy_ms(str(src), dst)
    tb = _table(dst, nomodify=False)
    try:
        tb.putcol("DATA", 2.0 * tb.getcol("DATA"))
    finally:
        tb.close()
    tb = _table(os.path.join(dst, "FIELD"), nomodify=False)
    try:
        tb.putcell("NAME", 0, "changed")
    finally:
        tb.close()
    after = _columns(backing, "DATA")
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    tb = _table(os.path.join(backing, "FIELD"))
    try:
        assert tb.getcell("NAME", 0) != "changed"
    finally:
        tb.close()
    f, d = _columns(dst, "DATA")
    np.testing.assert_array_equal(d, 2.0 * before[1])
