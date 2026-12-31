"""A gain table left from an earlier solve is never read as the result of a new one."""
import pytest

from ajisai import core


def test_a_table_that_could_not_be_removed_stops_the_run(tmp_path, monkeypatch):
    table = tmp_path / "sc2.pcal"
    table.mkdir()
    (table / "table.dat").write_bytes(b"old")
    run = object.__new__(core.AJISAI)
    monkeypatch.setattr(run, "_check_antenna_rows", lambda vis: None, raising=False)
    monkeypatch.setattr(core, "gaincal_every_observation", lambda *a, **kw: pytest.fail("solved"))
    run.cfg = None
    with pytest.raises(core.StorageError, match="could not be removed") as failure:
        run._run_gaincal("copy.ms", str(table), "inf", None, "0", "A1", append=False)
    assert core.is_io_failure(failure.value)
    assert (table / "table.dat").read_bytes() == b"old"
