"""
An MS copy whose files differ from the source's in name or size stops the run as an I/O failure. Pure (no CASA).

casacore reads a truncated data file as zeros without an error, so a cut copy would only show as missing solutions.
"""
from __future__ import annotations

import errno
import os
import shutil

import pytest

from ajisai import core


@pytest.fixture()
def ms(tmp_path):
    """A directory shaped like an MS: data files, an empty file, a subtable, a lock, a link."""
    src = tmp_path / "input.ms"
    (src / "ANTENNA").mkdir(parents=True)
    for name, size in {"table.dat": 700, "table.f17_TSM0": 40000, "table.f3": 0, "table.lock": 325,
                       "ANTENNA/table.f0": 5000}.items():
        (src / name).write_bytes(os.urandom(size))
    os.symlink("table.dat", src / "linked")
    return src


def _copy_with(monkeypatch, then):
    """``then(copy)`` after the whole copy is made (copytree calls itself for the subtables)."""
    copytree = shutil.copytree

    def copy(src, dst, *args, **kwargs):
        out = copytree(src, dst, *args, **kwargs)
        if str(dst).endswith("copy.ms"):
            then(str(dst))
        return out

    monkeypatch.setattr(core.shutil, "copytree", copy)


def test_a_good_copy_passes(ms, tmp_path):
    core._copy_ms(ms, tmp_path / "copy.ms")
    for name in ("table.dat", "table.f17_TSM0", "table.f3", "ANTENNA/table.f0"):
        assert (tmp_path / "copy.ms" / name).read_bytes() == (ms / name).read_bytes()
    assert os.readlink(tmp_path / "copy.ms" / "linked") == "table.dat"


def test_the_lock_is_not_compared(ms, tmp_path, monkeypatch):
    _copy_with(monkeypatch, lambda dst: os.truncate(os.path.join(dst, "table.lock"), 0))
    core._copy_ms(ms, tmp_path / "copy.ms")


@pytest.mark.parametrize("name, size", [("table.f17_TSM0", 20000), ("table.f17_TSM0", 0), ("table.f17_TSM0", 39999),
                                        ("ANTENNA/table.f0", 2500), ("table.f17_TSM0", 40001)])
def test_a_file_of_another_size_stops(ms, tmp_path, monkeypatch, name, size):
    _copy_with(monkeypatch, lambda dst: os.truncate(os.path.join(dst, name), size))
    with pytest.raises(core.MSCopyError) as failure:
        core._copy_ms(ms, tmp_path / "copy.ms")
    text = str(failure.value)
    assert name in text and str(size) in text and str((ms / name).stat().st_size) in text
    assert failure.value.errno == errno.EIO and core.is_io_failure(failure.value)


@pytest.mark.parametrize("name", ["table.f17_TSM0", "table.f3", "ANTENNA/table.f0"])
def test_a_missing_file_stops(ms, tmp_path, monkeypatch, name):
    _copy_with(monkeypatch, lambda dst: os.remove(os.path.join(dst, name)))
    with pytest.raises(core.MSCopyError) as failure:
        core._copy_ms(ms, tmp_path / "copy.ms")
    assert name in str(failure.value) and core.is_io_failure(failure.value)


def test_a_missing_subtable_stops(ms, tmp_path, monkeypatch):
    _copy_with(monkeypatch, lambda dst: shutil.rmtree(os.path.join(dst, "ANTENNA")))
    with pytest.raises(core.MSCopyError) as failure:
        core._copy_ms(ms, tmp_path / "copy.ms")
    assert "ANTENNA" in str(failure.value) and core.is_io_failure(failure.value)


def test_no_data_are_read(ms, tmp_path, monkeypatch):
    """The comparison opens no file: it costs nothing beside the copy."""
    opened, real_open = [], open
    _copy_with(monkeypatch, lambda dst: monkeypatch.setattr(
        "builtins.open", lambda *a, **k: opened.append(a) or real_open(*a, **k)))
    core._copy_ms(ms, tmp_path / "copy.ms")
    monkeypatch.undo()
    assert opened == []


@pytest.mark.parametrize("number", [errno.ENOSPC, errno.EIO, errno.EACCES, errno.ENOENT])
def test_a_copy_that_fails_keeps_the_number_of_its_error(ms, tmp_path, monkeypatch, number):
    """copytree collects the errors of the files in one exception without a number."""
    copy2 = shutil.copy2

    def fail(src, dst, **kwargs):
        if os.path.basename(str(src)) == "table.f17_TSM0":
            raise OSError(number, os.strerror(number), str(src))
        return copy2(src, dst, **kwargs)

    copytree = shutil.copytree

    def copy(src, dst, *args, **kwargs):        # copytree hands the function on to its calls for the subtables
        if str(dst).endswith("copy.ms"):
            kwargs["copy_function"] = fail
        return copytree(src, dst, *args, **kwargs)

    monkeypatch.setattr(core.shutil, "copytree", copy)
    with pytest.raises(core.MSCopyError, match="table.f17_TSM0") as failure:
        core._copy_ms(ms, tmp_path / "copy.ms")
    assert failure.value.errno == number and core.is_io_failure(failure.value)
    assert isinstance(failure.value, OSError) and failure.value.__cause__ is not None
