"""Pure tests of the I/O failure classifier and the gaincal handler."""
from __future__ import annotations

import errno

import pytest

from ajisai import AJISAI, AJISAIConfig, SelfcalStep
from ajisai import core
from ajisai.core import is_io_failure


@pytest.mark.parametrize("exc,expected", [
    (OSError(errno.ENOSPC, "x"), True),
    (OSError(122, "x"), True),
    (OSError(errno.EROFS, "x"), True),
    (RuntimeError("SEVERE ... No space left on device"), True),
    (RuntimeError("Directory::create error"), True),
    (RuntimeError("Disk quota exceeded"), True),
    (RuntimeError("Read-only file system"), True),
    (OSError(errno.ENOENT, "missing"), False),
    (RuntimeError("no solutions found"), False),
    (ValueError("bad"), False),
])
def test_is_io_failure(exc, expected):
    assert is_io_failure(exc) is expected


def test_is_io_failure_follows_the_cause():
    try:
        try:
            raise OSError(errno.ENOSPC, "No space")
        except OSError as inner:
            raise RuntimeError("gaincal failed") from inner
    except RuntimeError as e:
        assert is_io_failure(e)


def _gaincal(monkeypatch, exc):
    class Tasks:
        def gaincal(self, **kw):
            raise exc
    monkeypatch.setattr(core, "casatasks", Tasks())
    aj = object.__new__(AJISAI)
    aj.cfg = AJISAIConfig(vis="x.ms")
    aj._derived = {"refant_id": 0, "antenna_names": ["A"]}
    return aj._run_gaincal("x.ms", "/nonexistent/c.pcal", "inf", SelfcalStep("p", "inf"), "0", "A")


def test_gaincal_reraises_io_failure(monkeypatch):
    with pytest.raises(RuntimeError, match="Directory::create"):
        _gaincal(monkeypatch, RuntimeError("Directory::create error"))
    with pytest.raises(OSError):
        _gaincal(monkeypatch, OSError(errno.ENOSPC, "No space left on device"))


def test_gaincal_other_exception_is_a_warning(monkeypatch):
    with pytest.warns(UserWarning, match="gaincal raised"):
        assert _gaincal(monkeypatch, RuntimeError("no data")) == (0, False)
