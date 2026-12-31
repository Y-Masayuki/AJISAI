"""Pure tests of the I/O failure classifier and the gaincal handler."""
from __future__ import annotations

import errno
import shutil
from types import SimpleNamespace

import pytest

from ajisai import AJISAI, AJISAIConfig, ImagingConfig, SelfcalStep
from ajisai import core, stage_growth
from ajisai.core import is_io_failure


@pytest.mark.parametrize("exc,expected", [
    (OSError(errno.ENOSPC, "x"), True),
    (OSError(122, "x"), True),
    (OSError(errno.EROFS, "x"), True),
    (OSError(errno.EIO, "x"), True),
    (RuntimeError("[Errno 5] Input/output error"), True),
    (RuntimeError("FilebufIO::write - Input/output error"), True),      # casacore without a number
    (RuntimeError("[Errno 51] Network is unreachable"), False),
    (RuntimeError("SEVERE ... No space left on device"), True),
    (RuntimeError("Directory::create error"), True),
    (RuntimeError("Disk quota exceeded"), True),
    (RuntimeError("Read-only file system"), True),
    (RuntimeError("[Errno 28]"), True),
    (RuntimeError("Error in gaincal: errno = 122"), True),
    (RuntimeError("[Errno 30] x.cal"), True),
    (RuntimeError("[Errno 2] No such file: 28.cal"), False),
    (RuntimeError("[Errno 280]"), False),
    (OSError(errno.ENOENT, "missing"), False),
    (RuntimeError("write error: errno=28: x"), True),              # casacore
    (RuntimeError("[Errno 51]"), False),
    (RuntimeError("no solutions found in errno28.ms"), False),
    (RuntimeError("no solutions found in errno 28.ms"), False),
    (core.TableReplaceError(errno.EBUSY, "x"), True),
    (OSError(errno.EBUSY, "x"), False),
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
    with pytest.raises(RuntimeError, match="Errno 28"):
        _gaincal(monkeypatch, RuntimeError("[Errno 28]"))
    with pytest.raises(OSError):
        _gaincal(monkeypatch, OSError(errno.ENOSPC, "No space left on device"))


def test_a_table_that_cannot_be_replaced_is_not_a_stage_without_solutions(monkeypatch):
    with pytest.raises(core.TableReplaceError, match="busy"):
        _gaincal(monkeypatch, core.TableReplaceError(errno.EBUSY, "busy"))


def test_gaincal_other_exception_is_a_warning(monkeypatch):
    with pytest.warns(UserWarning, match="gaincal raised"):
        assert _gaincal(monkeypatch, RuntimeError("no data")) == (0, False)


# ------------------------------------------------------------- every copy and every write of a working file

#: a copy of a file, and a copy of a folder (shutil collects the errors of the files as text)
DISK = [OSError(errno.EIO, "Input/output error"), OSError(errno.ENOSPC, "No space left on device"),
        shutil.Error([("a", "b", "[Errno 5] Input/output error")]),
        shutil.Error([("a", "b", "[Errno 28] No space left on device")])]


def _fail(exc):
    def fail(*a, **k):
        raise exc
    return fail


def _run(tmp_path, **cfg):
    aj = object.__new__(AJISAI)
    aj.cfg = AJISAIConfig(vis="x.ms", **cfg)
    aj.workdir, aj.justification, aj._sfg = tmp_path, {"derived": {}}, None
    aj._derived = {"imsize": [8, 8], "working_vis": "w.ms"}
    (tmp_path / "intermediate").mkdir()
    return aj


@pytest.mark.parametrize("exc", DISK)
@pytest.mark.parametrize("product", ["fits", "image"])
def test_a_final_product_that_cannot_be_copied_stops_the_run(tmp_path, monkeypatch, product, exc):
    aj = _run(tmp_path)
    fits, image = tmp_path / "stage.fits", tmp_path / "stage.image"
    fits.write_bytes(b"x")
    image.mkdir()
    aj.final_fits = str(fits) if product == "fits" else None
    aj.final_image = str(image) if product == "image" else None
    aj.best_fits = aj.best_image = None
    monkeypatch.setattr(core.shutil, "copy2" if product == "fits" else "copytree", _fail(exc))
    with pytest.raises(OSError) as failure:
        aj._copy_final()
    assert failure.value is exc


@pytest.mark.parametrize("exc", DISK)
def test_the_start_of_the_final_image_that_cannot_be_copied_stops_the_run(tmp_path, monkeypatch, exc):
    aj = _run(tmp_path)
    for product in ("image", "model", "residual", "psf"):
        (tmp_path / f"sc1.{product}").mkdir()
    aj._selected_stage = lambda: {"stage": 1, "image_base": str(tmp_path / "sc1"), "nterms": 1}
    monkeypatch.setattr(core.shutil, "copytree", _fail(exc))
    with pytest.raises(OSError) as failure:
        aj._start_final_from_selected_stage(tmp_path / "final_clean")
    assert failure.value is exc


@pytest.mark.parametrize("exc", DISK[:2])
def test_a_mask_that_cannot_be_copied_or_written_stops_the_run(tmp_path, monkeypatch, exc):
    source = tmp_path / "user.crtf"
    source.write_text("#CRTFv0\n")
    grower = stage_growth.StageMaskGrower.from_user_crtf(str(source), str(tmp_path / "copy.crtf"))
    grower._event = _fail(exc)
    with pytest.raises(OSError):
        grower({"event": "stage", "stage": 1})
    assert grower({"event": "end", "ok": False})["action"] == "error"      # it closes a run that already stopped
    grower._event = _fail(ValueError("no residual"))
    assert grower({"event": "stage", "stage": 1})["action"] == "error"
    monkeypatch.setattr(stage_growth.shutil, "copyfile", _fail(exc))
    with pytest.raises(OSError):
        stage_growth.StageMaskGrower.from_user_crtf(str(source), str(tmp_path / "copy2.crtf"))


@pytest.mark.parametrize("exc", DISK[:2] + [RuntimeError("FilebufIO: write error: errno=28")])
def test_a_working_image_that_cannot_be_written_or_read_stops_the_run(tmp_path, monkeypatch, exc):
    """The noise image, the user mask on the grid and the start model: another way was taken instead."""
    model = tmp_path / "start.model"
    model.mkdir()
    aj = _run(tmp_path, imaging=ImagingConfig(mask_mode="user", user_mask="user.crtf", startmodel=(str(model),)))
    monkeypatch.setattr(core, "casatasks", SimpleNamespace(makemask=_fail(exc)))
    monkeypatch.setattr(core, "casatools", SimpleNamespace(image=lambda: SimpleNamespace(open=_fail(exc))))
    aj._tclean = _fail(exc)
    for step in (lambda: aj._noise_i_image({}), aj._user_mask_region, aj._start_model_kwargs):
        with pytest.raises(type(exc)) as failure:
            step()
        assert failure.value is exc


@pytest.mark.parametrize("exc", DISK[:2] + [RuntimeError("FilebufIO: write error: errno=28")])
def test_frame_labels_that_cannot_be_written_stop_the_run(tmp_path, monkeypatch, exc):
    (tmp_path / "x.ms" / "FIELD").mkdir(parents=True)
    monkeypatch.setattr(core, "_HAS_CASA", True)
    table = SimpleNamespace(open=_fail(exc), close=lambda: None, colnames=lambda: ["PHASE_DIR"])
    monkeypatch.setattr(core, "casatools", SimpleNamespace(table=lambda: table))
    with pytest.raises(type(exc)):
        core.relabel_J2000_to_ICRS(str(tmp_path / "x.ms"))
    table.open = lambda *a, **k: None
    monkeypatch.setattr(core, "_relabel_column", _fail(exc))
    with pytest.raises(type(exc)):
        core.relabel_J2000_to_ICRS(str(tmp_path / "x.ms"))


@pytest.mark.parametrize("halves_known", [True, False])
def test_a_failed_read_is_not_a_band_that_cannot_be_halved(monkeypatch, halves_known):
    """The first read asks for the band halves (the ML gate), or a second one does (scans of few integrations)."""
    aj = object.__new__(AJISAI)
    aj._derived = {"resolved_field_id": ""}
    aj.cfg = AJISAIConfig(vis="a.ms")
    aj._sc = {"halves": False, "ml": halves_known, "state0": None}
    monkeypatch.setattr(aj, "_check_antenna_rows", lambda vis: None, raising=False)
    monkeypatch.setattr(core._solint, "geometry", lambda st: None)
    monkeypatch.setattr(core._solint, "split_mode", lambda geom, half: "band")

    def read(path, fid, band_halves=False, per_hand=False):
        if band_halves:
            raise RuntimeError("TiledStMan read error: errno=5")
        return SimpleNamespace(y_half=None, y_hand=None, y_half_hand=None)
    monkeypatch.setattr(core, "read_vis_summary", read)
    with pytest.raises(RuntimeError, match="errno=5"):
        aj._read_state("a.ms")
