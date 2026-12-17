"""Do applycal and tclean raise when they cannot write ?

AJISAI does not catch the exceptions of applycal and tclean (only gaincal's, where it re-raises an I/O failure), so a
failed write stops the run only if the CASA task raises. A read-only target stands in for a full disk.
"""
from __future__ import annotations

import os
import shutil
import stat

import pytest

pytestmark = pytest.mark.casa


def _readonly(path):
    for root, dirs, files in os.walk(path):
        for n in dirs + files:
            p = os.path.join(root, n)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    os.chmod(path, os.stat(path).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _writable(path):
    for root, dirs, files in os.walk(path):
        os.chmod(root, os.stat(root).st_mode | stat.S_IWUSR)
        for n in files:
            p = os.path.join(root, n)
            os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


@pytest.fixture()
def small_ms(tmp_path):
    from tests.casa_sim import simulate_ms
    if os.geteuid() == 0:
        pytest.skip("root ignores read-only permissions")
    return simulate_ms(str(tmp_path / "w19.ms"), nant=8, nchan=(2, 2), chan_mhz=(500.0, 500.0), scans=2,
                       scan_s=60.0)


def test_applycal_raises_on_a_read_only_ms(small_ms, tmp_path):
    import casatasks
    cal = str(tmp_path / "w19.pcal")
    casatasks.gaincal(vis=small_ms, caltable=cal, solint="inf", calmode="p", refant="0", minsnr=0.0)
    _readonly(small_ms)
    try:
        with pytest.raises(Exception):
            casatasks.applycal(vis=small_ms, gaintable=[cal], applymode="calonly", calwt=False)
    finally:
        _writable(small_ms)


def test_tclean_raises_when_it_cannot_write_its_images(small_ms, tmp_path):
    import casatasks
    out = tmp_path / "ro"
    out.mkdir()
    _readonly(str(out))
    try:
        with pytest.raises(Exception):
            casatasks.tclean(vis=small_ms, imagename=str(out / "img"), imsize=64, cell="0.1arcsec", niter=0,
                             specmode="mfs", gridder="standard", deconvolver="hogbom", savemodel="none")
    finally:
        _writable(str(out))
        shutil.rmtree(str(out), ignore_errors=True)
