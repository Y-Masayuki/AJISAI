"""Guards at the edges of a run: CASA that fails at import, the output name, the metric name.

None of these tests needs CASA.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from ajisai import AJISAI, AJISAIConfig

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def existing_vis(tmp_path):
    p = tmp_path / "fake.ms"
    p.mkdir()
    return str(p)


def test_casa_that_raises_a_non_import_error_counts_as_absent(tmp_path):
    """casatools raising its own error at import (e.g. runtime data not found) leaves ajisai importable."""
    fake = tmp_path / "fake_site"
    fake.mkdir()
    (fake / "casatools.py").write_text("raise RuntimeError('runtime data not found')\n")
    (fake / "casatasks.py").write_text("")
    code = textwrap.dedent("""
        import ajisai
        from ajisai import core, ms_utils
        assert core._HAS_CASA is False and ms_utils._HAS_CASA is False
        assert core._CASA_IMPORT_ERROR == "RuntimeError: runtime data not found"
        assert ms_utils._CASA_IMPORT_ERROR == "RuntimeError: runtime data not found"
        for mod in (core, ms_utils):
            try:
                mod._require_casa()
            except RuntimeError as err:
                assert "Import error: RuntimeError: runtime data not found" in str(err), err
            else:
                raise AssertionError("_require_casa did not raise")
        print("OK")
    """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(fake), REPO]), MPLBACKEND="Agg")
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("OK")


@pytest.mark.parametrize("suffix", ["", "/"])
def test_default_projname_ignores_a_trailing_slash(tmp_path, existing_vis, monkeypatch, suffix):
    monkeypatch.chdir(tmp_path)
    aj = AJISAI(AJISAIConfig(vis=existing_vis + suffix, field="0"))
    aj._setup_workdir()
    assert aj._derived["projname"] == "fake_field0"
    assert os.path.basename(aj._derived["workdir"]) == "ajisai_fake_field0"


@pytest.mark.parametrize("metric", ["dynamic_range", "peak_snr", "snr"])
def test_quality_metric_accepted(existing_vis, metric):
    AJISAI(AJISAIConfig(vis=existing_vis, quality_metric=metric))._validate_inputs()


@pytest.mark.parametrize("metric", ["dynamicrange", "SNR", "rms", ""])
def test_quality_metric_unknown_raises(existing_vis, metric):
    with pytest.raises(ValueError, match="quality_metric"):
        AJISAI(AJISAIConfig(vis=existing_vis, quality_metric=metric))._validate_inputs()
