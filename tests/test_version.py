"""The version, the interface number ASEBI checks and the interface behind that number."""
import re
from dataclasses import fields
from pathlib import Path

import ajisai
from ajisai import ampstage, core, peaks, solint, stage_growth


def test_version_is_the_same_everywhere():
    py = Path(__file__).resolve().parents[1] / "pyproject.toml"
    m = re.search(r'^version\s*=\s*"([^"]+)"', py.read_text(), re.M)
    assert m and ajisai.__version__ == core.__version__ == m.group(1)
    assert f"version: {ajisai.__version__}" in (py.parent / "CITATION.cff").read_text().splitlines()


def test_version_is_a_release_or_development_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", ajisai.__version__)


def test_asebi_api_is_a_positive_integer_exported_by_the_package():
    assert isinstance(ajisai.ASEBI_API, int) and ajisai.ASEBI_API >= 1
    assert ajisai.ASEBI_API == core.ASEBI_API and "ASEBI_API" in ajisai.__all__


def test_the_interface_of_this_asebi_api_number():
    """The entry points, settings and constants that ASEBI_API 17 promises."""
    assert ajisai.ASEBI_API == 17
    # the amplitude stage and its line re-solve
    assert callable(ajisai.selfcal_amplitude) and callable(ajisai.amplitude_closure_after)
    assert callable(core.amplitude_resolve)
    assert ampstage.UV_TREND_TEST is True and "uv_trend" in ampstage.PRECONDITION_KEYS
    # gain settings and mosaics
    assert core.GainCalConfig().per_antenna_band_correction == "one_sided"
    assert core.GainCalConfig().stage1_rule == "per_part"
    assert core.MOSAIC_FIELDS == "*" and core.ImagingConfig().phasecenter is None
    # stage-wise mask growth
    names = {f.name for f in fields(core.ImagingConfig)}
    assert {"mask_growth", "mask_growth_search", "mask_growth_search_detached_at_level",
            "mask_growth_candidates"} <= names
    assert "mask_growth_exclude" not in names and "mask_growth_extent" not in names
    assert stage_growth.SFG_VERSION == 8 and stage_growth.rule_record()["version"] == 8
    assert stage_growth.CANDIDATE_FACTORS == (1, 3) and stage_growth.CANDIDATE_Z_MIN == 3.0
    assert stage_growth.CANDIDATE_STAT == "variance_excess"
    assert stage_growth.CLIP_K == 2.0 and stage_growth.CLIP_FACTOR == 3
    assert callable(stage_growth.StageMaskGrower.undone) and callable(stage_growth.StageMaskGrower.remade)
    assert callable(core.AJISAI._sfg_remake_after_undo)
    # the re-solve of the last accepted phase stage against the final model
    assert callable(core.phase_resolve) and callable(solint.model_resolve_compare)
    assert core.PHASE_RESOLVE_FILES == {"receiving": "phase_resolve_receiving.ms", "table": "phase_resolve.pcal"}
    # peak tracking, flag reasons and the reach of the corrections
    assert callable(peaks.track)
    assert callable(core.flag_reasons) and callable(core.correction_reach)
