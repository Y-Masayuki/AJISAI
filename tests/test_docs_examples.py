"""Exercise the public examples offline, including interrupted preparation."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import runpy
import sys
import tarfile
from textwrap import dedent
from types import SimpleNamespace

import pytest

from ajisai import AJISAI, AJISAIConfig, solint


ROOT = Path(__file__).resolve().parents[1]


def test_quickstarts_identify_input_column():
    for path in ("README.md", "docs/quickstart.md"):
        text = (ROOT / path).read_text()
        assert "`DATA`" in text and "`CORRECTED_DATA`" in text


def test_held_out_decision_uses_corrected_score():
    # A raw loss on the held-out rows can still pass the score test.
    score = solint.corrected_improvement(0.002, 0.006, 10, 20, 0.001)
    assert score["improvement_corr"] == pytest.approx(0.003)
    assert solint.acceptance(2, score["improvement_corr"], 0.002)["accept"]
    assert not solint.acceptance(1, 0.003, float("nan"))["accept"]
    for path in ("README.md", "docs/index.rst"):
        assert "loss-corrected" in (ROOT / path).read_text().lower()


def test_tutorial_keeps_existing_continuum_ms(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    path = Path("twhya_continuum.ms")
    path.mkdir()
    tutorial = (ROOT / "docs/tutorials/twhya.md").read_text()
    script = tutorial.split("### Step 2:")[1].split("```python\n")[1].split("```")[0]
    tasks = SimpleNamespace(split=lambda **kw: pytest.fail("would overwrite an MS"),
                            rmtables=lambda *args: pytest.fail("would remove an MS"))
    monkeypatch.setitem(sys.modules, "casatasks", tasks)
    with pytest.raises(FileExistsError):
        exec(script, {})


def test_template_reproduces_defaults(monkeypatch):
    monkeypatch.setattr(AJISAI, "run", lambda self: self)
    cfg = runpy.run_path(str(ROOT / "examples/full_config_template.py"))["cfg"]
    assert cfg == AJISAIConfig(vis=cfg.vis)


def test_initial_clean_only_example():
    guide = (ROOT / "docs/configuration.md").read_text()
    steps = guide.split("`steps: Tuple[SelfcalStep, ...]`")[1]
    examples = [b.split("```")[0] for b in steps.split("```python\n")[1:]]
    script = next(code for code in examples if "steps=()" in code)
    ns = {}
    exec(dedent(script), ns)
    cfg = ns["cfg"]
    AJISAI(cfg)._validate_schedule()
    assert cfg.schedule.mode == "fixed" and not cfg.schedule.steps
    assert not cfg.imaging.final_depth


def test_retry_guide_identifies_the_solve_record():
    guide = (ROOT / "docs/configuration.md").read_text()
    section = guide.split('`combine: str = "scan"`')[1].split('`spw_mode:')[0]
    for key in ("casa_references", "calls", "recovered"):
        assert f"`{key}`" in section


def test_reference_matches_tutorial():
    base = ROOT / "docs/_static"
    log = json.loads((base / "justification.json").read_text())
    tutorial = (ROOT / "docs/tutorials/twhya.md").read_text()
    assert "AJISAI " + log["ajisai_version"] in tutorial
    assert "CASA " + log["casa_version"] in tutorial
    assert log["derived"]["refant"]["refant"] == "DA42"
    assert log["selfcal"]["accepted_stages"] == [1, 2, 3]
    assert log["final_image"]["stop_nsigma"] == 2
    with (base / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(log["iterations"]) == 4
    for row, metric in zip(rows, log["iterations"]):
        line = next(t for t in tutorial.splitlines() if t.startswith("| " + row["iteration"] + " "))
        fields = [x.strip() for x in line.strip("|").split("|")]
        assert fields[1] == metric["label"] == row["label"]
        for i, key, scale in [(4, "peak_jy_beam", 1e3), (5, "rms_jy_beam", 1e6), (6, "dynamic_range", 1)]:
            assert float(row[key]) == metric[key]
            assert fields[i] == f"{scale * metric[key]:.2f}"


@pytest.fixture
def demo(tmp_path, monkeypatch):
    # Keep the CASA-prompt entry point inactive, even on a CASA host.
    for name in ("casatasks", "casashell"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    spec = importlib.util.spec_from_file_location("demo", ROOT / "examples/run_twhya_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DATA_DIR = str(tmp_path)
    return mod


def test_short_download_is_not_cached(demo, monkeypatch, tmp_path):
    response = io.BytesIO(b"partial")
    response.headers = {"Content-Length": "128"}
    monkeypatch.setattr(demo.ssl, "create_default_context", lambda **kw: None)
    monkeypatch.setattr(demo.urllib.request, "urlopen", lambda *args, **kw: response)
    with pytest.raises((OSError, RuntimeError)):
        demo.prepare_data()
    assert not (tmp_path / demo.TAR_NAME).exists()


def test_incomplete_extraction_is_not_reused(demo, monkeypatch, tmp_path):
    with tarfile.open(tmp_path / demo.TAR_NAME, "w") as tf:
        t = tarfile.TarInfo(demo.RAW_MS_NAME + "/table.dat")
        t.size = 2
        tf.addfile(t, io.BytesIO(b"ok"))
    with monkeypatch.context() as m:
        def interrupted(self, path, **kwargs):
            (Path(path) / demo.RAW_MS_NAME).mkdir()
            raise OSError("interrupted")
        m.setattr(tarfile.TarFile, "extractall", interrupted)
        with pytest.raises(OSError):
            demo.prepare_data()
    assert (Path(demo.prepare_data()) / "table.dat").read_bytes() == b"ok"


@pytest.mark.parametrize("raises", [True, False])
def test_incomplete_split_is_not_reused(demo, monkeypatch, tmp_path, raises):
    def split(**kw):
        Path(kw["outputvis"]).mkdir()
        if raises:
            raise RuntimeError("interrupted")
        return False
    tasks = SimpleNamespace(split=split, rmtables=lambda *args: None)
    monkeypatch.setitem(sys.modules, "casatasks", tasks)
    with pytest.raises(RuntimeError):
        demo.split_continuum("input.ms")
    assert not (tmp_path / demo.CONT_MS_NAME).exists()

    def complete(**kw):
        path = Path(kw["outputvis"])
        path.mkdir()
        (path / "table.dat").write_bytes(b"ok")
    tasks.split = complete
    for _ in range(2):
        assert (Path(demo.split_continuum("input.ms")) / "table.dat").read_bytes() == b"ok"
