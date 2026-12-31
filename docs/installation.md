# Installation

Install AJISAI 0.4.0 from PyPI or from the public repository. Use the
Python interpreter that will run your analysis.

## Requirements

- AJISAI requires Python 3.8 or newer. Choose a Python version supported
  by your CASA distribution.
- Pipeline runs need CASA. Use monolithic CASA or the modular packages
  `casatools` and `casatasks` (both at least 6.5).
- pip installs NumPy, pandas, Matplotlib, Astropy and SciPy with AJISAI.
  Stage-wise mask growth uses SciPy to fill small holes.

### Python and CASA versions

AJISAI itself runs on Python 3.8 and newer. The CASA version follows from
the Python version. Modular CASA from PyPI publishes `casatools` wheels
(Linux and macOS) only for these combinations:

| Python | Modular CASA on PyPI (`pip install "ajisai[casa]"`) |
|---|---|
| 3.8 | 6.5.0 – 6.6.5 |
| 3.9 | none; use another Python or monolithic CASA |
| 3.10 | 6.6.0 – 6.7.0 |
| 3.11 | 6.6.5 – 6.7.0 |
| 3.12 | 6.7.0 – 6.7.6 |
| 3.13 | 6.7.2 – 6.7.6 |

With monolithic CASA, install AJISAI into the Python that comes with it
(for example CASA 6.5.6 with Python 3.8, CASA 6.7.4 with Python 3.12).

The full test suite, including the tests that run CASA on simulated
measurement sets, passes with monolithic CASA 6.5.6 (Python 3.8) and
6.7.4 (Python 3.12), and with modular CASA 6.7.0 (Python 3.11) and 6.7.6
(Python 3.12). AJISAI does not check the CASA version at run time; other
versions from 6.5 on are expected to work but are not tested.

:::{note}
**Interactive masking** requires the CASA viewer. AJISAI warns that
CASA 6.7 and later lack this viewer. Use `mask_mode="auto-multithresh"`
by default or supply a mask with `mask_mode="user"`.
See the [configuration reference](configuration.md).
:::

## Install AJISAI 0.4.0

In a Python environment with CASA already available, run

```bash
python -m pip install "ajisai==0.4.0"
```

For monolithic CASA, replace `python` with the Python interpreter from
that distribution. To install modular CASA along with AJISAI, use
`python -m pip install "ajisai[casa]==0.4.0"`.

For modular CASA, prepare the [runtime data](#runtime-data-of-modular-casa)
before importing CASA. Then [verify the installation](#verifying-the-installation)
in the Python environment you will use for analysis.

To work from the source, for example to run the tests, clone the tagged
release and install it in editable mode:

```bash
git clone --branch v0.4.0 https://github.com/Y-Masayuki/AJISAI
cd AJISAI
python -m pip install -e .
```

With the source, `python -m pip install -e ".[casa]"` adds modular CASA.

### Runtime data of modular CASA

Modular CASA (`casatools` and `casatasks` from PyPI) needs its runtime data,
including the measures tables, before its first import. With the default
location, create the folder and fetch the data once (about 340 MB):

```bash
mkdir -p ~/.casa/data
python -m casaconfig --pull-data
```

Later imports keep the data up to date. Monolithic CASA includes its data.

### Offline installation

On a connected system with matching Python and platform, collect wheels
for the build tools (`setuptools>=64` and `wheel`), the dependencies
and their dependencies. Include modular CASA if needed. Transfer those
wheels, the tagged AJISAI source and the data files required by CASA.
In the copied AJISAI directory, with CASA available, run

```bash
python -m pip install --no-index --find-links /path/to/wheels -e .
```

## Development install (editable, with tests and docs)

To develop or test AJISAI, run the following in your clone:

```bash
python -m pip install -e ".[dev]"
```

This installs AJISAI in editable mode along with development tools (`pytest`,
`ruff`). Tests that need CASA are skipped when `casatools` or
`casatasks` cannot be imported. To run them as well, install
modular CASA with the development tools, fetch its runtime data (see above)
and select the CASA tests; they build small simulated measurement sets and
take a few minutes:

```bash
python -m pip install -e ".[dev,casa]"
pytest -m casa
```

To also build the documentation locally:

```bash
python -m pip install -e ".[dev,docs]"
cd docs
make html
open _build/html/index.html      # or your preferred browser command
```

## Verifying the installation

Check the version and import location from outside the source directory.
The math check returns a Boolean. Neither command requires CASA.

```bash
python -c "import ajisai; print(ajisai.__version__, ajisai.__file__)"
python -c "from ajisai.ms_utils import _self_check_math; assert _self_check_math()"
```

Check that the same interpreter can also load the CASA tools and tasks.

```bash
python -c "import casatools, casatasks"
```

For an end-to-end check, run the demo from the repository root with CASA
and enough disk space for the data and outputs. It downloads the public
TW Hya dataset if needed and reuses cached data and the prepared MS.
It does not check that an MS already there is complete, so start in a fresh
directory if an earlier download was interrupted.

```bash
python examples/run_twhya_demo.py
```

See the [TW Hya tutorial](tutorials/twhya.md) for a full walkthrough.

## Troubleshooting

**Missing `casatools` or `casatasks`**
:   AJISAI can import without CASA. A run and the main functions raise
    `RuntimeError` if the modules are unavailable. Low-level helpers that
    call CASA directly can raise other errors. Use the same Python
    environment for the install and the run.

**CASA present but not usable**
:   If `casatools` fails at import, for example because its runtime data
    are missing and cannot be downloaded, AJISAI still imports and treats
    CASA as unavailable. The `RuntimeError` of an operation that needs CASA
    then ends with `Import error:` and the original message. Fetch the
    runtime data (see above) and try again.

**Interactive masking warning**
:   AJISAI warns whenever you select interactive masking. Check the
    reported CASA version and viewer availability. Without a viewer,
    use `"auto-multithresh"` or supply a mask with `"user"`.

**Warning: `actual dirty-image beam differs from predicted ... by N%`**
:   When `uvtaper` is set, AJISAI's predicted effective beam is based on an
    empirical approximation. Mismatches up to 20-30% are normal for strong
    tapers. The default cell rule (`cell_rule="umax"`, 1/(5 u_max)) does not
    depend on the prediction; with the legacy `cell_rule="percentile"`,
    override `ImagingConfig.cellpix` or set `ImagingConfig.cell` for tighter
    pixel sampling. See [Configuration reference](configuration.md).
