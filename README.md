# AJISAI: Automated Justification-based Imaging and Self-calibration for ALMA Infrastructure <img src="https://raw.githubusercontent.com/Y-Masayuki/AJISAI/main/docs/_static/ajisai_logo.png" align="right" height="139" />

[![CI](https://github.com/Y-Masayuki/AJISAI/actions/workflows/ci.yml/badge.svg)](https://github.com/Y-Masayuki/AJISAI/actions/workflows/ci.yml)
[![Documentation Status](https://app.readthedocs.org/projects/ajisai/badge/?version=latest)](https://ajisai.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/1248874800.svg)](https://doi.org/10.5281/zenodo.23053992)

**AJISAI 0.4.0** automates self-calibration and imaging of ALMA continuum
data in CASA. Its name comes from the Japanese word for hydrangea (紫陽花).

## Design principles

1. **Start with a measurement set (MS).** Only `vis` is required. AJISAI
   combines fixed defaults with settings measured from the data.
2. **Trace the decisions.** `justification.json` contains the configuration,
   measurements and reasons for key choices such as the reference antenna,
   image geometry and solution intervals.
3. **Check phase corrections on held-out data.** AJISAI solves trial gains
   on every other integration and measures how well they align the
   integrations in between with the sky model. Then it swaps the halves.
   Short scans can use halves of the band. The sky model uses both halves.
   The loss-corrected score estimates the gain in coherent signal, allowing
   for the extra noise of solving on half the data. Its uncertainty σ comes
   from leaving out one antenna at a time. It is not the noise of the image.
   The first stage lines up the execution blocks and may lose up to 2σ.
   Later stages must gain more than 1σ. From stage 2 a fall in image
   dynamic range also rejects a stage.

Automatic grouping prefers separate spectral windows in stage 1. If the
predicted signal-to-noise test (G1) fails, AJISAI combines the windows
and tries G1 again. Shorter intervals start with combined windows.
Held-out tests can favour separate windows or basebands.
The automated rules are deterministic for fixed data, configuration,
software versions and mask inputs.

![Main phase stages 2 and 3](https://raw.githubusercontent.com/Y-Masayuki/AJISAI/main/docs/_static/how_loop.png)

[How AJISAI works](https://ajisai.readthedocs.io/en/latest/how_it_works.html)
explains the method with figures and equations. The
[design guide](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/design.md)
explains the decision rules.

AJISAI reads the input MS and works on copies. Accepted stages keep
their MSs. The default phase product is `final_selfcal.ms` (DATA only).
If conditional amplitude calibration succeeds, AJISAI also writes
`final_selfcal_amplitude.ms` and delivers the image made from it.

## Installation

Use Python in a CASA-compatible environment.

```bash
python -m pip install ajisai             # CASA already in this Python
python -m pip install "ajisai[casa]"     # with modular CASA from PyPI
```

To install from the source, clone the tagged release
(`git clone --branch v0.4.0 https://github.com/Y-Masayuki/AJISAI`) and run
`python -m pip install -e ./AJISAI`.

See the [installation guide](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/installation.md) for CASA requirements,
offline setup and verification.

## Optional mask growth

Without a search or supplied candidates, mask growth checks whether
emission attached to the mask persists across accepted stages.
For search results and supplied candidates, AJISAI ranks the regions
and checks their support. It subtracts the point-spread function (PSF)
response of accepted detached regions and of accepted attached regions
when more candidates need testing. It then retests the remaining regions.
See the [stage-growth rules](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/configuration.md#stage-growth-validation)
and [output records](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/outputs.md).

## Example results: TW Hya Band 7 demo

The demo uses the public
[ALMA TW Hya Band 7 dataset](https://casaguides.nrao.edu/index.php?title=First_Look_at_Imaging_CASA_6)
(Project 2011.0.00340.S) and the default data schedule.
Run `examples/run_twhya_demo.py` with AJISAI 0.4.0 and CASA 6.7.6.14
to reproduce the example.

<p align="center">
  <img src="https://raw.githubusercontent.com/Y-Masayuki/AJISAI/main/docs/_static/selfcal_summary.png" alt="TW Hya self-cal summary" width="500"/>
</p>

| metric           | no self-cal   | stage 3 (best) | change                    |
| ---------------- | ------------- | -------------- | ------------------------- |
| Dynamic range    | 95.35         | 209.72         | **2.20x up**              |
| Peak [mJy/beam]  | 322.41        | 347.90         | +25.50 mJy/beam (+7.9%)   |
| RMS  [uJy/beam]  | 3381.38       | 1658.93        | **2.04x down**            |
| Beam [arcsec]    | 0.559 x 0.415 | 0.559 x 0.415  | unchanged                 |

Three phase stages were applied: one interval per execution block
(stage 1), then solution intervals of 72.58 s (stage 2) and 187.5 s
(stage 3), both chosen from the data and accepted on the held-out
integrations. This single-window dataset reached the main loop limit.
There was no constants stage. Stage 3 was the last accepted stage.
Amplitude calibration was off (`amplitude="never"`). The final CLEAN
stopped at 2 sigma_th (3.17 mJy) with dynamic range 218.03,
peak 347.41 mJy/beam, RMS 1593.44 uJy/beam. The thermal noise sigma_th
(1.585 mJy/beam) is measured on the `(XX-YY)/2` dirty image with its copy of
the Stokes I image removed: in this dataset that image holds 0.107 times
Stokes I (see the
[tutorial](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/tutorials/twhya.md)).
The [tutorial](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/tutorials/twhya.md#compare-your-run-with-the-reference)
says how to compare your run with these numbers and what the run costs.

In this run, `selfcal_images.png` shows the initial CLEAN and three
phase images on a shared colour scale. The top row is linear. The bottom
row uses a gamma of 0.3 to show the noise pattern. The frame marks stage 3.

<p align="center">
  <img src="https://raw.githubusercontent.com/Y-Masayuki/AJISAI/main/docs/_static/selfcal_images.png" alt="TW Hya self-cal images, one panel per stage" width="900"/>
</p>

AJISAI's hybrid reference-antenna selection chose `DA42`, the antenna
nearest (3-D distance) to the geometric center of the 19 antennas with data
for this field, all below the flag-fraction threshold (<25%). The other
seven antennas have no data here and are crossed out:

<p align="center">
  <img src="https://raw.githubusercontent.com/Y-Masayuki/AJISAI/main/docs/_static/ajisai_refant_selection.png" alt="TW Hya refant selection" width="500"/>
</p>

The TW Hya examples include [per-stage metrics](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/_static/metrics.csv)
and [the run record](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/_static/justification.json). See the
[TW Hya tutorial](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/tutorials/twhya.md) for the full walk-through.

## Quick start

Use a flagged, continuum-ready MS with calibrated visibilities in `DATA`.
If your calibration is in `CORRECTED_DATA`, first use CASA
`split(datacolumn="corrected", ...)` to put those values in a new MS.
For a multi-field input, specify the field explicitly below. The default
is the lowest populated field ID, which can be a calibrator.

```python
from ajisai import AJISAI, AJISAIConfig

cfg = AJISAIConfig(vis="/path/to/data.ms")
aj = AJISAI(cfg).run()

print(aj.best_image)         # CLEAN image of the best (last accepted) stage
print(aj.best_metric_value)  # dynamic range with the default settings
print(aj.final_image)        # final CLEAN image, if delivered
print(aj.final_ms)           # delivered measurement set
print(aj.metrics)            # per-iteration metrics (list of dicts)
print(aj.stages)             # per-stage MS, image, model, solve and decision record
print(aj.justification)      # settings, measurements and key decisions
```

After the run, the working directory contains:

```
ajisai_<projname>/
  ajisai_refant_selection.png   # which antenna was chosen, and why
  metrics.csv                    # per-stage peak / RMS / SNR / DR / beam
  selfcal_summary.png            # 4-panel diagnostic plot
  selfcal_images.png             # images or status panels for each attempt
  justification.json             # configuration, measurements and key decisions
  progress.jsonl                 # run events
  final.image / final.fits       # delivered image (tt0 when nterms > 1)
  final_selfcal.ms               # selected iteration's DATA
  final_selfcal_amplitude.ms     # only after successful conditional amplitude calibration
  intermediate/                  # retained stage MSs, images and gain tables
  diagnostics/                   # optional gain plots
```

The final CLEAN can converge at its first threshold or continue deeper.
If it is disabled or runs away, `final.*` uses the selected stage image.
Gain plots require `casaplotms` and, on Linux, a working X display.

## Multi-field workflow

For measurement sets containing several target fields, check the list
first. If the intents cannot be read it holds every field with scans,
calibrators included.

```python
from ajisai import AJISAI, AJISAIConfig, list_target_fields

vis = "/path/to/multi_field.ms"

for f in list_target_fields(vis):
    cfg = AJISAIConfig(
        vis=vis,
        field=f["id"],                # field ID as string
        projname=f"run_{f['id']}",  # names can repeat
    )
    AJISAI(cfg).run()
```

Without a phase shift, the delivered MS retains the other fields with
their original DATA. Use only the chosen field from each run.
For a joint mosaic, use `field="*"`, `phase_shift=False` and
`imaging=ImagingConfig(gridder="mosaic")`. This includes all populated fields.

## Advanced configuration

`AJISAIConfig` exposes sub-configs for imaging, gain calibration, the
self-cal stages, and the diagnostic figures. All have defaults; override
only what you need. For example:

```python
from ajisai import (
    AJISAI, AJISAIConfig, ImagingConfig, GainCalConfig,
    SelfcalSchedule,
)

cfg = AJISAIConfig(
    vis="/path/to/data.ms",
    # Optional: shift the source to the phase center first
    phase_shift=True,
    # Supply the frame. Use colons, spaces or h/m/s for RA in hours.
    # Dec in degrees also accepts dots and uses d/m/s for unit labels.
    phase_center=("16:25:45.0", "-24:12:23.0", "ICRS"),
    # Sub-configs
    imaging=ImagingConfig(robust=0.5, mask_mode="auto-multithresh"),
    # spw_mode="auto" (default): stage 1 per spw (combined if per spw fails G1),
    # shorter stages combined,
    # per-baseband/per-spw only when the held-out test adopts it
    gaincal=GainCalConfig(minsnr=3.0, gaintype="T", spw_mode="auto"),
    # Up to three main phase attempts, then a constants stage and up to
    # five re-solves when eligible.
    schedule=SelfcalSchedule(mode="data"),
)
AJISAI(cfg).run()
```

For each numbered data-driven attempt, `stages[k]["selection"]` in
`justification.json` records the decision and available evidence.
Stage 0 is the initial CLEAN.

Copy [the configuration template](https://github.com/Y-Masayuki/AJISAI/blob/main/examples/full_config_template.py)
and set `vis` to run with the defaults. Comments show optional growth
settings. See the [configuration reference](https://github.com/Y-Masayuki/AJISAI/blob/main/docs/configuration.md)
for the options and their effects.

## Tools

`tools/sigma_clip_rms_test.py` compares off-source RMS estimators on a
CASA-exported FITS image. Supply `--target-radius` to include the annulus
estimator. The pipeline also corrects for clipping bias.


## Support and contributing

Bug reports and questions are welcome on
[GitHub Issues](https://github.com/Y-Masayuki/AJISAI/issues). For bug
reports, please include your AJISAI and CASA versions, the command you ran,
and the `justification.json` from the affected run. Support is provided on a
best-effort basis; we usually reply within one to two weeks.

See [CONTRIBUTING.md](https://github.com/Y-Masayuki/AJISAI/blob/main/CONTRIBUTING.md) for development setup, testing,
the design policy on held-out selection and the dynamic-range veto, and how
the project is maintained. Participants follow the
[code of conduct](https://github.com/Y-Masayuki/AJISAI/blob/main/CODE_OF_CONDUCT.md).

## License

MIT — see [LICENSE](https://github.com/Y-Masayuki/AJISAI/blob/main/LICENSE).

## Citation

If AJISAI helps your work, please cite both the paper describing the method and the specific version of the software you used.

**Paper** (the self-calibration procedure is described in Appendix B):
Yamaguchi, M., Machida, M. N., Tominaga, R. T., et al. 2026, ApJ, 1006, 232, [doi:10.3847/1538-4357/ae819b](https://doi.org/10.3847/1538-4357/ae819b)

**Software**: Yamaguchi, M. 2026, AJISAI 0.4.0, Zenodo,
[doi:10.5281/zenodo.25829692](https://doi.org/10.5281/zenodo.25829692) (see also [CITATION.cff](https://github.com/Y-Masayuki/AJISAI/blob/main/CITATION.cff)).

The [concept DOI](https://doi.org/10.5281/zenodo.23053992) covers all archived
releases, and its page lists the DOI of each one. Cite the version-specific DOI of the release you used (for
example, [v0.2.1](https://doi.org/10.5281/zenodo.23094438)).


## Author

Masayuki Yamaguchi (Kyushu Univ. / NAOJ)
