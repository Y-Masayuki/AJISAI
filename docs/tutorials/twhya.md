# Tutorial: TW Hya Band 7 continuum

This tutorial walks through a complete AJISAI self-calibration run on the
public ALMA dataset of the protoplanetary disk TW Hya, observed at Band 7
(~372 GHz) with the ALMA 12 m array under
[Project 2011.0.00340.S](https://almascience.eso.org/aq/?result_view=observation).

```{note}
The reference run uses AJISAI 0.4.0, CASA 6.7.6.14 and the default
[data-driven phase schedule](../design.md). See
[Compare your run with the reference](#compare-your-run-with-the-reference)
for other CASA versions.
```

By the end of this tutorial you will have:

- Downloaded and pre-processed the calibrated MS,
- Run AJISAI with the default science settings,
- Located the final image and the justification log,
- Understood what the per-stage metrics tell you.

## Prerequisites

- AJISAI installed (see [Installation](../installation.md)).
- About 1.2 GB of free disk space: the raw MS tarball and the extracted MS
  (about 420 MB each), the continuum MS and the AJISAI products (about
  330 MB). Accepted stages retain their MSs.
- About 1 GB of free memory. The reference run used 0.8 GB at its peak.
- A working CASA environment.

After the download, the demo took 40 seconds on a Linux server and two to
four minutes on an Apple-silicon Mac mini, with four OpenMP threads on
both.

## The one-command demo

The repository ships a self-contained demonstration script,
`examples/run_twhya_demo.py`, that does the download, the pre-processing,
and the AJISAI run in a single command. From the repository root:

```bash
# Inside CASA's Python or with modular CASA installed:
python examples/run_twhya_demo.py
```

```python
# Or from CASA's interactive prompt:
exec(open("examples/run_twhya_demo.py").read())
```

The script will:

1. Download `twhya_calibrated.ms.tar` from the NRAO casaguides server
   (about 420 MB; cached locally on subsequent runs).
2. Extract `twhya_calibrated.ms`.
3. Run `split(vis=..., field='5', width=8, datacolumn='data')` to extract
   the TW Hya field and channel-average for continuum imaging. Output:
   `twhya_continuum.ms`.
4. Run AJISAI with the default science settings and project name `TWHya_demo`.
5. Print the paths to the best image and the output files, and the dynamic
   range of the best stage.

The script stores its archive and both input MSs in `./twhya_demo_data/`.
It reuses an existing calibrated MS or cached archive and skips the split
if `twhya_continuum.ms` already exists there. The result directory is
`./ajisai_TWHya_demo/`. Use a fresh working directory for the manual
workflow below so that it has its own inputs and results.

## Step-by-step explanation

If you want to understand what the demo script is doing under the hood,
the equivalent manual workflow is below.

### Step 1: Download the data

The calibrated MS is hosted by NRAO at:

```
https://bulk.cv.nrao.edu/almadata/public/casaguides/FirstLook_TWHya_Band7_6.6.1/twhya_calibrated.ms.tar
```

Download and extract:

```bash
wget https://bulk.cv.nrao.edu/almadata/public/casaguides/FirstLook_TWHya_Band7_6.6.1/twhya_calibrated.ms.tar
tar xvf twhya_calibrated.ms.tar
```

This produces the directory `twhya_calibrated.ms`.

### Step 2: Pre-process for continuum

`twhya_calibrated.ms` contains calibrator fields in addition to the science
target and the full spectral coverage. This tutorial prepares a target-only
continuum MS. AJISAI can also select one field from a multi-field MS or
process all populated fields as a [joint mosaic](../quickstart.md#multi-field-measurement-sets).
For this example, run the following in Python with CASA.

```python
from pathlib import Path
from casatasks import split

if Path("twhya_continuum.ms").exists():
    raise FileExistsError("Choose a fresh directory for this example")
ok = split(
    vis        = "twhya_calibrated.ms",
    field      = "5",                  # TW Hya
    width      = 8,                    # average every 8 channels
    outputvis  = "twhya_continuum.ms",
    datacolumn = "data",
)
if ok is False or not Path("twhya_continuum.ms").is_dir():
    raise RuntimeError("The continuum split failed")
```

The resulting `twhya_continuum.ms` is a single-field, channel-averaged
measurement set ready for AJISAI.

### Step 3: Run AJISAI

Use the default science settings and set the project name for this demo.

```python
from ajisai import AJISAI, AJISAIConfig

cfg = AJISAIConfig(
    vis      = "twhya_continuum.ms",
    projname = "TWHya_demo",
)
aj = AJISAI(cfg).run()

print(f"Best image      : {aj.best_image}")
print(f"Best DR         : {aj.best_metric_value:.1f}")
print(f"Working directory: {aj.workdir}")
```

While AJISAI runs, you will see a banner, then progress messages. The
reference run (AJISAI 0.4.0, CASA 6.7.6.14) printed the following (abridged:
`...` stands for omitted lines, among them the lines of the other candidate
intervals of stages 2 and 3). This run used a cell of 1/(5 u_max) and
a self-calibration CLEAN threshold of 3 sigma_th. All three phase
stages passed the held-out tests (see [Design](../design.md)). The
final CLEAN reached 2 sigma_th.

```
[AJISAI] refant = DA42 (hybrid: nearest to the geometric center (3-D distance) among 19 antennas with flag_fraction < 0.25)
...
[AJISAI] integration time      : 6.05 s
[AJISAI] on-source time        : 30.64 min
[AJISAI] median frequency      : 372.650 GHz
[AJISAI] spectral windows      : 1 (channels: [48])
[AJISAI] cell                  : 0.09636 arcsec (umax)
[AJISAI] imsize                : [250, 250]
...
[AJISAI] MRS                   : 4.51 arcsec
...
[AJISAI] sigma_th              : 1585.399 uJy/bm (Stokes Q dirty image, Stokes I copy a = 0.1071 removed; raw 2331.238 uJy/bm)
[AJISAI] multiscale scales     : [0, 5, 15] pix
[AJISAI] iter 0 (no selfcal)   : DR=95.3, peak=322.406 mJy/bm, RMS=3381.38 uJy/bm (threshold 4756.20 uJy)
[AJISAI] --- stage 1 (mode='data') ---
...
[AJISAI]   rule A EB, rule B EB -> EB: apply (stage 1 (one solution per EB): corrected held-out improvement +0.01070 >= -2 sigma (-0.01078); applied)
[AJISAI]   -> stage 1 applied (EB). DR=148.7 (diagnostic), RMS=2252.79 uJy/bm
[AJISAI] --- stage 2 (mode='data') ---
...
[AJISAI]     72.58s: G1 pass (SNR 25.7), V_pred 0.0043, dV_held -0.0077 +- 0.0019, corrected improvement +0.0087
...
[AJISAI]   rule A 72.58s, rule B 42.34s -> 72.58s: apply (corrected held-out improvement +0.00871 > 1 sigma = 0.00192; accepted)
[AJISAI]   -> stage 2 applied (72.58s). DR=198.8 (diagnostic), RMS=1736.27 uJy/bm
[AJISAI] --- stage 3 (mode='data') ---
...
[AJISAI]     187.5s: G1 pass (SNR 40.4), V_pred 0.0021, dV_held -0.0003 +- 0.0003, corrected improvement +0.0008
...
[AJISAI]   rule A 187.5s, rule B 187.5s -> 187.5s: apply (corrected held-out improvement +0.000779 > 1 sigma = 0.000254; accepted)
[AJISAI]   -> stage 3 applied (187.5s). DR=209.7 (diagnostic), RMS=1658.93 uJy/bm
[AJISAI] self-cal (mode='data'): accepted stages [1, 2, 3]; the limit of 3 phase stages was reached
[AJISAI] best iteration: #3, dynamic_range = 209.71602163869014
...
[AJISAI] final image 3 sigma : F_model=2086.879, F_unc=not measurable, F_corr=2086.879 mJy -> continue (no part of the CLEAN mask has a measurable F_unc: F_corr = F_model (no previous stage to compare with))
[AJISAI] final image 2 sigma : F_model=2106.619, F_unc=not measurable, F_corr=2106.619 mJy -> stop (F_corr changed by 19.7 mJy since the previous stage <= max(3 sigma_F, 1% F_corr) = 21.1 mJy)
```

Match the stage log to the equations in [How AJISAI works](../how_it_works.md).

- `G1 pass (SNR 25.7)` means the median of positive predicted solution
  SNRs reached the threshold of 5.
- `V_pred` estimates the remaining phase variance per antenna in rad².
  Smaller is better.
- `dV_held` is the change in held-out log loss (`g2.dV_raw`), with
  jackknife uncertainty σ. A negative value favours the new gains.
- `corrected improvement` reverses the sign and accounts for the extra
  noise of half-data solves. A positive value favours the new gains.
- `rule A` takes the interval with the largest corrected improvement.
  `rule B` moves one passing interval shorter than the raw loss minimum
  if possible. AJISAI takes the longer usable answer. The printed rules
  refer to the initial search. Check `selection.h3` if the search expands.
- The arrow gives the chosen interval and the trial decision. Check the
  following lines for the outcome after imaging.

Stage 3 tested the updated model. One scan gave the smallest raw loss,
so rule B proposed the next shorter interval, 187.5 s. This also gave the
largest corrected improvement, even after the search extended to 114.9 s.
Thus stage 3 used a longer interval than stage 2 (72.58 s).

The `sigma_th` line shows a property of this dataset. sigma_th is measured
on the Stokes Q dirty image, `(XX-YY)/2`, taken as free of signal, but in
this MS that image holds a copy of the Stokes I dirty image with all its
sidelobes. AJISAI measures the copy where the source dominates, on the 189
pixels where the absolute Stokes I value exceeds five times its MAD-based
standard deviation. The fitted `a_hat` is 0.1071. The scaled copy of I
explains 99.0% of the Q sum of squares there. The amplitude scales of
the two hands in the public MS appear to differ by a
factor of about 1.24, `(1 + a_hat)/(1 - a_hat)`; where this difference comes
from is not established. The raw MAD-based
estimate from the Q image, 2331.238 uJy/beam, is
therefore 1.47 times the value without the copy, and taken as sigma_th it
would put every CLEAN threshold 1.47 times too high (3 sigma_th = 6.99 mJy/beam
instead of 4.76 mJy/beam). AJISAI removes the copy (the default
`ImagingConfig.noise_leakage="subtract_i"`). With `d` the MAD-based standard
deviation of `Q - a_hat I`, the noise is estimated as 1549.415 uJy/beam,
`d/sqrt(1 + a_hat^2)`, if the hands differ in their signal only and have
equal noise, and as 1585.399 uJy/beam,
`d sqrt(1 + a_hat^2)/(1 - a_hat^2)`, if their gains differ and scale their
noise too. sigma_th is the second, the larger one (a higher sigma_th CLEANs
less deep). These estimates rest on their noise models and are not limits:
a time-differenced copy of the data gives 1.41-1.48 mJy/beam. The raw value,
`a_hat`, the number of pixels it was fitted on and both estimates are recorded
in `justification.json` under `derived.sigma_th.leakage` (see the excerpt in
Step 4).

### Step 4: Inspect the results

When AJISAI finishes, the working directory contains:

```
ajisai_TWHya_demo/
├── ajisai_refant_selection.png    ← which antenna AJISAI chose
├── metrics.csv                     ← one row per stage
├── selfcal_summary.png             ← 4-panel diagnostic plot
├── selfcal_images.png              ← initial CLEAN and three phase images
├── justification.json              ← settings, measurements and key decisions
├── progress.jsonl                  ← run events
├── final.image  / final.fits       ← the final image (made from the best stage's data)
├── final_selfcal.ms                ← the best stage's self-calibrated visibilities (DATA only)
├── intermediate/                   ← retained MSs, images and tables
└── diagnostics/                    ← optional gain plots (casaplotms and a graphical display)
```

Open `selfcal_summary.png` first: it shows how dynamic range, peak, RMS,
and beam evolved across the stages, with one tick per stage labelled with
what the stage did. You should see DR climbing through the three phase
stages; with the default settings there is no amplitude stage.

The reference run produced the following result on the TW Hya Band 7 demo:

```{image} ../_static/selfcal_summary.png
:alt: TW Hya self-cal summary
:width: 600px
:align: center
```

In `selfcal_images.png`, the four images share a colour scale. The top
row is linear. The bottom row uses `gamma = 0.3` to show the noise.
The large-scale pattern around TW Hya weakens after self-calibration.
The frame marks stage 3, the last accepted stage.

```{image} ../_static/selfcal_images.png
:alt: TW Hya self-cal images, one panel per stage
:width: 100%
:align: center
```

Full per-stage metrics:

| stage | label        | calmode | solint  | peak [mJy/bm] | RMS [uJy/bm] | DR       | gain table rows with a solution |
| ----- | ------------ | ------- | ------- | ------------- | ------------ | -------- | -------------- |
| 0     | no_selfcal   | -       | -       | 322.41        | 3381.38      |  95.35   | -              |
| 1     | phase_EB     | p       | EB      | 335.00        | 2252.79      | 148.71   | 19             |
| 2     | phase_72.58s | p       | 72.58 s | 345.18        | 1736.27      | 198.81   | 508            |
| 3     | phase_187.5s | p       | 187.5 s | 347.90        | 1658.93      | 209.72   | 207            |

Overall improvement (no self-cal -> stage 3):

| metric                  | change                          |
| ----------------------- | ------------------------------- |
| Dynamic range           | 95.35 -> 209.72 (**2.20x up**)  |
| Peak [mJy/beam]         | 322.41 -> 347.90 (+25.50, +7.9%) |
| RMS  [uJy/beam]         | 3381.38 -> 1658.93 (**2.04x down**) |
| Beam [mas, geom. mean]  | 481.4 -> 481.4 (unchanged)      |

All three stages have `status="ok"`. Stage 1 (one interval per execution
block) was applied, and stages 2 (72.58 s) and 3 (187.5 s) were accepted on
the held-out integrations. The main loop reached its three-attempt limit.
This MS has one window, so no constants stage followed. From stage 2,
a decrease in dynamic range can veto a stage. No veto occurred here.
Stage 3 was the last accepted stage. With `amplitude="never"`, the
default, no amplitude stage ran. The final image continued the CLEAN of
stage 3 and stopped at 2 sigma_th (3.17 mJy), where the model flux changed
by less than 1% (2086.9 to 2106.6 mJy). No mask component had measurable
residual flux. The final dynamic range was 218.03, with peak 347.41 mJy/beam
and RMS 1593.44 uJy/beam.

The reference-antenna selection picked `DA42`, the antenna nearest (3-D
distance) to the geometric center of the 19 antennas with data for this
field. All 19 passed the flag-fraction threshold (<25%). The other seven
of the 26 antennas in the table have no data here. They count as fully
flagged and are crossed out in grey:

```{image} ../_static/ajisai_refant_selection.png
:alt: TW Hya reference antenna selection
:width: 600px
:align: center
```

Read `justification.json` to trace decisions. The excerpt uses ellipses
for omitted fields. Python's JSON encoder can also write nonfinite values
such as `NaN` in a real run. Normalise them before using a strict JSON
reader.

```text
{
  "ajisai_version": "0.4.0",
  "casa_version": "6.7.6.14",
  ...
  "derived": {
    "refant": {
      "refant": "DA42",
      "strategy": "hybrid",
      "flag_threshold": 0.25,
      "fallback_used": false,
      "reason": "hybrid: nearest to the geometric center (3-D distance)
                 among 19 antennas with flag_fraction < 0.25",
      ...
    },
    ...
    "avg_int_time_sec":  {"value": 6.047999999999997, ...},
    "onsource_time_sec": {"value": 1838.592001914978, ...},
    "median_freq_hz":    {"value": 372649968750.1997, ...},
    ...
    "mrs_arcsec":        {"value": 4.513516449903234, ...},
    "cellsize":          {"value_arcsec": 0.09636, "rule": "umax", ...},
    "imsize":            {"value": [250, 250], ...},
    ...
    "phase_shift": {
      "applied": false,
      "reason": "phase_shift=False (default; no correction applied)"
    },
    "sigma_th": {
      "value_jy_beam": 0.0015853991056157116,
      "stokes": "Q",
      ...
      "leakage": {
        "rule": "subtract_i",
        "value_jy_beam": 0.0015853991056157116,
        "applied": true,
        "measured": true,
        "raw_jy_beam": 0.002331238240003586,
        "a_hat": 0.10713999208870893,
        "explained_fraction": 0.9899771657337684,
        "corrected_jy_beam": 0.0015853991056157116,
        "corrected_equal_noise_jy_beam": 0.001549414647804635,
        "corrected_gain_scale_jy_beam": 0.0015853991056157116,
        "n_pix": 46265,
        "n_fit_pix": 189,
        "source_nsigma": 5.0,
        "few_source_pixels": false,
        "fallback_reason": null,
        ...
      }
    },
    ...
  },
  "iterations": [
    {"iteration": 0, "label": "no_selfcal",   ..., "dynamic_range": 95.34738168785141, ...},
    {"iteration": 1, "label": "phase_EB",     ..., "dynamic_range": 148.70603728377415, ..., "status": "ok", ...},
    {"iteration": 2, "label": "phase_72.58s", ..., "dynamic_range": 198.8079581981088, ..., "status": "ok", ...},
    {"iteration": 3, "label": "phase_187.5s", ..., "dynamic_range": 209.71602163869014, ..., "status": "ok", ...}
  ],
  ...
  "best": {"iteration": 3, "rule": "last accepted stage (schedule.mode='data'); ...",
           "metric_key": "dynamic_range", "value": 209.71602163869014, ...},
  ...
  "selfcal": {"mode": "data", ..., "accepted_stages": [1, 2, 3], "best_stage": 3,
              "stop_reason": "the limit of 3 phase stages was reached", ...},
  ...
}
```

Keep the run record with the input data, masks and software versions
to help others reproduce the reduction.

### Step 5: Compare images

Open both FITS files in CARTA or another FITS viewer. Use the same
field of view and brightness scale to compare the images.

- Before self-calibration, open `ajisai_TWHya_demo/intermediate/clean_iter0.fits`.
- For the delivered image, open `ajisai_TWHya_demo/final.fits`.

For TW Hya the final image of the reference run has a dynamic range of
218.03, against 95.35 without self-calibration. The 209.72 of the tables
above belongs to the image of stage 3, which is CLEANed to 3 sigma_th. The
final image uses the same calibrated data and is CLEANed to 2 sigma_th.

## Compare your run with the reference

Compare these two files with your output.

- `docs/_static/metrics.csv`: per-stage metrics in CSV form
- `docs/_static/justification.json`: settings, measurements and key decisions

Check these in order:

1. The accepted stages are 1, 2 and 3, with the solution intervals EB,
   72.58 s and 187.5 s, and the reference antenna is `DA42`.
2. The peak, RMS and dynamic range of each stage agree with the table of
   Step 4.
3. The final CLEAN stops at 2 sigma_th.

The reference run used CASA 6.7.6.14 on macOS (Apple silicon). The same code
with CASA 6.7.4.8 on Linux gave the same stages and intervals, and the same
peak, RMS and dynamic range in every digit printed in the tables. Only later
digits of the full-precision values in `metrics.csv` differed. If your run
accepts other stages or intervals, please
[report it](https://github.com/Y-Masayuki/AJISAI/issues) with your
`justification.json`.

## What to do if things look wrong

**The summary plot shows DR decreasing late in the run.** With the default
`mode="data"`, a stage from stage 2 on whose image has a lower dynamic range
than the previous applied stage is not applied, and `final.image` (and
`final_selfcal.ms`) are made from the last accepted stage. With
`mode="fixed"`, AJISAI attempts each configured step, records skipped
failures and chooses the highest available `quality_metric`. The default
metric is dynamic range.

**Gain calibration produced zero solutions in one iteration.** With
`mode="fixed"` that iteration is recorded as `status="skipped"`, and the
next iteration tries again from the previous good MS state. If this happens
on every iteration, your data may be too faint or too flagged for self-cal
at the requested solution intervals; try lengthening solints or relaxing
`minsnr`. With `mode="data"` a stage that is evaluated but not applied is
recorded as `status="rejected"` with the reason of the decision.

**Actual dirty-image beam differs from predicted by more than 20%.**
This warning appears when AJISAI's predicted effective beam (especially
under uvtaper) is significantly off from what CASA actually produces. With
the default `cell_rule="umax"` the cell (1/(5 u_max)) does not depend on
the prediction. With the legacy `cell_rule="percentile"` the cell is based
on the prediction, so it might be too coarse or fine: override
`ImagingConfig.cellpix` (more pixels per beam) or specify `cell` and
`imsize` explicitly.

## Next steps

- Try AJISAI on your own data.
- Explore the [Configuration reference](../configuration.md) to customize
  the pipeline.
- Read the [Design](../design.md) page to understand AJISAI's choices.
