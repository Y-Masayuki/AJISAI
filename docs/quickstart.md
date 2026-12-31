# Quickstart

[Install AJISAI 0.3.4](installation.md) in your CASA environment.
For a worked example with public ALMA data, see the
[TW Hya tutorial](tutorials/twhya.md).

## Minimal usage

Start with a flagged, continuum-ready MS. AJISAI reads `DATA`. If the
calibrated visibilities are in `CORRECTED_DATA`, use CASA to copy them
to the DATA column of a new MS before starting:

```python
from casatasks import split

split(vis="/path/to/calibrated.ms", outputvis="/path/to/data.ms",
      datacolumn="corrected")
```

The smallest possible AJISAI invocation for a single target:

```python
from ajisai import AJISAI, AJISAIConfig

cfg = AJISAIConfig(vis="/path/to/data.ms")
aj  = AJISAI(cfg).run()
```

With these defaults, AJISAI works on copies and leaves the input MS intact.

- It selects a reference antenna from the flag statistics and array geometry.
  The cell size is `1/(5 u_max)` radians, where `u_max` is the largest
  usable projected UV distance in wavelengths across spectral windows.
  The smallest dish sets the primary beam used for image sizing.
- It estimates thermal noise from dirty Q or V, correcting for leakage
  of Stokes I when possible. Without a parallel-hand pair it uses the
  off-source RMS of dirty I. Each self-calibration CLEAN targets three
  times this noise estimate.
- It tries up to three main phase stages. Stage 1 fits one solution per
  execution block and allows a corrected coherence change down to −2σ
  with finite uncertainty. Later stages require a gain greater than 1σ
  with finite σ ≥ 10⁻¹⁰. Validation uses held-out integrations or available
  frequency halves when the median scan has fewer than four integrations.
  A drop in image dynamic range can veto a stage from stage 2 onward.
- With multiple windows and an accepted short stage, automatic grouping
  can add a constants stage and up to five re-solves against updated models.
  The last accepted stage wins, or the initial CLEAN if none pass.
- AJISAI writes `final_selfcal.ms` and tries the final CLEAN depth sequence.
  It can converge at the first threshold. If no final CLEAN is delivered,
  `final.image` and `final.fits` use the selected stage image.

## What you get back

Use the returned `AJISAI` object to review the run. Its attributes are
listed in the [API reference](api/ajisai.rst).

```python
print(aj.workdir)               # output directory (./ajisai_<projname>/)
print(aj.best_image)            # CLEAN image of the best (last accepted) stage
print(aj.best_fits)             # its FITS
print(aj.best_metric_value)     # dynamic range by default
print(aj.metrics)               # list of per-iteration dicts
print(aj.stages)                # per-stage MS, image, model and solve information
print(aj.final_image)           # final CLEAN image, if delivered
print(aj.final_ms)              # final_selfcal.ms (self-calibrated DATA only)
print(aj.justification)         # settings, measurements and key decisions
```

The same information is also written to disk:

- `<workdir>/metrics.csv` — one row per iteration
- `<workdir>/selfcal_summary.png` — 4-panel diagnostic plot
- `<workdir>/selfcal_images.png` — available images and status placeholders
- `<workdir>/justification.json` — configuration, measurements and key decisions
- `<workdir>/progress.jsonl` — run events
- `<workdir>/ajisai_refant_selection.png` — refant choice visualization
- `<workdir>/final.{image,fits}` — the final image (Taylor term 0 when `nterms > 1`)
- `<workdir>/final_selfcal.ms` — the self-calibrated visibilities of the best round

With `amplitude="conditional"` in the data schedule, an accepted amplitude
stage adds `final_selfcal_amplitude.ms`. Then `aj.final_ms` points to it
and `final.*` contains the remade image. See [Output artifacts](outputs.md).

## Required vs optional inputs

Only `vis` is required. You can override both fixed and data-derived
defaults. With no field selector, AJISAI uses the lowest populated
`FIELD_ID` and warns if several are present. The project name defaults
to the MS basename without `.ms`. Explicit selectors add `_field<field>`
or `_mosaic`.

```python
from ajisai import AJISAI, AJISAIConfig, ImagingConfig, GainCalConfig

cfg = AJISAIConfig(
    vis      = "/path/to/data.ms",
    projname = "my_target",
    field    = "0",
    imaging  = ImagingConfig(
        robust  = 0.5,
        nterms  = 2,                 # mtmfs (Taylor terms); default 1
        uvtaper = ("1arcsec",),      # optional taper
    ),
    gaincal  = GainCalConfig(
        minsnr      = 3.0,
        minblperant = 4,
    ),
)
AJISAI(cfg).run()
```

See [Configuration reference](configuration.md) for every option.

## Multi-field measurement sets

If your MS contains several target fields, loop over them:

```python
from ajisai import AJISAI, AJISAIConfig, list_target_fields

vis = "/path/to/multi_field.ms"

for f in list_target_fields(vis):
    cfg = AJISAIConfig(
        vis      = vis,
        field    = f["id"],                # the FIELD_ID as a string
        projname = f"run_{f['id']}",
    )
    AJISAI(cfg).run()
```

The ID keeps directories distinct even when names repeat. Without a
phase shift, the output MS retains other fields with their original DATA.
Use only the selected field from each run. Check the list before running
if the observation lacks target intents.

To process **all populated fields** together, use the following settings.
Multiple pointings need a gridder that applies the primary beam.
A joint multi-field run requires `phase_shift=False`.

```python
from ajisai import AJISAI, AJISAIConfig, ImagingConfig

cfg = AJISAIConfig(
    vis="/path/to/mosaic.ms", field="*", phase_shift=False,
    imaging=ImagingConfig(gridder="mosaic"),
)
AJISAI(cfg).run()
```

## Running from inside CASA

AJISAI is normally invoked from a Python script that you run with CASA's
Python. From a CASA prompt:

```python
exec(open("/path/to/my_script.py").read())
```

Or in batch mode from the shell:

```bash
casa --nogui --nologger -c /path/to/my_script.py
```

If you have modular CASA installed (`casatools` and `casatasks` via pip),
you can also run the script with vanilla Python:

```bash
python /path/to/my_script.py
```

## Where to go next

- Walk through a complete example with public ALMA data:
  [TW Hya tutorial](tutorials/twhya.md).
- Understand all the configurable parameters:
  [Configuration reference](configuration.md).
- Understand what every output file contains:
  [Output artifacts](outputs.md).
- Read the design philosophy behind AJISAI:
  [Design](design.md).
