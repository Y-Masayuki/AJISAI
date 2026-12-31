# Design

## Why AJISAI

Writing a self-calibration script for each dataset takes time. A missed
setting can change the result. Even a sharper CLEAN image can mean that
the gains have fitted noise. AJISAI asks whether the gains also align
other visibilities with the sky model. Use its record to repeat a
reduction, check a manual result or learn how a choice was made.
For an introduction with figures, read [How AJISAI works](how_it_works.md)
first.

## Anatomy of a run

The initial CLEAN (stage 0) supplies the first sky model. At each phase
attempt, AJISAI predicts useful solution intervals and tests gains on
data left out of each trial solve. If a trial passes, AJISAI solves on
the full data, applies usable gains to a working copy and images it.
An accepted stage supplies the data and model for the next attempt.
The input stays intact.

(at-a-glance)=
### What to look for in the record

| Question | Where to look in `justification.json` |
|---|---|
| Did any correction survive? | `selfcal.accepted_stages` and `selfcal.best_stage`. Stage 0 means the initial CLEAN. |
| Why this interval? | Find the numbered entry in `stages`. Its `selection` gives the candidates, choice, decision and reason. |
| Why did the loop end? | Compare `selfcal.loop_stop_reason` with `selfcal.stop_reason`. Extra solves can follow the main loop. |
| Which products should I use? | Check `final_ms` and `final_image`. The selected stage and the final CLEAN can have different images. |

In the [summary plot](outputs.md#selfcal_summarypng), find the dashed
line marking the selected stage. Compare its peak and RMS with stage 0.
Then [trace the decision](outputs.md#trace-a-decision-in-justificationjson)
for that stage or the next rejected attempt.

## Scope

Use calibrated, flagged ALMA continuum data from one or more execution
blocks (EBs). Remove unwanted line channels before starting. AJISAI
reads the `DATA` column of the measurement set (MS).

(checking-the-continuum-selection-before-imaging)=
### Check the fields before imaging

Before combining inputs, check fields, windows and observations. Compare
row counts, including duplicates, and effective natural weights in each
input and the combined MS. A calling pipeline can do this check.

AJISAI defaults to the lowest populated field ID. Select one field by
ID or name. Use the ID if names repeat. Use `field="*"` to solve jointly across
all populated fields. Joint runs with multiple fields require
`phase_shift=False`. For multiple pointings use a primary-beam-aware gridder
such as `"mosaic"`.

(three-design-principles)=
## What AJISAI sets for you

(fire-and-forget)=
### From the MS to the initial model

Only `vis` is required. AJISAI validates the configuration and creates a
work directory. It reads the mean integration time from metadata or uses
the median applicable `INTERVAL` as a fallback. For ALMA data observed
before Cycle 3 it changes a J2000 frame label to ICRS on a working copy by
default. The coordinate values stay the same.

(antenna-rows-and-the-reference)=
### Which antenna sets phase zero?

The default hybrid rule finds the three-dimensional centre of the
antenna rows with data. Among those below the flag threshold it chooses
the closest to that centre. If necessary it drops the threshold. Ties go
to the first row. The record gives the positions, flag fractions,
threshold and chosen row. A substitute can be needed for a particular
solution. Check the row ID when names repeat.

### What sets the resolution and CLEAN depth?

The default cell is `1/(5 u_max)` radians. For each window AJISAI
multiplies the longest usable projected baseline by the highest usable
frequency and divides by the speed of light. The largest result is `u_max`. The
smallest dish sets the image size through its 20% primary-beam response. AJISAI
checks the predicted beam against the dirty beam. You can request a
phase-centre shift for a single field.

Defaults include Briggs robust 0.5, one Taylor term and CLEAN gain 0.1.
AJISAI checks scales of zero, one and three measured beams against the
point spread function (PSF). It estimates thermal noise from dirty Q or V,
correcting for leakage from I when possible. Without a parallel-hand
pair it uses the off-source RMS of dirty I. The default stage threshold
is three times this estimate. Stage 0 keeps the model images.
See [imaging options](configuration.md#imagingconfig) for overrides.

(deterministic-and-data-driven)=
## How long should a phase solution last?

Short intervals follow the atmosphere but give noisy gains. Long
intervals average over real phase changes. The same number of integrations
can span different times in different EBs. The default data schedule
balances these effects again at each attempt.

### What the prediction measures

AJISAI estimates a noise variance scale $s$ per window from adjacent
integrations. Model power and the rescaled weights give each antenna a
signal-to-noise ratio (SNR) rate $r_i$. Over $T$ seconds its predicted SNR is
roughly $r_i\sqrt{T}$. A `gaincal` solution has its own
measured SNR.

AJISAI also correlates model-weighted visibilities at different time
lags. Uncorrelated thermal noise adds no mean cross term at nonzero lag.
The phase structure function `D_eff` measures how quickly coherence falls
with lag. A significant power-law fit gives $(T/\tau_0)^\beta$, with time scale
$\tau_0$ and slope $\beta$. Otherwise the prediction uses zero atmospheric loss.

For a representative rate $r$, a simple picture of the residual phase
variance per antenna is

$$
\sigma_\phi^2(T) \simeq a (T/\tau_0)^\beta + \kappa L(r\sqrt{T}).
$$

Here $a$ weights atmospheric changes and $\kappa$ weights solution noise.
Both depend on sampling and interpolation. The solver loss $L$ is minus
the natural log of coherence. Long-baseline coherence is roughly $e^{-\sigma_\phi^2}$.
If the atmospheric term grows with $T$, an inverse-square loss gives an
[analytic minimum](implementation_notes.md#interpret-the-analytic-optimum).
Its value, `T_star_closed_s`, is a diagnostic. AJISAI ranks candidates
by `V_pred` using sampled times, interpolation and tabulated solver loss.

### Which intervals have enough signal?

Stage 1 targets instrumental offsets with one interval per EB. Automatic
grouping tries separate spectral windows first. It combines them if the
prediction fails. Separate polarisation solutions are possible when the
per-hand prediction also passes.

Later grids start with divisors of the median scan length. AJISAI fills
gaps larger than a factor of two and includes scan and EB when distinct.
For mixed integration times it seeks a common multiple within 1%, up to
four times the longest integration, then falls back to the median.

For each candidate, AJISAI predicts an SNR for each antenna, interval
and window group. The first test (G1) requires a median of at least 5
over the positive predictions. Each mosaic field must also pass.
If none pass after any retry, AJISAI stops. It flags matched solutions
below 5. Stage 1 and the later constant offsets use CASA, which also
checks its own `minsnr` (default 3).

Eligible later solves use maximum likelihood (ML). An ML gain also needs
a valid solution and a score $z_{\rm cv} \ge 2$ measuring agreement across band
halves. This score occupies the SNR column in ML tables.
Starting from unit gains, the fit can reach a local maximum on
a sparse array. High SNR and agreement between halves cannot exclude it.

## How do trial gains perform on other data?

### What is held out?

The second test (G2) starts near the predicted minimum and includes the
EB if eligible. AJISAI solves on even integrations and tests on odd ones,
then reverses the split. It uses frequency halves when available if the
median scan has fewer than four integrations. A time split cannot test
a one-integration interval. If that leaves no candidates, the loop stops.
Both halves inform the model and G1. AJISAI fits the trial gains on
one side at a time.

AJISAI uses NumPy on a visibility summary. Frequency halves can require
a second read. It recovers the phase applied since stage 0 from visibility
sums before and after correction, separately by hand when needed. This
lets it compare the previous corrections with and without the new one
against the current model, starting from the original data. Trial solves
sum the parallel hands even for a later per-hand production solve.

In each direction $h$, sum the weighted visibility times the conjugate
model on the held rows after phase correction. Call this complex sum
$N_h$ and the weighted model power $D_h$. Coherence is

$$
C = \frac{|N_1|+|N_2|}{D_1+D_2}.
$$

The half with more model power carries more weight. An odd channel
count can give unequal powers even with uniform channel weights.
To estimate uncertainty $\sigma$, AJISAI leaves out each antenna with positive
held power in turn and recomputes the paired change in log loss.

### Why can a lower raw coherence pass?

Training on half the data can make the gains noisier. AJISAI estimates
the extra loss relative to a full solve, weighting each training loss
by the power of the opposite half. An unsolved antenna gets no new
correction and adds no solution noise. The recorded improvement is

$$
\Delta = -\Delta L_{\rm raw} + c_{\rm cand} - c_{\rm ref}.
$$

The estimated extra losses $c_{\rm cand}$ and $c_{\rm ref}$ are
`correction_cand` (also `corr`) and `correction_ref` in `g2`.

$\Delta L_{\rm raw}$ (`dV_raw`) is the candidate loss minus the reference
loss. Each is $-\ln C$.
Positive $\Delta$ (`improvement_corr`) favours the candidate. Use the
previous stage's correction for $c_{\rm ref}$ only if the new interval is
no longer. Otherwise it is zero. The correction can outweigh a small raw loss.

### Which candidate wins?

Rule A maximises the corrected improvement. Rule B takes one passing
interval shorter than the raw optimum, staying at the shortest if
necessary. AJISAI takes the longer answer when both are usable.
In later main attempts it can test neighbouring intervals if A lies at
the edge of the sampled range. See `selection.h3` for that search.

At the predicted interval AJISAI measures the mean square change in
baseline phase between adjacent solutions and subtracts solution noise.
Above 1 rad² it can test nearest interpolation alongside linear.
At the chosen interval the coherence gain must exceed the larger of
two paired standard errors and 10⁻⁹. Later automatic trials start with
combined windows. A per-window or per-baseband alternative must beat
that grouping in corrected coherence by more than $\max(2\sigma, 0.001)$,
with positive finite paired uncertainty for this comparison.

## When does a stage survive?

Both the score and its uncertainty must be finite.

| Decision | Default rule |
|---|---|
| Stage 1 | Keep the offset candidate if $\Delta \ge -2\sigma$. A failed score skips it and the next attempt can still run. |
| Later phase attempts | Require $\Delta > \sigma$ and $\sigma \ge 10^{-10}$. A failed score stops the sequence being tested. |
| Full solve | If no usable solutions remain, the loop stops even after a good trial. |
| Image check | From stage 2, reject a strict fall in dynamic range from the previous applied stage if both values are finite. |

Stage 1 allows a small loss. Later stages need evidence of improvement,
with no additional absolute floor. The image check uses the same data
as the solve. Dynamic range is peak divided by RMS. By default AJISAI first
tries sigma clipping outside the centre. AJISAI records and warns
about iteration anomalies separately.

AJISAI can give a weak antenna a longer interval if a separate held-out
comparison supports the change. Writing those tables or solving a common
phase component first can require several `gaincal` calls.
There are up to three main attempts. With automatic grouping, multiple
windows and an accepted scan or shorter interval, AJISAI then tests
constant offsets per EB and window. If accepted, it can
re-solve them up to five times with updated models. The first unaccepted
re-solve ends this sequence. The last accepted stage wins, or stage 0
if none passed.

## Why change the phase zero after solving?

A reference antenna sets phase zero. On a baseline whose two ends share
a solution, that common phase cancels. If one end lacks a solution,
only the other end is corrected. The reference error can then reduce
coherent amplitude on many baselines, including long ones with an
antenna below the G1 threshold.

For one table AJISAI subtracts the circular mean phase of the corrected
antennas in each solution, with equal weights. For fitted phases
$\hat\phi_k$ this mean is

$$
\bar\phi = \arg\sum_k e^{\mathrm{i}\hat\phi_k}.
$$

This can average down reference errors while preserving gain amplitudes,
the model flux and the phase differences within that solution. Trials
and application use the same rule with their own phases and flags.

The mean can perform worse if unsolved antennas share the atmosphere
near the reference. The held-out test does not compare the two phase
origins. Frequency scaling and interpolation across a phase wrap can
also change individual baselines. With several tables, each mean follows
its own averaging time. Even two corrected ends can then change relative
phase. AJISAI fits constant antenna offsets when the contributing sets
or times do not match. See [common phase](implementation_notes.md#common-phase).

## What happens to the image?

### Stage mask growth

With optional growth enabled, the attached-growth rule looks for
persistent emission touching the mask even without a search. AJISAI
can also test supplied candidates. It ranks attached and detached candidates
together by local significance. It subtracts an accepted detached part, or an
accepted attached part if more candidates remain, and repeats discovery
and validation on the updated full and split residuals. A point has one
position and a separate amplitude in each image. Resolved emission has a
shared fitted shape convolved with each image's PSF. See [stage-growth
validation](configuration.md#stage-growth-validation).

### Final CLEAN and optional amplitude calibration

AJISAI writes the selected data to `final_selfcal.ms`. The default final
CLEAN tries thresholds of 3, 2, 1 and 0.5 times the thermal noise.
It can stop at the first depth if the measurable residual flux is small
enough. Later depths can also pass on a small change in corrected flux.
If there is no final CLEAN to deliver, `final.*` uses the selected stage.

Amplitude calibration is off by default. With `amplitude="conditional"`
a converged phase image can trigger one attempt. Checks include measurable
gain scatter and, when peak SNR is available, a comparison with the dynamic
range expected from coherent gain errors across EBs. The default
held-out improvement must exceed twice its own uncertainty. AJISAI applies
only amplitudes, checks short-baseline flux with the model fixed, then
checks closure, dynamic range and corrected flux after re-imaging. Success
keeps the phase MS, adds `final_selfcal_amplitude.ms` and delivers the
remade image. See [schedule settings](configuration.md#selfcalschedule).

(justification-based)=
## How to repeat a decision

Keep `justification.json` with the configuration, data, models, software
versions and masks. Automated choices are deterministic for fixed inputs.
Interactive masking adds input. CASA versions can interpolate phases
differently. For the table checks, flag counts, correction coverage and
peak comparisons, see the [implementation notes](implementation_notes.md).
