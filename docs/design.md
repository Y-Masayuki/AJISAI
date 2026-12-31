# Design

This page explains *why* AJISAI exists, the principles that govern its
behavior, and the design choices that define it.

## Why AJISAI

ALMA self-calibration is well understood algorithmically, but writing a
script that reliably performs it on a new dataset is still tedious and
error-prone, and the choices made in such scripts are rarely recorded in
a form that others can check.

AJISAI makes reductions easier to check and repeat. Its automated rules
are deterministic for fixed data, configuration, software and mask inputs.
Interactive masking supplies additional input, and CASA versions differ
in how they interpolate phases. Record both the environment and masks
along with `justification.json`.

The intended use cases are:

1. **Reproducible production self-calibration** for users who want a
   deterministic, well-documented pipeline and an audit trail.
2. **Cross-validation of other self-cal results**, since AJISAI's
   recorded decisions and explicit logging make it a useful reference.
3. **Pedagogy.** Reading AJISAI's code and justification log is an
   accessible introduction to the practical art of self-calibration.

## Three design principles

### Fire-and-forget

Only the measurement set path is required. Fixed defaults include
Briggs robust 0.5, one Taylor term and a CLEAN gain of 0.1.
AJISAI uses flag statistics and antenna positions to select a reference.
It derives image geometry from UV coverage and the primary beam, and
estimates thermal noise from dirty images. You can override these defaults.

### Justification-based

`justification.json` records the configuration, measurements and reasons
for principal decisions. For instance, the hybrid reference record gives
the selected antenna, flag threshold, positions and flag fractions.
This helps explain the choice. Repeating a solve also requires the data
and model it used.

### Antenna rows and the reference

Within an MS the zero-based ANTENNA row is the key across observations.
Keep NAME, STATION, POSITION, MAIN presence and fully flagged and total
row counts aligned by row. A baseline counts once per endpoint, once
for an autocorrelation. Name totals are for display. The baseline-length
distribution retains its separate convention.

For reference selection, read the selected field or joint fields
in bounded row blocks of one verified FLAG shape. A row is fully flagged
only when FLAG is set for every correlation and channel. Ignore FLAG_ROW
in this statistic. Carry just two integer counts per antenna row across
blocks. Divide after all blocks, pooling both counts by name first for
name-based output only. A zero total gives a fraction of 1.0.

Open MAIN, resolve the field selection and read the selected rows before
reading ANTENNA.NAME. Check the FLAG column shapes before reading blocks
of values. A change in correlation or channel count within a selected
DATA_DESC_ID, even across blocks, is a read error. Return no counts on
failure. Read each FLAG cell once, including the first. Shapes may differ
between data descriptions.

When all of MAIN has one shape, read it in table order. A fixed
column supplies its shape once. For a variable column, ask TaQL for the
first row with a different shape, checking both axes together. If the
shape cannot be verified, split the selection by DATA_DESC_ID and check
each group before reading it. Use bounded batches of per-row shape strings
when the native check cannot establish uniformity.

For a field selection, scan FIELD_ID in bounded blocks without retaining
a row number for every match. Filter after reducing FLAG only when the
shape proof covers all of MAIN, including unselected rows in the block.
Otherwise verify the selected runs of each data description across block
boundaries, then rescan and read FLAG only within those runs.

Check antenna ids after reading ANTENNA.NAME. Preserve the exceptions
of counting all selected rows together. Check totals before fully flagged
counts, adding the first endpoint to the second excluding autocorrelations
in each case. Preserve the type and text of errors from negative indices
and incompatible histogram lengths. After both sums, a total length
different from the ANTENNA row count raises
`ValueError("MAIN antenna id outside ANTENNA")`.

When a strategy skips flag measurement, as for a manually specified row,
`antenna_row_counts` is `None` (JSON `null`). The zeros in
`antenna_flag_frac` then stand for unmeasured fractions.

Choose the reference once. Hybrid takes the row nearest the 3-D centroid
of rows with data among those below the flag threshold, dropping the
threshold if necessary. Break ties in table order. An integer selects a
row. A unique manual name selects its row. For a repeated manual name use
hybrid restricted to its rows with data, keeping the same centroid, and
fail if none has data. Record the reason and `refant_id`. Use that row for
evaluation, solving, checks and amplitude calibration.
At the gaincal boundary keep a unique
name unchanged and send the decimal row for a repeated name. The stage
re-solve of a stage recorded by name alone compares with the first row of
a repeated name and sends the name to gaincal, as that stage's own solve
did; it records `refant_rows` and `refant_id_from`. Check
NAME, STATION and POSITION in order before reusing row numbers, including
the amplitude receiving copy, original gate table and fresh skeleton.
A concat selection may supply the populated field ids from the row scan.

Record the substitute and reason per affected solution interval. Phase
solutions use the largest baseline count and Fisher grounding uses the
largest information row sum. Names play no part. Record missing solutions
separately. CASA's internal choices are independent. In `refant_fallbacks`,
`solve_index` counts solves from zero, including those with no substitution.
For an ML table the full solution comes first, followed by the two band
halves. The record gives the candidate, observation, spectral group,
interval index, time and actual `refant_id` (null without a solution).
The `gaincal_refant` string records the request sent to CASA.
Before a phase table is applied or pre-applied, remove its common phase
with `remove_common_phase`, in one call with all tables of the stage that
correct different antennas. It is the last edit of the solutions: the
checks of a written table, the common-first merge and the restriction to
some antennas compare or combine phases as solved. Copies made from the
table, such as the expanded one, come after it. The held-out tests call
the same functions (`commonphase.centered`, `commonphase.centered_stage`)
on their training solutions, so change the rule there and nowhere else.
Read ANTENNA2 before editing each gaincal table. Treat a table as
amplitude only if its solve record gives `calmode='a'` or identifies an
`ap` skeleton with `applied='amplitude only'` whose gains are replaced
by amplitudes at zero phase. This includes the line re-solve. A phase
solution, including an ML phase skeleton or an `ap` solve retaining
phase, requires a valid reference on every valid row.

Send every gaincal call through `gaincal_every_observation`. Solve all
observations in one call. An observation is solved again on its own only
when one of its window labels has a measured SNR and no unflagged
solution. Its rows are then replaced in a copy of the table, and the
copy is kept only when solutions come back and the number of solutions
falls nowhere. Count per observation and window, or per observation for
a combined solve. Never solve the other observations again: CASA can
choose other substitutes there, which changes rows that are right.
gaincal with `append=True` sorts the rows of the whole table, so find
the rows of a call by observation and window label, not by row number.
A call that adds rows to a pair the table already holds is not checked.
Replace a table by renaming, never by removing it first, and do
everything else that can fail before that. Keep the working folder when
the original table could not be put back: it holds the only copy. Raise
file errors of AJISAI's own as a `core.StorageError` (here
`TableReplaceError`); `is_io_failure` is true for them whatever the
error number, so they are never taken for a stage without solutions.

Never apply a table to data it holds no row for. `applycal` gives an
observation without any row the solutions of another observation with
the same window number and antennas, with every interpolation. With
`linear` it does so for a single window without rows too. Compare the
pairs of observation and window in the source MS with the rows of the
table: a pair is served by a row of its own window, of its own baseband
in a per-baseband table, or by any row of its observation when all
windows are combined. Leave the other pairs out of the `applycal`
selection, record them and warn. A flagged row counts as a row, and data
without an unflagged sample of positive weight are not listed. AJISAI's
own phases and amplitudes go into the rows gaincal wrote. An
observation, window or baseband without any row there is no failure of
the written table: it stays good for the others. One missing solution
among rows that exist is a failure.

Remove the table of an earlier solve before a new one, and stop when it
is still there: gaincal would leave it or add to it, and old solutions
would be read as new.

Take a loss of solutions for a failure of the disk before taking it for
an answer of the data. Make the stage once more, from the copy on, when
gaincal returns nothing although the predicted median SNR reaches
`minsnr`, or no row for data with baselines enough. Read nothing again
from the first copy. If the second solve loses them too, go on without
the lost solutions. Compare the values of the second copy with those of
its source (without HISTORY, which every task writes to) before anything
reads it, because the evaluation of a damaged copy can end the stage
without a solve, and again after the solve. Stop the run when they
differ. gaincal takes its weights from
`SIGMA_SPECTRUM` or `SIGMA`, the predictions come from `WEIGHT_SPECTRUM`
or `WEIGHT`, so damage of the noise column alone does not show in the
prediction.

Stop the run at every failed copy or write of a working file when the
disk failed or is full (`is_io_failure`): measurement sets, gain tables,
images, masks and frame labels. No other way is taken instead of such a
file, such as another noise estimate or no mask. Only records and plots
may be missing.

Compare names and sizes of all files after every copy of an MS. This
finds a truncated or missing file, which casacore reads as zeros without
an error. It does not find wrong contents in a file of the right size.
Such damage is found only when the solutions of an observation are lost.

In `casa_references` count each row with any unflagged cell once.
Use `counts_by_id` for actual references and `unrecorded_count` for
ANTENNA2 = −1 (no reference recorded). Allow −1 only for amplitude-only
tables, without a substitution or a phase-origin comparison. Reject all
other out-of-range ids on valid rows. Record CASA substitutions by
observation, spectral window, time and row. Warn on a same-name substitution.
A complete correction has its own phase origin, including when applied
before another solve. A skeleton contributes no phase after the ML or
amplitude write. In a common-first stage each component cancels its
phase origin across the baseline when both ends use the same components.
If a common-only or residual-only correction is mixed with a different
combination, require matching actual origins for that observation,
window and polarisation before writing the merged phases. For a line re-solve joining different antennas from
separate CASA phase solves of one stage, the surviving groups must share a
constant reference or identical reference sequences by time in each
observation and window. Check membership even for one partial table.

Row-indexed records include unrounded rates, candidate G1 medians and
failed ids, reference SNR, Fisher scores, proposed assignments and reasons,
applied intervals and gate counts. Missing numbers are null. Name fields
retain the last finite rate or G1 median, last assignment and Fisher entry,
last available ML fraction and summed gaincal counts. Plot indices follow
table order including repeats. Re-read the restricted tables before use.
Require disjoint row groups and no unflagged solution outside its group.
A member may have no good solution. These checks leave thresholds,
candidate order, held-out tests and assignment by row unchanged.

### Deterministic and data-driven

The default `SelfcalSchedule(mode="data")` chooses phase intervals using
predictions and held-out evidence. Same-data image quality can improve
when a short interval fits noise. A fixed multiple of the integration
time can also represent very different durations across execution blocks
(EBs). The default schedule therefore tests the correction on other data
and checks for a decline in image dynamic range before retaining it.

**What decides a solution interval.** A long interval leaves atmospheric
phase changes uncorrected. A short interval increases solution noise.
A useful approximation to the residual variance per antenna is

    V(T) = a (T/tau0)^beta + kappa L(SNR(T)),   SNR_i(T) = r_i sqrt(T)

The approximate long-baseline coherence is `exp(-V)`. The terms are

- `s`, a noise scale estimated per window from adjacent integrations.
- `r_i`, the solution SNR rate derived from model power and weights.
  It predicts `SNR_i(T) = r_i sqrt(T)`. CASA's SNR column measures the
  solution obtained by `gaincal`.
- `D_eff(tau) = (tau/tau0)^beta`, the phase structure function from
  model-weighted lag correlation. Its numerator is free of additive
  thermal noise bias.
- `kappa`, the interpolation weight factor, and `a`, the atmospheric
  coefficient. Both depend on the time sampling and interpolation.
- `L(SNR) = -ln C`, the solver's coherence loss. Stage 1 and the constants
  solves use the CASA table. Eligible later stages use the maximum
  likelihood (ML) table when solved with ML.

Within one stage, `s` and `D_eff` use the same stable ascending order by
observation, spw, antenna 1, antenna 2 and time. Equal keys retain input
order. Scan boundaries affect adjacency only. Use the input order directly
only if the five keys and `geom.k_in_scan` all have shape `(vs.n_rows,)`,
every time is finite and every adjacent pair is in order. Otherwise use
a stable sort on those five keys and index by the integer permutation.
The same conditions apply to standalone measurements. Check each stage
independently and discard any permutation after the two measurements.

The analytic optimum `T* = [kappa tau0^beta / (a beta r^2)]^(1/(beta+1))`
illustrates the trade-off between phase variation and solution noise.
AJISAI records it as a diagnostic when available. It predicts candidate
variance numerically using sampled times, interpolation weights and
the loss table of the selected solver.

**How a phase stage is selected**

1. **Instrumental offsets.** Stage 1 fits one solution per EB. Automatic
   grouping prefers separate spectral windows. If no candidate passes
   the predicted SNR test (G1) per window, AJISAI tries combined windows.
   It stops if no candidate passes. It can solve per polarisation if
   the per-polarisation SNR also passes G1.
2. **Candidate intervals.** Later stages start with divisors of the median
   scan length. Extra intervals fill gaps larger than a factor of two.
   The grid also includes the scan and EB when distinct. For mixed
   integration times, AJISAI seeks a common multiple within 1% up to
   four times the longest integration. It falls back to the median.
3. **Predicted SNR.** G1 requires a median predicted solution SNR of at
   least 5. Every field of a mosaic must also pass. AJISAI flags individual
   solutions below 5. CASA solutions have a separate `minsnr` floor of 3
   by default. ML requires a valid solution and `z_cv ≥ 2` in addition
   to G1. The iterative ML fit starts from unit gains. On a sparse
   network it can converge to a local maximum even at high SNR. Neither
   the SNR nor the agreement of the band halves rules this out.
4. **Held-out choice (G2).** Start with promising intervals near the
   predicted minimum and the EB. Solve on even integrations and evaluate
   on odd integrations, then reverse the roles. Use frequency halves
   instead when the median scan has fewer than four integrations and
   these halves are available. For each direction `h`, let `N_h` be the
   weighted visibility–model cross sum and `D_h` the weighted model
   power on the held-out rows. Coherence is `sum_h abs(N_h) / sum_h D_h`.
   The loss from a training solution is weighted by the model power
   of the opposite, held-out half. The two powers can differ even for
   uniform weights when the channel count is odd. A paired jackknife
   over antennas with positive held-out power estimates the uncertainty.
   The split tests trial gains conditional on the sky model and G1
   prediction, which use both halves. Trial phase solves use the sum
   of the parallel hands even for a production solve per polarisation.
   Production gains are solved on the full data.
   Every stage is tested on the data before any correction, against its
   current model. AJISAI finds the phase the earlier stages applied to a
   row from the sum of its visibilities in both states and removes it.
   After a stage solved per polarisation it does so for each parallel
   hand before it adds the hands, because their corrections differ.
5. **Choose the interval.** Rule A optimises the loss-corrected score.
   Rule B chooses one step shorter than the raw optimum, or the shortest
   candidate if already there. Keep the longer answer. The default
   window walk tests adjacent intervals when the optimum lies at an edge.
   If `2 D_eff > 1 rad²`, nearest interpolation can replace linear when
   it wins by more than two paired standard errors at the chosen interval.
   Short stages start with combined windows. An available per-window or
   per-baseband alternative needs a corrected advantage greater than
   `max(2σ, 0.001)` to replace that grouping.
6. **Accept or skip.** Stage 1 needs a corrected change ≥ −2σ and finite
   σ. Otherwise it is skipped and the main loop can continue. Later stages
   require a corrected improvement strictly greater than 1σ. There is no
   absolute improvement floor. Nonfinite σ or σ below 10⁻¹⁰ stops the
   attempt. The loss correction includes the previous stage's term when
   the new interval is no longer than the previous one. In the record,
   `improvement_corr = -dV_raw + correction_cand - correction_ref`.
   A candidate can therefore pass even when its raw held-out coherence
   falls. An antenna
   without a solution is not corrected, gets no solution noise and has
   no part in the loss correction.
7. **Apply and check.** NumPy scores candidates from the stage visibility
   summary. A second read may be needed for frequency halves. Common-first
   solving or writing per-antenna tables can require several `gaincal`
   calls. The loop stops if there are no usable solutions. From stage 2, a strict
   fall in image dynamic range relative to the previous applied stage
   vetoes the correction if both values are finite. This check uses
   the same data as the solve.
   Before `applycal` the stage uses the same rule for the phase reference
   as the held-out test, using each solve's own phases and flags (see below).
8. **Stop or re-solve.** Up to three main attempts run unless a decision
   is `stop`. After the loop, automatic grouping with multiple windows
   and an accepted short stage triggers a per-EB, per-window constants
   attempt. Acceptance depends on current evidence. An accepted constants
   stage allows up to five re-solves against successively updated models.
   The first unaccepted re-solve ends this sequence. The last accepted
   stage wins, or the initial CLEAN if none passed.

Each numbered data-driven attempt has a `selection` record in
`justification.json`, including the reason for a skip or stop.


**The common phase of the solutions.** Self-calibration determines phases
only up to one phase common to all antennas of an interval. The solver
and `gaincal` remove it by setting the reference antenna to 0. Between
two antennas in the same solution the choice cancels. An antenna without a usable
solution stays uncorrected, and the other end of its baselines is
corrected alone. On all these baselines the phase error of the one
reference antenna then remains with the same sign and lowers their
coherent amplitude, most on the long baselines whose antennas fail G1.
For a stage with one table AJISAI therefore subtracts from every interval

    c = arg sum_a exp(i phi_a)

over the antennas it corrects, each with weight 1. The errors of many
antennas average out in `c`. This preserves the model flux and phase
differences within the solution.

A solution is a phase between −π and π, and a table solved with combined
windows is scaled by `nu / nu_ref` when it is applied. A solution beyond
±π is then off by `2π (nu / nu_ref − 1)`. This happens less often around
the mean than around one antenna. So in strong phase noise a few
baselines between two corrected antennas change too, and on average
their phase errors become smaller.

Between two solutions the phase of an antenna is interpolated along the
shorter arc. When it moves by more than π between them, relative to the
phase that is set to 0, the interpolated phase of its baselines goes the
wrong way round. The choice of that phase decides which antennas are
concerned, so single baselines can become worse with the mean, but fewer
do: one antenna adds its own motion to every baseline, the mean of many
hardly moves. With 40 antennas whose phases move independently by 40, 60
and 80 degrees rms from one solution to the next, 0.3%, 5.5% and 16% of
the baselines took the wrong arc around one antenna, and 0.001%, 0.8% and
10% around the mean.

For combined windows the held-out test interpolates first and scales by
`nu / nu_ref` afterwards. `phase_apply="expanded"` scales the solutions
first. Between two solutions on either side of ±π the two can differ.
When only one of the two antennas of a baseline crosses ±π, once, and its
shorter arc has the same direction before and after the scaling, the
difference is at most `2π |nu / nu_ref − 1|`. It is larger when the
scaling reverses the direction: solutions of 95 and −95 degrees at
100 GHz, applied at 94 GHz, give 169 degrees half way between them when
they are interpolated first and 0 when they are scaled first. The differences add up when the two antennas cross ±π in opposite
directions. Such differences exist for every choice of the common phase,
and a table cannot hold the number of turns that would remove them.

The mean is not always the better choice. When the atmosphere is
correlated over the array and the antennas without a solution stand
around the reference antenna, that antenna sees their phase and serves
them better than the mean. In a simulation with two groups of antennas
1200 m apart, phase noise of 0.6 and 1.2 rad and every antenna without a
solution in the group of the reference antenna, the amplitude on the
one-ended baselines falls from 0.90 to 0.81 and from 0.75 to 0.51. With
the same antennas spread over both groups it rises from 0.80 to 0.87 and
from 0.56 to 0.68. The layouts and flags of real phase tables were
examined with phase differences that follow a 5/3 power law up to an
outer scale of 300 m, of 1 km or without a limit. The reference antenna
would leave the antennas without a solution at least 20% less phase
variance than the mean in fewer than 1% of the solution intervals, and
at least 25% more in 99%, 31% and 9% of them. Layouts without such groups
are not free of the cost: in 2880 simulated data sets with random antenna
positions and 20 to 80% of the antennas solved, the peak of the image
came closer to the true one by 3.8% on average, but moved away from it in
9% of the sets, by 0.6% in the median and by 10% at most. The held-out
test judges the stage as it is applied in either case. It does not guard
against this cost: with either choice it accepted all stages of the
simulation with two groups.

When per-antenna intervals give a stage several tables, each table's
mean follows its own averaging time. **A baseline joining two tables
can change even when both ends are corrected.** On six real stages
solved on one half of the band and tested on the other, and in simulations
with known phases, taking each mean from its own solve gave smaller errors
on average than keeping the reference antenna at zero. Individual baselines
can get worse. The benefit persisted when the available antennas differed.

If all tables have the same solution times and the same antennas contribute
in each table at every time, keep the ordinary mean above. At each time
the contributors are the antennas corrected by any table whose phases
are known in the solve being averaged. Otherwise a change of contributors
can move the mean of one table even for constant antenna phases. To prevent
this, fit a constant offset per antenna across all scans and tables of
each observation and spectral-window group.

1. For each antenna take the largest fraction of solutions that correct
   it in any one table with rows in the group. Keep all antennas reaching
   half. If none do, keep those tied for the largest positive fraction.
   In each solution use every known phase of this set, even a phase
   excluded from application. A flagged entry with finite nonzero SNR
   still holds a phase. The held-out tests use the solver's validity mask.
2. Start with `c_u = 0`. Take the circular mean `m_a` of `phi_ua - c_u`
   for each antenna over all its contributing solutions in all tables.
   Then take the circular mean `c_u` of `phi_ua - m_a` over the contributing
   antennas of each solution. All weights are one. Empty sums and sums of
   magnitude at most 10⁻¹² have phase zero. Repeat until every change in
   `c_u` is at most 10⁻¹⁰ rad or 200 passes have run. The stage record
   gives the passes and the last change (`common_phase.fit`), and a fit
   that stopped at the limit gives a warning. Its last pass is applied.
3. Subtract `c_u + c0` from the known phases in solution `u`, where `c0`
   is the circular mean of the offsets `m_a`, each contributing antenna
   counted once. A solution without contributors still loses `c0`.

Do this separately per polarisation. With XY and YX (or RL and LR),
each (polarisation, antenna) pair counts as one element of a joint fit.
Both hands then lose the same phase, preserving their relative phase.
When all windows are combined, their gaincal labels can differ between
tables and do not separate the solutions into different groups.

Two other choices were tested on simulated data with a known truth.
Weights from the S/N of the solutions gave no gain over equal weights.
A common phase fitted to the baselines with one corrected end recovered
more amplitude in most cases but lowered the flux where two sources lie
within the beam and few antennas lack a solution, and it cannot serve
several tables at once.

**Additional measurements on the same rows and images**

`selection.flag_reasons` lists the applied tables in application order.
Each entry gives `table`, `n_rows`, `n_solutions`, `n_flagged` and `fraction`.
A row counts as flagged only when every entry is flagged. The placeholder
rows (`no_data.count` and `no_data.fraction` of all rows) are excluded from
the solution count, as in `flagged_solution_fraction`. The first flag that
survives determines the reason. The keys of `counts` and `fractions` are
`solve` for the original solve, `g1` for the predicted signal-to-noise gate,
`zcv` for the remaining cross-validation failures, `assignment` for an antenna
served by another interval or the previous stage, and `other`. Counts sum to
`n_flagged`. Fractions use `n_solutions`. For expanded tables,
`before_expansion` gives the same record before rows were copied to each
window. Use that record for comparison with the original solve.

`selection.correction_reach` gives `source`, `interp`, `total`, `by_spw`,
`by_antenna` and `by_uv`. Each summary holds `weight` and `fractions` of
that weight under `own`, `interpolated` and `previous`. The window and
antenna splits use decimal row numbers. Count each baseline once overall
and once for each endpoint in the antenna split. A zero denominator gives
null fractions.

`by_uv` groups the same weight by projected baseline length. For each row,
multiply `sqrt(u² + v²)` in metres by the centre frequency of its data
window in hertz and divide by the speed of light in metres per second.
The result is in wavelengths. Among rows with positive weight in the
stage, take the smallest and largest positive lengths. Divide that range
into 12 equal steps in log10 length. `edges_klambda` lists the 13 edges
in thousands of wavelengths. Each interior edge belongs to the higher
bin. The final edge belongs to the last bin. Zero lengths go in the first
bin. If there is only one distinct positive length, all edges equal it
and it goes in the last bin.

`bins` lists the 12 summaries in order of increasing length. Each adds
`weight_fraction`, its weight divided by the stage total. An empty bin
has zero weight, zero weight fraction and null class fractions. If any
row with positive weight lacks a usable length, or no such row has a
positive length, `by_uv` is null. The other summaries remain available.

With `source` set to `summary`, the stage uses the selected rows before
applying its correction. The weight is the solve weight of the row, split
equally between the two parallel hands. Only channels with both hands
usable contribute to that weight. When both hands have the same gain
flags, the whole weight goes to one class.

The fixed schedule and stages whose summary lacks integration times or
weights use `source` set to `measurement set`. They sum each unflagged
hand's positive finite weights on the selected cross-correlations,
excluding flagged rows. They use channel weights where defined and repeat
the row weight per channel otherwise.

Use the mapped window or the data window itself after expansion. `perobs`
limits the search to one observation. `PD` scales phase and leaves flags
unchanged. Nearest uses one solution (the earlier on a tie). Linear uses
both neighbours between solution times and just one at a solution time or
beyond an edge. A baseline is `previous` if either antenna has no usable
solution or a required solution is flagged, even without a `flag` suffix.
For each table, the distinct solution times of all antennas in the selected
window and observations form the slots. The datum's slot is the nearest
one in time, with ties going to the earlier slot. An antenna has that slot
if its nearest solution time differs from the slot time by at most half
the visibility row's integration time. If the integration time is missing
or non-positive, use half the smallest positive spacing between slots.
When correction is possible at both ends, the baseline is `own` if both
antennas have that slot and `interpolated` if either antenna lacks it.

These records describe the trial application even if its image is later
rejected. Without an application the list is empty and the reach is null.
The conditional amplitude stage keeps the same keys in
`amplitude_stage_engine.selection`. A failed read gives an `error` in the
affected record. Neither diagnostic enters a decision.

For each evaluated G2 candidate, `phase_sums` accumulates the signed
`weighted_cross_sum = sum(d y h)` and `weighted_prediction_square_sum = sum(d h²)`
over both held-out halves. Here d is the row model power with its weights,
d y is the imaginary part of the data times the conjugate model after the
reference correction, and h is the extra row phase in radians. Use the
same time or band split, including its interpolation and gate. The ratio
of these sums clipped to [0, 1] minimizes the linearized squared residual.
Mask the prediction as well as the data and weights to the held rows,
leaving the inputs intact. Confine numerical error handling to the two
extra sums. Record unavailable sums as null. Zero or unavailable prediction
power leaves `best_fraction` null. Keep these diagnostics
with the corresponding window mode. Coherence, selection and the phase
actually applied are unchanged.

Record `peak_tracking` for each imaged stage, including the initial CLEAN,
from the restored plane already in memory for its statistics. Sample the
preceding imaged stage's brightest pixel on the current grid only when the
direction coordinates, pixel increments, reference pixel and shape agree.
Use zero-based x, y. Record a unique peak at the same pixel as stationary.
For different pixels compare the two strongest positive local maxima
among eight neighbours. An exchange of ranks at fixed locations indicates
a switch. A common pixel displacement preserving both heights is consistent
with translation. Leave ties, missing evidence and incompatible grids
undetermined. Check both signed increments and the measured direction
coordinates, including frame, projection, reference values and rotation.
Missing grid information precludes comparison. A candidate touching an
equal neighbour or a missing sample cannot establish a unique peak.
Do not promote a weaker maximum in its place. A remake replaces the
measurement for that stage and invalidates comparisons against the
superseded plane. Clear its position and sample in those later stages
and record the reason. The
measurements are optional in the summary and never affect the image centre,
image metrics, calibration or decisions.

**Conditional amplitude calibration** is off by default. With
`amplitude="conditional"` a converged phase image can trigger one
amplitude attempt. The checks include measurable gain scatter and
a comparison with the combined coherent limit when peak SNR is
available. The default held-out test requires an improvement above 2σ.
AJISAI applies only amplitudes. It checks short-baseline flux with the
model fixed, then checks closure, dynamic range and corrected flux
after re-imaging. See [Configuration](configuration.md#selfcalschedule).

**Fixed mode** attempts each configured step. A step without usable
solutions can be skipped. AJISAI selects the highest available
`quality_metric`, and no stage when none has a finite value (a fixed
schedule without steps always selects stage 0). In either mode
an iteration anomaly is recorded and warned about (`on_iter_anomaly`).
The data-driven stop and veto rules operate separately. For benchmarks,
`acceptance="same_data_snr"` uses an increase in same-data image SNR for
acceptance while retaining the held-out interval tests.

## Checking the continuum selection before imaging

Before combining continuum data, check that the selected rows cover
the intended fields, windows and observations. Compare row counts,
including duplicates, and effective natural weights for each input and
the combined MS. A calling pipeline can do this before starting AJISAI.

By default AJISAI selects the lowest populated field ID. A field ID
or name selects one field. Use `field="*"` to process all populated fields
together. AJISAI combines fields in the gain solve. Multiple pointings
need a primary-beam-aware gridder such as `"mosaic"`. Joint multi-field
runs require `phase_shift=False`.

## Anatomy of a run

1. Validate the configuration and create the work directory.
2. Read the MS, resolve the field selection and choose a reference antenna.
   Use the mean integration time from metadata or the median applicable
   `INTERVAL` as a fallback. Relabel a copy of eligible pre-Cycle-3 ALMA
   data when requested.
3. Derive the default cell from `1/(5 u_max)`. Here `u_max` is the
   maximum usable projected UV distance in wavelengths across windows.
   Size the image to the smallest dish's 20% primary-beam response.
4. Make a dirty image. Check the predicted beam against the measured
   beam and shift a single field if requested.
5. Estimate noise from Q or V, correcting for leakage of I if possible.
   Without a parallel-hand pair, use the dirty Stokes I off-source RMS.
6. Choose default scales of zero, one and three measured beams. Check
   them against the PSF. Make the initial CLEAN to three times the
   noise by default. Stage 0 retains the model images. The input MS
   remains unchanged.
7. Run the chosen schedule described above. Apply CASA or ML solutions
   with the selected interpolation to a working copy. Re-image the
   calibrated data, run the applicable imaging and prediction checks
   and record decisions, including any dynamic-range veto.
8. Write the selected data to `final_selfcal.ms`. Try the configured
   final CLEAN depths until convergence or a stopping condition.
   If conditional amplitude calibration succeeds, retain the phase MS,
   add `final_selfcal_amplitude.ms` and deliver the remade image.
9. Write the [outputs](outputs.md). If no final CLEAN is delivered,
   `final.*` uses the selected stage image.

### Stage mask growth

Without a search, the attached-growth rule checks for persistent emission
touching the mask. Caller-supplied candidates can still be tested.
AJISAI ranks search results and supplied candidates by local significance.
It subtracts the response of accepted detached parts and, when candidates
remain, accepted attached parts. A point uses the common peak. A resolved
source uses a shared fitted shape convolved with each image's own PSF.
AJISAI repeats discovery and validation on the updated full and split
residuals. See [Stage-growth validation](configuration.md#stage-growth-validation).

## At a glance

| Aspect                          | AJISAI                                  |
|---------------------------------|-----------------------------------------|
| Data-driven phase attempts | Up to three main, one constants and five re-solves |
| Anomalies | Logged separately from stop and veto decisions |
| Reproducibility | Fix the MS, configuration, software and mask inputs |
| Reference antenna | Hybrid flag and three-dimensional distance rule |
| Default RMS | Sigma clipping with central exclusion |
| Data-mode selection | Last accepted stage, subject to the dynamic-range veto from stage 2 |
| Fixed-mode selection | Highest available configured image-quality metric |
| Decision record | `justification.json` |
| Supported data | ALMA continuum, single field or joint mosaic, one or more EBs |

## Scope

Start with a calibrated, flagged, continuum-ready measurement set.
Prepare the continuum selection and remove unwanted line channels
before running AJISAI.
