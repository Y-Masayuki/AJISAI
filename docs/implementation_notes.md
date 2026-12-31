# Implementation notes

[Design](design.md) explains the choices a user sees. These notes cover
the table operations, numerical conventions and diagnostic records
behind them. MS means measurement set and spw means spectral window.

## Antenna rows and the reference

### Count flags by row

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

In the flag counter, open MAIN, resolve the field selection and read the selected rows before
reading ANTENNA.NAME. Check the FLAG column shapes before reading blocks
of values. A change in correlation or channel count within a selected
DATA_DESC_ID, even across blocks, is a read error. Return no counts on
failure. On the normal path, read each FLAG cell once,
including the first. Shapes may differ between data descriptions.
If a field-filtered block read fails with a runtime error, the counter
can discard its totals and read the selected runs again.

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

### Choose and preserve the row ID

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
did. It records `refant_rows` and `refant_id_from`. Check
NAME, STATION and POSITION in order before reusing row numbers, including
the amplitude receiving copy, original gate table and fresh skeleton.
A concat selection may supply the populated field ids from the row scan.

### Record substitute references

Record the substitute and reason per affected solution interval. Phase
solutions use the largest baseline count and Fisher grounding uses the
largest information row sum. Names play no part. Record missing solutions
separately. CASA's internal choices are independent. In `refant_fallbacks`,
`solve_index` counts solves from zero, including those with no substitution.
For an ML table the full solution comes first, followed by the two band
halves. The record gives the candidate, observation, spectral group,
interval index, time and actual `refant_id` (null without a solution).
The `gaincal_refant` string records the request sent to CASA.

## Solving and applying gain tables

### Keep phase origins consistent

Before a phase table is applied or pre-applied, remove its common phase
with `remove_common_phase`, in one call with all tables of the stage that
correct different antennas. It is the last edit of the solutions. The
checks of a written table, the common-first merge and the restriction to
some antennas compare or combine phases as solved. Copies made from the
table, such as the expanded one, come after it. The held-out tests call
the same functions (`commonphase.centered`, `commonphase.centered_stage`)
on their training solutions, so change the rule there and nowhere else.
Read ANTENNA2 before editing each gaincal table. Treat a table as
amplitude only if its solve record gives `calmode='a'` or identifies an
`ap` skeleton with `applied='amplitude only'` whose gains are replaced
by amplitudes at zero phase. Keep the same requirement for a line re-solve. A phase
solution, including an ML phase skeleton or an `ap` solve retaining
phase, requires a valid reference on every valid row.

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
window and polarisation before writing the merged phases.

For callers joining different antennas from separate CASA phase solves
of one stage in a line re-solve, require the surviving groups to share a
constant reference or identical reference sequences by time in each
observation and window. Check membership even for one partial table.

The public `phase_resolve` path accepts a restricted CASA phase solve.
Do not assume that it validates arbitrary combinations of tables.

### Retry only the affected observation

Send every gaincal call through `gaincal_every_observation`. Solve all
observations in one call. Retry an observation on its own only if the call has
several observations with new rows and one of its window labels has
a measured signal-to-noise ratio (SNR) and no unflagged solution.
Replace its rows in a copy of the table. Keep the copy only if the
retry recovers solutions and no count decreases. Count per observation and window, or per observation for
a combined solve. Never solve the other observations again. CASA can
choose other substitutes there, which changes rows that are right.
gaincal with `append=True` sorts the rows of the whole table, so find
the rows of a call by observation and window label, not by row number.
A call that adds rows to a pair the table already holds is not checked.
Replace a table by renaming, never by removing it first, and do
everything else that can fail before that. Keep the working folder when
the original table could not be put back. It holds the only copy. Raise
file errors of AJISAI's own as a `core.StorageError` (here
`TableReplaceError`). `is_io_failure` is true for them whatever the
error number, so they are never taken for a stage without solutions.

### Check which data a table covers

Never apply a table to data it holds no row for. `applycal` gives an
observation without any row the solutions of another observation with
the same window number and antennas, across interpolation modes tested. With
`linear` it does so for a single window without rows too. Compare the
pairs of observation and window in the source MS with the rows of the
table. In the data schedule a pair is served by a row of its own window, of its own baseband
in a per-baseband table, or by any row of its observation when all
windows are combined. Leave the other pairs out of the `applycal`
selection, record them and warn. A flagged row counts as a row, and data
without an unflagged sample of positive weight are not listed. AJISAI's
own phases and amplitudes go into the rows gaincal wrote. An
observation, window or baseband without any row there is no failure of
the written table. It stays good for the others. One missing solution
among rows that exist is a failure.

For a fixed schedule, check coverage using the configured `spwmap`.

### Distinguish lost solutions from a bad copy

Remove the table of an earlier solve before a new one, and stop when it
is still there. Otherwise gaincal would leave it or add to it, and old solutions
would be read as new.

Take a loss of solutions for a failure of the disk before taking it for
an answer of the data. Make the stage once more, from the copy on, when
gaincal returns nothing although the predicted median SNR reaches
`minsnr`, or returns no row for a group with enough baselines.
Divide the prediction by √2 for separate hands. The maximum likelihood
(ML) skeleton uses a floor of zero. A later gate flag is not a loss.
Record the first comparison and do not reuse the first copy. If the
second solve still loses solutions, reject an empty solve or keep the
previous correction where rows are missing.

Compare the values of the second copy with those of
its source (without HISTORY, which every task writes to) before
evaluation. A damaged copy can end the stage without a solve.
Compare again after the solve, omitting `MODEL_DATA` and `CORRECTED_DATA`
if a model was written in the copy. Stop on a mismatch.
`gaincal` takes its weights from
`SIGMA_SPECTRUM` or `SIGMA`. The predictions use `WEIGHT_SPECTRUM` or
`WEIGHT`. Damage to the noise column alone does not show in the prediction.

Stop the run at every failed copy or write of a working file when the
disk failed or is full (`is_io_failure`). This includes measurement sets, gain tables,
images, masks and frame labels. No other way is taken instead of such a
file, such as another noise estimate or no mask. Only records and plots
may be missing. Failure to write the justification can itself
raise an error at the end of an otherwise successful run.

In `_copy_ms` compare names and sizes after every MS copy. Exclude
`table.lock` and check link targets for preserved links. This
finds a truncated or missing file, which casacore reads as zeros without
an error. It does not find wrong contents in a file of the right size.
The value comparisons triggered by lost solutions can reveal such damage.

## Interval measurements

### Interpret the analytic optimum

For a power-law structure function and inverse-square solution loss,
the smooth per-antenna approximation and its stationary point are

$$
\sigma_\phi^2(T) = a(T/\tau_0)^\beta + \frac{\kappa}{r^2 T},
\qquad
T_* = \left(\frac{\kappa \tau_0^\beta}{a\beta r^2}\right)^{1/(\beta+1)}.
$$

The minimum exists for positive $a$, $\beta$ and $\kappa$. Without an
atmospheric term the prediction only falls with $T$. At $\beta=2$ the ideal
coefficient $a$ of linear interpolation vanishes and $T_*$ has no meaning.
Here $T$ and $\tau_0$ are in seconds, $r$ is the median SNR rate per square
root second and $\beta$ is the slope. The diagnostic uses the atmospheric
coefficient $a$ for linear interpolation and $\kappa = 2/3$. The candidate
prediction uses sampled times and tabulated loss as described in
[Design](design.md#what-the-prediction-measures).

### Reuse a stable row order

Within one stage, `s` and `D_eff` use the same stable ascending order by
observation, spw, antenna 1, antenna 2 and time. Equal keys retain input
order. Scan boundaries affect adjacency only. Use the input order directly
only if the five keys and `geom.k_in_scan` all have shape `(vs.n_rows,)`,
the four ID arrays are integer, time is floating point, every time
is finite and every adjacent pair is in order. Otherwise use
a stable sort on those five keys and index by the integer permutation.
The same conditions apply to standalone measurements. Check each stage
independently and discard any permutation after the two measurements.

### Keep repeated names distinct in the records

Row-indexed records include unrounded rates, candidate G1 medians and
failed ids, reference SNR, Fisher scores, proposed assignments and reasons,
applied intervals and gate counts. Missing numbers are null. Name fields
retain the last finite rate or G1 median, last assignment and Fisher entry,
last available ML fraction and summed gaincal counts. Plot indices follow
table order including repeats. Re-read the restricted tables before use.
Require disjoint row groups and no unflagged solution outside its group.
A member may have no good solution. These checks leave thresholds,
candidate order, held-out tests and assignment by row unchanged.

## Common phase

### Choose contributors across tables

For one table subtract the angle of the sum of unit phasors over
corrected antennas in each solution. An empty sum gives zero.

For several nonempty tables keep that ordinary mean if the grouped
times match and each solve knows the phases of all antennas corrected
by any table at that time. Use that union of antennas in each table. Otherwise a change of contributors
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
   still above tolerance at the limit gives a warning. Its last pass is applied.
3. Subtract `c_u + c0` from the known phases in solution `u`, where `c0`
   is the circular mean of the offsets `m_a`, each contributing antenna
   counted once. A solution without contributors still loses `c0`.

Do this separately per polarisation. With any of XY, YX, RL or LR,
each (polarisation, antenna) pair counts as one element of a joint fit.
Both hands then lose the same phase, preserving their relative phase.
When all windows are combined, their gaincal labels can differ between
tables and do not separate the solutions into different groups.

### Wrapping and frequency scaling

A solution is a phase between −π and π, and a table solved with combined
windows scales phase by `nu / nu_ref` on application. Here `nu` is
the window frequency and `nu_ref` is the reference frequency of the
combined solve. A solution wrapped by one turn is then off by
`2π (nu / nu_ref − 1)`. Centring on the mean can
reduce the number of wraps. In strong phase noise even baselines with
two corrected ends can change. Their average error can fall.

The linear held-out calculation interpolates along the shorter arc.
CASA interpolation can vary with version. If the phase of one antenna
moves by more than π relative to phase 0 between solutions,
the shorter arc follows the wrong direction. The choice of zero
decides which antennas are affected. Individual baselines can get worse
even if fewer do overall. One reference adds its own motion to every
antenna phase. The mean of many can move much less.

For combined windows the held-out test interpolates first and scales by
`nu / nu_ref` afterwards. `phase_apply="expanded"` scales the solutions
first. Between two solutions on either side of ±π the two can differ.
When only one of the two antennas of a baseline crosses ±π, once, and its
shorter arc has the same direction before and after the scaling, the
difference is at most `2π |nu / nu_ref − 1|`. It can be larger when the
scaling reverses the direction, depending on the position between the solutions.
For example, solutions of 95 and −95 degrees at 100 GHz, applied at 94 GHz, give
about 169 degrees half way between them when they are interpolated first and 0
when they are scaled first. The differences add up when the two antennas cross
±π in opposite directions. Another common phase can remove the difference for
one pair of solutions, but any fixed choice can meet it elsewhere. A table
cannot hold the number of turns that would remove it.

The held-out test never joins solutions into a continuous phase, and neither
do CASA 6.5.x and 6.7.0. CASA 6.7.4 joins the good solutions of each antenna
in time within an observation, also across scan gaps, before it interpolates
and scales. Noise that carries a phase past ±π can therefore shift every
later solution. We compared the two forms on one self-calibration stage of each of two data
sets. The loss of coherence between them was about 0.003 % and 0.02 % when
each visibility is weighted by its data weight times the squared model
amplitude. In the first data set the shifts were on antennas with little
signal, and the loss was 1.5 % with the data weights alone. The agreement
with the model on the rows that differ favoured neither form there within
its uncertainty. These numbers describe those two data sets only.

`phase_apply="expanded"` avoids the accumulation, but it is not identical to
the form without joining. Between two solutions on either side of ±π it can
interpolate the other way round in some windows, as described above. In the
first data set this affected 0.7 % of the rows, with a loss of coherence
of 0.003 % in the same signal weighting.

### Reported limits of centring

The following examples describe particular simulations and comparisons.
The percentages describe those samples alone. They do not predict
performance for a new layout or set any decision threshold.

With 40 antennas whose phases move independently by 40, 60
and 80 degrees rms from one solution to the next, 0.3%, 5.5% and 16% of
the baselines took the wrong arc around one antenna, and 0.001%, 0.8% and
10% around the mean.

The mean is not always the better choice. When atmospheric errors are
correlated across the array, unsolved antennas near the reference
can share its phase. The reference can then serve them better than
the mean. In a simulation with two groups of antennas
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
are not free of the cost. In 2880 simulated data sets with random antenna
positions and 20 to 80% of the antennas solved, the peak of the image
came closer to the true one by 3.8% on average, but moved away from it in
9% of the sets, by 0.6% in the median and by 10% at most. The held-out
test uses the corresponding centring rule on the training solutions. It does not guard
against this cost. With either choice it accepted all stages of the
simulation with two groups.

When per-antenna intervals give a stage several tables, each table's
mean follows its own averaging time. **A baseline joining two tables
can change even when both ends are corrected.** On six real stages
solved on one half of the band and tested on the other, and in simulations
with known phases, taking each mean from its own solve gave smaller errors
on average than keeping the reference antenna at zero. Individual baselines
can get worse. The benefit persisted when the available antennas differed.

Two other choices were tested on simulated data with a known truth.
Weights from the S/N of the solutions gave no gain over equal weights.
A common phase fitted to the baselines with one corrected end recovered
more amplitude in most cases but lowered the flux where two sources lie
within the beam and few antennas lack a solution, and it cannot serve
several tables at once.

## Diagnostics on the same rows and images

### Flag reasons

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

### Correction reach and projected baseline bins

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

### Weights and solution slots

With `source` set to `summary`, the stage uses the selected rows before
applying its correction. The weight is the solve weight of the row, split
equally between the two parallel hands when paired. In that case only
channels with both hands usable contribute. A single hand retains its weight.
When both hands have the same gain
flags, the whole weight goes to one class.

The fixed schedule and stages whose summary lacks integration times or
weights use `source` set to `measurement set`. They sum each unflagged
hand's positive finite weights on the selected cross-correlations,
excluding flagged rows. They use channel weights where defined and repeat
the row weight per channel otherwise.

Use the mapped window or the data window itself after expansion. `perobs`
limits the search to one observation. `PD` scales phase and leaves flags
unchanged. Nearest uses one solution (the earlier for a tie
within 0.001 s in the distance comparison). Linear uses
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

### Held-out phase sums

For each evaluated G2 candidate, `phase_sums` accumulates the signed
`weighted_cross_sum = sum(d y h)` and `weighted_prediction_square_sum = sum(d h²)`
over both held-out halves. Here d is the row model power with its weights,
d y is the imaginary part of the data times the conjugate model after the
reference correction, and h is the extra row phase in radians. Use the
same time or band split, including its interpolation and gate. The ratio
of these sums clipped to [0, 1] minimizes the linearized squared residual.
Mask the prediction as well as the data and weights to the held rows,
leaving the inputs intact. Confine numerical error handling to the two
extra sums. Record unavailable sums as null. Zero prediction power or either sum
being unavailable leaves `best_fraction` null. Keep these diagnostics
with the corresponding window mode. Coherence, selection and the phase
actually applied are unchanged.

### Peak tracking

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
and record the reason. The measurements are optional in the summary.
They never affect the image centre, image metrics, calibration or decisions.

## Other schedule and benchmark settings

**Fixed mode** attempts each configured step. A step without usable
solutions can be skipped. AJISAI selects the highest available
`quality_metric`, and no stage when none has a finite value (a fixed
schedule without steps always selects stage 0). In either mode
an iteration anomaly is recorded and warned about (`on_iter_anomaly`).
The data-driven stop and veto rules operate separately. For benchmarks,
`acceptance="same_data_snr"` uses an increase in same-data image SNR for
acceptance while retaining the held-out interval tests.
