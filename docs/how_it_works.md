# How AJISAI works

Self-calibration by hand leaves three questions to you. Which solution
interval should I use? Did this round help? When should I stop? AJISAI
answers them with measurements on your own data. This page shows how,
with the public TW Hya data of the [tutorial](tutorials/twhya.md) as the
example. You do not need to know the code.

One round of self-calibration is a *stage*.

1. The initial CLEAN (stage 0) gives the first sky model. Stage 1 then
   corrects one constant phase offset per antenna in each execution block
   (EB), separately for each spectral window and polarisation when the
   signal allows it. This carries little risk, so a small loss is allowed.
2. Stages 2 and 3 follow faster changes. AJISAI measures how fast the
   phase changes and how strong the source is. From these it predicts
   which solution intervals can work.
3. It tests these intervals on data that the test solutions have not
   seen. The improvement must be larger than its uncertainty. If the
   dynamic range (image peak/RMS) then falls, the stage is undone.

```{figure} _static/how_loop.svg
:alt: Later phase stages test intervals before solving on all data and checking the image
:width: 100%

Steps 1–7 show stage 2 or 3. AJISAI works on copies of your data. It
keeps the last accepted stage, or stage 0 if none passes.
```

## What self-calibration corrects

The atmosphere and the electronics shift the phase of the signal at each
antenna. The visibility on the baseline of antennas $i$ and $j$ is

$$
V_{ij}(t) = e^{\,\mathrm{i}\,[\phi_i(t)-\phi_j(t)]}\,M_{ij}(t) + \mathrm{noise},
$$

where $V_{ij}$ is the observed visibility, $M_{ij}$ the ideal source
visibility and $\phi_i$ the phase error of antenna $i$. Varying phase
errors can blur the image and lower its peak.

```{figure} _static/how_phase_errors.png
:alt: Simulated antenna phase errors, the image made with them, and the image after correction
:width: 100%

Simulated disk, 40 antennas. Three antenna phases are shown at left.
Compare the image with phase errors (middle) to the same data corrected
using the true sky model (right). Both use the same colour scale.
```

Only phase differences matter. An array of $N$ antennas has $N-1$
unknown phases at a time, but up to $N(N-1)/2$ baselines. With enough
signal, the phases can therefore be solved for if $M$ is known and the
baselines connect all the antennas.
Self-calibration takes $M$ from the current CLEAN model. The corrected
data give a better image, the better image gives a better model, and the
procedure is repeated.

## Too short or too long: the solution interval

One gain solution averages the data over a *solution interval* $T$. This
is the most important choice in self-calibration.

```{figure} _static/how_interval.png
:alt: Simulated phase solutions at 6 s, 72 s and 9.6 min
:width: 100%

The grey curve shows the true phase relative to a reference antenna.
The thin purple line shows the interpolated solution at each interval
length.
```

- **Too short.** Few data enter each solution. The solution follows the
  noise, and applying it adds phase errors.
- **Too long.** The noise is small, but the solution misses the changes
  within the interval.

Both effects can be written as a phase variance per antenna, in rad².
Their sum $\sigma_\phi^2$ is what remains after the correction.

$$
\sigma_\phi^2(T) \simeq \underbrace{a\,D(T)}_{\text{phase changes missed}}
      + \underbrace{\kappa L(\mathrm{SNR}(T))}_{\text{solution noise}} .
$$

$D(T)$ says how much the phase changes over the time $T$. $L$ is the
loss caused by the noise of a solution. It falls roughly as
$1/\mathrm{SNR}^2$, where SNR is the signal-to-noise ratio of the
solution. The factors $a$ and $\kappa$ describe the interpolation between
solutions. For example, linear interpolation gives $\kappa=2/3$ on
average. The first term grows with $T$ and the second falls, so the sum
usually has a minimum, which is often broad. AJISAI evaluates both terms at the
actual times of your data, with a table of $L$ for each solver.

Independent Gaussian phase errors of variance $\sigma_\phi^2$ per antenna leave,
on average, the fraction $e^{-\sigma_\phi^2}$ of the signal on a baseline. This fraction is the
*coherence*. At $\sigma_\phi^2=0.01$ rad² (6° per antenna) the loss is about 1%. At $0.1$ rad² (18°) it is about
10%.

## What AJISAI measures

AJISAI measures three quantities from the visibilities, their weights
and the current model, before it solves for any gain.

**Noise.** Neighbouring integrations see almost the same sky and
atmosphere, so their difference gives the noise. AJISAI compares it with
the noise that the data weights promise. The ratio of the two variances is
the noise scale $s$ of each spectral window. A value near 1
means that the noise agrees with the weights. Any other value rescales the
noise in the steps below. Without neighbouring integrations to compare,
AJISAI assumes $s=1$. The weights
in your data are not changed.

**Strength of a solution.** For steady coverage the predicted SNR grows
with the square root of the interval.

$$
\mathrm{SNR}_i(T) \simeq r_i\sqrt{T},\qquad
r_i^2 = \frac{1}{t_i}\sum_{\text{data of antenna } i}\frac{w\,|M|^2}{s}.
$$

Here $r_i$ is the SNR rate per square root second, $w$ the visibility
weight and $t_i$ the time with data for antenna $i$. Combined windows
count simultaneous integrations once.

An interval is a candidate only if the median of the positive predicted SNRs
of its solutions is at least **5**. This is the **SNR gate**, called G1 in the
record. It uses the data that really fall into each interval, so gaps
count. In a mosaic each field must also pass. Single solutions
below 5 are not used. Those antennas keep their previous correction.

**Speed of the phase changes.** AJISAI divides the data by the model,
which leaves the phase errors, and compares integrations separated by a
time $\tau$. If nothing has changed, the two agree on average and
$D=0$. The less they agree, the larger $D$ becomes. The usual cause is the
phase, but a change of the amplitude also adds to $D$.

$$
D(\tau) = -\ln \frac{\big\langle {\rm Re}\,[\,z(t+\tau)\,z^{*}(t)\,]\big\rangle}
                    {\big\langle |z|^2 - 2s/P\big\rangle}
\;\approx\; \left(\frac{\tau}{\tau_0}\right)^{\beta}.
$$

Here $z=\sum w\,V M^*/P$ is the ratio of data and model in one integration
of one baseline, with $P=\sum w|M|^2$. The brackets are weighted means over
the pairs of integrations, with $|z|^2$ averaged over both members of a
pair, and $2s/P$ is the noise power of $z$. This is the
*structure function* used to describe the atmosphere, measured here on
your own target. AJISAI fits a time scale $\tau_0$ and a slope $\beta$.
Without a significant fit it assumes that the atmosphere costs nothing.

```{figure} _static/how_twhya_measured.png
:alt: Measured structure function, predicted solution SNR and predicted residual variance for TW Hya
:width: 100%

TW Hya, stage 2. The left panel shows $D$ and its fit. In the middle,
the G1 median (dark) passes even at one integration. Pale lines show
individual antenna medians. The predicted variance (right) is lowest
at 72.6 s, where the G1 median is 25.7.
```

The prediction only narrows the search. AJISAI takes the interval with
the lowest predicted variance, its neighbours and one solution per EB,
as far as they pass the gate, and tests them on the data. If the best
score lies at the edge of this range, it can extend the range.

## Testing on data the solution has not seen

It is easy to fool oneself here. Phases solved from some data make *the
same data* agree better with the model, even if they fit only noise.
AJISAI therefore solves on every other integration, scores on the
integrations in between, and then swaps the halves. An interval of a
single integration cannot be split this way and is not tested. If the
median scan has fewer than four integrations, AJISAI splits the channels
of each spectral window into two halves instead, when it can. A single
integration can then be tested too.

```{figure} _static/how_held_out.png
:alt: Alternating integrations and a simulation comparing fitted, held-out and true loss
:width: 100%

Left, six integrations per solution. Right, mean log losses in a
simulation. Scoring on the fitted data (dark, circles) favours
18 s and even gives a negative loss. The corrected held-out estimate
(dashed, squares) and the true loss (grey) both reach their minimum at
36 s.
```

The score is the coherent signal of the unseen data relative to the
current model, after the trial phases $\hat\phi$ are removed. $H_1$ and $H_2$
are the two unseen halves.

$$
C = \frac{\sum_h\big|\sum_{H_h} w\,V M^*\,e^{-\mathrm{i}(\hat\phi_i-\hat\phi_j)}\big|}
         {\sum_h\sum_{H_h}w\,|M|^2},
\qquad L_{\rm held} = -\ln C .
$$

$L_{\rm held}$ is the *loss*. A smaller loss means that the data add up
better. It is negative when the data hold more signal than the model. This is
the **held-out test**, called G2 in the record. The
*improvement* compares the loss with and without the new correction.

$$
\Delta = L_{\rm ref} - L_{\rm held}(T) + c_{\rm cand} - c_{\rm ref}.
$$

$L_{\rm ref}$ is the loss with the earlier stages only, solved on the
same half. The two small terms $c$ are needed because a trial solution uses
only half of the data and is noisier than the final one. $c_{\rm cand}$
is this extra loss for the new solution, taken from the table of $L$.
$c_{\rm ref}$ is the same for the previous stage. It counts only if the
new interval is not longer than the previous one, and is zero otherwise.

$\Delta$ has a direct meaning. A value of 0.01 predicts about 1% more
coherent signal.

**Uncertainty.** AJISAI leaves out one of the $n$ antennas at a time and
repeats the comparison, with the solutions unchanged. The scatter of the
results $\Delta_{(k)}$ around their mean $\overline{\Delta}$ gives the
uncertainty (a *jackknife*).

$$
\sigma^2 = \frac{n-1}{n}\sum_{k=1}^{n}\big(\Delta_{(k)}-\overline{\Delta}\big)^2 .
$$

An improvement that comes from only one or two antennas therefore gets a
large $\sigma$.

:::{note}
The sky model comes from an image of all the data, so the two halves are
not fully independent. The test protects against fitting noise. It cannot
correct a wrong model. Look at the images of each stage, as you would by
hand.
:::

## Accepting, stopping, undoing

**Which interval?** Two rules propose one each. Rule A takes the interval
with the largest $\Delta$. Rule B takes the interval with the lowest
$L_{\rm held}$ and goes one step shorter if it can. If the two disagree,
the longer interval wins, because its solutions have less noise. An
interval has no usable $\Delta$ when its half-data solutions are too noisy
for a reliable $c_{\rm cand}$. It is then never applied.

**Accept stage 1?** Yes, unless it is clearly harmful:
$\Delta\ge-2\sigma$. This stage removes constant offsets between EBs
and, where they are solved separately, between spectral windows and
polarisations. If it fails this test, AJISAI skips it and still tries
stage 2. If no interval passes the SNR gate, the main loop stops.

**Accept stage 2 or 3?** Only if $\Delta>\sigma$, with both values
finite and $\sigma\ge10^{-10}$. Otherwise the main loop
ends with the last accepted stage.

**Apply.** After a pass, AJISAI solves again on *all* the data and applies
the result to a copy. Stage 1 uses `gaincal`. Later stages normally
use a maximum-likelihood solver, which loses slightly less to noise (about
4% instead of 5% at an SNR of 5). Without usable solutions the loop stops.

**Undo?** From stage 2 on, AJISAI also compares the images. If the dynamic
range falls below that of the last accepted image, the stage is undone.

```{figure} _static/how_twhya_decisions.png
:alt: Improvement and its uncertainty for each tested interval in stages 2 and 3 of TW Hya
:width: 100%

TW Hya. Bars show $\pm1\sigma$. The dark points are the accepted
intervals.
At 72.6 s the predicted gain in coherent signal is about 0.9%.
Stage 3 clears the threshold with a gain about a tenth as large.
```

Some data need more than this. If the phase jumps strongly between
solutions, AJISAI also tests using the nearest solution instead of
interpolating. Weak antennas can get a longer interval than the others.
With several spectral windows, extra stages can solve for constant offsets
between them. Each of these must pass its own held-out test. See
[Design](design.md#which-candidate-wins).

## Antennas without a solution

Phases are relative, so a solver sets one *reference antenna* to zero.
This is harmless between two corrected antennas, because only the
difference counts. It matters when one antenna of a baseline has no
solution and stays uncorrected. The phase error of the reference antenna
then remains on that baseline.

AJISAI therefore does not rely on one antenna. In each solution it
subtracts the average phase of the corrected antennas,

$$
\hat\phi_i \rightarrow \hat\phi_i - \arg\sum_k e^{\mathrm{i}\hat\phi_k},
$$

where $\hat\phi_i$ is the solved phase of antenna $i$. The average is
usually closer to zero than a single antenna, but not in every array. See
[Design](design.md#why-change-the-phase-zero-after-solving) for the limits.

```{figure} _static/how_common_phase.png
:alt: Changing phase zero reduces the residual from 38 to 5 degrees in this example
:width: 90%

An example with eight corrected antennas (purple) and one without a
solution (white), which has no error of its own here. The baselines shown
keep the error of the reference antenna (38°) or of the average antenna
(about 5°).
```

## How deep the final image is cleaned

During the stages, CLEAN goes down to three times the estimated thermal
noise $\sigma_{\rm th}$ by default, unless an iteration or convergence
limit ends it earlier. This keeps most of the noise out of the model. The final
image goes deeper in steps of 3, 2, 1 and 0.5 $\sigma_{\rm th}$. After each step
AJISAI measures the flux density inside the CLEAN mask (or in a circle, if
you set one or there is no mask),

$$
F_{\rm corr}=F_{\rm model}+F_{\rm unc},
$$

the sum of the flux in the CLEAN model and of the flux still in the
residual image. $F_{\rm unc}$ is corrected for the beam and counts only
where it can be measured. AJISAI stops when $|F_{\rm unc}|$ or the
absolute change in $F_{\rm corr}$ is at most $\max(3\sigma_F,0.01|F_{\rm corr}|)$, where $\sigma_F$ is the
uncertainty of $F_{\rm unc}$. When no residual flux is measurable,
$F_{\rm corr}=F_{\rm model}$ and only the 1% change test applies.
For TW Hya this was the case at both depths. The model flux rose
from 2.087 to 2.107 Jy, within 1%, so CLEAN stopped at $2\sigma_{\rm th}$.

## TW Hya from start to end

| | Interval | $\Delta$ | $\sigma$ | Dynamic range |
|---|---|---|---|---|
| Initial image | – | – | – | 95.3 |
| Stage 1 | one per EB | 0.0107 | 0.0054 | 148.7 |
| Stage 2 | 72.6 s | 0.0087 | 0.0019 | 198.8 |
| Stage 3 | 187.5 s | 0.0008 | 0.0003 | 209.7 |

All three stages passed. The separate final CLEAN reached a dynamic range of 218.0.

```{figure} _static/selfcal_images.png
:alt: TW Hya images of the initial CLEAN and the three stages
:width: 100%

The initial CLEAN and three stages. The image labels round 72.58 and
187.5 s to whole seconds.
```

Stage 3 chose a *longer* interval than stage 2. This is no
contradiction. Every stage measures and tests again, with the new model
and the data corrected so far. What was left to correct in stage 3 was
small, and here both rules led to 187.5 s.

## Check it on your own data

Read `justification.json` from a default run. Substitute your output
directory for the tutorial's.

```python
import json

with open("ajisai_TWHya_demo/justification.json") as f:
    record = json.load(f)

for stage in record["stages"][1:]:
    sel = stage["selection"]
    print(stage["stage"], sel["chosen"], sel["decision"], sel["reason"])
    for c in sel["candidates"]:
        if c["evaluated"]:
            print("   ", c["label"], c["g2"]["improvement_corr"], c["g2"]["sigma"])
```

Let `m = sel["measured"]` and `c` be a candidate. Use a string window
ID for `spw` and an antenna row number for `i`. Only evaluated candidates
have `g = c["g2"]`. If `chosen` is null, `chosen_reason` is absent.

| Quantity | Record field |
|---|---|
| Noise scale $s$ | `m["s"][spw]["s"]` |
| SNR rate $r_i$ (median across separate groups) | `m["r"]["unit_per_antenna_id"][i]` |
| $D(\tau)$ and fit | `m["D_eff"]`, `m["D_fit"]` |
| G1 median | `c["g1"]["snr_median"]` |
| Predicted $\sigma_\phi^2$ (atmosphere, noise, total) if available | `c["V_atm"]`, `c["V_th"]`, `c["V_pred"]` |
| $L_{\rm held}$, $L_{\rm ref}$, $c_{\rm cand}$, $c_{\rm ref}$ | `g["V_held"]`, `g["V_ref"]`, `g["correction_cand"]`, `g["correction_ref"]` |
| $\Delta$, $\sigma$ | `g["improvement_corr"]`, `g["sigma"]` |
| Interval and decision | `sel["chosen"]`, `sel.get("chosen_reason")`, `sel["decision"]`, `sel["reason"]` |

## Where to read more

- [Outputs](outputs.md) explains the files and key fields.
- [Configuration](configuration.md) covers overrides and fixed intervals.
- [Design](design.md) and the [implementation notes](implementation_notes.md)
  explain the rules and their limits.
