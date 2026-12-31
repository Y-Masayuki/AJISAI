# How AJISAI works

This page explains, with figures and a few equations, what AJISAI does to
your data and how it reaches each decision. You need no knowledge of the
code. The worked numbers come from the public TW Hya data of the
[tutorial](tutorials/twhya.md), so you can reproduce them.

**In short.** Self-calibration by hand leaves three questions to the
user: which solution interval to use, whether a round helped, and when
to stop. AJISAI answers them with measurements:

1. It measures from the data how fast the phase changes and how strong
   the source is. These two set the useful range of solution intervals.
2. It tests the intervals in that range on data that the test solutions
   have not seen, and takes the one with the best score.
3. It applies the correction only when the score improves by more than
   its uncertainty. Otherwise it stops.

```{figure} _static/how_loop.png
:alt: Flow diagram of one self-calibration stage in eight steps, from the image to the final image
:width: 100%

One pass through steps 1–7 is a *stage*. AJISAI runs up to three main
stages. Steps 5 and 6 decide whether a correction is used.
```

## What self-calibration corrects

The atmosphere and the electronics shift the phase of the signal at each
antenna. The visibility on the baseline of antennas $i$ and $j$ is

$$
d_{ij}(t) = e^{\,\mathrm{i}\,[\phi_i(t)-\phi_j(t)]}\,M_{ij}(t) + \mathrm{noise},
$$

where $d_{ij}$ is the observed visibility, $M_{ij}$ the true visibility of
the source and $\phi_i$ the phase error of antenna $i$. These errors blur
the image and lower its peak, because the baselines no longer add up in
phase.

```{figure} _static/how_phase_errors.png
:alt: Simulated antenna phase errors, the image made with them, and the image after correction
:width: 100%

A simulated disk seen by 40 antennas. Left: phase errors of three of
them. Middle: the image with these errors. Right: the image after the
errors are solved for and removed. Both images use the same colour scale.
```

An array of $N$ antennas has only $N-1$ unknown phases at a time, but
$N(N-1)/2$ baselines. If $M$ is known, the phases can therefore be
solved for. Self-calibration takes $M$ from the current image. This is what the
CASA task `gaincal` does. A better image gives a better model, so the
procedure is repeated.

## Too short or too long: the solution interval

One solution averages the data over a *solution interval* $T$. This is
the most important choice in self-calibration:

```{figure} _static/how_interval.png
:alt: The same simulated antenna phase solved with intervals of 6 seconds, 72 seconds and 9.6 minutes
:width: 100%

The same simulated antenna solved with three intervals.
```

- **Too short.** Few data enter each solution. The solution follows the
  noise, and applying it adds phase errors.
- **Too long.** The noise is small, but the solution misses the changes
  within the interval.

Both effects can be written as a phase variance per antenna, in rad².
Their sum is what remains after the correction:

$$
V(T) \;=\; \underbrace{a\,D(T)}_{\text{phase changes missed}}
      \;+\; \underbrace{\frac{\kappa}{\mathrm{SNR}(T)^2}}_{\text{noise of the solutions}} .
$$

$D(T)$ says how much the phase changes over the time $T$, and
$\mathrm{SNR}(T)$ is the signal-to-noise ratio of one solution. The
factors $a$ and $\kappa$ are of order one and describe the interpolation
between solutions. For linear interpolation $\kappa=2/3$ between
solutions, and $a$ is about 0.1–0.3 for the usual atmospheric slopes.
The first term grows with $T$ and the second falls, so $V(T)$ has a
minimum.

A variance $V$ lowers the summed signal by the factor $e^{-V}$, called
the *coherence*. For example $V=0.01$ rad² (6° per antenna) costs 1% of
the signal, and $V=0.1$ rad² (18°) costs 10%.

## What AJISAI measures

Everything in $V(T)$ is measured from the visibilities, their weights
and the current model, before any gain is solved.

**Noise.** Neighbouring integrations see almost the same sky and
atmosphere. Their difference gives the noise. AJISAI compares it with the
noise that the data weights promise. The ratio of the two variances is
the noise scale $s$. With $s=1$ the weights are right, and with any other
value AJISAI corrects for it.

**Strength of a solution.** The SNR of a solution grows with the square
root of the interval:

$$
\mathrm{SNR}_i(T) = r_i\sqrt{T},\qquad
r_i^2 = \frac{1}{t_i}\sum_{\text{data of antenna } i}\frac{w\,|M|^2}{s},
$$

where $w$ is the data weight, $M$ the model visibility and $t_i$ the
observing time of antenna $i$. An interval is a candidate only if the
median predicted SNR over the antennas is **at least 5**. This is the
*SNR gate*. Single solutions below 5 are not used either; those data keep
the correction they already had. At an SNR of 5, noise alone costs 5% of the coherence; at 3
it already costs 18%.

**Speed of the phase changes.** AJISAI divides the data by the model,
which leaves the phase errors, and compares integrations separated by a
time $\tau$. With $z=d/M$ on each baseline and brackets for the weighted
mean over baselines and times,

$$
D(\tau) = -\ln \frac{\big\langle {\rm Re}\,[\,z(t+\tau)\,z^{*}(t)\,]\big\rangle}
                    {\big\langle |z|^2 - \text{noise}\big\rangle}
\;\approx\; \left(\frac{\tau}{\tau_0}\right)^{\beta}.
$$

If the phase does not change, the two integrations agree and $D=0$. This
is the *structure function* used to describe the atmosphere, measured
here on your own target.

```{figure} _static/how_twhya_measured.png
:alt: Measured structure function, predicted solution SNR and predicted residual variance for TW Hya
:width: 100%

The measurements of TW Hya in stage 2. Left: $D(\tau)$ with its power
law. Middle: predicted SNR of a solution for each antenna; the
median passes the gate even for one integration. Right: the two terms
and their sum. The minimum is broad and lies near one minute. "EB" is one
solution for the whole execution block.
```

The prediction only narrows the search. AJISAI takes the interval with
the smallest $V(T)$, its neighbours, and one solution per execution
block, and tests each of them on the data. If the best score lies at the
end of this range, the range is extended.

## Testing on data the solution has not seen

It is easy to fool oneself here. Phases solved from some data always make
*the same data* agree better with the model, even if they fit only noise.
AJISAI therefore solves on one half of the integrations and scores on the
other half, then swaps the halves.

```{figure} _static/how_held_out.png
:alt: Left, alternate integrations are solved and scored. Right, a simulation in which only the held-out score follows the true loss
:width: 100%

Left: the two halves are alternate integrations, so both cover every
solution interval. Right: a simulation in which the true loss is known.
Scored on the solved data (blue), the shortest interval always looks
best, and the loss is even negative. Scored on the other half (orange),
the result follows the true loss and shows the real minimum.
```

The score is the coherence of the unseen half after the trial solutions
$\phi$ are applied:

$$
C = \frac{\sum_{\text{halves}}\big|\sum w\,d\,M^{*}\,e^{-\mathrm{i}(\phi_i-\phi_j)}\big|}
         {\sum w\,|M|^2},
\qquad V_{\rm held} = -\ln C .
$$

The *improvement* compares this loss with that of the corrections
already accepted, on the same data:

$$
\Delta = V_{\rm held}({\rm so\ far}) - V_{\rm held}(T) + c(T).
$$

The small term $c(T)$ is needed because a trial solution uses only half
of the data and is noisier than the final one, which uses all. It is the
difference of the two noise losses, taken from the known behaviour of
`gaincal`. If the corrections so far also contain noise that the new
interval replaces, their term is subtracted.

$\Delta$ has a direct meaning. $\Delta=0.01$ says that the correction
recovers about 1% of the summed signal.

**Uncertainty.** AJISAI leaves out one antenna at a time and repeats the
comparison. The scatter of the $n$ results $\Delta_{(k)}$ around their mean gives the
uncertainty (a *jackknife*):

$$
\sigma^2 = \frac{n-1}{n}\sum_{k=1}^{n}\big(\Delta_{(k)}-\overline{\Delta}\big)^2 .
$$

A gain that comes from only one or two antennas thus gets a large
$\sigma$ and is not trusted.

:::{note}
The model itself comes from an image of all the data, so the two halves
are not fully independent. The test protects against fitting noise with
short intervals. It cannot correct a wrong model. Look at the images of
each stage, as you would by hand.
:::

If the scans are too short for this split (fewer than four
integrations), AJISAI uses the two halves of the frequency band instead.

## Accepting, stopping, undoing

**Which interval?** The one with the largest $\Delta$. A second rule takes
the interval one step shorter than the one with the smallest
$V_{\rm held}$. If the two disagree, the longer interval wins, because it
is safer against noise.

**Accept stage 1?** Yes, unless it is clearly harmful:
$\Delta \ge -2\sigma$. This stage solves for one phase per execution block.
It lines up the blocks with each other and carries little risk. If it is
rejected, AJISAI skips it and still tries stage 2.

**Accept a later stage?** Only if $\Delta > 1\sigma$. Otherwise AJISAI
stops and keeps the last accepted stage.

**Undo?** From stage 2 on, AJISAI also compares the images. If the dynamic
range (peak divided by noise) falls, the stage is undone.

```{figure} _static/how_twhya_decisions.png
:alt: Improvement and its uncertainty for each tested interval in stages 2 and 3 of TW Hya
:width: 100%

The tests of TW Hya. Bars show $\pm1\sigma$. In stage 2 the 73 s interval
recovers 0.9% of the signal, much more than its uncertainty. In stage 3
the remaining improvement is ten times smaller, but still significant.
```

If the best interval still leaves large phase jumps between solutions,
AJISAI also tests taking the nearest solution instead of interpolating.
With several spectral windows, an extra stage can solve for constant
offsets between them. Both must pass the same held-out test.

## Antennas without a solution

Phases are relative, so `gaincal` sets one *reference antenna* to zero.
This is harmless between two corrected antennas, because only the
difference counts. It matters when one antenna of a baseline has no
solution and stays uncorrected: the phase error of the reference antenna
then remains on that baseline.

AJISAI removes this dependence. In each interval it subtracts the
average phase of the corrected antennas,

$$
\phi_i \;\rightarrow\; \phi_i - \arg\sum_{k} e^{\,\mathrm{i}\phi_k},
$$

so that no single antenna decides what is left. The average is usually
closer to zero than one antenna, but not in every array. See
[Design](design.md#why-change-the-phase-zero-after-solving).

```{figure} _static/how_common_phase.png
:alt: Baselines between corrected antennas and one uncorrected antenna, with 38 degrees left before and 5 degrees left after the change of reference
:width: 90%

An example with eight corrected antennas (blue) and one without a
solution (white). The reference antenna has an error of 38°, and the
average antenna 5°.
```

## How deep the final image is cleaned

During the stages, CLEAN stops at three times the expected thermal noise
$\sigma_{\rm th}$. This keeps noise out of the model. The final
image goes deeper in steps of 3, 2, 1 and 0.5 $\sigma_{\rm th}$. After
each step AJISAI measures the flux density of the source

$$
F_{\rm corr} = F_{\rm model} + F_{\rm unc},
$$

the sum of the flux in the CLEAN model and of what is still in the
residual image. It stops as soon as $F_{\rm unc}$, or the change of
$F_{\rm corr}$ in the last step, is within three times its uncertainty or
1% of the flux. For TW Hya, going from 3 to 2 $\sigma_{\rm th}$ changed
the flux from 2.087 to 2.107 Jy, less than 1%, so CLEAN stopped there.

## TW Hya from start to end

| | Interval | $\Delta$ | $\sigma$ | Dynamic range |
|---|---|---|---|---|
| Initial image | – | – | – | 95.3 |
| Stage 1 | one per EB | 0.0107 | 0.0054 | 148.7 |
| Stage 2 | 72.6 s | 0.0087 | 0.0019 | 198.8 |
| Stage 3 | 187.5 s | 0.0008 | 0.0003 | 209.7 |

All three stages were accepted. EB stands for execution block.

```{figure} _static/selfcal_images.png
:alt: TW Hya images of the initial CLEAN and the three stages
:width: 100%

The images of the same run, from the initial CLEAN to stage 3.
```

The later stage chose a *longer* interval than the one before it. This is
no contradiction: stage 2 has already removed the fast changes, and what
remains is small and slow.

## Check it on your own data

AJISAI writes the measurements, scores and decisions of a run to
`justification.json`:

```python
import json

with open("ajisai_TWHya_demo/justification.json") as f:
    record = json.load(f)

for stage in record["stages"][1:]:
    sel = stage["selection"]
    print(stage["stage"], sel["chosen"], sel["reason"])
    for c in sel["candidates"]:
        if c["evaluated"]:
            print("   ", c["label"], c["g2"]["improvement_corr"], c["g2"]["sigma"])
```

| On this page | In `stages[k]["selection"]` |
|---|---|
| noise scale $s$ | `measured["s"]` |
| SNR rate $r_i$ | `measured["r"]` |
| $D(\tau)$ and its power law | `measured["D_eff"]`, `measured["D_fit"]` |
| predicted SNR | `candidates[i]["g1"]["snr_median"]` |
| $a\,D$, noise term, $V(T)$ | `candidates[i]["V_atm"]`, `["V_th"]`, `["V_pred"]` |
| $V_{\rm held}$, $c$, $\Delta$, $\sigma$ | `candidates[i]["g2"]`: `V_held`, `corr`, `improvement_corr`, `sigma` |
| chosen interval and reason | `chosen`, `chosen_reason`, `reason` |

## Where to read more

- [Outputs](outputs.md) lists every file and every field of the record.
- [Configuration](configuration.md) shows how to change the rules, or to
  give your own intervals.
- [Design](design.md) describes the decision rules with their limits, and
  the [implementation notes](implementation_notes.md) give the special
  cases that this page leaves out.

The figures are drawn by `docs/figures/how_it_works.py` in the
repository. The simulations use fixed random seeds, and the TW Hya panels
read the record of the tutorial run.
