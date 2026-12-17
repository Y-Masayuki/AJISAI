---
title: 'AJISAI: Automated Justification-based Imaging and Self-calibration for ALMA Infrastructure'
tags:
  - Python
  - astronomy
  - radio astronomy
  - interferometry
  - ALMA
  - self-calibration
  - CASA
authors:
  - name: Masayuki Yamaguchi
    orcid: 0000-0002-8185-9882
    affiliation: "1, 2"
affiliations:
  - name: Department of Physics, Kyushu University, Japan
    index: 1
  - name: National Astronomical Observatory of Japan (NAOJ), Japan
    index: 2
date: 17 December 2026
bibliography: paper.bib
---

# Summary

Radio telescopes such as the Atacama Large Millimeter/submillimeter Array
[ALMA, @wootten2009] make images by combining the signals recorded by many
separate antennas. The atmosphere and the instruments alter the phase and
strength of the signal reaching each antenna, which blurs the image and adds
spurious features. Self-calibration [@schwab1980; @cornwell1981] corrects these
errors by using the image itself as a reference: a model of the sky is used to
estimate each antenna's errors, the data are corrected, a better image is made,
and the cycle is repeated. Every run involves choices, above all how often the
corrections are updated (the solution interval), and these are usually made by
hand and rarely reported, so it is often difficult to reproduce how a published
image was made, or to know whether a correction helped or merely fitted noise.

`AJISAI` (*Automated Justification-based Imaging and Self-calibration for ALMA
Infrastructure*) is a Python package that self-calibrates ALMA continuum data
on top of CASA [@casa2022]. Its only required input is the location of the
data. It derives its calibration and imaging settings from measured properties
of the data, accepts each self-calibration stage only after testing it on data
that were not used to solve it, never modifies its input, and writes every choice, with the reason and the
numbers behind it, to one machine-readable file, `justification.json`.

# Statement of need

`AJISAI` is intended for ALMA users who need self-calibration that is both
correct on faint data and fully documented. It addresses three needs.

First, **protection against noise fitting**. Gain solutions are fitted to the
noise of the data they are solved from, so quality measures computed on the
same data, such as the peak signal-to-noise ratio of the self-calibrated image,
tend to improve as the solution interval shortens, even when the corrections
are mostly noise [@martividal2008]. On faint sources this produces images that
look better but are biased. `AJISAI` tests the most promising intervals on
held-out data, so a short-interval stage is accepted only if it improves data
it was not fitted to.

Second, **auditability**. A reader with the same measurement set and the
`justification.json` file can trace every decision: the measured noise, signal
rates and phase structure, the candidate intervals and the reasons each was
accepted or rejected, the gain tables, and the final imaging parameters.

Third, **use as an engine**. The data-combination tool `ASEBI`, which aligns
and flux-scales ALMA execution blocks before they are combined, calls `AJISAI`
for its self-calibration with its own imaging geometry and masks, so the same
rules apply whether `AJISAI` runs alone or inside a larger reduction.

`AJISAI` assumes a continuum-ready measurement set and does not perform flagging
or continuum-line separation.

# State of the field

ALMA self-calibration is assembled from general-purpose CASA tasks for solving
antenna gains (`gaincal`), applying them (`applycal`) and imaging (`tclean`),
most often in hand-written scripts that follow a common ladder of solution
intervals (one solution per execution, then progressively shorter intervals,
then an amplitude stage) and judge each stage by the image peak
signal-to-noise ratio. Such scripts differ between groups and record their
choices only implicitly. The trade-off behind the interval is well understood:
a shorter interval follows the atmosphere better but each solution is noisier,
and the optimum follows from the phase structure function and the solution
signal-to-noise ratio, as derived for VLBI fringe fitting by @blackburn2019 and
@pesce2024. What `AJISAI` adds is to measure these quantities for each dataset,
to confirm the predicted choice on held-out data, and to record the whole
chain, as one recorded workflow layered on the general-purpose CASA tasks.

# Software design

**Measured quantities instead of a fixed schedule.** Before each stage,
`AJISAI` measures, without imaging, the noise scale of each spectral
window from differences of adjacent integrations, the rate at which each
antenna's solution signal-to-noise ratio grows with the interval (from the
model visibilities and the weights), and the phase structure function from the
lag correlation of model-weighted visibilities, whose numerator carries no
thermal-noise bias. The residual phase variance of an interval $T$ is then
approximately $V(T) = a\,(T/\tau_0)^{\beta} + \kappa/(r^{2}T)$, where the
first term is the atmosphere left within an interval and the second the noise
of the solutions; the prediction for each candidate also accounts for the
sampled times, the interpolation and the loss of the solver. Candidates are
multiples of the integration time that divide the scan, with intermediate
values where neighbours are far apart, plus one solution per scan and per
execution.

**Gates and held-out validation.** A candidate is admitted only where the
median predicted solution signal-to-noise ratio is at least 5 (gate G1, about
4% coherence loss), in every field of a mosaic; individual solutions below it
are flagged, so those antennas keep the previous correction. The promising
candidates are tested by gate G2: gains are solved on the even integrations
and applied to the odd ones and vice versa (or on the two halves of the band
when scans are short), and the coherence of the held-out data is measured with
a delete-one-antenna jackknife error. The held-out result is corrected for the
known loss of half-data solutions; the corrected optimum and the interval one
step shorter than the raw optimum are compared, and the longer is taken. The
first stage, which solves once per execution, is applied unless it degrades the
held-out data by more than two standard errors; each later stage must improve
them by more than one standard error and must not lower the image dynamic
range. At most three such phase stages are run. The amplitude stage is off by default
(`SelfcalSchedule(amplitude="never")`); when it is enabled
(`amplitude="conditional"`), it is kept only when it passes the
held-out test and checks of the short-baseline flux (gate G3), the closure
quantities and the dynamic range. The number of stages therefore depends on the
data, but the rule does not: in a fixed software environment the same data and
configuration give the same result. After the shorter stages, the
per-window offsets of the first stage are solved again against the newest model
for as long as the held-out test accepts them. The final image is the one made
after the last accepted stage. Mosaics are solved with their fields combined
and imaged with a primary-beam gridder.

**The input is never modified.** Each stage solves and applies its gains on a
copy of the previous stage's data, and each accepted stage keeps its own
measurement set for inspection; the product is a data-only measurement set of
the selected stage, and the input can be shared between tools.

**Imaging rules from the data.** The pixel size is one fifth of the finest
fringe spacing of the unflagged data, the image covers the primary beam of the
smallest dish, the scales of multi-scale deconvolution follow from the beam,
multi-term multi-frequency synthesis [@cornwell2008; @rau2011] can be chosen,
and masks can be supplied as text region files. Inside the loop the image is
cleaned to three times a noise level measured on a source-free polarization
image where the data allow one; the final image is cleaned in steps until the
flux left in the residual, counted in the units of the dirty beam
[@jorsater1995], or its change between steps falls within its noise, and the
remaining bias of the restored image is recorded. Weighting is Briggs [@briggs1995]. Optionally, the mask grows from
stage to stage: emission left in the residual joins the mask only where it is
significant against the local noise, and a part detached from the mask joins
only if it is also found in images made from two independent halves of the
data.

**One structured record.** Each measured quantity, candidate, gate result,
decision and reason is stored in `justification.json`, together with the
per-stage solution settings, why each solution was flagged, how much of the
data weight each stage corrected, by baseline length, antenna and window, and
checks that every image and model prediction covered the data. `AJISAI` adds orchestration, measurement and decision rules on
top of CASA rather than new imaging algorithms.

# Research impact statement

Version 0.2 of `AJISAI`, with a fixed schedule of solution intervals, was used
for the self-calibration of ALMA observations of the protoplanetary disk V1094
Sco [@yamaguchi2026]. Reprocessing those data showed that the fixed ladder
drove some solution signal-to-noise ratios into the range where noise fitting
biases the image by several per cent, which motivated the data-driven rules of
version 0.3 described here. Version 0.3 is the self-calibration engine of
`ASEBI`, with which it has been run on archival ALMA observations of ten
protostellar and protoplanetary disks from the eDisk [@ohashi2023] and DSHARP
[@andrews2018] programmes. The public TW Hya demonstration
(`examples/run_twhya_demo.py`, project 2011.0.00340.S) runs in under a minute
on one server: three phase stages are accepted on held-out data and the
dynamic range rises from 95 to 209, as in the committed reference outputs.
The software is MIT-licensed, archived on Zenodo, documented on Read the
Docs, and tested: continuous integration runs the tests
that need no CASA, and the CASA tests, run outside it on simulated data, check
among other things that the contents of the input are left unchanged.

# AI usage disclosure

The core of `AJISAI` up to version 0.2, including its algorithms and their
implementation, was written by the author before any generative AI tool was
used in this project. Generative AI was used from 2026 onwards. Anthropic
Claude through Claude Code (the Claude Opus, Fable and Sonnet model families,
including Claude Opus 5.5 and Claude Fable 5.2) proposed designs, wrote code,
tests and documentation of version 0.3 and later, and drafted this paper from
the author's documentation and design notes. OpenAI Codex (GPT-6.3 models)
wrote parts of the implementation and tests and reviewed the code. The author
set the scientific goals and the acceptance criteria of every rule, made or
approved each design decision, and reviewed, edited and validated all
AI-assisted code, tests, documentation and text, against the test suites with
and without CASA and on real ALMA data. The author takes full responsibility
for the software and this paper.

# Acknowledgements

We acknowledge the developers of CASA, on which this package is built. This
work was supported by JSPS KAKENHI Grant Numbers JP26K17220 and JP26K00741 and
by the NAOJ ALMA Scientific Research Grant Code 2022-22B.

This paper makes use of the following ALMA data: ADS/JAO.ALMA#2011.0.00340.S.
ALMA is a partnership of ESO (representing its member states), NSF (USA) and
NINS (Japan), together with NRC (Canada), NSTC and ASIAA (Taiwan), and KASI
(Republic of Korea), in cooperation with the Republic of Chile. The Joint ALMA
Observatory is operated by ESO, AUI/NRAO and NAOJ.

# References
