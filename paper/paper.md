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
data. It derives the solution intervals, the cleaning depth and the image
geometry from measured properties of the data. By default it accepts each
self-calibration stage only after testing it on data that were not used to
solve it. It never modifies its input, and it writes its main decisions, with
the reasons and the numbers behind them, to one machine-readable file,
`justification.json`.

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
`justification.json` file can trace the main decisions: the measured noise and
phase structure, the predicted performance of each candidate interval, the
held-out tests that were made, and the reason each stage was accepted or
rejected.

Third, **use as an engine**. The data-combination tool `ASEBI`, which aligns
and flux-scales ALMA execution blocks before they are combined, calls `AJISAI`
for its self-calibration with its own imaging geometry and masks, so the same
rules apply whether `AJISAI` runs alone or inside a larger reduction.

`AJISAI` assumes a continuum-ready measurement set and does not perform flagging
or continuum-line separation.

# State of the field

Most ALMA self-calibration is still done with hand-written scripts around the
general-purpose CASA tasks for solving antenna gains (`gaincal`), applying them
(`applycal`) and imaging (`tclean`). They step through a ladder of solution
intervals (one solution per execution, then shorter intervals, then an
amplitude stage) and judge each step by the image peak signal-to-noise ratio.
Two open tools automate this. `auto_selfcal` [@autoselfcal], from which the
self-calibration stage of the ALMA pipeline [@hunter2023] derives, runs such
a ladder and accepts a step when the image made from the same data does not
lose signal-to-noise ratio and its beam and noise do not grow by more than a
few per cent. `Wenuray` [@wenuray] runs a recipe of rounds written by the user,
for any interferometer, and by default keeps a round when the image peak
signal-to-noise ratio rises. In both, a step is judged on the data it was
solved from. The trade-off behind the interval is well understood: the
optimum follows from the phase structure function and the solution
signal-to-noise ratio, as derived for VLBI fringe fitting by @blackburn2019
and @pesce2024.

`AJISAI` measures these quantities for each dataset, confirms the predicted
choice on held-out data and records the whole chain. It is a separate package
rather than an option of the existing tools because these changes replace the
core of their loop: the candidate intervals, the acceptance rule and the
record. `auto_selfcal` supports more observing modes, such as spectral scans
and ephemeris targets, and remains the choice for results that must match the
ALMA pipeline.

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
of the solutions. Candidates run from the integration time to one solution per
execution.

**Gates and held-out validation.** A candidate is admitted only where the
median predicted solution signal-to-noise ratio is at least 5 (gate G1, about
4% coherence loss), in every field of a mosaic; individual solutions below it
are flagged, so those antennas keep the previous correction. The promising
candidates are tested by gate G2: gains are solved on the even integrations
and applied to the odd ones and vice versa (or on the two halves of the band
when scans are short; the halves are then not fully independent after a stage
solved per polarisation), and the coherence of the held-out data is measured with
a delete-one-antenna jackknife error. Testing on half of the data costs
signal-to-noise ratio and run time; `AJISAI` accepts that cost because a step
judged on the data it was fitted to cannot separate a real improvement from
fitted noise. The first stage, which solves once per execution, is applied unless it degrades the
held-out data by more than two standard errors; each later stage must improve
them by more than one standard error and must not lower the image dynamic
range where it can be measured. At most three main phase stages, the first
included, are run. If a shorter interval was accepted and the data have several
spectral windows, one more stage solves the constant phase offset of each
window, and it can be repeated up to five times against the improved model. An
optional amplitude stage is kept only when it passes the
held-out test and checks of the short-baseline flux (gate G3), the closure
quantities and the dynamic range. The number of stages therefore depends on the
data, but the rule does not: for the same data, configuration, masks and
software versions it makes the same decisions. The final image is made from
the data of the last accepted stage. Mosaics are solved with their fields combined
and imaged with a primary-beam gridder.

**The input is never modified.** Each stage works on a copy of the previous
stage's data, and each accepted stage keeps its own measurement set; the
product is a data-only measurement set of the selected stage. A run whose
products would overwrite its input, also through a link, is refused, so the input can be shared
between tools.

**Imaging rules from the data.** The pixel size is one fifth of the finest
fringe spacing of the unflagged data, the image covers the primary beam of the
smallest dish, the scales of multi-scale deconvolution follow from the beam,
multi-term multi-frequency synthesis [@cornwell2008; @rau2011] can be chosen,
and masks can be supplied as text region files. Inside the loop the image is
cleaned to three times a noise level measured on the Stokes $Q$ or $V$ image,
corrected for leakage from Stokes $I$, or on Stokes $I$ away from the source
where the data lack two parallel hands. The final image is cleaned in steps
until the flux left in the residual, or the change of the total flux corrected
for the units of the dirty beam [@jorsater1995], is at most three times the
noise of that flux or 1% of it, whichever is larger. Weighting is Briggs [@briggs1995]. Optionally, the mask grows between
stages, but only with emission that is significant against the local noise
and, if detached from the mask, confirmed in two independent halves of the
data.

**One structured record.** The measured quantities, the candidates with the
tests made on them, the decisions and their reasons are stored in
`justification.json`, together with the solution settings, the reasons for
flagged solutions and the share of the data each stage corrected at both ends
of the baseline. If a run
fails after it has started, the error is recorded there too. `AJISAI` adds orchestration, measurement and decision rules on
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
Docs and tested in continuous integration; CASA tests on simulated data
check, among other things, that the input is left unchanged.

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
by the NAOJ ALMA Scientific Research Grant Code 2022-22B. The funders had no
role in the design of the software or in this paper. The author declares no
competing interests.

This paper makes use of the following ALMA data: ADS/JAO.ALMA#2011.0.00340.S.
ALMA is a partnership of ESO (representing its member states), NSF (USA) and
NINS (Japan), together with NRC (Canada), NSTC and ASIAA (Taiwan), and KASI
(Republic of Korea), in cooperation with the Republic of Chile. The Joint ALMA
Observatory is operated by ESO, AUI/NRAO and NAOJ.

# References
