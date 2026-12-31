"""Convergence watch of a CLEAN.

A CLEAN can fall into a limit cycle in which the minor cycle adds what the next major cycle takes back: the peak
residual at the start of every major cycle stays well above the value every minor cycle reports, the step of the
total model flux changes sign at every minor cycle (for example model fluxes +0.42 -> -0.14 -> +0.50 -> -0.16 Jy),
and tclean loops until ``niter``. The watch reads the per-minor-cycle summary CASA writes to its log
(``SDAlgorithmBase::deconvolve [imagename] iters=a->b, model=x->y, peakres=p->q``) and stops on two signs:

- ``model_oscillation`` (:func:`limit_cycle`): the step of the total model flux changes sign in each of the last
  ``window`` (6) minor cycles and every step is at least ``swing`` of the largest ``|model flux|`` in them;
- ``casa_divergence`` (:func:`casa_stop_pathology`): tclean's own divergence stops (stopcode 4: no change of the
  peak residual over two major cycles, 5: the peak residual rose 3x over the previous major cycle, 6: 3x over the
  minimum), which tclean reports as a normal end.

Both judge only the cycles that start above the noise floor (:func:`noise_floor`: the largest noise peak expected
in the mask, exceeded by pure noise with probability 1 %): below it a CLEAN wobbles on noise peaks.

A third sign needs no floor and no stop code:

- ``residual_runaway`` (:func:`residual_runaway`): a minor cycle started with a peak residual above
  ``RUNAWAY_PEAK_FACTOR`` (10) times the reference peak, or with one that is not finite. The reference is the
  larger of the dirty image's peak and the CLEAN's own first start peak (the peak of the data's residual when its
  first minor cycle starts from the dirty image; a CLEAN that continues another one or starts from a model has no
  such peak). tclean's divergence stops are made inside one tclean call; a watched CLEAN is a chain of calls of
  ``stall_chunk_niter`` iterations, and a call that uses all its iterations returns stopcode 1 (iteration limit),
  which is not a pathology. A CLEAN whose every call ended that way ran to ``niter`` with a residual of
  2.6e20 Jy/beam and a model flux of -1.1e21 Jy  and was returned as an image. The same test reads the
  residual tclean logs after the last major cycle of a call (:func:`final_peak`: after the last call no minor
  cycle starts from it) and reports a summary whose model flux, peak residual or Taylor-term flux is inf or nan;
  values that are not finite need no reference.

The factor of 10 (``RUNAWAY_PEAK_FACTOR``) was evaluated against
ratios to the CLEAN's own first start peak: 1.00 for every CLEAN that reached its threshold, 1.62 for the worst
limit cycle; 10 is six times above 1.62. In a runaway example (first CLEAN of the self-cal
loop, dirty peak 0.257 Jy/beam, which is also its first start peak) the residual after the last major cycle of
tclean calls 3, 4 and 5 was 1.49, 21.0 and 330 Jy/beam: the factor of 10 (2.57 Jy/beam) stops the CLEAN after call
4, with the model that the next call would have read from disk at -24.2 Jy, where the factor of 1000 (257 Jy/beam)
stopped it after call 5, at 358.7 Jy. In the 7 CLEANs of the same test that converged no start peak exceeded the first one
and the last residual was at most 0.005 of it. Replayed on 2582 CLEANs of 197 CASA logs (test runs and runs on real
data), the test fired only on 4 runaways of another self-calibration tool, which tclean had stopped
itself (stop code 5; residual 971 to 6730 Jy/beam on dirty peaks of 0.061 to 0.076 Jy/beam); in the others no start
peak and no last residual exceeded the reference.

The model flux of a minor-cycle summary is the minor cycle's own figure: in mtmfs it is not the model tclean writes
to disk (for example, 5.11 Jy at the end of call 5, 358.7 Jy when call 6 read the model back), so the
watch sums the model images when it stops a runaway (``model_flux_on_disk_jy`` in the diagnosis). The flux of the Taylor term 1 (``Total flux by Taylor coefficient``, mtmfs) is read and recorded, and a
value that is not finite stops the CLEAN; a finite one has no bound of its own (the corpus has no figure for it):
a runaway of term 1 is stopped when it reaches the residual of term 0. In the example, both ran away together: the
term-0 residual after each call grew 11.5 to 20.9 times per call from call 2 on, while the ratio of the term-1 to
the term-0 model flux went from -0.06 to +0.66 (calls 1 to 3) to -1.4 (call 4) and -21 to -34 (calls 5 to 7); in
another simulation that ran away it was -182 at call 4, after which the factor of 10 stops it.

A restored image (the images of the self-cal loop and the final image) is judged by the image test of
:mod:`ajisai.core` with ``IMAGE_RUNAWAY_FACTOR`` (1000 times the dirty image's peak) and
``IMAGE_RUNAWAY_RMS_FACTOR`` (an rms of 1e6 times the dirty image's): self-calibration can raise an image's peak
over the dirty image's by the coherence it restores, which a residual of the same data does not have.

The thresholds lie in the gap between healthy and pathological CLEANs measured on a corpus of 583 CLEAN calls:
none of the 498 CLEANs that reached their threshold had 6 alternating model steps; CLEANs that recovered or
progressed slowly alternated with steps of at most 0.057 of the model, every pathological one with 0.24 or more
(up to 1.29). ``swing`` = 0.12 is the geometric middle of the gap (a margin of 2 on both sides). A residual-trend
test is not used: a CLEAN that diverged (residual 2.2-2.5x its minimum at the moment of the test) and one that
recovered to its threshold (2.3x) were not separable at that moment, and tclean itself stops a divergence that
continues (stopcodes 5, 6).

Pure Python: no CASA.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence

#: A number as CASA prints it, including the values that are not finite ("inf", "-inf", "nan", "-nan"): a summary
#: with such a value is the record of a CLEAN that ran away and must reach :func:`residual_runaway`.
_NUM = r"[-+]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[iI][nN][fF](?:[iI][nN][iI][tT][yY])?|[nN][aA][nN])"
_MINOR = re.compile(r"SDAlgorithmBase::deconvolve\s+\[(?P<name>[^\]]+)\]\s+iters=(?P<i0>\d+)->(?P<i1>\d+).*?"
                    r"model=(?P<m0>" + _NUM + r")->(?P<m1>" + _NUM + r").*?"
                    r"peakres=(?P<p0>" + _NUM + r")->(?P<p1>" + _NUM + r")")
#: The Taylor-term fluxes of the model that mtmfs logs at the end of every minor cycle, before the summary
#: (``MultiTermMatrixCleaner::mtclean() Total flux by Taylor coefficient :  [0]: a  [1]: b``). The line carries no
#: image name.
_TAYLOR = re.compile(r"Total flux by Taylor coefficient\s*:\s*(?P<terms>(?:\[\d+\]\s*:\s*" + _NUM + r"\s*)+)")
_TAYLOR_TERM = re.compile(r"\[(?P<k>\d+)\]\s*:\s*(?P<v>" + _NUM + r")")
#: The peak residual tclean logs after every major cycle (``SynthesisDeconvolver::initMinorCycle``). The line carries
#: no image name.
_PEAK = re.compile(r"Absolute Peak residual within mask\s*:\s*(?P<p>" + _NUM + r")\s*,\s*over full image")


def noise_floor(sigma_jy: float, n_beams: float, false_rate: float = 0.01) -> float:
    """The level that ``|noise|`` rarely exceeds in a mask of ``n_beams`` independent beams.

    Pure Gaussian noise of rms ``sigma_jy`` exceeds it somewhere in the mask with a probability of at most
    ``false_rate`` (two-sided, Bonferroni): ``sigma * Phi^-1(1 - false_rate / (2 N))``. N = 1e4 beams
    gives 4.9 sigma, 100 beams 3.9 sigma.

    Args:
        sigma_jy: image rms (Jy/beam).
        n_beams: number of independent beams in the mask (values below 1 count as 1).
        false_rate: upper bound of the probability that pure noise exceeds the floor anywhere in the mask.

    Returns:
        The noise floor in Jy/beam.
    """
    from statistics import NormalDist
    n = max(float(n_beams), 1.0)
    return float(sigma_jy) * NormalDist().inv_cdf(1.0 - float(false_rate) / (2.0 * n))


def minor_cycles(lines: Sequence[str], imagename: str) -> List[Dict[str, float]]:
    """Parse the per-minor-cycle summaries of one image from CASA log lines.

    Args:
        lines: CASA log lines (any lines; only ``SDAlgorithmBase::deconvolve`` summaries are read).
        imagename: the image name as tclean logs it (a trailing "/" is ignored).

    Returns:
        list of dict: one dict per minor cycle, in log order, with ``iters`` (the iteration counter after the cycle),
        ``iters_done`` (``after - before``: their sum is the call's total whether CASA counts per cycle or
        cumulatively), ``model_before``/``model_after`` (total model flux, Jy, as the minor cycle reports it: in
        mtmfs the minor cycle's own figure, which can differ from the model written to disk) and
        ``peak_before``/``peak_after`` (peak residual, Jy/beam). When mtmfs logged the Taylor-term fluxes of the
        model just before the summary, ``taylor_flux_jy`` holds them (term 0 first).
    """
    key = str(imagename).rstrip("/")
    out: List[Dict[str, Any]] = []
    taylor: Optional[List[float]] = None
    for ln in lines:
        t = _TAYLOR.search(ln)
        if t:
            terms = sorted((int(x.group("k")), float(x.group("v"))) for x in _TAYLOR_TERM.finditer(t.group("terms")))
            taylor = [v for _k, v in terms]
            continue
        m = _MINOR.search(ln)
        if m and m.group("name").strip().rstrip("/") == key:
            cyc: Dict[str, Any] = {"iters": int(m.group("i1")), "iters_done": int(m.group("i1")) - int(m.group("i0")),
                                   "model_before": float(m.group("m0")),
                                   "model_after": float(m.group("m1")), "peak_before": float(m.group("p0")),
                                   "peak_after": float(m.group("p1"))}
            if taylor is not None:
                cyc["taylor_flux_jy"] = taylor
            out.append(cyc)
        if m:
            taylor = None                           # a Taylor line belongs to the summary that follows it
    return out


def final_peak(lines: Sequence[str], imagename: str) -> Optional[float]:
    """The peak residual within the mask after the last major cycle of a tclean call.

    tclean ends every call with a major cycle and logs the residual it leaves (``Absolute Peak residual within mask :
    p, over full image : q``) before it reports why it stopped. In a chain of calls this is the value the next call's
    first minor cycle starts from; after the last call nothing else reports it. The line has no image name: the last
    one after the last minor-cycle summary of ``imagename`` is taken, so ``lines`` must be the log of one tclean
    call that makes one image.

    Args:
        lines: the CASA log lines of one tclean call.
        imagename: the image name as tclean logs it (a trailing "/" is ignored).

    Returns:
        The peak residual (Jy/beam; it can be inf or nan), or None when the call logged no minor cycle of this
        image or no residual after it.
    """
    key = str(imagename).rstrip("/")
    seen, peak = False, None
    for ln in lines:
        m = _MINOR.search(ln)
        if m:
            if m.group("name").strip().rstrip("/") == key:
                seen, peak = True, None
            continue
        if seen:
            p = _PEAK.search(ln)
            if p:
                peak = float(p.group("p"))
    return peak


def limit_cycle(cycles: Sequence[Dict[str, float]], window: int = 6, swing: float = 0.12,
                floor_jy: float = 0.0, **_unused) -> Optional[Dict[str, Any]]:
    """Detect a limit cycle of the total model flux (``model_oscillation``).

    Only the cycles whose peak residual at the start is at least ``floor_jy`` are judged. The last ``window``
    steps of the model flux must alternate in sign and each be at least ``swing`` times the largest ``|model flux|``
    of the last ``window + 1`` values.

    Args:
        cycles: minor-cycle summaries from :func:`minor_cycles`.
        window: number of alternating steps required (at least 2).
        swing: smallest step as a fraction of the largest ``|model flux|`` in the window.
        floor_jy: noise floor (Jy/beam, :func:`noise_floor`); 0 judges every cycle.
        ``**_unused``: further keywords, ignored.

    Returns:
        None when the model flux does not oscillate; otherwise the diagnosis (``kind``, number of cycles, the
        model fluxes and peak residuals of the window, ``reason``).
    """
    if floor_jy and floor_jy > 0:
        cycles = [c for c in cycles if float(c["peak_before"]) >= floor_jy]
    n = len(cycles)
    window = max(int(window), 2)
    if n < window + 1:
        return None
    model = [float(c["model_after"]) for c in cycles]
    recent = model[-window - 1:]
    steps = [recent[i] - recent[i - 1] for i in range(1, len(recent))]
    amp = max(abs(x) for x in recent)
    if amp > 0 and all(steps[i] * steps[i - 1] < 0 for i in range(1, len(steps))) \
            and all(abs(x) >= swing * amp for x in steps):
        return {"kind": "model_oscillation", "cycles": n, "window": window, "swing": swing,
                "model_flux_jy": [round(x, 6) for x in recent],
                "start_peaks_jy": [float(c["peak_before"]) for c in cycles[-window:]],
                "end_peaks_jy": [float(c["peak_after"]) for c in cycles[-window:]],
                "reason": (f"the total model flux swung in sign at every one of the last {window} minor cycles "
                           f"({', '.join(f'{x:+.3f}' for x in recent)} Jy; each step >= {swing:.0%} of the largest "
                           "value): the minor cycle adds a component that the next major cycle takes back")}
    return None


#: tclean stop codes that mark a divergence, with their meaning.
CASA_DIVERGENCE_STOPCODES = {4: "no change in the peak residual over two major cycles",
                             5: "the peak residual rose more than 3x over the previous major cycle",
                             6: "the peak residual rose more than 3x over its minimum"}


#: A peak residual this many times the reference peak is a runaway (:func:`residual_runaway`). The reference is the
#: larger of the dirty image's peak and the CLEAN's own first start peak (when its first minor cycle starts from the
#: dirty image of the data). The residual is the data minus the model, so a CLEAN that removes flux starts no minor
#: cycle above its first one: of the 583 CLEANs of the corpus (module docstring) the largest start-of-cycle peak
#: residual was 1.00 times the first one in every CLEAN that reached its threshold, and 1.62 times in the worst one
#: that did not (a limit cycle); tclean's own divergence stops (stop codes 5 and 6) are at 3 times within one call.
#: 10 is about six times 1.62. In the runaway example it stops CLEAN after call 4.
RUNAWAY_PEAK_FACTOR = 10.0

#: A restored image whose peak is more than this many times the dirty image's peak ran away (the image test of
#: :mod:`ajisai.core`; also the bound of a residual after the last major cycle when no minor cycle of the CLEAN was
#: read). Self-calibration can raise an image's peak over the dirty image's by the coherence it restores; a factor
#: of 100 would need a coherence of 1 % (a phase-difference rms of 3 rad), which hardly leaves a peak. 1000
#: leaves another factor of 10 and is 18 orders of magnitude below the runaway example (2.6e20 Jy/beam on a
#: dirty peak of 0.257 Jy/beam).
IMAGE_RUNAWAY_FACTOR = 1000.0

#: A restored image whose rms is more than this many times the dirty image's rms ran away, like one whose rms is
#: infinite (the rms of pixels of 1e20 Jy/beam overflows; the same runaway met earlier has a finite rms). The rms of
#: a restored image is not far above the dirty image's (0.06 to 0.5 times it in the arm that converged on
#: the runaway example, where the dirty image rms includes source sidelobes).
IMAGE_RUNAWAY_RMS_FACTOR = 1.0e6


def _positive(value: Any) -> Optional[float]:
    """``abs(value)`` when it is a finite number above 0, else None (no reference)."""
    try:
        v = abs(float(value))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def runaway_reference(dirty_peak_jy: Optional[float], first_start_peak_jy: Optional[float]) -> Dict[str, Any]:
    """The reference peak of the runaway test: the larger of the dirty image's peak and the CLEAN's first start peak.

    Args:
        dirty_peak_jy: peak of the dirty image of the run (Jy/beam); None, not finite or not positive: not used.
        first_start_peak_jy: the peak residual at the start of the CLEAN's first minor cycle when that cycle starts
            from the dirty image of the data (Jy/beam); None for a CLEAN that continues another one or starts from
            a model (its first residual is not the data's peak).

    Returns:
        dict: ``ref_peak_jy`` (None when neither is known) and ``ref_from`` ("dirty_peak", "first_start_peak" or None).
    """
    dirty, first = _positive(dirty_peak_jy), _positive(first_start_peak_jy)
    if dirty is None and first is None:
        return {"ref_peak_jy": None, "ref_from": None}
    if first is not None and (dirty is None or first > dirty):
        return {"ref_peak_jy": first, "ref_from": "first_start_peak"}
    return {"ref_peak_jy": dirty, "ref_from": "dirty_peak"}


def residual_runaway(cycles: Sequence[Dict[str, Any]], dirty_peak_jy: Optional[float],
                     factor: float = RUNAWAY_PEAK_FACTOR, stopcode: Optional[int] = None,
                     final_peak_jy: Optional[float] = None,
                     first_start_peak_jy: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Detect a CLEAN whose residual has run away from the data (``residual_runaway``).

    The first minor cycle whose peak residual at the start is not finite, or larger in magnitude than ``factor``
    times the reference peak (:func:`runaway_reference`: the larger of the dirty image's peak and the CLEAN's first
    start peak), is reported, whatever stop code tclean returned. When no start peak is one, two further values are
    read: a minor-cycle summary whose model flux, end peak or Taylor-term flux is not finite (inf or nan in CASA's
    log), and the peak residual after the last major cycle (``final_peak_jy``), judged as a start peak (it is the
    one the next minor cycle would start from). With no minor cycle read (``cycles`` empty) only ``final_peak_jy``
    is judged, against ``IMAGE_RUNAWAY_FACTOR`` times the dirty image's peak (the bound of the image test: without
    the CLEAN's first start peak the coherence that self-calibration restored is not known).

    Args:
        cycles: minor-cycle summaries from :func:`minor_cycles` (all calls of one CLEAN, in order).
        dirty_peak_jy: peak of the dirty image of the same data and weighting (Jy/beam); None, not finite or not
            positive: not used.
        factor: the runaway factor (``RUNAWAY_PEAK_FACTOR``).
        stopcode: tclean's stop code of the last call (recorded only).
        final_peak_jy: the peak residual after the last major cycle (:func:`final_peak`, or the residual image);
            None: not read.
        first_start_peak_jy: the CLEAN's first start peak when its first minor cycle starts from the dirty image
            of the data; None: not used (a CLEAN that continues another one, or starts from a model).

    Returns:
        None, or the diagnosis (``kind`` "residual_runaway", the cycle, its peak residual, the reference, ``reason``;
        ``where`` is "summary_not_finite" or "after_last_major_cycle" for the two further values;
        ``minor_cycle_model_flux_jy`` is the model flux the last summary reports, the minor cycle's own figure).
    """
    code = None if stopcode is None else int(stopcode)
    ref = runaway_reference(dirty_peak_jy, first_start_peak_jy)
    ref_peak = ref["ref_peak_jy"]
    if not cycles:
        dirty = _positive(dirty_peak_jy)
        if final_peak_jy is None:
            return None
        fp = float(final_peak_jy)
        if math.isfinite(fp) and (dirty is None or abs(fp) <= IMAGE_RUNAWAY_FACTOR * dirty):
            return None
        than = (f"more than {IMAGE_RUNAWAY_FACTOR:g}x the peak of the dirty image ({dirty:.3g} Jy/beam; no minor "
                "cycle was read, so the bound of the image test)" if dirty is not None and math.isfinite(fp)
                else "not a finite number")
        return {"kind": "residual_runaway", "cycles": 0, "cycle": 0, "start_peak_jy": fp, "where":
                "after_last_major_cycle", "final_peak_jy": fp, "dirty_peak_jy": dirty, "first_start_peak_jy": None,
                "ref_peak_jy": dirty, "ref_from": "dirty_peak" if dirty is not None else None,
                "factor": IMAGE_RUNAWAY_FACTOR, "last_start_peak_jy": None, "minor_cycle_model_flux_jy": None,
                "stopcode": code,
                "reason": (f"the peak residual after the last major cycle was {fp:.3g} Jy/beam, {than}: the CLEAN "
                           f"has run away from the data (no minor-cycle summary was read; tclean's stop code {code})")}

    def fine(value: float) -> bool:
        return math.isfinite(value) and (ref_peak is None or abs(value) <= factor * ref_peak)

    model = float(cycles[-1]["model_after"])
    than = (f"more than {factor:g}x the reference peak ({ref_peak:.3g} Jy/beam, "
            + ("the dirty image's peak" if ref["ref_from"] == "dirty_peak" else "the CLEAN's first start peak")
            + ")" if ref_peak is not None else "not a finite number")

    def diagnosis(cycle: int, peak: float, what: str, **more) -> Dict[str, Any]:
        return {"kind": "residual_runaway", "cycles": len(cycles), "cycle": cycle, "start_peak_jy": peak,
                "dirty_peak_jy": _positive(dirty_peak_jy), "first_start_peak_jy": _positive(first_start_peak_jy),
                **ref, "factor": float(factor),
                "last_start_peak_jy": float(cycles[-1]["peak_before"]), "minor_cycle_model_flux_jy": model,
                "stopcode": code, **more,
                "reason": (f"{what}: the CLEAN has run away from the data (the minor cycle's total model flux at the "
                           f"end of major cycle {len(cycles)} is {model:.3g} Jy; tclean's stop code {code})")}

    for i, c in enumerate(cycles):
        peak = float(c["peak_before"])
        if not fine(peak):
            return diagnosis(i + 1, peak, f"the peak residual at the start of major cycle {i + 1} was {peak:.3g} "
                                          f"Jy/beam, {than}")
    for i, c in enumerate(cycles):
        bad = {k: float(c[k]) for k in ("model_before", "model_after", "peak_after")
               if k in c and not math.isfinite(float(c[k]))}
        bad.update({f"taylor_flux_jy[{t}]": float(v) for t, v in enumerate(c.get("taylor_flux_jy") or [])
                    if not math.isfinite(float(v))})
        if bad:
            return diagnosis(i + 1, float(c["peak_before"]),
                             f"the minor-cycle summary of major cycle {i + 1} has values that are not finite ("
                             + ", ".join(f"{k} = {v}" for k, v in bad.items()) + ")",
                             where="summary_not_finite", not_finite=sorted(bad))
    if final_peak_jy is not None and not fine(float(final_peak_jy)):
        peak = float(final_peak_jy)
        return diagnosis(len(cycles), peak, f"the peak residual after major cycle {len(cycles)} (the last) was "
                                            f"{peak:.3g} Jy/beam, {than}",
                         where="after_last_major_cycle", final_peak_jy=peak)
    return None


def casa_stop_pathology(stopcode: Optional[int], cycles: Sequence[Dict[str, float]],
                        floor_jy: float = 0.0) -> Optional[Dict[str, Any]]:
    """Report tclean's own divergence stop (stopcodes 4, 5, 6) as a pathology.

    A stop is not a pathology when the lowest peak residual at the start of a minor cycle was below ``floor_jy``:
    tclean then stopped on noise peaks and the CLEAN is done.

    Args:
        stopcode: tclean's stop code (None when unknown).
        cycles: minor-cycle summaries from :func:`minor_cycles`.
        floor_jy: noise floor (Jy/beam, :func:`noise_floor`); 0 disables the noise test.

    Returns:
        None when the stop code is None or not a divergence stop, when ``cycles`` is empty, or when the lowest
        start peak is below ``floor_jy``; otherwise the diagnosis (``kind`` "casa_divergence", stop code, residuals,
        ``reason``).
    """
    if stopcode is None or int(stopcode) not in CASA_DIVERGENCE_STOPCODES or not cycles:
        return None
    lowest = min(float(c["peak_before"]) for c in cycles)
    if floor_jy and lowest < floor_jy:
        return None
    return {"kind": "casa_divergence", "stopcode": int(stopcode), "cycles": len(cycles),
            "lowest_start_peak_jy": lowest, "last_start_peak_jy": float(cycles[-1]["peak_before"]),
            "reason": (f"tclean stopped with stopcode {int(stopcode)} ({CASA_DIVERGENCE_STOPCODES[int(stopcode)]}) "
                       f"after {len(cycles)} major cycles, the residual never reaching the noise level (lowest "
                       f"{lowest * 1e3:.3g} mJy, above the floor {floor_jy * 1e3:.3g} mJy)")}
