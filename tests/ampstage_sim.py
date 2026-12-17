"""
Simulated reduced visibilities for the tests of ``ajisai.ampstage`` (numpy only).

Simulated execution blocks have ``n_ant`` antennas at random positions in a disc, scans of integrations and spws.
Every row (baseline, integration, spw) of EB ``k`` has model power ``P`` and

    y = P A_k a_i a_j rho(b_ij) exp(i (phi_i - phi_j)) + noise,   Var(Re y) = Var(Im y) = s P,

which is the reduction ``y = sum w V M*``, ``P = sum w |M|^2`` of a measurement set whose weights are wrong by the
factor ``s`` (``tests/solint_sim.py``'s convention; ``SNR_i(T) = r sqrt(T)`` over all spws). The antenna amplitudes
``ln a`` are a static error (``sigma_amp``), a per-spw error (``spw_sigma``), a random walk from scan to scan
(``walk``) and bad antennas (``bad``: {antenna: factor}); ``A_k`` is the EB's scale against the model (``eb_scale``);
``rho(b) = 1 + deficit exp(-b^2 / (2 b0^2))`` is a model that lacks an extended component (the data exceed it on the
baselines shorter than about ``b0``); ``phase_rms`` adds white antenna phase noise per integration. ``remodel``
makes the summary of the same data with a stage applied and another model.

The second half of the module defines the Monte Carlo grids (:func:`frozen_grid`, :func:`pilot2_grid`),
one realisation of the whole stage (:func:`run_stage`) or of G2a
alone (:func:`run_g2a`), the resumable driver (:func:`run_grid`) and the summary (:func:`summarise`);
``python -m tests.ampstage_sim run|summary|count``.
"""
from __future__ import annotations

import json
import math
import sys
import time as _time

import numpy as np

from ajisai import ampstage as am
from ajisai import solint as so
from tests.solint_sim import reorder


def antenna_layout(n_ant, rng, radius_m=1000.0, kind="disc"):
    """Antenna positions (n_ant, 2) in m: uniform in a disc (``kind`` "disc"), or centrally condensed ("condensed":
    radial density ~ 1/r, so many short baselines between central antennas; the same random draws)."""
    u = rng.random(n_ant)
    r = radius_m * (np.sqrt(u) if kind == "disc" else u)
    th = 2 * np.pi * rng.random(n_ant)
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=1)


def simulate(*, n_ant=12, n_obs=1, n_scans=4, n_int=10, it=6.0, gap=60.0, n_spw=1, r=20.0, s=1.0,
             sigma_amp=0.0, walk=0.0, spw_sigma=0.0, eb_scale=None, deficit=0.0, b0=300.0, bad=None,
             halves=False, seed=1, radius_m=1000.0, phase_rms=0.0, steps=0.0, drift=0.0, variability=0.0,
             decor=0.0, array="disc"):
    """EBs of reduced rows; returns (VisSummary, truth).

    ``truth``: ``ln_a`` {observation: (n_scans, n_spw, n_ant)}, ``eb_scale`` (list), ``rho_b`` and ``b`` per
    baseline (index of ``np.triu_indices(n_ant, 1)``), ``pos``, ``ln_flux`` {observation: (n_scans,)} and ``y0`` (the
    noise-free ``y`` of every row, in the order of the summary).

    The optional time behaviours use a second random stream (``default_rng([seed, 1])``) to keep the other draws
    reproducible. ``steps`` sets the RMS of independent per-scan offsets of ``ln a``. ``drift`` sets the RMS end-to-end
    change of a linear per-antenna drift across the EB, sampled once per scan. ``variability`` changes the source
    flux linearly in log space across the EB, common to all baselines and kept separate from ``ln_a``. ``decor``
    sets the baseline-length decorrelation ``rho *= exp(-decor (b / radius_m)^(5/3))``. ``array`` selects the antenna
    layout (:func:`antenna_layout`).
    """
    rng = np.random.default_rng(seed)
    pos = antenna_layout(n_ant, rng, radius_m, array)
    a1, a2 = np.triu_indices(n_ant, 1)
    nbl = a1.size
    b = np.hypot(*(pos[a1] - pos[a2]).T)
    rho_b = 1.0 + deficit * np.exp(-0.5 * (b / b0) ** 2)
    if decor:
        rho_b = rho_b * np.exp(-decor * (b / radius_m) ** (5.0 / 3.0))
    rng2 = np.random.default_rng([seed, 1]) if (steps or drift or variability) else None
    p_row = r ** 2 * it * s / (n_ant - 1) / n_spw
    cols = {k: [] for k in ("time", "obs", "scan", "spw", "a1", "a2", "y", "P", "uv")}
    yh_parts, ph_parts, y0_parts = [], [], []
    truth_ln, truth_flux = {}, {}
    for k in range(n_obs):
        static = sigma_amp * rng.standard_normal(n_ant)
        per_spw = spw_sigma * rng.standard_normal((n_spw, n_ant))
        wsteps = walk * rng.standard_normal((n_scans, n_ant))
        wsteps[0] = 0.0
        lna = static[None, None, :] + per_spw[None, :, :] + np.cumsum(wsteps, axis=0)[:, None, :]
        lnf = np.zeros(n_scans)
        if rng2 is not None:
            x = (np.arange(n_scans) - 0.5 * (n_scans - 1)) / max(n_scans - 1, 1)   # -1/2 .. +1/2
            if steps:
                lna = lna + steps * rng2.standard_normal((n_scans, 1, n_ant))
            if drift:
                lna = lna + drift * x[:, None, None] * rng2.standard_normal(n_ant)[None, None, :]
            if variability:
                lnf = variability * x
        truth_flux[k] = lnf
        if bad:
            for ant, fac in bad.items():
                lna[..., int(ant)] += np.log(fac)
        truth_ln[k] = lna
        A = 1.0 if eb_scale is None else float(eb_scale[k])
        times, scans = [], []
        t = 1.0e5 * k
        for sc in range(n_scans):
            for _ in range(n_int):
                times.append(t)
                scans.append(sc + 1)
                t += it
            t += gap - it
        times = np.asarray(times)
        scans = np.asarray(scans)
        phi = phase_rms * rng.standard_normal((times.size, n_ant))
        ti = np.repeat(np.arange(times.size), n_spw * nbl)
        sp = np.tile(np.repeat(np.arange(n_spw), nbl), times.size)
        bl = np.tile(np.arange(nbl), times.size * n_spw)
        A1, A2 = a1[bl], a2[bl]
        sc_i = scans[ti] - 1
        n = ti.size
        P = np.full(n, p_row)
        gain = A * np.exp(lna[sc_i, sp, A1] + lna[sc_i, sp, A2] + lnf[sc_i])
        sig = gain * rho_b[bl] * np.exp(1j * (phi[ti, A1] - phi[ti, A2]))
        y0_parts.append(P * sig)
        if halves:
            yh = np.zeros((2, n), complex)
            for h in range(2):
                yh[h] = P / 2 * sig + np.sqrt(s * P / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            y = yh[0] + yh[1]
            yh_parts.append(yh)
            ph_parts.append(np.stack([P / 2, P / 2]))
        else:
            y = P * sig + np.sqrt(s * P) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        for key, val in (("time", times[ti]), ("obs", np.full(n, k)), ("scan", scans[ti]), ("spw", sp),
                         ("a1", A1), ("a2", A2), ("y", y), ("P", P), ("uv", b[bl])):
            cols[key].append(val)
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    vs = so.VisSummary(time=cat["time"], obs=cat["obs"], scan=cat["scan"], spw=cat["spw"], a1=cat["a1"],
                       a2=cat["a2"], y=cat["y"], P=cat["P"], antenna_names=[f"A{k:02d}" for k in range(n_ant)],
                       S=cat["y"].copy(), uvdist_m=cat["uv"],
                       y_half=np.concatenate(yh_parts, axis=1) if halves else None,
                       P_half=np.concatenate(ph_parts, axis=1) if halves else None,
                       interval=np.full(cat["time"].size, float(it)))
    order = np.lexsort((vs.time, vs.a2, vs.a1, vs.spw, vs.obs))
    truth = {"ln_a": truth_ln, "eb_scale": [1.0 if eb_scale is None else float(eb_scale[k]) for k in range(n_obs)],
             "rho_b": rho_b, "b": b, "pos": pos, "n_ant": n_ant, "ln_flux": truth_flux,
             "y0": np.concatenate(y0_parts)[order]}
    return reorder(vs, order), truth


def true_ln_a_rows(vs, truth):
    """``(ln a_1, ln a_2)`` of every row from the truth (its EB, scan, spw and antennas)."""
    l1 = np.zeros(vs.n_rows)
    l2 = np.zeros(vs.n_rows)
    for k, lna in truth["ln_a"].items():
        sel = vs.obs == k
        sc = vs.scan[sel] - 1
        sp = vs.spw[sel]
        l1[sel] = lna[sc, sp, vs.a1[sel]]
        l2[sel] = lna[sc, sp, vs.a2[sel]]
    return l1, l2


def remodel(vs, k_row=None, gain_row=None):
    """The same data with a real per-row model factor ``k`` (``M' = k M``) and a stage applied (``V' = V / gain``):
    ``y' = k y / gain``, ``P' = k^2 P`` (halves alike)."""
    k = np.ones(vs.n_rows) if k_row is None else np.asarray(k_row, float)
    g = np.ones(vs.n_rows) if gain_row is None else np.asarray(gain_row, float)
    f = k / g
    return so.VisSummary(time=vs.time, obs=vs.obs, scan=vs.scan, spw=vs.spw, a1=vs.a1, a2=vs.a2, y=vs.y * f,
                         P=vs.P * k ** 2, antenna_names=list(vs.antenna_names),
                         S=None if vs.S is None else vs.S / g, uvdist_m=vs.uvdist_m,
                         y_half=None if vs.y_half is None else vs.y_half * f[None, :],
                         P_half=None if vs.P_half is None else vs.P_half * (k ** 2)[None, :],
                         interval=vs.interval, w=vs.w, scan_bounds=vs.scan_bounds)


# ============================================================================
# Monte Carlo configuration
# The simulator calls the production algorithms and compares their output with the simulation truth.
# tests/test_ampstage_mc.py pins the grid and selected fixed-seed results.

MC_VERSION = "1"
#: seed = base + SEED_STRIDE x (index of the configuration in its grid) + realisation.
#: The preliminary and full runs use disjoint seed ranges above those of the unit tests.
PILOT_SEED_BASE = 1_100_000
FROZEN_SEED_BASE = 5_300_000
#: The reduced grid uses a separate seed range above those of the other grids.
PILOT2_SEED_BASE = 30_000_000
SEED_STRIDE = 10_000

#: Scan layouts: one 5 min scan of 15 s integrations, or ten 5 min scans of 30 s integrations.
LAYOUTS = {"1x20": dict(n_scans=1, n_int=20, it=15.0), "10x10": dict(n_scans=10, n_int=10, it=30.0)}

#: "12e" uses the uniformly filled disc of the default simulation, "12c" a centrally condensed 12 m array,
#: and "7m" a condensed 7 m array. The extended component's width is ``b0_frac`` times the array radius,
#: so it is resolved on every array.
ARRAYS = {"12e": ("disc", 1000.0), "12c": ("condensed", 300.0), "7m": ("condensed", 25.0)}

#: Defaults of a configuration (see :func:`mc_config`).
CONFIG_DEFAULTS = dict(block="", mode="stage", n_ant=12, n_obs=1, layout="1x20", n_spw=1, snr_eb=300.0,
                       sigma_true=0.0, behaviour="constant", f_miss=0.0, b0_frac=0.2, array="12e", eb_spread=0.0,
                       variability=0.0, phase_deg=0.0, decor=0.0, bad=None, spw_sigma=0.0, gate_open=0.05, R=10)


def mc_config(**kw):
    """A configuration of the Monte Carlo: ``CONFIG_DEFAULTS`` updated by ``kw``.

    ``mode`` "stage" (the whole stage, :func:`run_stage`) or "g2a" (G2a alone with the gate open, :func:`run_g2a`);
    ``snr_eb`` the predicted amplitude SNR of one antenna over the whole EB, all spws (``SNR_i(T = EB) = r sqrt(T)``,
    ``ajisai.solint.unit_snr``; per scan it is ``snr_eb / sqrt(n_scans)``); ``sigma_true`` the rms of the static
    ``ln a`` per antenna; ``behaviour`` "constant", "steps" (plus independent per-scan offsets of rms ``sigma_true``)
    or "drift" (plus a linear drift with an end-to-end rms ``sigma_true``); ``f_miss`` the flux of an extended
    component missing from the model (Gaussian in uv of width ``b0_frac`` x radius, the data exceed the model by ``f_miss`` at
    zero spacing); ``eb_spread`` EB scales 1, 1 + x, 1 - x, ... (observation 0 is the anchor at 1); ``variability``
    the source's ln flux change across the EB; ``array`` a key of :data:`ARRAYS`; ``b0_frac`` the width of the missing
    component in uv as a fraction of the array radius; ``phase_deg`` white antenna phase noise per integration; ``decor`` a
    baseline-length decorrelation; ``bad`` {antenna: factor}; ``spw_sigma`` a static per-spw ``ln a`` error (with
    ``n_spw`` > 1 the candidate "EB_per_spw" is evaluated); ``R`` the realisations.
    """
    cfg = dict(CONFIG_DEFAULTS)
    unknown = set(kw) - set(cfg)
    if unknown:
        raise ValueError(f"unknown configuration keys {sorted(unknown)}")
    cfg.update(kw)
    return cfg


def config_key(cfg):
    """A stable text key of a configuration (without ``R``)."""
    return json.dumps({k: cfg[k] for k in sorted(cfg) if k != "R"}, sort_keys=True)


def simulate_config(cfg, seed):
    """The data of one realisation of ``cfg`` (:func:`simulate`)."""
    lay = LAYOUTS[cfg["layout"]]
    T = lay["n_scans"] * lay["n_int"] * lay["it"]
    st = float(cfg["sigma_true"])
    beh = cfg["behaviour"]
    if beh not in ("constant", "steps", "drift"):
        raise ValueError(f"behaviour {beh!r}")
    n_obs = int(cfg["n_obs"])
    eb_scale = None
    if cfg["eb_spread"]:
        x = float(cfg["eb_spread"])
        eb_scale = [1.0] + [1.0 + x if k % 2 else 1.0 - x for k in range(1, n_obs)]
    return simulate(n_ant=int(cfg["n_ant"]), n_obs=n_obs, n_spw=int(cfg["n_spw"]), r=float(cfg["snr_eb"]) / math.sqrt(T),
                    sigma_amp=st, steps=st if beh == "steps" else 0.0, drift=st if beh == "drift" else 0.0,
                    deficit=float(cfg["f_miss"]), b0=float(cfg["b0_frac"]) * ARRAYS[cfg["array"]][1],
                    eb_scale=eb_scale, array=ARRAYS[cfg["array"]][0], radius_m=ARRAYS[cfg["array"]][1],
                    variability=float(cfg["variability"]), phase_rms=math.radians(float(cfg["phase_deg"])),
                    decor=float(cfg["decor"]), bad=cfg["bad"], spw_sigma=float(cfg["spw_sigma"]), seed=int(seed),
                    **lay)


def clean_summary(vs, truth):
    """The same rows without thermal noise (``y = y0``): the truth against which the held-out improvement is read."""
    return so.VisSummary(time=vs.time, obs=vs.obs, scan=vs.scan, spw=vs.spw, a1=vs.a1, a2=vs.a2,
                         y=np.asarray(truth["y0"], complex), P=vs.P, antenna_names=list(vs.antenna_names),
                         uvdist_m=vs.uvdist_m, interval=vs.interval)


def _wmean(x, w):
    tw = float(np.sum(w))
    return float(np.sum(w * x) / tw) if tw > 0 else float("nan")


def gain_metrics(vs, truth, sol, obs):
    """Recovered against true antenna amplitudes for the rows of the EBs ``obs``, as the table applies them.

    The correction of a row is :func:`ajisai.ampstage.row_amplitudes` of the solution; the true baseline error is
    ``ln a_1 + ln a_2`` of the truth minus its P-weighted mean per EB (the common factor is not an antenna error and
    is kept by the normalisation). ``rms_before`` / ``rms_after``: the P-weighted rms per antenna (the
    baseline rms / sqrt 2) of the true error before and after the correction; ``slope``: the regression of the applied
    ``ln (a_1 a_2)`` on the true error (1 = unbiased, < 1 shrunk); ``offset``: the P-weighted mean of the applied
    ``ln (a_1 a_2)`` (0 by the normalisation up to the W/P weights).
    """
    g, _ = am.row_amplitudes(vs, sol["units"], sol["amplitude"], sol["good"])
    l1, l2 = true_ln_a_rows(vs, truth)
    t = l1 + l2
    est = np.log(g)
    sel = np.isin(vs.obs, np.asarray(list(obs), dtype=np.int64))
    tc = np.zeros(vs.n_rows)
    for o in obs:
        m = vs.obs == o
        tc[m] = t[m] - _wmean(t[m], vs.P[m])
    P = np.where(sel, vs.P, 0.0)
    res = tc - est
    res = res - _wmean(res, P)
    before = math.sqrt(max(_wmean(tc ** 2, P), 0.0) / 2.0)
    after = math.sqrt(max(_wmean(res ** 2, P), 0.0) / 2.0)
    den = float(np.sum(P * tc ** 2))
    slope = float(np.sum(P * tc * est) / den) if den > 0 else None
    return {"rms_before": before, "rms_after": after, "slope": slope, "offset": _wmean(est, P), "g_row": g}


def flux_metrics(vs, g_row, obs):
    """The flux-scale change of every EB: ``dlnA = ln(sum Re(y) / g / sum Re(y))`` over its rows (all baselines,
    the data against the fixed model), and against the anchor (observation 0, or the first EB in ``obs``).

    A numpy proxy of ASEBI's paired flux network (``|dlnA| <= max(3 sigma_D, AMP_SCALE_FLOOR)``): the
    network grids the data, this sums the rows with the model power as weight; both are linear in the correction.
    """
    out = {}
    for o in sorted(set(int(x) for x in np.unique(vs.obs))):
        m = vs.obs == o
        den = float(np.sum(vs.y[m].real))
        out[o] = math.log(float(np.sum(vs.y[m].real / g_row[m])) / den) if den > 0 else float("nan")
    ref = 0 if 0 in out else min(out)
    return {"dlnA": out, "dlnA_vs_anchor": {o: v - out[ref] for o, v in out.items()},
            "max_abs_dlnA": max(abs(v) for v in out.values()),
            "max_abs_dlnA_vs_anchor": max(abs(v - out[ref]) for v in out.values())}


def remade_model_factor(vs, g_row, n_bins=8):
    """A proxy of the model remade after the stage: the P-weighted data/model ratio of the corrected data in
    ``n_bins`` uv-distance bins (quantiles) per EB, as a real factor of every row's model.

    The final CLEAN after the stage follows the corrected data; an axisymmetric, smooth source
    lets the radial profile of the ratio stand for it. Used only to drive :func:`ajisai.ampstage.closure_change`.
    """
    k = np.ones(vs.n_rows)
    uv = np.asarray(vs.uvdist_m, float)
    for o in np.unique(vs.obs):
        m = vs.obs == o
        edges = np.quantile(uv[m], np.linspace(0, 1, n_bins + 1))
        idx = np.clip(np.searchsorted(edges, uv[m], side="right") - 1, 0, n_bins - 1)
        num = np.bincount(idx, (vs.y[m].real / g_row[m]), n_bins)
        den = np.bincount(idx, vs.P[m], n_bins)
        ratio = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0)
        k[m] = ratio[idx]
    return k


def _per_eb_conditions(rec):
    out = {}
    for name, r in (rec.get("per_eb") or {}).items():
        cl = r.get("closure") or {}
        out[name] = {"sigma_a": r.get("sigma_a"), "snr_eb": r.get("snr_eb"), "E1": bool(r.get("measurable")),
                     "E3": bool(cl.get("pass")), "attempt": bool(r.get("attempt")),
                     "n_gated_snr": r.get("n_gated_snr"), "n_valid": r.get("n_valid"),
                     "n_applied": r.get("n_applied"), "n_gated_outlier": r.get("n_gated_outlier")}
    return out


def run_stage(cfg, seed):
    """One realisation of the whole stage (``ajisai.ampstage.evaluate_stage``) and the checks the numpy model has.

    Returns a JSON-able dict: the decision and reason, the chosen candidate, ``z = dE_corr / sigma`` of the chosen,
    the per-EB conditions (E1, E3, sigma_a, G1a counts), and, whenever a production solution exists (the stage was
    attempted, applied or not): :func:`gain_metrics`, :func:`flux_metrics`, G3 (:func:`ajisai.ampstage.g3_stage`),
    the closure change with the remade-model proxy (:func:`ajisai.ampstage.closure_change`,
    :func:`remade_model_factor`) and the common-mode warning of the scan candidate's solution
    (:func:`ajisai.ampstage.solution_summary`) when the EBs have several scans.
    """
    t0 = _time.time()
    vs, truth = simulate_config(cfg, seed)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    rec = am.evaluate_stage(vs, geom, s_rows=s_rows)
    out = {"seed": int(seed), "decision": rec["decision"], "reason": rec["reason"],
           "chosen": (rec.get("chosen") or {}).get("label"), "per_eb": _per_eb_conditions(rec)}
    tr = (rec.get("uv_trend") or {}).get("per_eb") or {}
    out["uv_trend"] = {"pass": bool((rec.get("uv_trend") or {}).get("pass", True)),
                       "per_eb": {k: {"pass": v["pass"], "D": v.get("D"), "dof": v.get("dof"),
                                      "threshold": v.get("threshold"), "D_raw": v.get("D_raw"),
                                      "raw_fail": bool(v.get("D_raw") is not None and v.get("threshold_raw") is not None
                                                       and v["D_raw"] > v["threshold_raw"])}
                                  for k, v in tr.items()}}
    if not out["uv_trend"]["pass"]:
        # Evaluate the same data with the baseline-length trend test disabled.
        wb = am.evaluate_stage(vs, geom, s_rows=s_rows, uv_trend=False)
        out["without_e3b"] = {"decision": wb["decision"], "chosen": (wb.get("chosen") or {}).get("label")}
    refused = ((rec.get("selection") or {}).get("refused") or {})
    out["scan_refused"] = bool("scan" in refused)
    hid = rec["_"]
    included = [int(r["observation_id"]) for r in rec["per_eb"].values() if r.get("attempt")]
    if hid.get("results") and out["chosen"] in hid["results"]:
        r = hid["results"][out["chosen"]]
        sig = r.get("sigma")
        out.update({"dE_corr": r.get("dE_corr"), "sigma": sig, "Pi_half": r.get("Pi_half"),
                    "z": (r["dE_corr"] / sig) if (r.get("dE_corr") is not None and sig and np.isfinite(sig)
                                                  and sig > 0) else None,
                    "noop": bool((rec.get("accept") or {}).get("noop"))})
    sol = hid.get("solution")
    if sol is not None:
        gm = gain_metrics(vs, truth, sol, included)
        g_row = gm.pop("g_row")
        out["gain"] = gm
        out["flux"] = flux_metrics(vs, g_row, included)
        g3 = am.g3_stage(vs, sol, s_rows)
        out["g3"] = {"exceeds": g3["exceeds"],
                     "max_abs_change": max((abs(v["relative_change"]) for v in g3["per_eb"].values()), default=None)}
        after = remodel(vs, remade_model_factor(vs, g_row), g_row)
        cc = am.closure_change(vs, after, geom=geom, obs=included)
        out["closure_after"] = {"fail": bool(any(not v.get("pass", True) for v in cc.values())),
                                "max_z": max(((v["delta"] / v["sigma"]) for v in cc.values()
                                              if v.get("sigma") and v.get("delta") is not None), default=None)}
        # the same check with the model remade from the data without the stage (g = 1): a failure here is the
        # remade-model proxy's, not the stage's
        one = np.ones(vs.n_rows)
        cc0 = am.closure_change(vs, remodel(vs, remade_model_factor(vs, one), one), geom=geom, obs=included)
        out["closure_after"]["fail_without_stage"] = bool(any(not v.get("pass", True) for v in cc0.values()))
        if any(np.unique(vs.scan[vs.obs == o]).size > 1 for o in included):
            cands = {c["label"]: c for c in am.amplitude_candidates(vs, geom, included)}
            sigma_a = {int(v["observation_id"]): v.get("sigma_a") for v in rec["per_eb"].values()}
            ssol = am.solve_amplitudes(vs, geom, cands["scan"]["cand"], "all", sigma_a, s_rows, obs=included)
            cm = [am.solution_summary(ssol, o, vs.antenna_names)["common_mode"] for o in included]
            out["common_mode_warn"] = bool(any(c["warn"] for c in cm))
    out["seconds"] = round(_time.time() - t0, 3)
    return out


def run_g2a(cfg, seed):
    """One realisation of G2a alone (``ajisai.ampstage.heldout_residual``, the EB candidate) with G1a opened by a
    sigma_a of ``cfg["gate_open"]``.

    ``expect`` is computed from the noise-free rows (:func:`clean_summary`) with the same splits:
    ``dE_raw(clean) - Pi_half (N - 1)/N + Pi_half / 2``. The normalisation removes one of N antenna parameters
    from the full-data solution's training-noise cost.
    ``pull = (dE_corr - expect) / sigma``; ``accept = dE_corr > AMP_ACCEPT_SIGMA sigma`` (:func:`acceptance`).
    """
    t0 = _time.time()
    vs, truth = simulate_config(cfg, seed)
    geom = so.geometry(vs)
    s_rows = so._s_rows(vs, so.noise_scale(vs, geom))
    splits = so.make_splits(vs, geom, "time")
    gate = {int(o): float(cfg["gate_open"]) for o in np.unique(vs.obs)}
    cand = am.eb_candidate(geom)
    r = am.heldout_residual(vs, geom, cand, "all", splits, s_rows, gate)
    c = am.heldout_residual(clean_summary(vs, truth), geom, cand, "all", splits, s_rows, gate)
    n = int(cfg["n_ant"])
    expect = c["dE_raw"] - r["Pi_half"] * (n - 1) / n + r["Pi_half"] / 2
    acc = am.acceptance(r["dE_corr"], r["sigma"])
    sig = r["sigma"]
    return {"seed": int(seed), "dE_corr": r["dE_corr"], "sigma": sig, "Pi_half": r["Pi_half"], "expect": expect,
            "z": r["dE_corr"] / sig if sig and np.isfinite(sig) and sig > 0 else None,
            "pull": (r["dE_corr"] - expect) / sig if sig and np.isfinite(sig) and sig > 0 else None,
            "accept": bool(acc["accept"]), "seconds": round(_time.time() - t0, 3)}


def run_one(cfg, seed):
    return run_g2a(cfg, seed) if cfg["mode"] == "g2a" else run_stage(cfg, seed)


# ---------------------------------------------------------------------------- the grids


def _x_to_sigma(x, snr):
    return float(x) / float(snr)


def frozen_grid():
    """Full simulation grid in fixed order. Each configuration's index determines its seeds.

    The blocks cover G2a calibration, the null case, model error, gain power and time dependence, EB scales,
    source variability, decorrelation, a bad antenna, per-spw gains and E3b rejection rates across arrays.
    """
    g = []
    ants = (7, 9, 12, 24, 40)
    for n in ants:
        for lay in ("1x20", "10x10"):
            for x in (0.0, 1.0, 2.0, 4.0):
                g.append(mc_config(block="B0", mode="g2a", n_ant=n, layout=lay, snr_eb=300.0,
                                   sigma_true=_x_to_sigma(x, 300.0), R=400 if x <= 1.0 else 100))
    for n in ants:
        for lay in ("1x20", "10x10"):
            for snr in (30.0, 100.0, 300.0, 1000.0, 3000.0):
                for n_obs in (1, 3):
                    g.append(mc_config(block="B1", n_ant=n, layout=lay, snr_eb=snr, n_obs=n_obs, R=100))
    for arr, n in (("7m", 9), ("12c", 24), ("12c", 40), ("12e", 9), ("12e", 24), ("12e", 40)):
        for lay in ("1x20", "10x10"):
            for snr in (300.0, 3000.0):
                for f in (0.01, 0.03, 0.10):
                    g.append(mc_config(block="B2", array=arr, n_ant=n, layout=lay, snr_eb=snr, f_miss=f, R=100))
    for n in ants:
        for snr in (100.0, 300.0, 1000.0, 3000.0):
            for st in (0.0025, 0.005, 0.01, 0.02, 0.05):
                for lay, beh in (("1x20", "constant"), ("10x10", "constant"), ("10x10", "steps"),
                                 ("10x10", "drift")):
                    g.append(mc_config(block="B3", n_ant=n, layout=lay, behaviour=beh, snr_eb=snr, sigma_true=st,
                                       R=40))
    for n in (9, 40):
        for lay in ("1x20", "10x10"):
            for snr in (300.0, 3000.0):
                for st in (0.0, 0.01):
                    g.append(mc_config(block="B4", n_ant=n, n_obs=3, layout=lay, snr_eb=snr, sigma_true=st,
                                       eb_spread=0.005, R=100))
    for n in (9, 40):
        for snr in (300.0, 3000.0):
            for st in (0.005, 0.02):
                for f in (0.03, 0.10):
                    g.append(mc_config(block="B5", n_ant=n, layout="10x10", snr_eb=snr, sigma_true=st, f_miss=f,
                                       R=100))
    for n in (9, 40):
        for snr in (300.0, 3000.0):
            for st in (0.0, 0.01):
                g.append(mc_config(block="B6", n_ant=n, layout="10x10", snr_eb=snr, sigma_true=st,
                                   variability=0.05, R=100))
    for arr, n in (("7m", 9), ("12c", 40), ("12e", 9), ("12e", 40)):
        for snr in (300.0, 3000.0):
            for st in (0.0, 0.01):
                g.append(mc_config(block="B7", array=arr, n_ant=n, layout="1x20", snr_eb=snr, sigma_true=st,
                                   decor=0.03, R=100))
                g.append(mc_config(block="B7", array=arr, n_ant=n, layout="1x20", snr_eb=snr, sigma_true=st,
                                   phase_deg=20.0, R=100))
    for n in (9, 40):
        for snr in (300.0, 3000.0):
            g.append(mc_config(block="B8", n_ant=n, layout="1x20", snr_eb=snr, sigma_true=0.005, bad={0: 1.10},
                               R=100))
    for n in (12, 40):
        for snr in (300.0, 3000.0):
            for st, ss in ((0.0, 0.0), (0.01, 0.0), (0.005, 0.01)):
                g.append(mc_config(block="B9", n_ant=n, layout="1x20", n_spw=4, snr_eb=snr, sigma_true=st,
                                   spw_sigma=ss, R=50))
    for arr, n in (("7m", 7), ("7m", 12), ("12c", 12), ("12c", 40), ("12e", 12), ("12e", 40)):
        for lay in ("1x20", "10x10"):
            for snr in (300.0, 3000.0):
                for st in (0.0, 0.01, 0.02):
                    g.append(mc_config(block="B10", array=arr, n_ant=n, layout=lay, snr_eb=snr, sigma_true=st,
                                       R=100))
    return g


def pilot2_grid():
    """Reduced simulation grid with its own seeds (:data:`PILOT2_SEED_BASE`)."""
    g = []
    for c in frozen_grid():
        b = c["block"]
        if b == "B0":
            continue
        if b == "B1":
            if c["snr_eb"] in (100.0, 1000.0):
                continue
            g.append(dict(c, R=10))
        elif b == "B3":
            if c["n_ant"] in (7, 24) or c["snr_eb"] in (100.0, 1000.0):
                continue
            g.append(dict(c, R=5))
        elif b == "B10":
            g.append(dict(c, R=20))
        else:
            g.append(dict(c, R=10))
    return g


#: Available grids and their seed bases.
GRIDS = {"frozen": (frozen_grid, FROZEN_SEED_BASE), "pilot2": (pilot2_grid, PILOT2_SEED_BASE)}


# ---------------------------------------------------------------------------- driver and summary


def run_grid(name, out_path, blocks=None, max_seconds=None, max_mem_gb=None):
    """Run the realisations of grid ``name`` not yet in ``out_path`` (JSON lines; resumable), block by block.

    Each line: ``grid``, ``index`` (of the configuration), ``key``, ``block``, ``seed`` and the result of
    :func:`run_one`. Stops before starting a realisation once ``max_seconds`` have passed. Returns the number run.
    """
    make, base = GRIDS[name]
    grid = make()
    done = set()
    try:
        with open(out_path) as fh:
            for line in fh:
                d = json.loads(line)
                done.add((d["index"], d["seed"]))
    except FileNotFoundError:
        pass
    t0 = _time.time()
    n = 0
    with open(out_path, "a") as fh:
        for i, cfg in enumerate(grid):
            if blocks and cfg["block"] not in blocks:
                continue
            for j in range(int(cfg["R"])):
                seed = base + SEED_STRIDE * i + j
                if (i, seed) in done:
                    continue
                if max_seconds is not None and _time.time() - t0 > max_seconds:
                    return n
                res = run_one(cfg, seed)
                res.update({"grid": name, "mc_version": MC_VERSION, "index": i, "block": cfg["block"],
                            "key": config_key(cfg)})
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                n += 1
    return n


def _rate(k, n):
    return {"k": int(k), "n": int(n), "rate": (k / n) if n else None}


def summarise(path):
    """Rates and means per configuration from a simulation results file."""
    by = {}
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            by.setdefault((d["index"], d["key"]), []).append(d)
    out = []
    for (i, key), rows in sorted(by.items()):
        cfg = json.loads(key)
        s = {"index": i, "block": cfg["block"], "cfg": cfg, "n": len(rows),
             "seconds_mean": float(np.mean([r["seconds"] for r in rows]))}
        if cfg["mode"] == "g2a":
            pull = np.array([r["pull"] for r in rows if r["pull"] is not None])
            s.update({"accept": _rate(sum(r["accept"] for r in rows), len(rows)),
                      "pull_mean": float(np.mean(pull)) if pull.size else None,
                      "pull_sd": float(np.std(pull, ddof=1)) if pull.size > 1 else None,
                      "expect_mean": float(np.mean([r["expect"] for r in rows]))})
        else:
            dec = [r["decision"] for r in rows]
            app = [r for r in rows if r["decision"] == "apply"]
            sol = [r for r in rows if "gain" in r]
            snr = float(cfg["snr_eb"])
            lim = max(float(cfg["sigma_true"]) / 2.0, 1.5 / snr)
            s.update({
                "apply": _rate(dec.count("apply"), len(rows)), "reject": _rate(dec.count("reject"), len(rows)),
                "not_attempted": _rate(dec.count("not_attempted"), len(rows)),
                "E1_pass": _rate(sum(v["E1"] for r in rows for v in r["per_eb"].values()),
                                 sum(len(r["per_eb"]) for r in rows)),
                "E3_pass": _rate(sum(v["E3"] for r in rows for v in r["per_eb"].values()),
                                 sum(len(r["per_eb"]) for r in rows)),
                "chosen_scan": _rate(sum(r.get("chosen") == "scan" for r in app), len(app)),
                "G1a_gated_frac": (float(np.mean([v["n_gated_snr"] / v["n_valid"] for r in sol
                                                  for v in r["per_eb"].values()
                                                  if v.get("n_valid")])) if sol else None),
                "resid_ok_applied": _rate(sum(r["gain"]["rms_after"] <= lim for r in app), len(app)),
                "worse_applied": _rate(sum(r["gain"]["rms_after"] > r["gain"]["rms_before"] for r in app), len(app)),
                "rms_before_mean": float(np.mean([r["gain"]["rms_before"] for r in sol])) if sol else None,
                "rms_after_mean_applied": float(np.mean([r["gain"]["rms_after"] for r in app])) if app else None,
                "slope_median_applied": (float(np.median([r["gain"]["slope"] for r in app
                                                          if r["gain"]["slope"] is not None])) if app else None),
                "dlnA_max_applied": max((r["flux"]["max_abs_dlnA"] for r in app), default=None),
                "dlnA_mean_applied": (float(np.mean([r["flux"]["max_abs_dlnA"] for r in app])) if app else None),
                "dlnA_vs_anchor_ok_applied": _rate(sum(r["flux"]["max_abs_dlnA_vs_anchor"] <= am.AMP_SCALE_FLOOR
                                                       for r in app), len(app)),
                "flux_floor_exceeds_applied": _rate(sum(r["flux"]["max_abs_dlnA"] > am.AMP_SCALE_FLOOR
                                                        for r in app), len(app)),
                "g3_exceeds_applied": _rate(sum(r["g3"]["exceeds"] for r in app), len(app)),
                "g3_max_change_applied": max((r["g3"]["max_abs_change"] or 0.0 for r in app), default=None),
                "closure_fail_applied": _rate(sum(r["closure_after"]["fail"] for r in app), len(app)),
                "common_mode_warn": _rate(sum(bool(r.get("common_mode_warn")) for r in sol),
                                          sum("common_mode_warn" in r for r in sol)),
                "z_median": (float(np.median([r["z"] for r in rows if r.get("z") is not None]))
                             if any(r.get("z") is not None for r in rows) else None)})
        out.append(s)
    return out


def main(argv=None):
    """``python -m tests.ampstage_sim run GRID OUT.jsonl [--blocks ID,ID] [--max-seconds S]`` |
    ``summary OUT.jsonl SUMMARY.json`` | ``count GRID``."""
    a = list(sys.argv[1:] if argv is None else argv)
    if a[0] == "run":
        blocks = None
        max_s = None
        if "--blocks" in a:
            blocks = a[a.index("--blocks") + 1].split(",")
        if "--max-seconds" in a:
            max_s = float(a[a.index("--max-seconds") + 1])
        n = run_grid(a[1], a[2], blocks, max_s)
        print(f"ran {n} realisations")
    elif a[0] == "summary":
        s = summarise(a[1])
        with open(a[2], "w") as fh:
            json.dump(s, fh, indent=1)
        print(f"{len(s)} configurations")
    elif a[0] == "count":
        g = GRIDS[a[1]][0]()
        per = {}
        for c in g:
            per.setdefault(c["block"], [0, 0])
            per[c["block"]][0] += 1
            per[c["block"]][1] += int(c["R"])
        for b, (nc, nr) in sorted(per.items()):
            print(f"{b}: {nc} configurations, {nr} realisations")
        print(f"total {len(g)} configurations, {sum(int(c['R']) for c in g)} realisations")


if __name__ == "__main__":
    main()
