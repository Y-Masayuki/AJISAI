"""Noise-scale uncertainty and edge cases in calibration records, image RMS and final data copying."""
from __future__ import annotations

import errno
import math

import numpy as np
import pytest

from ajisai import AJISAI, AJISAIConfig
from ajisai import core
from ajisai import solint as so
from tests import solint_sim as sim


# Chain-block noise-scale uncertainty

def _chains(rng, n_chains, n_int, snr=None):
    """Ratios of overlapping pairs of white noise (s = 1), as noise_scale forms them, one chain per row."""
    vals, ids = [], []
    for c in range(n_chains):
        z = rng.standard_normal(n_int) + 1j * rng.standard_normal(n_int)
        if snr is not None:
            z = z + snr                      # a strong common signal fixes the projection axis
        z = z / math.sqrt(2.0)
        par = np.real((z[1:] - z[:-1]) * np.exp(-1j * np.angle(z[1:] + z[:-1])))
        vals.append(par ** 2)                # the ratio up to a constant factor (P = 1)
        ids.append(np.full(n_int - 1, c))
    return np.concatenate(vals), np.concatenate(ids)


@pytest.mark.parametrize("snr", [None, 30.0])
def test_chain_block_sigma_matches_the_scatter_of_the_mean(snr):
    rng = np.random.default_rng(3)
    means, sig_new, sig_iid = [], [], []
    for _ in range(300):
        v, ch = _chains(rng, 30, 20, snr)
        means.append(v.mean())
        s, C = so.chain_block_sigma(v, ch)
        assert C == 30
        sig_new.append(s)
        sig_iid.append(v.mean() * math.sqrt(2.0 / v.size))
    true = float(np.std(means, ddof=1))
    assert np.mean(sig_new) == pytest.approx(true, rel=0.15)
    if snr is not None:                       # high SNR: the iid formula is about 0.82 of the truth
        assert np.mean(sig_iid) / true == pytest.approx(math.sqrt(2.0 / 3.0), rel=0.12)


def test_chain_block_sigma_needs_two_chains():
    assert so.chain_block_sigma(np.array([1.0, 2.0]), np.array([0, 0])) == (None, 1)
    assert so.chain_block_sigma(np.zeros(0), np.zeros(0)) == (None, 0)


def test_noise_scale_records_both_sigmas():
    vs, _ = sim.simulate(n_ant=8, n_scans=3, n_int=12, r=2.0, s=1.3, tau0=400.0, seed=4)
    rec = so.noise_scale(vs, so.geometry(vs))[0]
    assert rec["sigma_method"] == "chain blocks" and rec["n_chains"] > 1
    assert rec["sigma_iid"] == pytest.approx(rec["s"] * math.sqrt(2.0 / rec["n_pairs"]))
    assert rec["sigma"] > 0 and rec["sigma"] != rec["sigma_iid"]


# Zero held-out coherence

def test_zero_coherence_is_nan_not_a_math_error():
    sums = [{"N": 0j, "D": 4.0, "Na": np.zeros(3, complex), "Da": np.ones(3)}]
    assert math.isnan(so._coherence(sums))
    assert math.isnan(so._coherence(sums, drop=1))
    assert math.isnan(-math.log(so._coherence(sums)))        # was ValueError: math domain error
    assert so._coherence([{"N": 2 + 0j, "D": 4.0}]) == 0.5
    assert math.isnan(so._coh_drop_block(sums, [(np.zeros(2, complex), np.ones(2))], 0))


def test_rules_prefer_finite_values():
    ev = [{"index": 0, "improvement_corr": float("nan"), "V_held": float("nan")},
          {"index": 1, "improvement_corr": 0.01, "V_held": 0.20},
          {"index": 2, "improvement_corr": 0.02, "V_held": 0.10}]
    assert so.rule_a(ev) == 2
    assert so.rule_b(ev, [0, 1, 2]) == 1
    nan_only = [{"index": 0, "improvement_corr": float("nan"), "V_held": float("nan")}]
    assert so.rule_a(nan_only) == 0                           # the stage then stops on the unusable sigma
    acc = so.acceptance(2, float("nan"), float("nan"))
    assert not acc["accept"] and acc["sigma_unusable"]


# Aperture uncertainty fallback

def _psf(n, b):
    yy, xx = np.mgrid[0:n, 0:n]
    return np.exp(-4.0 * math.log(2.0) * ((xx - n // 2) ** 2 + (yy - n // 2) ** 2) / b ** 2)


def test_sigma_f_fallback_is_recorded():
    n, b = 40, 3.0
    rng = np.random.default_rng(1)
    resid = rng.standard_normal((n, n)) * 1e-3
    model = np.zeros((n, n))
    psf = _psf(n, b)
    yy, xx = np.mgrid[0:n, 0:n]
    small = (xx - 20) ** 2 + (yy - 20) ** 2 <= 36
    t = core.aperture_flux_terms(model.T, resid.T, psf.T, small.T, 1.0, b, b)
    assert t["sigma_f_fallback"] is None
    almost_all = np.ones((n, n), bool)
    almost_all[0, :5] = False                               # 5 pixels outside the aperture: below 10
    t2 = core.aperture_flux_terms(model.T, resid.T, psf.T, almost_all.T, 1.0, b, b)
    assert t2["sigma_f_method"] == "beam_formula"
    assert t2["sigma_f_fallback"] == "whole_image_std"
    assert t2["residual_rms_jy"] == pytest.approx(float(np.nanstd(resid)))
    given = core.aperture_flux_terms(model.T, resid.T, psf.T, almost_all.T, 1.0, b, b, sigma_jy=1e-3)
    assert given["sigma_f_fallback"] is None


# Final-copy I/O failures

def _aj(tmp_path):
    aj = object.__new__(AJISAI)
    aj.cfg = AJISAIConfig(vis="x.ms")
    aj.workdir = tmp_path
    src = tmp_path / "stage.fits"
    src.write_bytes(b"x")
    aj.final_fits, aj.best_fits, aj.final_image, aj.best_image = str(src), None, None, None
    return aj


def test_final_copy_stops_on_a_full_disk(tmp_path, monkeypatch):
    aj = _aj(tmp_path)

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(core.shutil, "copy2", full)
    with pytest.raises(OSError):
        aj._copy_final()


def test_final_copy_other_failure_is_a_warning(tmp_path, monkeypatch):
    aj = _aj(tmp_path)

    def other(*a, **k):
        raise RuntimeError("permission denied by a policy")
    monkeypatch.setattr(core.shutil, "copy2", other)
    with pytest.warns(UserWarning, match="Could not copy final FITS"):
        aj._copy_final()
    monkeypatch.undo()
    aj._copy_final()
    assert (tmp_path / "final.fits").read_bytes() == b"x"


# ----------------------------------------------------------------------------- Dynamic-range veto (record only)

def test_dr_veto_records_the_parts_without_changing_the_decision():
    base = so.dr_veto(2, 100.0, 99.0)
    r = so.dr_veto(2, 100.0, 99.0, peak_before=1.0, peak_after=1.0, rms_before=0.010, rms_after=0.0101,
                   heldout_z=1.7, n_antennas=9)
    assert r["veto"] is base["veto"] is True and r["reason"] == base["reason"]
    assert r["peak_change"] == pytest.approx(0.0) and r["rms_change"] == pytest.approx(0.01)
    assert r["heldout_z"] == 1.7 and r["n_antennas"] == 9
    assert base["peak_change"] is None and base["heldout_z"] is None and base["n_antennas"] is None
    nan = so.dr_veto(2, 100.0, 101.0, peak_before=0.0, peak_after=1.0, heldout_z=float("nan"))
    assert nan["peak_change"] is None and nan["heldout_z"] is None and nan["veto"] is False


# Band-split loss and expanded phase rows

def test_g2pair_loss_masks():
    from ajisai import perant as pa
    from tests.test_perant import _setup
    vs, geom, cands = _setup()
    s_rows = np.ones(vs.n_rows)
    splits = so.make_splits(vs, geom, "time")
    bases = so.reference_bases([], geom, splits, "all", 0, 4)
    gp = pa.G2Pair(vs, geom, splits, bases, s_rows, cands, 0, 4)
    a = np.zeros(vs.n_ant, np.int64)
    g1 = gp.loss(a, variant="B")
    assert gp.loss(a, variant="B", mask="g1") == g1                 # the default is the rule
    app = gp.loss(a, variant="B", mask="applied")
    assert app["thermal_full"] == g1["thermal_full"]                # full side stays G1 without full_gate
    assert app["thermal_held"] <= g1["thermal_held"] + 1e-15        # fewer terms where solutions are not applied
    with pytest.raises(ValueError):
        gp.loss(a, mask="valid")
    with pytest.raises(ValueError):
        pa.G2Pair(vs, geom, splits, bases, s_rows, cands, 0, 4, full_gate="z")
    gpa = pa.G2Pair(vs, geom, splits, bases, s_rows, cands, 0, 4, full_gate="applied")
    fa = gpa.loss(a, variant="B", mask="applied")
    assert fa["thermal_full"] <= g1["thermal_full"] + 1e-15


# ----------------------------------------------------------------------------- Expanded phase tables (pure part)

def test_expanded_phase_rows_scale_and_copy():
    spw = np.array([0, 0, 2])
    obs = np.array([0, 0, 1])
    ph = np.array([0.5, 3.0, -2.0])
    cp = np.exp(1j * ph)[None, None, :] * np.array([[[1.0]], [[2.0]]])      # two polarisations, amplitudes 1 and 2
    maps = {"global": None, "per_observation": {"0": [0, 0, 2], "1": [2, 2, 2]}}
    nu_c = {0: 220e9, 1: 240e9, 2: 230e9}
    nu_ref = {0: 230e9, 2: 230e9}
    r = core.expanded_phase_rows(spw, obs, cp, maps, nu_c, nu_ref)
    # obs 0: rows 0 and 1 (label 0) -> spws 0 and 1; obs 1: row 2 (label 2) -> spws 0, 1, 2
    assert r["src"].tolist() == [0, 0, 1, 1, 2, 2, 2]
    assert r["spw"].tolist() == [0, 1, 0, 1, 0, 1, 2]
    f = np.array([220 / 230, 240 / 230, 220 / 230, 240 / 230, 220 / 230, 240 / 230, 1.0])
    want = np.angle(np.exp(1j * ph[r["src"]] * f))
    np.testing.assert_allclose(np.angle(r["cparam"][0, 0]), want, atol=1e-12)
    np.testing.assert_allclose(np.abs(r["cparam"][1, 0]), 2.0)
    assert r["factors"]["0:1"] == pytest.approx(240 / 230)
    one = core.expanded_phase_rows(spw[:2], obs[:2], cp[:, :, :2], {"global": [0, 0]}, nu_c, nu_ref)
    assert one["spw"].tolist() == [0, 1, 0, 1]
    assert core.strip_pd("linearPDperobs") == "linearperobs" and core.strip_pd("nearestPD") == "nearest"
    assert core.GainCalConfig().phase_apply == "linearPD" and core.PHASE_APPLY_MODES == ("linearPD", "expanded")


# Record partial stage-1 solutions

def test_stage1_partial_record():
    # 6 antennas x 2 spws x 2 polarisations in one observation; row = (antenna, spw)
    ant = np.repeat(np.arange(6), 2)
    spw = np.tile([0, 1], 6)
    obs = np.zeros(12, int)
    flag = np.zeros((2, 1, 12), bool)
    flag[0, 0, 1] = True  # Antenna 0 fails in one part; the five other antennas pass.
    for a in range(1, 6):
        flag[1, 0, 2 * a + 1] = True  # antennas 1-5 fail (spw 1, pol 1), passed by 1 of 6: a weak part
    snr = np.ones((2, 1, 12))
    cp = np.exp(0.3j) * np.ones((2, 1, 12))
    names = [f"A{a}" for a in range(6)]
    rec = core.stage1_partial_record(flag, ant, obs, spw, snr, cp, names)
    by = {x["antenna"]: x for x in rec["antennas"]}
    assert rec["n_partial"] == 6 and rec["n_b8_type"] == 1
    assert by["A0"]["b8_type"] and by["A0"]["parts_passed"] == 3 and by["A0"]["parts_total"] == 4
    assert not by["A1"]["b8_type"] and by["A1"]["common_parts_failed"] == 0
    # a row written for an antenna without data (all flagged, SNR 0, gain 1) is not counted
    flag2 = np.concatenate([flag, np.ones((2, 1, 1), bool)], axis=2)
    rec2 = core.stage1_partial_record(flag2, np.r_[ant, 6], np.r_[obs, 0], np.r_[spw, 0],
                                      np.concatenate([snr, np.zeros((2, 1, 1))], axis=2),
                                      np.concatenate([cp, np.ones((2, 1, 1))], axis=2))
    assert rec2["n_antenna_observations"] == 6


# Minimum noise area in beams

def _fits(path, n, beam_pix, sigma=1e-5, source=0.0, seed=7):
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, sigma, (1, 1, n, n))
    yy, xx = np.mgrid[:n, :n]
    data[0, 0] += source * np.exp(-((xx - n // 2) ** 2 + (yy - n // 2) ** 2) / (2.0 * (n / 6.0) ** 2))
    cell = 0.01
    hdr = fits.Header()
    hdr["CDELT1"], hdr["CDELT2"] = -cell / 3600.0, cell / 3600.0
    hdr["CRPIX1"], hdr["CRPIX2"] = n // 2 + 1, n // 2 + 1
    hdr["BMAJ"] = hdr["BMIN"] = beam_pix * cell / 3600.0
    hdr["BPA"] = 0.0
    hdr["BUNIT"] = "Jy/beam"
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
    return str(path)


def test_compute_rms_counts_beams_and_keeps_the_default(tmp_path):
    big = _fits(tmp_path / "big.fits", 128, 3.0)
    d = core.compute_rms(big)
    j = d["justification"]
    assert j["fallback"] == "none" and j["min_beams"] is None
    assert j["n_beams_outside"] == pytest.approx(j["n_beams_outside"]) and j["n_beams_outside"] > 10
    assert j["rms_rel_uncertainty"] == pytest.approx(1.0 / (2.0 * math.sqrt(j["n_beams_outside"])))
    same = core.compute_rms(big, min_beams=10.0)
    assert same["rms"] == d["rms"] and not same.get("below_min_beams")
    # a field a few beams wide: 5 beams excluded leave nothing, the default falls back to the MAD of every pixel
    small = _fits(tmp_path / "small.fits", 40, 6.0, source=2e-4)
    dflt = core.compute_rms(small)
    assert dflt["justification"]["fallback"] == "mad_all"
    opt = core.compute_rms(small, min_beams=10.0)
    assert opt["below_min_beams"] and math.isnan(opt["rms"])
    assert opt["justification"]["n_beams_outside"] < 10


def test_residual_image_rms():
    rng = np.random.default_rng(2)
    res = rng.normal(0.0, 1e-5, (60, 60))
    r = core.residual_image_rms(res, beam_pix=3.0, min_beams=10.0)
    assert r["rms"] == pytest.approx(1e-5, rel=0.05) and r["n_beams"] > 10
    tiny = core.residual_image_rms(res[:8, :8], beam_pix=3.0, min_beams=10.0)
    assert math.isnan(tiny["rms"]) and "beam areas" in tiny["reason"]
    assert core.AJISAIConfig(vis="x.ms").rms_min_beams is None
