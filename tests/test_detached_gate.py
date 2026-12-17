"""The detached-component tests of a stage's growth: local Stokes I significance and split data."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ajisai import stage_growth as g

CELL = math.radians(0.02 / 3600.0)
BMAJ = BMIN = math.radians(0.1 / 3600.0)
BEAM = (BMAJ, BMIN, 0.0, CELL)


def _field(seed, n=160):
    rng = np.random.default_rng(seed)
    return g.smooth_to_beam(rng.normal(size=(n, n)), *BEAM, 1)


def _blob(n, y, x, sigma_pix=4.0):
    yy, xx = np.mgrid[:n, :n]
    return np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * sigma_pix ** 2))


def _setup(amp_full, amp_halves, seed=1):
    n = 160
    mask = np.zeros((n, n), bool)
    mask[70:90, 70:90] = True
    noise = _field(seed, n)
    sig = g.robust_rms(noise)
    blob = _blob(n, 80, 130)
    res = noise + amp_full * sig * blob
    halves = [_field(seed + 10 + i, n) * math.sqrt(2) + a * sig * blob for i, a in enumerate(amp_halves)]
    part = blob > 0.3
    return res, mask, part, halves


def test_isolated_component_with_consistent_halves_is_added():
    res, mask, part, halves = _setup(12.0, (12.0, 12.0))
    gate = g.DetachedGate(res, mask, BEAM, halves=lambda: tuple(halves))
    row = gate.judge(part, 1, res)
    assert row["z_loc"] >= g.DETACHED_Z_LOC_MIN
    assert row["accepted"], row["reason"]


def test_weak_component_fails_the_local_test_without_imaging_the_halves():
    res, mask, part, halves = _setup(2.0, (2.0, 2.0))
    called = []
    gate = g.DetachedGate(res, mask, BEAM, halves=lambda: called.append(1) or tuple(halves))
    row = gate.judge(part, 1, res)
    assert not row["accepted"] and row["reason"].startswith("local significance")
    assert not called


def test_component_in_one_half_only_is_not_added():
    res, mask, part, halves = _setup(12.0, (24.0, 0.0))
    row = g.DetachedGate(res, mask, BEAM, halves=lambda: tuple(halves)).judge(part, 1, res)
    assert not row["accepted"] and row["reason"].startswith("split data")


def test_untestable_split_is_not_added():
    res, mask, part, _ = _setup(12.0, (12.0, 12.0))
    row = g.DetachedGate(res, mask, BEAM, halves=None).judge(part, 1, res)
    assert not row["accepted"] and row["reason"].startswith("split data not tested")


def test_symmetric_error_pattern_round_a_bright_source_is_not_added():
    # positive and negative lobes of equal size at the same radius: sigma_loc counts the negative ones
    n = 160
    mask = np.zeros((n, n), bool)
    mask[70:90, 70:90] = True
    res = 0.2 * _field(3, n)
    for k in range(8):
        a = 2 * math.pi * k / 8
        res += (1.0 if k % 2 == 0 else -1.0) * _blob(n, 80 + 45 * math.sin(a), 80 + 45 * math.cos(a), 6.0)
    part = (_blob(n, 80, 125, 6.0) > 0.3)
    row = g.DetachedGate(res, mask, BEAM, halves=lambda: (res, res)).judge(part, 1, res)
    assert not row["accepted"] and row["z_loc"] < g.DETACHED_Z_LOC_MIN


def test_candidate_growth_gates_only_the_detached_parts():
    res, mask, part, _ = _setup(12.0, (12.0, 12.0))
    attached = np.zeros_like(mask)
    attached[75:85, 90:96] = True
    res = res + 10 * g.robust_rms(res) * attached
    cand = attached | part
    seen = []

    def reject(p, f, sm):
        seen.append(int(p.sum()))
        return {"accepted": False, "reason": "test"}
    out, rec = g.candidate_growth(res, mask, cand, *BEAM, origins={"search": cand}, detached_gate=reject)
    assert out[attached].all() and not out[part].any()
    assert seen == [int((part & ~mask).sum())]
    rows = {bool(r.get("detached_rejected")): r for r in rec["parts"]}
    assert rows[True]["detached_gate"]["reason"] == "test"


@pytest.mark.parametrize("starts, want", [
    ({(0, 1): 0.0, (0, 2): 5.0, (1, 1): 10.0, (2, 3): 20.0, (3, 1): 30.0},
     [{"observation": "0,2"}, {"observation": "1,3"}]),
    ({(0, 4): 3.0, (0, 1): 0.0, (0, 9): 9.0}, [{"scan": "1,4"}, {"scan": "9"}]),
])
def test_split_selections(starts, want):
    assert g.split_selections(starts) == want


HH_STARTS = {(0, 7): 0.0, (1, 8): 10.0, (1, 10): 12.0, (2, 11): 20.0, (3, 12): 30.0, (3, 14): 32.0}
HH_ARRAYS = {0: ((12.0,), 458.0), 1: ((7.0,), 43.0), 2: ((12.0,), 481.0), 3: ((7.0,), 42.0)}


def test_split_selections_keeps_every_array_in_each_half():
    # 12 m, 7 m, 12 m, 7 m in time order: alternate EBs would give one half the 12 m data only
    assert g.split_selections(HH_STARTS, HH_ARRAYS) == [{"scan": "7,12,14"}, {"scan": "8,10,11"}]


def test_split_selections_splits_the_scans_of_a_lone_configuration():
    starts = {(0, 1): 0.0, (0, 2): 1.0, (1, 5): 10.0, (1, 6): 11.0, (1, 7): 12.0}
    arrays = {0: ((12.0,), 1400.0), 1: ((12.0,), 8500.0)}
    assert g.split_selections(starts, arrays) == [{"scan": "1,5,6"}, {"scan": "2,7"}]
    with pytest.raises(ValueError):
        g.split_selections({(0, 1): 0.0, (0, 2): 1.0, (1, 1): 10.0, (1, 2): 11.0}, arrays)


def test_split_selections_needs_two_scans():
    with pytest.raises(ValueError):
        g.split_selections({(0, 1): 0.0})


def test_standalone_split_refuses_a_single_scan_configuration():
    """Both arrays must contribute to each half."""
    starts = {(0, 10): 0.0, (1, 20): 60.0}
    arrays = {0: ((7.0,), 35.0), 1: ((12.0,), 120.0)}
    with pytest.raises(ValueError, match="one scan"):
        g.split_selections(starts, arrays)


def _ring_case(n=160):
    rng = np.random.default_rng(7)
    res = rng.normal(size=(n, n))
    mask = np.zeros((n, n), bool)
    mask[70:90, 70:90] = True
    yy, xx = np.mgrid[:n, :n]
    r = np.hypot(yy - 79.5, xx - 79.5)
    return res, mask, (r >= 45) & (r <= 55)


def test_an_annulus_the_part_fills_is_widened_to_enough_smoothed_beams():
    res, mask, ring = _ring_case()
    gate = g.DetachedGate(res, mask, BEAM)
    sig, n, radii = gate.sigma_loc(res, ring, gate.away(ring, 1), 1)
    assert sig is not None and n >= g.DETACHED_ANNULUS_BEAMS_MIN * gate.area1
    assert radii[0] < 45 and radii[1] > 55
    row = gate.judge(ring, 1, res)
    assert row["annulus_radii_pix"] == radii and row["annulus_pix"] == n


def test_no_local_rms_when_the_image_cannot_hold_enough_smoothed_beams():
    res, mask, ring = _ring_case()
    gate = g.DetachedGate(res, mask, BEAM)
    row = gate.judge(ring, 9, gate.smoothed(9))
    assert row["sigma_loc"] is None and not row["accepted"]
    assert row["reason"].startswith("no local rms")



def _ridge(n, y, x0, x1, sigma_pix=4.0):
    yy, xx = np.mgrid[:n, :n]
    return np.exp(-((yy - y) ** 2 + (xx - np.clip(xx, x0, x1)) ** 2) / (2 * sigma_pix ** 2))


def _ridge_case(west_in_b, ridge_in_b):
    # an elongated component away from the mask, the full data's peak near its east end; half B carries a bump at the
    # west end (its own maximum far from the full data's) and, optionally, the ridge itself
    n = 160
    mask = np.zeros((n, n), bool)
    mask[70:90, 70:90] = True
    noise = _field(5, n)
    sig = g.robust_rms(noise)
    ridge, east, west = _ridge(n, 130, 40, 110), _blob(n, 130, 105), _blob(n, 130, 45)
    res = noise + sig * (10.0 * ridge + 4.0 * east)
    half_a = _field(20, n) * math.sqrt(2) + sig * (10.0 * ridge + 4.0 * east)
    half_b = _field(21, n) * math.sqrt(2) + sig * (10.0 * ridge * ridge_in_b + 4.0 * west * west_in_b)
    return res, mask, ridge > 0.3, (half_a, half_b)


def test_a_half_reproducing_the_peak_of_an_extended_component_passes_wherever_its_own_maximum_lies():
    res, mask, part, halves = _ridge_case(1.0, 1.0)
    gate = g.DetachedGate(res, mask, BEAM, halves=lambda: halves)
    row = gate.judge(part, 1, res)
    assert row["accepted"], row["reason"]
    pos = row["peak_yx"]
    _, own = g.DetachedGate._peak(g.smooth_to_beam(halves[1], *BEAM, 1), part)
    assert math.hypot(own[0] - pos[0], own[1] - pos[1]) > gate.fwhm1
    assert all(h["distance_pix"] <= gate.fwhm1 for h in row["halves"])


def test_a_half_without_the_full_data_peak_is_not_added_even_with_a_maximum_elsewhere():
    res, mask, part, halves = _ridge_case(3.0, 0.0)
    gate = g.DetachedGate(res, mask, BEAM, halves=lambda: halves)
    row = gate.judge(part, 1, res)
    assert not row["accepted"] and row["reason"].startswith("split data")
    half_b = row["halves"][1]          # judged near the full data's peak, not at its own (west) maximum
    assert half_b["distance_pix"] <= gate.fwhm1 and half_b["z_loc"] < 4.0


def _point_and_sidelobe():
    n = 160
    source, sidelobe, companion = (108, 90), (64, 38), (28, 117)
    mask = np.zeros((n, n), bool)
    mask[74:86, 74:86] = True
    # The halves have unequal peak amplitudes and asymmetric, different dirty beams.
    # Specify the sky response directly so the fixture is independent of the subtraction routine.
    halves, psfs = [], []
    core = _blob(n, *source, 1.7)
    lobe = _blob(n, *sidelobe, 1.7)
    point = _blob(n, *companion, 1.7)
    for seed, amp, fraction, centre in [(23, 30., 0.10, (78, 82)), (24, 34., 0.14, (80, 79))]:
        noise = _field(seed, n)
        noise[source] = 0.
        noise[sidelobe] = 2.2
        halves.append(noise + amp * (core + fraction * lobe) + 9. * point)
        offset = (centre[0] + sidelobe[0] - source[0], centre[1] + sidelobe[1] - source[1])
        psfs.append(2. * _blob(n, *centre, 1.7) + 2. * fraction * _blob(n, *offset, 1.7))
    full = (halves[0] + halves[1]) / 2
    full_fraction = (30. * 0.10 + 34. * 0.14) / 64.
    psfs.insert(0, _blob(n, 80, 80, 1.7) + full_fraction * _blob(n, 36, 28, 1.7))
    return full, mask, halves, psfs, source, sidelobe, companion


def test_candidate_growth_retests_the_noisy_sidelobe_and_keeps_the_weak_source():
    full, mask, halves, psfs, source, sidelobe, companion = _point_and_sidelobe()
    sources = {"sidelobe": sidelobe, "weak": companion, "bright": source}
    origins = {name: _blob(len(full), *pos, 1.7) > 0.25 for name, pos in sources.items()}
    candidates = np.logical_or.reduce(list(origins.values()))
    readers = g.GrowthHalves(lambda: halves, lambda: psfs)
    gate = g.DetachedGate(full, mask, BEAM, readers)
    before = gate.judge(origins["sidelobe"], 1, full)
    assert before["accepted"] and all(h["z_loc"] >= g.DETACHED_HALF_Z_MIN for h in before["halves"])
    saved = [plane.copy() for plane in (full, *halves)]
    added, record = g.candidate_growth(full, mask, candidates, *BEAM, factors=(1,), origins=origins,
                                       detached_gate=gate.judge)
    rows = {row["origin"]: row["detached_gate"] for row in record["parts"]}
    assert added[source] and added[companion] and not added[sidelobe]
    assert rows["bright"]["subtracted_peak_yx"] == list(source)
    assert rows["bright"]["subtracted_amplitudes"] == pytest.approx([32., 30., 34.])
    assert rows["weak"]["accepted"] and not rows["sidelobe"]["accepted"]
    assert rows["sidelobe"]["z_loc"] < g.DETACHED_Z_LOC_MIN
    for work in (gate.residual, *gate._halves_smoothed(1)):
        assert work[sidelobe] == pytest.approx(2.2)
    for plane, original in zip((full, *halves), saved):
        np.testing.assert_array_equal(plane, original)


def test_stage_search_reapplies_its_negative_floor_after_psf_subtraction(tmp_path, monkeypatch):
    full, mask, halves, psfs, source, sidelobe, companion = _point_and_sidelobe()
    # The remaining fluctuation passes both local tests but falls below the discovery floor.
    for plane in (full, *halves):
        plane[sidelobe] += 2.
        plane[37, 41] = -6.
    reference = _field(72, len(full))
    crtf = tmp_path / "mask.crtf"
    proj = g.SinProjection((80., 80.), (1., -0.4), (-CELL, CELL))
    crtf.write_text(g.crtf_from_region(mask, proj))
    grower = g.StageMaskGrower(str(crtf), search_factors=(1,))
    data = dict(residual=full, mask=mask, beam=BEAM[:3], cell_rad=CELL, peak=1.,
                image_pixels=full, reference=reference, image="stage.image", proj=proj, frame="J2000")
    monkeypatch.setattr(grower, "read_stage", lambda stage, event: data)

    def split(image, directory, paths):
        paths.extend(["full.psf", "a.psf", "b.psf"])
        return halves

    monkeypatch.setattr(g, "_split_residuals", split)
    monkeypatch.setattr(g, "read_image_plane", dict(zip(("full.psf", "a.psf", "b.psf"), psfs)).__getitem__)
    for stage in (1, 2):
        record = grower(dict(event="stage", stage=stage, status="ok"))
    assert record["action"] == "grown"
    gates = [r["detached_gate"] for r in record["candidates"]["parts"] if "detached_gate" in r]
    assert {tuple(r["subtracted_peak_yx"]) for r in gates if r["accepted"]} == {source, companion}
    false = next(r for r in gates if r["peak_yx"] == list(sidelobe))
    assert false["z_loc"] >= g.DETACHED_Z_LOC_MIN
    assert not false["accepted"] and false["reason"] == "below discovery criteria after PSF subtraction"


@pytest.mark.parametrize("measurement", [False, True], ids=["production", "measurement"])
@pytest.mark.parametrize("verified", [True, False], ids=["verified", "unverified"])
def test_stage_growth_uses_the_callers_halves_and_psfs(tmp_path, monkeypatch, measurement, verified):
    """The stage gate uses the caller's residuals, PSFs and generation check."""
    from ajisai import AJISAI, AJISAIConfig, ImagingConfig, selfcal_measurement

    full, mask, halves, psfs, source, sidelobe, companion = _point_and_sidelobe()
    proj = g.SinProjection((80., 80.), (1., -0.4), (-CELL, CELL))
    crtf = tmp_path / "user.crtf"
    crtf.write_text(g.crtf_from_region(mask, proj))
    image = str(tmp_path / "stage.image.tt0")
    calls = []

    def read_halves(image_path, directory):
        directory = Path(directory)
        calls.append((image_path, directory))
        assert directory.is_dir()
        if not verified:
            raise ValueError("image and MS generations differ")
        paths = [directory / name for name in ("full.npy", "a.npy", "b.npy")]
        for path, psf in zip(paths, psfs):
            np.save(str(path), psf)
        return halves[0], halves[1], [str(path) for path in paths]

    imaging = ImagingConfig(mask_mode="user", user_mask=str(crtf), mask_growth="sfg", mask_growth_search=(1,))
    vis = str(tmp_path / "input.ms")
    if measurement:
        monkeypatch.setattr(AJISAI, "run", lambda run: run)
        run = selfcal_measurement(vis, imaging=imaging, results_dir=str(tmp_path), halves=read_halves)
    else:
        run = AJISAI(AJISAIConfig(vis=vis, imaging=imaging), halves=read_halves)
    run.workdir = tmp_path
    grower = run._sfg_grower()
    data = dict(residual=full, mask=mask, beam=BEAM[:3], cell_rad=CELL, peak=1., image=image,
                image_pixels=full, reference=_field(72, len(full)), proj=proj, frame="J2000")
    monkeypatch.setattr(grower, "read_stage", lambda stage, event: data)
    monkeypatch.setattr(g, "read_image_plane", np.load)
    for stage in (1, 2):
        record = grower(dict(event="stage", stage=stage, status="ok"))
    assert len(calls) == 1 and calls[0][0] == image and not calls[0][1].exists()
    rows = record["candidates"]["parts"]
    if verified:
        added = {tuple(row["detached_gate"]["subtracted_peak_yx"]) for row in rows if row["added"]}
        assert record["action"] == "grown" and source in added and companion in added and sidelobe not in added
    else:
        assert record["action"] == "nothing added" and not any(row["added"] for row in rows)
        reasons = [row["detached_gate"]["reason"] for row in rows if row.get("detached_rejected")]
        assert "split data not tested: image and MS generations differ" in reasons


def test_missing_half_psf_holds_remaining_candidates():
    full, mask, halves, psfs, source, _, companion = _point_and_sidelobe()
    candidates = (_blob(len(full), *source, 1.7) + _blob(len(full), *companion, 1.7)) > 0.25
    gate = g.DetachedGate(full, mask, BEAM, g.GrowthHalves(lambda: halves, lambda: psfs[:2]))
    added, record = g.candidate_growth(full, mask, candidates, *BEAM, factors=(1,), detached_gate=gate.judge)
    assert added[source] and not added[companion]
    rows = [p["detached_gate"] for p in record["parts"]]
    error = next(r["psf_subtraction_error"] for r in rows if r["accepted"])
    assert error and any(r["reason"] == "PSF retest unavailable: " + error for r in rows)


def test_resolved_source_uses_a_common_sky_and_each_dirty_beam_at_the_field_edge():
    # The sky fits inside the image; the dirty core is cut off at its left edge.
    y, x = np.indices((112, 144))
    mask = (y - 55)**2 + (x - 65)**2 < 6**2
    intrinsic = [(42, 1, 32.), (44, 5, 24.), (45, 9, 16.)]
    offset = 42
    halves, psfs = [], []
    for i, (cy, cx, width, fraction) in enumerate([(51, 70, 1.5, .20), (58, 72, 1.9, .21)]):
        def beam_at(yy, xx):
            def core(dx):
                return np.exp(-.5 * (((xx - dx) / width)**2 + (yy / 1.6)**2))
            return core(0) + fraction * core(offset + i) - .13 * core(-offset)
        psfs.append(beam_at(y - cy, x - cx))
        noise = np.random.default_rng(42 + i).normal(0, .35, size=mask.shape)
        halves.append(noise + (1.7 / width) * sum(amp * beam_at(y - sy, x - sx) for sy, sx, amp in intrinsic))
    full = np.mean(halves, axis=0)
    # Align both dirty beams at a third reference pixel for the full image.
    psfs.insert(0, (1.7 / 1.5 * np.roll(psfs[0], (5, 2), axis=(0, 1))
                    + 1.7 / 1.9 * np.roll(psfs[1], (-2, 0), axis=(0, 1))) / 2)
    source = (y >= 36) & (y <= 52) & (x <= 16)
    lobe = (y >= 36) & (y <= 52) & (x >= 38) & (x <= 58)
    gate = g.DetachedGate(full, mask, (4., 4., 0., 1.), g.GrowthHalves(lambda: halves, lambda: psfs))
    before = gate.judge(lobe, 1, full)
    assert before["accepted"], before["reason"]
    region = source | lobe
    added, rec = g.candidate_growth(full, mask, region, 4., 4., 0., 1.,
                                    factors=(1,), detached_gate=gate.judge)
    rows = [part["detached_gate"] for part in rec["parts"]]
    assert added[42, 1] and not added[lobe].any()
    assert any(row.get("subtraction_model") == "extended" for row in rows)
    for plane in (gate.residual, *gate._split):
        assert np.abs(plane[lobe]).max() < 2.
