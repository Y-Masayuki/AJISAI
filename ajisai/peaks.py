"""Internal module; not part of the public API.

Pixel measurements on successive restored image planes. No image I/O.
"""
from __future__ import annotations

import math

import numpy as np


def fits_grid(image):
    """Direction grid of an already loaded image, with zero-based reference pixel."""
    h = image["header"]
    keys = ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "RADESYS", "EQUINOX",
            "CD1_1", "CD1_2", "CD2_1", "CD2_2", "CROTA1", "CROTA2", "LONPOLE", "LATPOLE")
    direction = {k: h[k] for k in keys if k in h}
    for k in h:
        if k.startswith(("PV1_", "PV2_", "PS1_", "PS2_")):
            direction[k] = h[k]
    for i in (1, 2):
        direction[f"CUNIT{i}"] = h.get(f"CUNIT{i}", "deg")
        for j in (1, 2):
            key = f"PC{i}_{j}"
            direction[key] = float(h.get(key, i == j))
    if "RADESYS" not in direction and "RADECSYS" in h:
        direction["RADESYS"] = h["RADECSYS"]
    grid = {"shape_yx": list(image["data2d"].shape)}
    reference = list(image["crpix"])
    increments = [float(h["CDELT1"]), float(h["CDELT2"])]
    if all(math.isfinite(v) for v in reference):
        grid["reference_xy_pix"] = reference
    if all(math.isfinite(v) for v in increments):
        grid["increment_deg"] = increments
    if all(isinstance(v, str) or (v is not None and math.isfinite(v)) for v in direction.values()):
        grid["direction"] = direction
    return grid


def _known_grid(grid):
    d = grid.get("direction") or {}
    return (all(d.get(k) for k in ("CTYPE1", "CTYPE2", "RADESYS", "CUNIT1", "CUNIT2"))
            and all(isinstance(d.get(k), (float, int)) for k in
                    ("CRVAL1", "CRVAL2", "PC1_1", "PC1_2", "PC2_1", "PC2_2"))
            and all(math.isfinite(v) for v in d.values() if not isinstance(v, str))
            and len(grid.get("increment_deg", [])) == len(grid.get("reference_xy_pix", [])) == 2
            and all(math.isfinite(v) and v != 0 for v in grid["increment_deg"])
            and all(math.isfinite(v) for v in grid["reference_xy_pix"]))


def _isolated(data, y, x):
    """A full neighbourhood is needed to separate a peak from a flat shoulder."""
    if not (0 < y < data.shape[0] - 1 and 0 < x < data.shape[1] - 1):
        return False
    patch = data[y-1:y+2, x-1:x+2]
    return bool(np.isfinite(patch).all() and np.count_nonzero(patch == data[y, x]) == 1)


def _secondary(data, peak):
    """Highest other positive local maximum, excluding ties and plateaux."""
    maxima = (data > 0) & (data < peak)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                here = (slice(max(0, -dy), data.shape[0] - max(0, dy)),
                        slice(max(0, -dx), data.shape[1] - max(0, dx)))
                other = (slice(max(0, dy), data.shape[0] - max(0, -dy)),
                         slice(max(0, dx), data.shape[1] - max(0, -dx)))
                # Rank potential maxima before testing uniqueness. A gap must
                # not remove the runner-up and promote a weaker peak.
                maxima[here] &= ~(data[here] < data[other])
    if not maxima.any():
        return None, None
    value = float(np.max(data, where=maxima, initial=0))
    maxima &= data == value
    if np.count_nonzero(maxima) != 1:
        return None, None
    y, x = divmod(int(maxima.argmax()), data.shape[1])
    return ([x, y], value) if _isolated(data, y, x) else (None, None)


def track(data, peak, grid, previous=None, previous_stage=None):
    """Compare two ranked maxima and sample the prior maximum on the current grid."""
    prev = previous or {}
    old = prev.get("peak_xy_pix")
    out = {"grid": grid, "previous_stage": previous_stage, "previous_xy_pix": old,
           "at_previous_jy_beam": None, "peak_xy_pix": None, "peak_jy_beam": None,
           "secondary_xy_pix": None, "secondary_jy_beam": None, "tied": False,
           "change": "undetermined", "reason": None}
    if not math.isfinite(peak):
        return dict(out, reason="no finite peak")
    top = data == peak
    y, x = divmod(int(top.argmax()), data.shape[1])
    tied = bool(np.count_nonzero(top) != 1)
    del top
    out.update(peak_xy_pix=[x, y], peak_jy_beam=float(peak), tied=tied,
               isolated=_isolated(data, y, x))
    if not tied and peak > 0:
        out["secondary_xy_pix"], out["secondary_jy_beam"] = _secondary(data, peak)
    if old is None:
        return dict(out, reason="no previous peak")
    prior = prev.get("grid") or {}
    if not _known_grid(grid) or not _known_grid(prior):
        return dict(out, reason="unverified grid")
    if (any(grid[k] != prior.get(k) for k in ("shape_yx", "reference_xy_pix", "direction"))
            or not np.allclose(grid["increment_deg"], prior["increment_deg"], rtol=1e-10, atol=0)):
        return dict(out, reason="different grids")
    old_x, old_y = old
    sample = float(data[old_y, old_x])
    if not math.isfinite(sample):
        return dict(out, reason="missing previous pixel")
    out["at_previous_jy_beam"] = sample
    if tied or prev.get("tied"):
        return dict(out, reason="tied maximum")
    if not out["isolated"] or not prev.get("isolated"):
        return dict(out, reason="incomplete peak neighbourhood")
    if old == [x, y]:
        return dict(out, change="stationary")
    a, b = prev.get("secondary_xy_pix"), out["secondary_xy_pix"]
    if a is None or b is None:
        return dict(out, reason="no unique second peak")
    if a == [x, y] and b == old:
        return dict(out, change="switch")
    if (x - old_x == b[0] - a[0] and y - old_y == b[1] - a[1]
            and peak == prev["peak_jy_beam"] and out["secondary_jy_beam"] == prev["secondary_jy_beam"]):
        return dict(out, change="translation")
    return dict(out, reason="ambiguous displacement")
