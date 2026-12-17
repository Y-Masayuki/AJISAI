"""Stage 1 with the common phase removed first (GainCalConfig.stage1_rule="common_first"):
the merge of the common EB phase into the parts' residual table (pure)."""
from __future__ import annotations

import numpy as np
import pytest

from ajisai import core


def test_merge_common_residual():
    # rows: (residual unflagged, common), (residual flagged, common), (residual unflagged, no common),
    # (residual flagged, no common); two polarisations, the second flagged in row 0
    r = np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4]))[None, None, :] * np.ones((2, 1, 4))
    fl = np.array([[[False, True, False, True]], [[True, True, False, True]]])
    ph_c = np.array([1.0, 2.0, np.nan, np.nan])
    f = np.array([0.9, 1.1, 1.0, 1.0])
    m = core.merge_common_residual(r, fl, ph_c, f)
    a = np.angle(m["cparam"])
    assert a[0, 0, 0] == pytest.approx(0.1 + 0.9)                 # residual + f x common
    assert a[1, 0, 0] == pytest.approx(0.9) and not m["flag"][1, 0, 0]   # flagged residual: f x common, unflagged
    assert a[0, 0, 1] == pytest.approx(np.angle(np.exp(1j * 2.2))) and not m["flag"][:, 0, 1].any()
    assert a[0, 0, 2] == pytest.approx(0.3) and not m["flag"][:, 0, 2].any()   # no common: the residual
    assert m["flag"][:, 0, 3].all()                                # neither: flagged
    assert np.abs(m["cparam"][:, 0, 1]) == pytest.approx(1.0)
    assert (m["n_sum"], m["n_common_only"], m["n_residual_only"]) == (1, 3, 2)


def test_stage1_rule_setting():
    assert core.GainCalConfig().stage1_rule == "per_part"
    assert core.STAGE1_RULES == ("per_part", "common_first")
