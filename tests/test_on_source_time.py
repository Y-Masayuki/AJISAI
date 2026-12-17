"""get_on_source_time on a concatenated MS: scans are taken per observation.

msmetadata's default obsid = -1 means every observation, and concat keeps scan numbers, so scan 5 of two EBs a day
apart was one scan whose first-to-last span is a day.
"""
from __future__ import annotations

import numpy as np
import pytest

from ajisai import ms_utils


class FakeMsmd:
    """The msmetadata calls ``_on_source_seconds`` makes; ``rows``: (obs, scan, field id, intent, times)."""

    def __init__(self, rows, names=None, intent_raises=False):
        self.rows, self.names, self.intent_raises = rows, names or {}, intent_raises

    def nobservations(self):
        return 1 + max(r[0] for r in self.rows)

    def _sel(self, obsid):
        return [r for r in self.rows if obsid in (-1, r[0])]

    def scansforintent(self, intent, obsid=-1):
        if self.intent_raises:
            raise RuntimeError("no such intent")
        return np.array(sorted({r[1] for r in self._sel(obsid) if r[3] == intent}))

    def scannumbers(self, obsid=-1):
        return np.array(sorted({r[1] for r in self._sel(obsid)}))

    def fieldsforname(self, name):
        return np.array(self.names[name])

    def scansforfield(self, fid, obsid=-1):
        got = sorted({r[1] for r in self._sel(obsid) if r[2] == fid})
        if not got:
            raise RuntimeError("field not in this observation")
        return np.array(got)

    def timesforscan(self, scan, obsid=-1):
        return np.sort(np.concatenate([r[4] for r in self._sel(obsid) if r[1] == scan]))


ON = "OBSERVE_TARGET#ON_SOURCE"
DAY = 86400.0


def _scan(t0, n=121, dt=6.0):
    return t0 + dt * np.arange(n)            # 720 s from the first to the last integration


def test_scans_of_the_same_number_in_two_ebs_are_not_one_scan():
    rows = [(0, 3, 9, "CALIBRATE_PHASE#ON_SOURCE", _scan(0.0, 21)), (0, 5, 0, ON, _scan(1000.0)),
            (1, 3, 9, "CALIBRATE_PHASE#ON_SOURCE", _scan(DAY, 21)), (1, 5, 1, ON, _scan(DAY + 1000.0))]
    m = FakeMsmd(rows, names={"target_A": [0, 1]})
    assert ms_utils._on_source_seconds(m, None, ON) == pytest.approx(1440.0)        # before: 86400 + 720
    # the name selects both FIELD rows of that name (concat keeps them when the directions differ)
    assert ms_utils._on_source_seconds(m, "target_A", ON) == pytest.approx(1440.0)
    assert ms_utils._on_source_seconds(m, "1", ON) == pytest.approx(720.0)          # a FIELD_ID: that EB only
    assert ms_utils._on_source_seconds(m, "9", ON) == 0.0                           # the calibrator has no such scan


def test_an_ms_without_the_intent_counts_every_scan():
    rows = [(0, 1, 0, "", _scan(0.0)), (1, 1, 0, "", _scan(DAY))]
    for raises in (True, False):             # the call fails, or returns nothing
        m = FakeMsmd(rows, intent_raises=raises)
        assert ms_utils._on_source_seconds(m, None, ON) == pytest.approx(1440.0)
