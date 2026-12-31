"""Internal module; not part of the public API.

Read-only stage diagnostics for gain solutions and visibility weights.
"""
from __future__ import annotations

from decimal import Context, Decimal, localcontext
from itertools import chain

import numpy as np

from . import solint
from .ms_utils import uv_klambda


_REASONS = ("solve", "g1", "zcv", "assignment", "other")


def _rows(flags):
    """A partial flag leaves the solution row in use."""
    f = np.asarray(flags, bool)
    return f.all(axis=tuple(range(f.ndim - 1)))


class FlagHistory:
    """Keep the first transition to a fully flagged row in one byte per row."""

    def __init__(self):
        self.codes = None
        self.failed = False

    def snapshot(self, reason, flags):
        """``flags`` is an array or a callable returning one. A failure only ends the trace."""
        if self.failed:
            return
        try:
            mask = _rows(flags() if callable(flags) else flags)
            if self.codes is None:
                self.codes = np.zeros(mask.size, np.uint8)
            elif self.codes.size != mask.size:
                raise ValueError("row count changed")
            self.codes[~mask] = 0
            self.codes[mask & (self.codes == 0)] = 1 + _REASONS.index(reason)
        except Exception:
            self.lost()

    def reorder(self, rows):
        """Follow a row sort or a copy into several windows."""
        if self.failed or self.codes is None:
            return
        try:
            self.codes = self.codes[np.asarray(rows, int)]
        except Exception:
            self.lost()

    def lost(self):
        """The diagnostic never stops the analysis; it reports that the reasons are unknown."""
        self.codes, self.failed = None, True


def flag_reasons(history, flags, no_data):
    """Count surviving flags. Placeholders have their own denominator."""
    mask = _rows(flags)
    empty = np.asarray(no_data, bool)
    real = mask & ~empty
    n_empty = int(empty.sum())
    n = int(mask.size) - n_empty
    k = int(real.sum())
    out = {"n_rows": int(mask.size), "n_solutions": n, "n_flagged": k, "fraction": k / n if n else None,
           "no_data": {"count": n_empty, "fraction": n_empty / int(mask.size) if mask.size else None}}
    codes = history.codes
    if history.failed or (codes is not None and codes.size != mask.size):
        out.update(counts=None, fractions=None, error="the flag history could not be traced")
        return out
    if codes is None:
        codes = np.zeros(mask.size, np.uint8)
    hist = np.bincount(codes[real], minlength=len(_REASONS) + 1)
    hist[-1] += hist[0]
    counts = {key: int(hist[i]) for i, key in enumerate(_REASONS, 1)}
    out.update(counts=counts, fractions={key: v / n if n else None for key, v in counts.items()})
    return out


# The less complete correction of the two ends determines the baseline.
OWN, INTERPOLATED, PREVIOUS = range(3)
_REACH = ("own", "interpolated", "previous")
_UV_BINS = 12
_BLOCK_ROWS = 1 << 20


def _groups(*columns):
    """Group rows by ids without allocating an array sized by the largest id."""
    if not columns[0].size:
        return
    order = np.lexsort(columns)
    change = np.zeros(order.size - 1, bool)
    for col in columns:
        v = col[order]
        change |= v[1:] != v[:-1]
    for rows in np.split(order, np.flatnonzero(change) + 1):
        yield tuple(int(col[rows[0]]) for col in columns), rows


def _slots(times):
    """All antennas contribute slots, including rows with flagged solutions."""
    grid = np.unique(times)
    spacing = np.diff(grid).min() if grid.size > 1 else 0.
    return grid, spacing


class GainIndex:
    """Keep antenna solutions and their shared slots on the same window map."""

    def __init__(self, time, obs, spw, ant, flags, interval=None, maps=None):
        # Accept the old interval argument for callers with gain row widths.
        self.mapping = (maps or {}).get("global", [])
        self.per_obs = {int(o): m for o, m in ((maps or {}).get("per_observation") or {}).items()}
        self.series = {}
        time, obs, spw, ant = map(np.asarray, (time, obs, spw, ant))
        self.slots = {key: _slots(time[rows]) for key, rows in _groups(spw, obs)}
        bad = np.asarray(flags, bool)
        if bad.ndim == 3:
            bad = bad.all(axis=1)
        bad = np.atleast_2d(bad)
        self.shared_flags = len(bad) == 1 or np.array_equal(bad[0], bad[-1])
        for key, rows in _groups(ant, spw, obs):
            order = rows[np.argsort(time[rows], kind="stable")]
            self.series[key] = (time[order], bad[:, order])

    def get(self, antenna, window, observation, perobs, split):
        """The stored series of one antenna and spw label (times, flags and the label's time slots), or None."""
        mapping = self.per_obs.get(observation) if split else None
        mapping = mapping or self.mapping or []
        label = int(mapping[window]) if window < len(mapping) else window
        key = (antenna, label, observation if perobs else None)
        if not perobs and key not in self.series:
            parts = [v for (a, w, o), v in self.series.items() if a == antenna and w == label and o is not None]
            if not parts:
                return None
            times, bad = (np.concatenate(cols, axis=-1) for cols in zip(*parts))
            order = np.argsort(times, kind="stable")
            self.series[key] = (times[order], bad[:, order])
            if (label, None) not in self.slots:
                grids = [grid for (w, o), (grid, _) in self.slots.items() if w == label and o is not None]
                self.slots[label, None] = _slots(np.concatenate(grids))
        if key not in self.series:
            return None
        return self.series[key] + self.slots[key[1:]]


def _nearest_time(times, grid):
    """Pick the closer time, with exact ties going to the earlier slot."""
    pos = np.searchsorted(grid, times)
    left = grid[np.maximum(pos - 1, 0)]
    right = grid[np.minimum(pos, grid.size - 1)]
    return np.where(times - left <= right - times, left, right)


def _classify(times, series, nearest, hand, interval):
    """Time interpolation uses only the chosen neighbour or the nonzero linear terms."""
    grid, flags, slots, spacing = series
    bad = flags[min(hand, len(flags) - 1)]
    if bad.all():
        return PREVIOUS
    if nearest:
        pick = solint.nearest_weights(times, grid)[0]
        blocked = bad[pick]
    else:
        lo, hi, fraction = solint.interpolation_weights(times, grid)
        blocked = bad[lo] | ((fraction > 0) & bad[hi])

    # The interpolation tie rule only affects the flag check. Compare the
    # nearest solution times using the integration time of each visibility.
    tolerance = np.where(np.isfinite(interval) & (interval > 0), interval, spacing) * 0.5
    own = np.abs(_nearest_time(times, grid) - _nearest_time(times, slots)) <= tolerance
    return np.where(blocked, PREVIOUS, np.where(own, OWN, INTERPOLATED))


def classify_rows(tables, interp, time, obs, spw, ant1, ant2, hand=0, interval=None):
    """Classify a block from one data description for one parallel hand."""
    mode = interp.split(",", 1)[0].strip().lower()
    perobs = "perobs" in mode
    # A time flag veto already applies to both methods. A suffix on
    # the frequency part does not enter a single-channel gain lookup.
    if mode.endswith("flag"):
        mode = mode[:-4]
    method = mode.replace("pd", "").replace("perobs", "")
    if method not in ("linear", "nearest"):
        raise ValueError("Unknown time interpolation")
    nearest = method == "nearest"
    split = any(t.mapping is None for t in tables)
    selected = {o for t in tables for o in t.per_obs} if split else None
    time, obs = np.asarray(time), np.asarray(obs)
    interval = np.broadcast_to(0. if interval is None else interval, time.shape)

    def endpoint(a, o, times, widths):
        best = PREVIOUS
        if selected is not None and o not in selected:
            return best
        for table in tables:
            series = table.get(a, spw, o, perobs, split)
            if series is not None:
                best = np.minimum(best, _classify(times, series, nearest, hand, widths))
        return best

    # Reuse an antenna's class across baselines only when the time fixes
    # the integration width. Keep the grid no larger than the block.
    ant1, ant2 = np.asarray(ant1, int), np.asarray(ant2, int)
    if time.size and np.all(obs == obs[0]):
        times, first, slots = np.unique(time, return_index=True, return_inverse=True)
        slots = slots.ravel()
        widths = interval[first]
        n_ant = int(max(ant1.max(), ant2.max())) + 1
        if (n_ant * times.size <= time.size and min(ant1.min(), ant2.min()) >= 0
                and np.array_equal(widths[slots], interval)):
            grid = np.empty((n_ant, times.size), np.uint8)
            used = np.bincount(ant1, minlength=n_ant) + np.bincount(ant2, minlength=n_ant)
            for a in np.flatnonzero(used):
                grid[a] = endpoint(int(a), int(obs[0]), times, widths)
            return np.maximum(grid[ant1, slots], grid[ant2, slots])

    status = np.zeros(time.size, np.uint8)
    for ants in (ant1, ant2):
        for (a, o), rows in _groups(ants, obs):
            status[rows] = np.maximum(status[rows], endpoint(a, o, time[rows], interval[rows]))
    return status


def _summary(weights):
    total = float(sum(weights))
    return {"weight": total, "fractions": {name: float(w) / total if total else None
                                          for name, w in zip(_REACH, weights)}}


def _summary_rows(summary):
    """Slice rows ordered by observation and window. Group unordered rows one block at a time."""
    for start in range(0, summary.time.size, _BLOCK_ROWS):
        block = slice(start, start + _BLOCK_ROWS)
        obs, spw = summary.obs[block], summary.spw[block]
        if np.any((obs[1:] < obs[:-1]) | ((obs[1:] == obs[:-1]) & (spw[1:] < spw[:-1]))):
            for (w, _), rows in _groups(spw, obs):
                yield w, start + rows
            continue
        change = (obs[1:] != obs[:-1]) | (spw[1:] != spw[:-1])
        left = 0
        for right in np.append(np.flatnonzero(change) + 1, obs.size):
            yield int(spw[left]), slice(start + left, start + right)
            left = right


def _summary_lengths(summary, spw, rows):
    try:
        distance = np.asarray(summary.uvdist_m)
        if distance.shape != summary.time.shape or not summary.spw_freq_hz:
            return None
        return uv_klambda(distance[rows], summary.spw_freq_hz.get(spw))
    except Exception:
        # Lengths are optional even when the weights and times are complete.
        return None


def _summary_blocks(summary, shared):
    """Both hands have half the solve weight. Shared flags give them the same class."""
    for spw, rows in _summary_rows(summary):
        w = summary.w[rows]
        if shared:
            weights = [(0, w)]
        else:
            half = w * 0.5
            weights = [(0, half), (1, half)]
        yield (spw, summary.time[rows], summary.obs[rows], summary.a1[rows], summary.a2[rows],
               weights, summary.interval[rows], _summary_lengths(summary, spw, rows))


def _antenna_sums(ants, status, weight):
    """Bin directly for compact antenna numbers, including antennas with zero weight."""
    ants = np.asarray(ants, int)
    if ants.size and ants.min() >= 0 and ants.max() < ants.size:
        counts = np.bincount(ants)
        present = np.flatnonzero(counts)
        sums = np.bincount(3 * ants + status, weights=weight, minlength=3 * counts.size)
        return zip(present, sums.reshape(-1, 3)[present])
    unique, idx = np.unique(ants, return_inverse=True)
    sums = np.bincount(3 * idx.ravel() + status, weights=weight, minlength=3 * unique.size)
    return zip(unique, sums.reshape(-1, 3))


def _usable_weight(weight):
    """A weight that is not finite or below zero counts as no weight."""
    weight = np.asarray(weight)
    bad = ~np.isfinite(weight) | (weight < 0)
    return np.where(bad, 0., weight) if bad.any() else weight


def _uv_edges(pairs):
    """Find one range for the stage, ignoring rows with no usable weight."""
    low, high = np.inf, 0.
    for lengths, weight in pairs:
        keep = np.asarray(weight) > 0
        if not keep.any():
            continue
        try:
            lengths = np.asarray(lengths, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if lengths.shape != keep.shape:
            return None
        uv = lengths[keep]
        if not np.isfinite(uv).all() or (uv < 0).any():
            return None
        positive = uv[uv > 0]
        if positive.size:
            low = min(low, positive.min())
            high = max(high, positive.max())
    if not high:
        return None
    # Round just once per edge. A rounded logarithm can put an exact
    # boundary slightly above its row, sending that row to the lower bin.
    with localcontext(Context()):
        first, last = Decimal.from_float(float(low)), Decimal.from_float(float(high))
        ratio = (last / first) ** (Decimal(1) / _UV_BINS)
        return np.array([float(first * ratio ** i) for i in range(_UV_BINS + 1)])


def _measurement_blocks(blocks):
    """Find the range before classifying. Reopen large inputs to bound memory use."""
    source = iter(blocks() if callable(blocks) else blocks)
    saved = []

    def pairs():
        nonlocal saved
        count = 0
        for block in source:
            count += len(block[1])
            if callable(blocks) and count > _BLOCK_ROWS:
                saved = None
            if saved is not None:
                saved.append(block)
            lengths = block[7] if len(block) > 7 else None
            for _, weight in block[5]:
                yield lengths, weight

    edges = _uv_edges(pairs())
    if saved is None:
        if hasattr(source, "close"):
            source.close()
        return edges, blocks()
    # A missing length can end the range check before the last block.
    return edges, chain(saved, source)


def _uv_record(edges, sums, total):
    if edges is None or not total:
        return None
    bins = [_summary(row) for row in sums]
    for part in bins:
        part["weight_fraction"] = part["weight"] / total
    return {"edges_klambda": edges.tolist(), "bins": bins}


def correction_reach(tables, interp, blocks=None, *, summary=None, leave=()):
    """Measure reach from a stage summary or from measurement set blocks.

    Count a baseline once overall and once for each of its two antennas.
    Pass a function that opens a fresh block stream for large measurement sets.
    """
    # Explicit exclusions take priority even if interpolation across
    # observations could find rows for the same window elsewhere.
    excluded = {}
    for o, w in leave:
        excluded.setdefault(w, []).append(o)
    windows, antennas = {}, {}
    total = np.zeros(3)
    shared = all(t.shared_flags for t in tables)
    uv_sums = np.zeros((_UV_BINS, 3))
    if summary is not None:
        # The summary is already in memory. Find its range before classifying.
        edges = _uv_edges((_summary_lengths(summary, spw, rows), summary.w[rows])
                          for spw, rows in _summary_rows(summary))
        blocks = _summary_blocks(summary, shared)
    else:
        edges, blocks = _measurement_blocks(blocks)
    for spw, time, obs, a1, a2, weights, *extra in blocks:
        interval = extra[0] if extra else None
        lengths = extra[1] if len(extra) > 1 else None
        bins = None
        if edges is not None and lengths is not None and np.shape(lengths) == np.shape(time):
            # Search only interior edges. Zero and the final edge stay in range.
            bins = np.searchsorted(edges[1:-1], lengths, side="right")
        if shared and len(weights) == 2:
            weights = [(0, np.add(weights[0][1], weights[1][1]))]
        for hand, weight in weights:
            weight = _usable_weight(weight)
            status = classify_rows(tables, interp, time, obs, spw, a1, a2, hand, interval)
            if spw in excluded:
                status[np.isin(obs, excluded[spw])] = PREVIOUS
            sums = np.bincount(status, weights=weight, minlength=3)
            total += sums
            windows.setdefault(int(spw), np.zeros(3))[:] += sums
            for ants in (a1, a2):
                for a, w in _antenna_sums(ants, status, weight):
                    antennas.setdefault(int(a), np.zeros(3))[:] += w
            if bins is not None:
                hist = np.bincount(3 * bins + status, weights=weight, minlength=uv_sums.size)
                uv_sums += hist.reshape(uv_sums.shape)
            elif edges is not None and sums.sum() > 0:
                # A coordinate read may have failed on the second pass.
                edges = None
    overall = _summary(total)
    return {"source": "summary" if summary is not None else "measurement set",
            "interp": str(interp), "total": overall,
            "by_uv": _uv_record(edges, uv_sums, overall["weight"]),
            "by_spw": {str(k): _summary(v) for k, v in sorted(windows.items())},
            "by_antenna": {str(k): _summary(v) for k, v in sorted(antennas.items())}}
