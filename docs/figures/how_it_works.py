"""Draw the figures of docs/how_it_works.md.

    python docs/figures/how_it_works.py

Needs numpy, matplotlib and the ajisai package of this repository, not CASA. The simulated data are made here with
fixed seeds. The TW Hya panels read the reference record, docs/_static/justification.json.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from ajisai.solint import casa_loss  # noqa: E402

OUT = os.path.join(HERE, "..", "_static")
# One hue, the purple of the AJISAI logo, from dark to light. Line styles and markers separate the series as well.
MAIN, ACCENT, THIRD, OTHER, TINT = "#351a85", "#6c44c2", "#a67be0", "#b9a6e6", "#ddd3f3"
INK, SOFT, FAINT, GRID, PALE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#f0efec"
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "savefig.dpi": 300, "savefig.facecolor": "white", "mathtext.fontset": "dejavusans", "svg.fonttype": "path", "svg.hashsalt": "ajisai"})


def save(fig, name, vector=False):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.12)
    if vector:                                           # sharp at any zoom, for the web pages
        fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.12, metadata={"Date": None})
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# A small simulated observation
# ---------------------------------------------------------------------------------------------------------------------
def atmosphere(rng, n_ant, n_int, rms, beta=1.2, n_long=8):
    """Antenna phases (rad) with a power-law structure function, one independent series per antenna."""
    n = n_int * n_long
    f = np.fft.rfftfreq(n)
    f[0] = np.inf
    spec = f ** (-(beta + 1) / 2) * np.exp(2j * np.pi * rng.random((n_ant, f.size)))
    x = np.fft.irfft(spec, n)[:, :n_int]
    x -= x.mean(axis=1, keepdims=True)
    return x * rms / x.std()


def solve(y, groups):
    """Least-squares antenna phases of a point-source model: ``y`` (antenna, antenna, integration), Hermitian."""
    n_ant = y.shape[0]
    out = np.zeros((n_ant, groups.max() + 1))
    for k in range(groups.max() + 1):
        m = y[:, :, groups == k].sum(axis=2)
        g = np.ones(n_ant, complex)
        for _ in range(60):
            new = m @ g
            g = np.exp(1j * np.angle(new + 0.5 * np.abs(new) * g))
        out[:, k] = np.angle(g * np.conj(g[0]))
    return out


def interpolate(t, t_sol, phase):
    """Linear interpolation between solutions along the shorter arc; the nearest one outside them."""
    return np.array([np.interp(t, t_sol, np.unwrap(p)) for p in phase])


def coherence_loss(y, phase, use):
    """``-ln(|sum y e^{-i phase}| / sum of the model power)`` over the baselines and the integrations ``use``."""
    n_ant = y.shape[0]
    iu = np.triu_indices(n_ant, 1)
    turn = np.exp(-1j * (phase[iu[0]] - phase[iu[1]]))
    num = (y[iu][:, use] * turn[:, use]).sum()
    return num, iu[0].size * int(np.sum(use))


def observe(rng, phi, sigma):
    """Visibilities of a 1 Jy point source with antenna phases ``phi`` and complex noise ``sigma`` per part."""
    n_ant, n_int = phi.shape
    v = np.exp(1j * (phi[:, None, :] - phi[None, :, :]))
    e = sigma * (rng.standard_normal((n_ant, n_ant, n_int)) + 1j * rng.standard_normal((n_ant, n_ant, n_int)))
    v = v + np.triu(np.ones((n_ant, n_ant)), 1)[:, :, None] * e
    up = np.triu(np.ones((n_ant, n_ant)), 1)[:, :, None]
    v = v * up
    return v + np.conj(np.swapaxes(v, 0, 1))


# ---------------------------------------------------------------------------------------------------------------------
# 1. What self-calibration corrects
# ---------------------------------------------------------------------------------------------------------------------
def figure_phase_errors():
    rng = np.random.default_rng(3)
    n_ant, n_int, dt = 40, 120, 60.0
    t = np.arange(n_int) * dt / 60.0
    r = 230.0 * rng.random(n_ant) ** 0.6 + 8.0
    a = 2 * np.pi * rng.random(n_ant)
    x, yy = r * np.cos(a), r * np.sin(a)
    phi = atmosphere(rng, n_ant, n_int, np.deg2rad(50))
    i, j = np.triu_indices(n_ant, 1)
    ha = np.deg2rad(np.linspace(-15, 15, n_int))
    bx, by = x[i] - x[j], yy[i] - yy[j]
    u = (bx[:, None] * np.cos(ha) - by[:, None] * np.sin(ha)) * 1e3                 # wavelengths
    v = (bx[:, None] * np.sin(ha) + by[:, None] * np.cos(ha)) * 1e3 * 0.9
    asec, exp = np.pi / 180 / 3600, np.exp
    rho = np.hypot(u, v * 0.7) * asec
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = sum(exp(2j * np.pi * (u * 1.3 * np.cos(p) + v * 1.3 * 0.7 * np.sin(p)) * asec) for p in th) / th.size
    vis = 0.18 + 0.82 * ring * exp(-(np.pi * rho * 0.16) ** 2 * 2)
    noise = 0.2 * (rng.standard_normal(vis.shape) + 1j * rng.standard_normal(vis.shape))
    bad = vis * exp(1j * (phi[i] - phi[j])) + noise
    # one solution per integration against the true model
    fixed = np.empty_like(bad)
    for k in range(n_int):
        m = np.zeros((n_ant, n_ant), complex)
        m[i, j] = bad[:, k] * np.conj(vis[:, k])
        m = m + np.conj(m.T)
        p = solve(m[:, :, None], np.zeros(1, int))[:, 0]
        fixed[:, k] = bad[:, k] * exp(-1j * (p[i] - p[j]))
    g = np.linspace(-2.6, 2.6, 130)
    taper = exp(-(np.hypot(u, v) / 3.2e5) ** 2)

    def image(d):
        out = np.zeros((g.size, g.size))
        for k in range(n_int):
            eu = exp(-2j * np.pi * np.outer(g * asec, u[:, k]))
            ev = exp(-2j * np.pi * np.outer(g * asec, v[:, k]))
            out += np.real((ev * (d[:, k] * taper[:, k])) @ eu.T)
        return out / taper.sum()
    ims = [image(d) for d in (bad, fixed)]
    top = ims[1].max()

    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.3, 1, 1], "wspace": 0.3})
    for k, (n, c, ls) in enumerate(zip((4, 11, 17), (MAIN, ACCENT, THIRD), ("-", (0, (3, 1.1)), "-"))):
        ax[0].plot(t, np.rad2deg(phi[n]), color=c, ls=ls, label=f"antenna {k + 1}")
    ax[0].axhline(0, color=GRID, lw=1, zorder=0)
    ax[0].set(xlabel="time [min]", ylabel="phase error [deg]", title="Phase errors of three antennas")
    ax[0].legend(loc="lower left", ncol=3, handlelength=1.2, columnspacing=0.7, handletextpad=0.5, fontsize=8.3, bbox_to_anchor=(-0.02, -0.02))
    ax[0].set_ylim(ax[0].get_ylim()[0] - 45, None)
    for q, im, title in zip(ax[1:], ims, ("Image with these errors", "Image after correction")):
        q.imshow(im, origin="lower", extent=[2.6, -2.6, -2.6, 2.6], cmap="inferno", vmin=-0.05 * top, vmax=top)
        q.set(title=title, xlabel="offset [arcsec]")
        q.set_yticks([-2, 0, 2])
        q.set_xticks([2, 0, -2])
    save(fig, "how_phase_errors")


# ---------------------------------------------------------------------------------------------------------------------
# 2. The loop
# ---------------------------------------------------------------------------------------------------------------------
def arrow(ax, a, b, color=MAIN):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_width=0.22,head_length=0.42", mutation_scale=17, lw=1.7,
                                 color=color, shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt"))


def step(ax, x, y, w, h, number, title, text):
    """One numbered box of the flow chart."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.16", fc="white", ec=ACCENT, lw=1.5))
    label = ax.text(0, 0, title, fontsize=12, weight="bold", color=MAIN, va="center")
    size = label.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    r, line = 0.19, y + h - 0.36
    left = x + w / 2 - (size.width + 2 * r + 0.12) / 2
    ax.add_patch(Circle((left + r, line), r, fc=ACCENT, ec="none"))
    ax.text(left + r, line - 0.015, str(number), fontsize=10, weight="bold", color="white", ha="center",
            va="center")
    label.set_position((left + 2 * r + 0.12, line))
    ax.text(x + w / 2, y + (h - 0.5) / 2, text, ha="center", va="center", fontsize=10.6, color=INK, linespacing=1.3)


def figure_loop():
    fig = plt.figure(figsize=(9.4, 4.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 14.1), ylim=(0, 6.08))
    ax.axis("off")
    ax.text(7.05, 5.8, "Main phase stages 2 and 3", ha="center", va="center", fontsize=13, weight="bold", color=MAIN)

    def note(x, y, text, **kw):
        ax.text(x, y, text, ha="center", va="center", fontsize=10.8, color=MAIN, **kw)
    w, h, wide = 2.42, 1.5, 3.7
    top, low = 3.95, 1.05
    xs = [0.05 + k * (w + (14.0 - 5 * w) / 4) for k in range(5)]
    x7, x8 = 6.15, 0.75
    step(ax, xs[0], top, w, h, 1, "Sky model", "from the last\nretained CLEAN")
    step(ax, xs[1], top, w, h, 2, "Measure", "noise, model power,\nphase changes")
    step(ax, xs[2], top, w, h, 3, "List intervals", "within scans,\nper scan or per EB")
    step(ax, xs[3], top, w, h, 4, "SNR gate", "median predicted\nSNR \u2265 5")
    step(ax, xs[4], top, w, h, 5, "Held-out test", "solve on one half,\nscore on the other")
    step(ax, xs[4], low, w, h, 6, "Decide", "improvement above\nits uncertainty?")
    step(ax, x7, low, wide, h, 7, "Apply and reimage", "solve on all data, image a copy,\nveto if peak/RMS falls")
    step(ax, x8, low, wide, h, 8, "Final CLEAN", "use the last retained data\nafter any extra stages")
    y = top + h / 2
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w + 0.05, y), (b - 0.05, y))
    mid, y = xs[4] + w / 2, low + h / 2
    arrow(ax, (mid, top - 0.05), (mid, low + h + 0.05))
    arrow(ax, (xs[4] - 0.05, y), (x7 + wide + 0.05, y))
    arrow(ax, (x7 - 0.05, y), (x8 + wide + 0.05, y))
    note((xs[4] + x7 + wide) / 2, y + 0.27, "yes", weight="bold")
    note((x7 + x8 + wide) / 2, y + 0.27, "veto or limit")
    # The next stage, above, and the end of the main loop, below.
    for x0, y0, x1, y1, bend, shift, text in (
            (x7 + wide / 2, low + h + 0.05, xs[0] + w / 2, top - 0.05, (top + low + h) / 2 - 0.12, 0.26,
             "After a successful stage 2, try stage 3"),
            (mid, low - 0.05, x8 + wide / 2, low - 0.05, 0.62, -0.28,
             "No usable trial or too little improvement ends the main loop")):
        ax.plot([x0, x0, x1], [y0, bend, bend], color=MAIN, lw=1.7, solid_joinstyle="miter")
        arrow(ax, (x1, bend - 0.018), (x1, y1))
        note((x0 + x1) / 2, bend + shift, text)
    save(fig, "how_loop", vector=True)


# ---------------------------------------------------------------------------------------------------------------------
# 3. Too short, too long: the trade-off
# ---------------------------------------------------------------------------------------------------------------------
N_ANT, N_INT, DT = 16, 192, 6.0
SIGMA, RMS = 1.2, np.deg2rad(32)
LENGTHS = [1, 3, 6, 12, 24, 48, 96]


def trial(seed):
    rng = np.random.default_rng(seed)
    phi = atmosphere(rng, N_ANT, N_INT, RMS)
    return phi, observe(rng, phi, SIGMA)


def full_solution(y, n):
    t = np.arange(N_INT) + 0.5
    groups = np.arange(N_INT) // n
    t_sol = np.array([t[groups == k].mean() for k in range(groups.max() + 1)])
    sol = solve(y, groups)
    return t, t_sol, sol


def figure_tradeoff():
    phi, y = trial(5)
    ant = 7
    true = phi[ant] - phi[0]                               # solutions are relative to the reference antenna
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for q, n, title in zip(ax, (1, 12, 96), ("Too short: follows the noise", "Balanced", "Too long: misses the changes")):
        t, t_sol, sol = full_solution(y, n)
        est = interpolate(t, t_sol, sol)[ant]
        est += 2 * np.pi * np.round((true.mean() - est.mean()) / (2 * np.pi))
        q.plot(t * DT / 60, np.rad2deg(true), color="#a9a79f", lw=3, label="true phase")
        q.plot(t * DT / 60, np.rad2deg(est), color=MAIN, lw=1.5 if n > 1 else 1.0, label="solution, interpolated")
        q.set(title=title, xlabel="time [min]")
        q.text(0.02, 0.03, f"interval {n * DT:.0f} s" if n * DT < 300 else f"interval {n * DT / 60:.1f} min",
               transform=q.transAxes, color=SOFT, fontsize=9)
        q.grid(axis="y", color=GRID, lw=0.7)
    ax[0].set_ylabel("phase of one antenna [deg]")
    ax[0].legend(loc="upper left", fontsize=8.5)
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.22 * (hi - lo))
    save(fig, "how_interval")


# ---------------------------------------------------------------------------------------------------------------------
# 4. The held-out test
# ---------------------------------------------------------------------------------------------------------------------
def held_out_curves(n_trial=24):
    """Per interval: loss on the solved data, loss on the other half (loss-corrected), true loss."""
    t = np.arange(N_INT) + 0.5
    even = np.arange(N_INT) % 2 == 0
    every = np.ones(N_INT, bool)
    rate = np.sqrt((N_ANT - 1) / SIGMA ** 2)                   # SNR of one integration
    rows = {n: [] for n in LENGTHS}
    for seed in range(n_trial):
        phi, y = trial(100 + seed)
        clean = np.exp(1j * (phi[:, None, :] - phi[None, :, :]))
        for n in LENGTHS:
            if n == 1:
                continue
            _, t_sol, sol = full_solution(y, n)
            est = interpolate(t, t_sol, sol)
            a, p = coherence_loss(y, est, every)
            b, _ = coherence_loss(clean, est, every)
            groups = np.arange(N_INT) // n
            num = den = 0.0
            for train in (even, ~even):
                part = np.where(train, y, 0)
                ts = np.array([t[(groups == k) & train].mean() for k in range(groups.max() + 1)])
                e = interpolate(t, ts, solve(part, groups))
                c, d = coherence_loss(y, e, ~train)
                num += abs(c)
                den += d
            ts = np.arange(groups.max() + 1) * n + n / 2.0
            k = np.clip(np.searchsorted(ts, t) - 1, 0, max(ts.size - 2, 0))
            if ts.size > 1:
                f = np.clip((t - ts[k]) / (ts[k + 1] - ts[k]), 0, 1)
                kappa = np.mean(f ** 2 + (1 - f) ** 2)
            else:
                kappa = 1.0
            corr = kappa * (casa_loss(rate * np.sqrt(n / 2)) - casa_loss(rate * np.sqrt(n)))
            rows[n].append((-np.log(abs(a) / p), -np.log(num / den) - float(corr), -np.log(abs(b) / p)))
    return {n: np.array(v) for n, v in rows.items() if v}


def figure_held_out():
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.7), gridspec_kw={"width_ratios": [1.12, 1], "wspace": 0.24})
    q = ax[0]
    q.axis("off")
    q.set(xlim=(0, 12.4), ylim=(-0.15, 6.4))
    q.set_title("Solve on one half, score on the other")
    for y0, first, name in ((4.1, True, "A"), (1.35, False, "B")):
        q.text(0.0, y0 + 1.42, f"Direction {name}", weight="bold", fontsize=9.5)
        for k in range(12):
            train = (k % 2 == 0) == first
            q.add_patch(Rectangle((k * 1.0 + 0.1, y0), 0.86, 0.72, fc=MAIN if train else "white",
                                  ec=MAIN if train else ACCENT, lw=1.6))
            q.text(k + 0.53, y0 + 0.36, "solve" if train else "score", ha="center", va="center", fontsize=6.3,
                   color="white" if train else INK)
        for g in range(2):
            q.plot([g * 6 + 0.1, g * 6 + 5.96], [y0 + 1.02] * 2, color=SOFT, lw=1.2)
            for e in (g * 6 + 0.1, g * 6 + 5.96):
                q.plot([e, e], [y0 + 0.9, y0 + 1.02], color=SOFT, lw=1.2)
            q.text(g * 6 + 3.03, y0 + 1.12, "one solution interval", ha="center", fontsize=8, color=SOFT)
    arrow(q, (0.1, 0.62), (12.0, 0.62), color=SOFT)
    q.text(6.0, 0.12, "time: one box is one integration", ha="center", fontsize=8.6, color=SOFT)

    curves = held_out_curves()
    n = np.array(sorted(curves))
    T = n * DT
    mean = np.array([curves[k].mean(axis=0) for k in n])
    q = ax[1]
    q.plot(T, mean[:, 2], color="#a9a79f", lw=5, solid_capstyle="round", label="true loss")
    q.plot(T, mean[:, 0], color=MAIN, marker="o", ms=5.5, label="scored on the solved data")
    q.plot(T, mean[:, 1], color=ACCENT, marker="s", ms=5.5, ls=(0, (3, 1.1)), label="held out, loss-corrected")
    q.set_xscale("log")
    q.set_xticks([18, 36, 72, 144, 288, 576], ["18 s", "36 s", "72 s", "2.4 min", "4.8 min", "9.6 min"])
    q.minorticks_off()
    q.set(xlabel="solution interval", ylabel="log loss", title="Why the halves matter")
    q.grid(axis="y", color=GRID, lw=0.7)
    q.legend(loc="upper left", fontsize=8.7)
    q.axhline(0, color=SOFT, lw=1.0, zorder=0)
    q.set_ylim(min(0, mean.min() * 1.15), mean.max() * 1.1)
    save(fig, "how_held_out")
    return T, mean


# ---------------------------------------------------------------------------------------------------------------------
# 5, 6. TW Hya: what is measured, and the decisions
# ---------------------------------------------------------------------------------------------------------------------
TICKS = ([6, 60, 600, 4268], ["6 s", "1 min", "10 min", "EB"])


def time_axis(q, label):
    q.set_xscale("log")
    q.set_xticks(*TICKS)
    q.minorticks_off()
    q.set_xlabel(label)
    q.grid(axis="y", color=GRID, lw=0.7)


def load():
    with open(os.path.join(OUT, "justification.json"), encoding="utf-8") as fh:
        return {s["stage"]: s for s in json.load(fh)["stages"]}


def figure_measured():
    sel = load()[2]["selection"]
    m = sel["measured"]
    cand = [c for c in sel["candidates"]]
    T = np.array([c["T_s"] for c in cand])
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.3), gridspec_kw={"wspace": 0.34})
    d = m["D_eff"]
    tau, D, e = (np.array(d[k]) for k in ("tau_s", "D", "sigma_D"))
    q = ax[0]
    q.errorbar(tau, D, e, fmt="o", ms=4, color=MAIN, elinewidth=0.9, label="measured")
    x = np.geomspace(6, 4300, 100)
    q.plot(x, m["D_fit"]["amplitude"] * x ** m["D_fit"]["beta"], color=INK, lw=1.5, label="power law")
    time_axis(q, "time difference $\\tau$")
    q.set(ylabel="$D(\\tau)$ [rad$^2$]", title="How fast the phase changes", ylim=(-0.005, None))
    q.legend(loc="upper left")
    q = ax[1]
    # G1 pools the positive predictions. Its median differs from both
    # the median of antenna medians and the continuous-coverage estimate.
    per_ant = np.array([c["g1"]["antenna_snr_median_by_id"] for c in cand], dtype=float)
    q.plot(T, per_ant, color=TINT, lw=1)
    q.plot([], [], color=TINT, lw=1.4, label="per-antenna medians")
    q.plot(T, [c["g1"]["snr_median"] for c in cand], color=MAIN, marker="o", ms=4, label="G1 median")
    q.axhline(5, color=ACCENT, lw=1.8)
    q.text(4300, 4.2, "gate: 5", ha="right", va="top", color=INK, fontsize=9)
    time_axis(q, "solution interval $T$")
    q.set_yscale("log")
    q.set(ylabel="predicted SNR of a solution", title="How strong a solution is")
    q.set_yticks([2, 5, 10, 30, 100, 300], ["2", "5", "10", "30", "100", "300"])
    q.minorticks_off()
    q.legend(loc="upper left")
    q = ax[2]
    at, th, v = (np.array([c[k] for c in cand]) for k in ("V_atm", "V_th", "V_pred"))
    q.plot(T, at, color=THIRD, marker="o", ms=4, lw=1.5, label="phase changes left")
    q.plot(T, th, color=ACCENT, marker="s", ms=4, lw=1.5, ls=(0, (3, 1.1)), label="noise of the solutions")
    q.plot(T, v, color=INK, marker="o", ms=5, label="sum $\\sigma_\\phi^2(T)$")
    time_axis(q, "solution interval $T$")
    q.set(ylabel="predicted variance [rad$^2$]", title="Which intervals look best", ylim=(0, None))
    q.legend(loc="upper right")
    save(fig, "how_twhya_measured")


def figure_decisions():
    stages = load()
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.5), gridspec_kw={"wspace": 0.26})
    for q, k in zip(ax, (2, 3)):
        sel = stages[k]["selection"]
        ev = [c for c in sel["candidates"] if c.get("evaluated")]
        x = np.arange(len(ev))
        imp = 1e3 * np.array([c["g2"]["improvement_corr"] for c in ev])
        sig = 1e3 * np.array([c["g2"]["sigma"] for c in ev])
        chosen = [c["label"] for c in ev].index(sel["chosen"])
        for i in x:
            on = i == chosen
            q.errorbar(i, imp[i], sig[i], fmt="o", ms=10 if on else 7, color=MAIN if on else OTHER, elinewidth=2,
                       capsize=0, zorder=3)
        q.axhline(0, color=SOFT, lw=1.2)
        q.annotate("chosen: accepted", (chosen, imp[chosen] + sig[chosen]), xytext=(0, 7),
                   textcoords="offset points", ha="center", fontsize=9, weight="bold")
        q.set_xticks(x, [f"{c['T_s']:.1f} s" if c["label"][0].isdigit() else
                         {"scan": "one scan", "EB": "one EB"}[c["label"]] for c in ev])
        q.set_xlim(-0.6, len(ev) - 0.4)
        q.set_ylim(min(0, (imp - sig).min()) - 0.06 * (imp + sig).max(), 1.2 * (imp + sig).max())
        q.set(title=f"Stage {k}", xlabel="solution interval", ylabel="improvement $\\Delta$ [$10^{-3}$]")
        q.grid(axis="y", color=GRID, lw=0.7)
        q.text(-0.55, 0, "no change", ha="left", va="bottom", fontsize=8.6, color=SOFT)
    save(fig, "how_twhya_decisions")


# ---------------------------------------------------------------------------------------------------------------------
# 7. The common phase
# ---------------------------------------------------------------------------------------------------------------------
def figure_common_phase():
    err = np.deg2rad([38.0, 6.0, -9.0, 14.0, -15.0, 2.0, -6.0, 9.0])
    sol = err - err[0]                                      # as gaincal writes them: the reference antenna is 0
    c = float(np.angle(np.sum(np.exp(1j * sol))))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.12})
    for q, left, title in ((ax[0], err - sol, "Reference antenna at zero"), (ax[1], err - (sol - c), "Mean at zero")):
        q.axis("off")
        q.set(xlim=(-3.4, 2.6), ylim=(-1.75, 1.65))
        q.set_title(title)
        ang = np.linspace(np.pi * 0.62, -np.pi * 0.62, err.size)
        px, py = 1.9 * np.cos(ang) - 0.2, 1.25 * np.sin(ang)
        for x, y in zip(px, py):
            q.plot([-1.9, x], [0, y], color=ACCENT if abs(left[0]) > np.deg2rad(20) else OTHER,
                   lw=2.6 if abs(left[0]) > np.deg2rad(20) else 1.4,
                   zorder=1)
        for k, (x, y) in enumerate(zip(px, py)):
            q.plot(x, y, "o", ms=17, color=MAIN, zorder=2)
            q.text(x, y, "ref" if k == 0 else "", ha="center", va="center", color="white", fontsize=7.6, zorder=3)
        q.plot(-1.9, 0, "o", ms=17, mfc="white", mec=INK, mew=1.5, zorder=2)
        q.text(-2.18, 0, "no solution", ha="right", va="center", fontsize=8.8)
        q.text(0.15, -1.68, f"phase error left on these baselines: {abs(np.rad2deg(left[0])):.0f} deg",
               ha="center", fontsize=9.2)
    save(fig, "how_common_phase")


if __name__ == "__main__":
    figure_phase_errors()
    figure_loop()
    figure_tradeoff()
    print(np.round(figure_held_out()[1], 4))
    figure_measured()
    figure_decisions()
    figure_common_phase()
