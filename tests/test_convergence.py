"""Limit-cycle detection for observational and simulated CLEAN sequences."""
from ajisai import convergence as C

NAME = "/w/intermediate/final_clean"


def _line(i0, i1, m0, m1, p0, p1, name=NAME):
    return (f"2000-01-01 01:39:17\tINFO\tSDAlgorithmBase::deconvolve \t[{name}] iters={i0}->{i1} [{i1 - i0}], "
            f"model={m0}->{m1}, peakres={p0}->{p1}, Reached cyclethreshold.")


def test_minor_cycles_are_parsed_from_the_casa_log():
    lines = ["noise", _line(0, 281, 0.422738, -0.135441, 0.0144427, 0.00246101),
             _line(281, 495, -0.121, 0.498, 0.0183, 0.0032, name="/w/other"),
             _line(281, 495, -0.121, 0.498, 0.0183, 0.0032)]
    c = C.minor_cycles(lines, NAME)
    assert len(c) == 2 and c[0]["iters"] == 281 and c[0]["iters_done"] == 281 and c[0]["model_after"] == -0.135441
    assert c[1]["iters_done"] == 214 and sum(x["iters_done"] for x in c) == 495
    assert c[1]["peak_before"] == 0.0183 and c[1]["peak_after"] == 0.0032 and c[1]["model_before"] == -0.121


def _cycles(starts, ends, models):
    return [{"iters": 170 * (i + 1), "peak_before": s, "peak_after": e, "model_before": models[i - 1] if i else 0.4,
             "model_after": m} for i, (s, e, m) in enumerate(zip(starts, ends, models))]


def test_model_oscillation_is_caught_within_seven_cycles():
    models = [-0.135, 0.498, -0.161, 0.511, -0.167, 0.509, -0.161, 0.505]
    starts = [0.0144, 0.0183, 0.0201, 0.0219, 0.0225, 0.0233, 0.0233, 0.0234]
    ends = [0.0025, 0.0032, 0.0036, 0.0038, 0.0039, 0.0042, 0.0042, 0.0041]
    c = _cycles(starts, ends, models)
    assert C.limit_cycle(c[:6]) is None                       # 6 cycles: five steps, not yet a window of six
    d = C.limit_cycle(c[:7])
    assert d and d["kind"] == "model_oscillation" and d["cycles"] == 7 and "swung in sign" in d["reason"]
    # the late phase: +0.33 -> +0.01 -> +0.35 -> +0.00 ... is the same oscillation
    late = _cycles([0.0122] * 8, [0.0022] * 8, [0.334, 0.009, 0.346, 0.005, 0.338, 0.013, 0.352, 0.003])
    assert C.limit_cycle(late)["kind"] == "model_oscillation"


def test_a_flat_clean_with_a_steady_model_is_left_to_tclean():
    """No progress with a steady model is tclean's stopcode 4 (no change over two major cycles): the watch records
    that stop as a pathology when the residual never reached the noise floor, and does not judge it itself."""
    starts = [0.0125, 0.0121, 0.0123, 0.0119, 0.0122, 0.0120, 0.0121, 0.0123, 0.0122, 0.0119, 0.0124, 0.0122, 0.0121]
    c = _cycles(starts, [0.0022] * 13, [0.30 + 0.001 * i for i in range(13)])
    assert C.limit_cycle(c) is None
    d = C.casa_stop_pathology(4, c, floor_jy=0.3e-3)
    assert d and d["kind"] == "casa_divergence" and d["stopcode"] == 4 and "two major cycles" in d["reason"]
    assert C.casa_stop_pathology(2, c, floor_jy=0.3e-3) is None          # threshold reached: not a pathology
    assert C.casa_stop_pathology(6, c, floor_jy=0.02) is None            # lowest residual below the floor: noise


def test_healthy_and_threshold_hovering_cleans_are_not_flagged():
    # healthy: every major cycle reveals about what the minor cycle reported, the peak falls geometrically
    starts, ends, models = [], [], []
    s, m = 0.25, 0.0
    for i in range(20):
        e = 0.15 * s
        starts.append(s); ends.append(e); m += 0.05 * (0.9 ** i); models.append(m)
        s = 1.05 * e
    assert C.limit_cycle(_cycles(starts, ends, models)) is None
    # hovering at the threshold: start ~ end ~ threshold, the model creeping up by tiny amounts
    thr = 0.0002
    hov = _cycles([thr * 1.1] * 16, [thr] * 16, [0.5 + 1e-5 * i for i in range(16)])
    assert C.limit_cycle(hov) is None
    # tiny sign changes of the model (cleaning negative sidelobes) are not an oscillation
    small = _cycles([0.01 * 0.8 ** i for i in range(10)], [0.0015 * 0.8 ** i for i in range(10)],
                    [0.5 + (0.001 if i % 2 else -0.001) for i in range(10)])
    assert C.limit_cycle(small) is None


def test_observed_clean_log_is_stopped_at_cycle_seven():
    """Replay 431 minor-cycle lines from an observational CLEAN log. The detector first fires at major cycle 7
    (model_oscillation).

    The log is read from the path in the environment variable ``AJISAI_TEST_CLEAN_LOG`` and the image name tclean
    logged from ``AJISAI_TEST_CLEAN_LOG_IMAGE``; the test is skipped when either is unset or the file is missing."""
    import os, pytest
    p = os.environ.get("AJISAI_TEST_CLEAN_LOG", "")
    name = os.environ.get("AJISAI_TEST_CLEAN_LOG_IMAGE", "")
    if not p or not name:
        pytest.skip("Set AJISAI_TEST_CLEAN_LOG and AJISAI_TEST_CLEAN_LOG_IMAGE to replay an observational CLEAN log")
    if not os.path.exists(p):
        pytest.skip("the log named by AJISAI_TEST_CLEAN_LOG is not on this machine")
    cyc = C.minor_cycles(open(p).read().splitlines(), name)
    assert len(cyc) == 431
    hits = [n for n in range(1, 13) if C.limit_cycle(cyc[:n])]
    assert hits and hits[0] == 7 and C.limit_cycle(cyc[:7])["kind"] == "model_oscillation"
    assert C.limit_cycle(cyc[300:312])["kind"] == "model_oscillation"       # the late phase alone, too


def test_divergence_is_tcleans_stop_and_a_recovering_clean_is_not_stopped():
    """An observational CLEAN with start residuals 258, 48, 8.9, 2.5, 3.3, 5.2, 7.5 and 11.4 mJy stops with code 6.
    A simulated mixed-array CLEAN with small model swings (2.5 %) rises from 0.75 to 1.73 mJy and reaches its
    threshold at cycle 31. The watch records the first stop and leaves the recovering run alone."""
    starts = [0.258, 0.0479, 0.0089, 0.0025, 0.0033, 0.0052, 0.0075, 0.0114]
    ends = [0.046, 0.0084, 0.0016, 0.00062, 0.00097, 0.0013, 0.002, 0.0025]
    c = _cycles(starts, ends, [0.28, 0.47, 0.35, 0.32, 0.10, 0.31, -0.03, 0.44])
    assert C.limit_cycle(c) is None
    d = C.casa_stop_pathology(6, c, floor_jy=0.3e-3)
    assert d and d["kind"] == "casa_divergence" and "3x over its minimum" in d["reason"]
    rec_s = [0.199, 0.080, 0.031, 0.0121, 0.00452, 0.00174, 0.00075, 0.00123, 0.00142, 0.00150, 0.00173, 0.00148,
             0.00149, 0.00122, 0.00127, 0.00103, 0.00108, 0.00087, 0.00092, 0.00074, 0.00066, 0.00051, 0.00037,
             0.00032, 0.00023, 0.00024, 0.00021, 0.00016, 0.00014, 0.00009, 0.00008]
    rec_m = [0.120, 0.173, 0.196, 0.205, 0.228, 0.221, 0.2015, 0.2072, 0.1968, 0.2072, 0.1977, 0.2063, 0.1987, 0.2057,
             0.1992, 0.2052, 0.1996, 0.2048, 0.2000, 0.2039, 0.2003, 0.2029, 0.2018, 0.2033, 0.2029, 0.2043, 0.2034,
             0.2044, 0.2041, 0.2044, 0.2044]
    rec = _cycles(rec_s, [x / 2.5 for x in rec_s], rec_m)
    floor = C.noise_floor(0.0718e-3, 500)
    assert all(C.limit_cycle(rec[:n], floor_jy=floor) is None for n in range(1, len(rec) + 1))
    assert C.casa_stop_pathology(2, rec, floor_jy=floor) is None


def test_noise_floor_and_cycles_below_it_are_not_judged():
    """The watch ignores cycles that start below the largest noise peak expected in the mask (1 % false rate):
    N = 1e4 beams -> 4.9 sigma, 100 -> 3.9 sigma. A CLEAN wobbling on noise (start residual 2-4 sigma, model
    flux steps of noise) is ignored. The observed divergence starts well above the floor and is flagged."""
    assert 4.8 < C.noise_floor(1.0, 1e4) < 5.0 and 3.8 < C.noise_floor(1.0, 100) < 4.0
    sig = 0.04e-3
    starts = [10e-3, 3e-3, 1e-3, 0.4e-3, 0.16e-3, 0.12e-3, 0.14e-3, 0.17e-3, 0.11e-3, 0.15e-3, 0.13e-3, 0.16e-3,
              0.14e-3, 0.12e-3, 0.15e-3]
    ends = [s / 2.1 for s in starts]
    models = [0.17 + (0.0004 if i % 2 else -0.0004) for i in range(len(starts))]
    c = _cycles(starts, ends, models)
    floor = C.noise_floor(sig, 2000)
    assert C.limit_cycle(c, floor_jy=floor) is None
    starts_d = [0.258, 0.0479, 0.0089, 0.0025, 0.0033, 0.0052, 0.0075, 0.0114]
    d = C.casa_stop_pathology(6, _cycles(starts_d, [x / 5 for x in starts_d],
                                         [0.28, 0.47, 0.35, 0.32, 0.10, 0.31, -0.03, 0.44]),
                              floor_jy=C.noise_floor(0.056e-3, 5000))
    assert d and d["kind"] == "casa_divergence"
