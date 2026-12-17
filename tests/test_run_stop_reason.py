"""Pure tests of the end-of-run stop_reason."""
from __future__ import annotations

from ajisai.core import run_stop_reason

LOOP = "the limit of 3 phase stages was reached"


def test_no_constants_stage_leaves_the_loop_text():
    stages = [{"stage": 1, "decision": "apply", "reason": "ok"}]
    assert run_stop_reason(LOOP, stages, {"attempted": False, "reason": "no constants stage"}) == LOOP
    assert run_stop_reason(LOOP, [], None) == LOOP


def test_constants_stage_not_applied():
    stages = [{"stage": 4, "decision": "skip", "reason": "G2 did not accept", "constants": True}]
    out = run_stop_reason(LOOP, stages, {"attempted": False, "reason": "the constants stage was not applied"})
    assert out == (f"the constants stage (stage 4) was not applied: G2 did not accept "
                   f"(the loop of short phase stages had ended: {LOOP})")


def test_resolve_not_applied():
    stages = [{"stage": 4, "decision": "apply", "reason": "r", "constants": True},
              {"stage": 5, "decision": "stop", "reason": "DR fell", "constants": True, "resolve": 1}]
    out = run_stop_reason(LOOP, stages, {"reason": "re-solve 1 not accepted: DR fell"})
    assert out.startswith("re-solve 1 of the constants (stage 5) was not applied: DR fell (the loop")
    assert out.endswith(LOOP + ")")


def test_last_resolve_applied_names_the_cap():
    cap = "the limit of 2 re-solves was reached"
    stages = [{"stage": 4, "decision": "apply", "reason": "r", "constants": True},
              {"stage": 5, "decision": "apply", "reason": "r", "constants": True, "resolve": 1}]
    out = run_stop_reason(LOOP, stages, {"reason": cap})
    assert out == f"{cap}; stage 5, the last, was applied (the loop of short phase stages had ended: {LOOP})"


def test_loop_text_already_naming_the_end_is_kept_and_idempotent():
    stages = [{"stage": 4, "decision": "skip", "reason": "G2 did not accept", "constants": True}]
    once = run_stop_reason(LOOP, stages, None)
    assert run_stop_reason(once, stages, None) == once
    assert run_stop_reason("", stages, None) == "the constants stage (stage 4) was not applied: G2 did not accept"
