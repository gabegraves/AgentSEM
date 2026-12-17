"""Budget, image quality and answer checks common to the nine tasks."""

import math

from .model import NoTarget, parse_charge_drift_m
from .optics import quality
from .tasks import MEASURE, TASKS


class BudgetExhausted(NoTarget):
    """No first-answer writes or insufficient time left."""


TASK_TOLERANCE_M = {
    TASKS[0]: 2.0e-6,   # particle-find
    TASKS[2]: 1.5e-6,   # pad-crack
    TASKS[3]: 0.45e-6,  # gap-particle
    TASKS[4]: 0.6e-6,   # track-crack
    TASKS[5]: 0.6e-6,   # track-short
    TASKS[6]: 3.0e-6,   # patch-etched
}

def drift_limit(task, tolerance_m):
    # Four archived pad views still moved >1.8 µm with 220–255 nm reported drift.
    return (0.10 if task == TASKS[2] else 0.25) * tolerance_m


def _controls_match(actual, requested):
    return not any(
        actual.get(k) != v
        and not (
            isinstance(v, (float, int))
            and isinstance(actual.get(k), (float, int))
            and math.isclose(actual[k], v, abs_tol=1e-12)
        )
        for k, v in requested.items()
    )


def budget(state, submitting=False):
    run = state["run"]
    if not (
        0 <= run["time_used"] < 580
        and 0 <= run["actions_used"] < (150 if submitting else 149)
        and run["attempts_used"] == 0
    ):
        raise BudgetExhausted("No remaining first-answer budget")
    if state["readouts"]["touchAlarm"]:
        raise NoTarget("Stage alarm")


def proposal(task, target):
    if task in MEASURE:
        return {"value": float(target.value)} if target.value is not None else {}
    x, y = target.xy
    return {"x": x, "y": y}


def validate(task, target, state, alarms=0):
    if task not in TASKS:
        raise ValueError("Practice only")
    budget(state, submitting=True)
    f = target.frame
    ro = state["readouts"]
    c = state["controls"]
    if (
        alarms
        or f.ro["touchAlarm"]
        or not ro["beam"]
        or ro["scan"]["frozen"]
        or ro["scan"]["frame"] != f.ro["scan"]["frame"]
        or f.state["controls"] != c
        or c["reduced"]
        or c["tvScan"]
        or c["wobble"]
        or c.get("xover")
        or ro["stage"] != f.ro["stage"]
    ):
        raise NoTarget("Unsafe or stale final image")
    if not (math.isfinite(target.width) and target.width >= 15 * f.step):
        raise NoTarget("Target below 15 sampled pixels")
    if not (
        target.width / 2 <= target.u <= 1024 - target.width / 2
        and target.width / 2 <= target.v <= 768 - target.width / 2
    ):
        raise NoTarget("Target extends past image frame bounds")
    min_q = 3.0 if c.get("lowVac") else 100.0
    if not quality(target) > min_q:
        raise NoTarget("Insufficient local edge sharpness")
    answer = proposal(task, target)
    if task in MEASURE:
        limit = math.pi / 2 if MEASURE[task] == "rad" else 0.0013
        if not 0 < answer.get("value", 0) < limit:
            raise NoTarget("Measurement outside SI bounds")
    elif math.hypot(target.u - 512, target.v - 384) > max(12, target.width / 4):
        raise NoTarget("Target has not been centred")
    return answer
