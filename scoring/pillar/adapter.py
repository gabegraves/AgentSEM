"""Official identity adapter for the P46 acquisition. Only the current run's images enter the estimates."""

import math

import contingency
from agentsem import fast_start
from agentsem.episode import budget, validate
from agentsem.model import NoTarget, parse_charge_drift_m
from agentsem.server import TASKS
from checks import CONE, require
from grid import measure_burst
from once import OfficialScope

from pillar_burst import BurstInstrument, Estimate, ca, recording


class Scope(BurstInstrument, OfficialScope):
    def __init__(self, *args):
        super().__init__(*args)
        self.maps = []

    def capture(self, **settings):
        f = super().capture(**settings)
        if contingency.has_optics(f):
            self.maps.append(f)
        return f


def current(scope):
    require(scope.official == CONE and scope.task == TASKS[8], "Wrong official solver")
    scope._verify_session(scope.session, scope.task)
    state = scope.state
    budget(state, submitting=True)
    r = state["readouts"]
    c = state["controls"]
    require(
        scope.latest is not None
        and scope.latest.state is state
        and not scope.alarms
        and not scope.reordered
        and not r["touchAlarm"]
        and r["beam"]
        and not r.get("charging")
        and not r["scan"]["frozen"]
        and not any(c.get(k) for k in ("xover", "wobble", "tvScan", "reduced"))
        and parse_charge_drift_m(state) <= 15e-9,
        "Invalid live endpoint",
    )
    return state


def commit_choice(scope, value, label, reason=None, **details):
    state = current(scope)
    require(math.isfinite(value) and 0 < value < math.pi / 2, "Invalid SI angle")
    scope.trace.log(
        "choice",
        source=label,
        primary=label == "p46_midpoint",
        reason=reason,
        value=value,
        **details,
    )
    return {"value": float(value)}, state, label


def optical(scope, reason):
    current(scope)
    option = contingency.consider(
        CONE, scope.maps, exhausted=True, mode="measured_or_guess"
    )
    if option is None:
        raise NoTarget("No admissible map or all-blurred fallback")
    return commit_choice(
        scope, option.value_rad, option.source, reason, pillars=option.pillars
    )


def saved(scope, target, reason):
    current(scope)
    f = target.frame
    sig = Estimate()
    try:
        with recording(sig):
            measured, _ = ca._measure_inlens_taper(f)
        width = sig.signal["sig_rec_nm"]
        if (
            measured != target.value
            or width is None
            or not 0 < width <= 7
            or f.ro.get("charging")
            or parse_charge_drift_m(f.state) > 5e-9
        ):
            raise NoTarget("Invalid central observation")
        answer = validate(scope.task, target, f.state, scope.alarms)
    except NoTarget as exc:
        return optical(scope, str(exc))
    return commit_choice(
        scope,
        answer["value"],
        "saved_centre_100k",
        reason,
        measurement_frame=f.ro["scan"]["frame"],
    )


def choose(scope, desc):
    # An interrupted request, alarm or incomplete scan must escape without a guess.
    try:
        center = fast_start.solve(scope.task, scope, "projected", wires=False)
    except NoTarget as exc:
        if not str(exc).startswith(
            (
                "No isolated pillars detected in 50kX InLens locator frame",
                "InLens pillar frame has insufficient rim contrast",
                "Could not isolate pillar top core in InLens frame",
                "Centered pillar too close to InLens frame border",
                "No valid rim peak range in InLens radial profile",
                "No valid outer moat range in InLens radial profile",
                "InLens rim peak prominence too low",
                "No rising inner edge range in InLens radial profile",
                "No centered pillar detected in InLens frame",
            )
        ):
            raise
        return optical(scope, str(exc))
    current(scope)
    if center.frame is not scope.latest:
        raise NoTarget("Stale central observation")
    try:
        chosen = measure_burst(scope, desc, center)
    except NoTarget as exc:
        if str(exc) not in (
            "P46 insufficient valid pillars",
            "No sharp 12k frame for the lattice",
            "P46 lattice axes disagree",
            "P46 raster overlap",
            "P46 site outside test array",
            "No measured array boundary",
            "Unexpected first pillar",
        ):
            raise
        return saved(scope, center, str(exc))
    current(scope)
    try:
        if chosen.frame is scope.latest:
            answer, _ = scope._checked_answer(scope.task, chosen)
        else:
            require(chosen is scope.completed_burst, "Unrecognized grid endpoint")
            answer = validate(scope.task, chosen, chosen.frame.state, scope.alarms)
            scope.trace.log(
                "check",
                measurement_frame=chosen.frame.ro["scan"]["frame"],
                alarms=scope.alarms,
                from_wait=True,
                **scope.state,
            )
    except NoTarget as exc:
        if str(exc) not in (
            "Insufficient local edge sharpness",
            "Target below 15 sampled pixels",
            "Target extends past image frame bounds",
        ):
            raise
        return saved(scope, center, str(exc))
    return commit_choice(scope, answer["value"], "p46_midpoint")
