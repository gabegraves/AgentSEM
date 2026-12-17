"""Calibration options for practice. Preserve the standard measurement and submit paths."""

from dataclasses import replace

from . import (
    asic,
    column_projection,
    gap_particle,
    metalens,
    pad_crack,
    particles,
    practice,
)
from .calibration import SOURCE, align_five, corrections, crossover, probes
from .decisions import decision, stage, target_data
from .episode import TASK_TOLERANCE_M, _controls_match, budget, drift_limit, validate
from .model import NoTarget, parse_charge_drift_m
from .optics import align_column, reacquire, sc_swing, swing
from .server import TASKS


def first_view(task):
    if task in TASKS[:2]:
        return {
            "stageX": 0.0,
            "stageY": 0.0,
            "mag": 100,
            "res": "1024x768",
            "hv": 4000,
            "spot": 4,
        }
    if task == TASKS[2]:
        return {"mag": 100, "hv": 15000, "detector": "bse", "res": "512x384"}
    if task == TASKS[3]:
        return {"mag": 100, "hv": 10000, "res": "1024x768"}
    if task in TASKS[4:6]:
        return {
            "mag": 100,
            "hv": 15000,
            "detector": "bse",
            "spot": 6,
            "res": "1024x768",
        }
    return {"mag": 100, "hv": 1500, "spot": 3, "res": "512x384"}


class Survey:
    """Return an already acquired first view once, only on an exact settings match."""

    def __init__(self, scope, frame):
        self.scope = scope
        self.first = frame
        self.trace = scope.trace

    def capture(self, **settings):
        if self.first is not None:
            frame, self.first = self.first, None
            if self.scope.latest is frame and _controls_match(
                frame.state["controls"], settings
            ):
                return frame
        return self.scope.capture(**settings)

    def clear_charging(self, tol_m):
        return self.scope.clear_charging(tol_m)


def calibrated_position(task, target):
    """Convert final sample indices to pixel centers after all moves."""
    if task not in TASKS[2:7] or target.frame.step != 1:
        return target
    # A half-turn scan of a fixed pad places the field center at
    # (511.5, 383.5). At 1 µs, horizontal detector lag is about 0.18 px.
    dwell = target.frame.state["controls"].get("dwell")
    if not dwell:
        return target
    dx = 0.32 if dwell < 1.5e-6 else 0.5
    adjusted = replace(target, sample_offset=(dx, 0.5))
    decision(
        "stage.pixel_center",
        inputs=target_data(target),
        outputs={"offset_px": adjusted.sample_offset, "stage_xy": adjusted.xy},
    )
    return adjusted


def solve(task, scope, mode="combined", *, wires=False):
    target = _measure(task, scope, mode, wires=wires)
    return (
        calibrated_position(task, target)
        if mode in ("crossover", "projected", "ranged")
        else target
    )


def _measure(task, scope, mode, *, wires):
    if task not in TASKS:
        raise ValueError("Practice only")
    if mode == "original":
        return practice.solve(task, scope)
    stage("Joint alignment")
    initial = scope.state
    if mode == "five":
        return practice.solve_aligned(task, scope, align_five(scope.tick, initial))
    fine = mode == "ranged"
    projected = fine or mode == "projected"
    if projected:
        if initial is not None:
            raise ValueError("Projected calibration requires a fresh opening")
        mode = "crossover"
    if mode not in ("combined", "crossover"):
        raise ValueError("Unknown calibration")

    def standard(t, **values):
        # The ordinary probe sequence assumes imaging mode. A partial
        # crossover experiment can leave the tip view enabled.
        if mode == "crossover":
            values["xover"] = False
        if values.get("detector") == "etd":
            values["lowVac"] = False
        return scope.tick(max(t, 0.5), **values)

    if mode == "combined":
        if any(initial["controls"].get(k) != 0 for k in SOURCE):
            return practice.solve(task, scope)
        readings = [scope.tick(0.1, **cfg) for cfg in probes()]
    chip = wires and task in asic.TASKS
    try:
        if projected:
            adjust, samples = column_projection.align(
                scope.tick, prime_chip=chip, fine=fine
            )
        elif mode == "crossover":
            adjust, samples = crossover(scope.tick, initial, prime_chip=chip), 2
        else:
            adjust = corrections(initial, readings)
    except NoTarget as err:
        if scope.alarms or scope.state is None:
            # A refused opening write leaves no valid state for recovery.
            raise
        decision("column.repeat", inputs={"reason": str(err)}, outputs={})
        align_column(standard)
        adjust = {}
    else:
        if mode == "crossover":
            decision("column.crossover", inputs={"samples": samples}, outputs=adjust)
        else:
            decision("column.four", inputs={"samples": 4}, outputs=adjust)
    stage("Survey")
    survey = first_view(task)
    pad = task == TASKS[2]
    if chip:
        survey.update(lowVac=True, pres=80, spot=5)
        # Recalibration or a late change can leave the chamber unpumped.
        # At >=65 Pa the survey itself brings it to within 1.5 Pa of 80.
        if not adjust or (scope.state.get("readouts", {}).get("pressure") or 0.0) < 65:
            survey["settle_seconds"] = 9.0
    elif pad:
        survey.update(lowVac=True, pres=80, spot=4, res="1024x768")
    if fine:
        # Any survey without a specified spot previously inherited spot 5.
        survey.setdefault("spot", 5)
    frame = scope.capture(**survey, **adjust)
    if adjust and not survey_aligned(frame.state):
        stage("Joint alignment")
        decision("column.repeat", inputs={"reason": "alignment check"}, outputs={})
        align_column(standard)
        stage("Survey")
        if chip:
            survey["settle_seconds"] = 9.0
        frame = scope.capture(**survey)
    if not survey_aligned(frame.state):
        raise NoTarget("Column still misaligned after calibration")
    particle = task in TASKS[:2] and mode == "crossover"
    gap = task == TASKS[3] and mode == "crossover"
    if chip or pad or particle or gap or task in TASKS[6:8]:
        scope.trace.log(
            "alignment",
            transmission=frame.ro["gunTransmission"],
            swing=frame.ro["panel"]["apMeta"],
            sc_swing=sc_swing(frame.state),
        )
        stage("Detection")
        if particle:
            target = particles.resolve_particle(task, frame, scope)
            if task == TASKS[0] and not _ready(task, scope, target):
                target = practice.finish_target(task, scope, target)
                return replace(target, sample_offset=(0.5, 0.5))
            return target
        if chip:
            return solve_wires(task, scope, frame)
        if gap:
            target, orientation = gap_particle.locate(
                frame, scope.capture, triangle=True
            )
            target, focused = _focus_gap(scope, target, orientation)
            if not focused:
                return practice.finish_target(task, scope, target)
        elif pad:
            target = pad_crack.survey_trench(frame, scope.capture)
            if target is None:
                # The conventional ETD survey needs its original vacuum,
                # field, and dose even after a failed low vacuum zoom.
                frame = scope.capture(
                    **first_view(task),
                    stageX=0.0,
                    stageY=0.0,
                    lowVac=False,
                    srot=0.0,
                    dwell=1e-6,
                    spot=5,
                )
                return practice.solve_aligned(task, Survey(scope, frame), frame.state)
        else:
            target = metalens._solve_patch(
                task.removeprefix("try-hunt-"), frame, scope.capture, compact=True
            )
            if task == TASKS[7]:
                return practice.finish_target(task, scope, target)
        if _ready(task, scope, target):
            decision(
                "detector.selected", inputs={"task": task}, outputs=target_data(target)
            )
            return target
        return practice.finish_target(task, scope, target)
    return practice.solve_aligned(task, Survey(scope, frame), frame.state)


def survey_aligned(state):
    # A nonzero stigmator reading at 100x is too coarse to certify alignment.
    # Keep the separate 2000x check in align_five for direct meter tests.
    try:
        return (
            state["readouts"]["gunTransmission"] >= 0.98
            and sc_swing(state) == 0.0
            and swing(state) <= 0.7
        )
    except (NoTarget, KeyError):
        return False


def _ready(task, scope, target):
    # A physical confirmation does not mean we have enough resolution or
    # charge stability to submit this exact exposure. Use the normal finishing
    # procedure when the target needs zoom, recovery, recentering or focus.
    if scope.latest is not target.frame or scope.alarms:
        raise NoTarget("Stale or unsafe verified view")
    budget(scope.state, submitting=True)
    if (
        target.frame.step != 1
        or target.frame.ro.get("charging")
        or parse_charge_drift_m(scope.state) > drift_limit(task, TASK_TOLERANCE_M[task])
    ):
        return False
    try:
        validate(task, target, scope.state, scope.alarms)
    except NoTarget:
        return False
    return True


def _focus_gap(scope, initial, orientation):
    target, focused = gap_particle.focus_gap(initial, orientation, scope.capture)
    if not focused and scope.latest is not initial.frame:
        # Restore the verified view after a declined pair. Do not match
        # a template against a charged, washed-out image.
        scope.clear_charging(TASK_TOLERANCE_M[TASKS[3]])
        c = initial.frame.state["controls"]
        restored = scope.capture(
            **{k: c[k] for k in ("focus", "stigX", "stigY", "stageX", "stageY")}
        )
        target = reacquire(initial, restored)
    # Bank contrast alone cannot certify the local focus of a particle.
    if not focused:
        target = replace(target, pre_tuned=False)
    return target, focused


def solve_wires(task, scope, frame):
    pair = asic.quick_pair(frame)
    if pair:
        zoom, terraces = frame, list(pair)
    else:
        zoom, terraces = asic.layout(frame, scope.capture)
    target = asic.wire_target(task, zoom, terraces, scope.capture)
    if target is not None and _ready(task, scope, target):
        decision(
            "detector.selected", inputs={"task": task}, outputs=target_data(target)
        )
        return target
    if target is None:
        # Weak harmonics can coexist with a clear seam. Preserve that geometry
        # and estimate both pitches after conventional focusing.
        target = asic.search_layers(task, zoom, terraces, scope.capture)
    return practice.finish_target(task, scope, target)
