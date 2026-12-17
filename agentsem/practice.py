"""Task routing, measurement and target refinement."""

import math

from . import asic, mems, metalens, particles
from .decisions import decision, stage, target_data
from .episode import TASK_TOLERANCE_M
from .model import NoTarget
from .optics import (
    align_column,
    align_gun,
    align_lenses,
    quality,
    reacquire,
    reset,
    sc_swing,
    tune,
)
from .tasks import MEASURE, TASKS


def solve(task, scope):
    controls = (getattr(scope, "state", None) or {}).get("controls") or {}
    if hasattr(scope, "tick") and all(
        k in controls for k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")
    ):
        stage("Joint alignment")
        final = align_column(scope.tick)
        return solve_aligned(task, scope, final)
    stage("Reset")
    start = scope.probe(**reset())
    stage("Source alignment")
    aligned = align_gun(scope.probe, start)
    stage("Lens alignment")
    final = align_lenses(scope.tick, aligned["controls"]["mag"])
    return solve_aligned(task, scope, final)


def solve_aligned(task, scope, final):
    """Run the same measurement and focus logic after either calibration."""
    scope.trace.log(
        "alignment",
        transmission=final["readouts"]["gunTransmission"],
        swing=final["readouts"]["panel"]["apMeta"],
        sc_swing=sc_swing(final),
    )
    stage("Survey")
    decision(
        "route",
        inputs={"task": task},
        outputs={
            "detector": ("particles", "mems", "asic", "metalens")[
                min(TASKS.index(task) // 2, 3)
            ]
        },
    )
    if task in TASKS[:2]:
        target = particles.solve(task, scope.capture)
        tol = TASK_TOLERANCE_M.get(task)
        if tol is not None and scope.clear_charging(tol):
            tx, ty = target.xy
            fresh = scope.capture(
                stageX=tx,
                stageY=ty,
                mag=target.frame.ro["mag"],
                res="1024x768",
                dwell=2e-6,
            )
            target = particles.best(fresh, True)
        return target
    if task == TASKS[2]:
        detector = mems.solve
        overview = scope.capture(
            mag=100, hv=15000, detector="bse", res="512x384"
        )
    elif task == TASKS[3]:
        detector = mems.solve
        overview = scope.capture(mag=100, hv=10000, res="1024x768")
    elif task in TASKS[4:6]:
        detector = asic.solve
        overview = scope.capture(
            mag=100, hv=15000, detector="bse", spot=6, res="1024x768"
        )
    else:
        detector = metalens.solve
        overview = scope.capture(mag=100, hv=1500, spot=3, res="512x384")
    stage("Detection")
    target = detector(task, overview, scope.capture)
    return finish_target(task, scope, target)


def finish_target(task, scope, target):
    stage("Detection")
    decision("detector.selected", inputs={"task": task}, outputs=target_data(target))
    if task in MEASURE:
        return target
    x, y = target.xy
    # Preserve local texture for matching, increasing sampling for tiny targets.
    scale = min(3.0, max(1.0, 45 / target.width))
    mag = min(500000, round(target.frame.ro["mag"] * scale))
    already_centred = (
        target.frame.step == 1
        and scale <= 1.05
        and target.width >= 30
        and math.hypot(target.u - 512, target.v - 384) <= max(12, target.width / 4)
    )
    if already_centred:
        centred = target
    else:
        stage("Centering")
        decision(
            "navigate",
            inputs=target_data(target),
            outputs={"x_m": x, "y_m": y, "mag": mag},
        )
        centre = scope.capture(
            stageX=x,
            stageY=y,
            mag=mag,
            res="1024x768",
            hv=target.frame.ro["hv"],
            detector=target.frame.ro["detector"],
        )
        centred = reacquire(target, centre)
    tol = TASK_TOLERANCE_M.get(task)
    if tol is not None and scope.clear_charging(tol):
        tx, ty = centred.xy
        clean = scope.capture(
            stageX=tx,
            stageY=ty,
            mag=centred.frame.ro["mag"],
            res="1024x768",
        )
        centred = reacquire(centred, clean)
    orig_ctrl = {
        k: centred.frame.state["controls"][k]
        for k in ("focus", "stigX", "stigY")
        if k in centred.frame.state["controls"]
    }
    orig_q = quality(centred)
    tuned_frame = tune(
        scope.capture, centred, final_dwell=3e-6, fine_only=centred.pre_tuned
    )
    if tol is not None and scope.clear_charging(tol):
        tx, ty = centred.xy
        tuned_frame = scope.capture(
            stageX=tx,
            stageY=ty,
            mag=tuned_frame.ro["mag"],
            res="1024x768",
            dwell=3e-6,
        )
    final = reacquire(centred, tuned_frame)
    min_q = 3.0 if final.frame.state["controls"].get("lowVac") else 100.0
    tuned_q = quality(final)
    if orig_ctrl and orig_q > min_q and tuned_q < min_q:
        tx, ty = centred.xy
        restored = scope.capture(
            stageX=tx,
            stageY=ty,
            mag=tuned_frame.ro["mag"],
            res="1024x768",
            dwell=3e-6,
            **orig_ctrl,
        )
        restored_target = reacquire(centred, restored)
        restored_q = quality(restored_target)
        decision(
            "focus.revert",
            inputs={"orig_q": round(orig_q, 2), "tuned_q": round(tuned_q, 2), "min_q": min_q},
            outputs={"restored_q": round(restored_q, 2), "orig_ctrl": orig_ctrl},
        )
        final = restored_target
        tuned_frame = restored
    # Re-center once if charge-drift decay or tuning shifted the target past the centering bar.
    if math.hypot(final.u - 512, final.v - 384) > max(10, final.width / 5):
        fx, fy = final.xy
        centered_frame = scope.capture(
            stageX=fx,
            stageY=fy,
            mag=tuned_frame.ro["mag"],
            res="1024x768",
            dwell=3e-6,
        )
        final = reacquire(final, centered_frame)
    return final
