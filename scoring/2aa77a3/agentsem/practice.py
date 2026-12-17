"""Run one fresh practice try at a time. No scored execution mode."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import httpx
from semtwin import TwinError

from . import asic, mems, metalens, particles
from .decisions import decision, recording, stage, target_data
from .episode import TASK_TOLERANCE_M, Instrument, Trajectory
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
from .replay import scorecard, summarize
from .server import MEASURE, TASKS, audit, connect, contract, owned, readiness, retry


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
    # Guard against tune() walking off a already-sharp focus peak (e.g. patch-etched/12: 128 -> 51).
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


def close_trial(client, task, sid=None):
    s = owned(client, task)
    if s is not None:
        if sid is not None and sid != s.id:
            raise RuntimeError("Session changed during practice")
        retry(s.give_up)

    if owned(client, task) is not None:
        raise RuntimeError("Practice session still open")
    row = retry(client.challenge, task, read=True)
    return {
        "gave_up": s is not None,
        **{k: row[k] for k in ("status", "tries", "attempts_left", "score")},
    }


def open_trial(client, task, d, attempts, trace):
    """A refused restart may have already allocated a new try without an engine."""
    for i in range(attempts):
        contract(d, task)
        action = "start" if d["status"] in ("available", "open") else "restart"
        trace.log("request", action=action, previous_try=d["tries"])
        try:
            return client.request("POST", f"/v1/challenges/{task}/{action}").json()[
                "id"
            ]
        except (httpx.TransportError, TwinError) as e:
            d = retry(client.challenge, task, read=True)
            trace.log(
                "reconcile",
                tries=d["tries"],
                status=d["status"],
                http=getattr(e, "status", None),
                has_session=bool(d.get("session")),
            )
            if d["status"] == "open" and d["session"]:
                return d["session"]
            if isinstance(e, httpx.TransportError) or getattr(e, "status", None) in (
                502,
                504,
                524,
            ):
                # A delayed start must be reconciled rather than replayed.
                for delay in (2, 5, 10):
                    time.sleep(delay)
                    current = retry(client.challenge, task, read=True)
                    if current["status"] == "open" and current.get("session"):
                        return current["session"]
                raise
            if i + 1 == attempts or getattr(e, "status", None) not in (429, 503):
                raise
            time.sleep(max(e.retry_after or 0, min(30, 5 * 2**i)))


def run_one(client, task, root, attempts, records=None):
    if task not in TASKS:
        raise ValueError("Practice only")
    d = retry(client.challenge, task, read=True)
    contract(d, task)
    if d.get("session") or retry(client.sessions, read=True):
        raise RuntimeError("Operator already in use")
    if d["status"] not in (
        "open",
        "available",
        "failed",
        "solved",
        "abandoned",
        "budget-time",
        "budget-actions",
        "budget-dose",
    ):
        raise RuntimeError("Unavailable practice task")
    attempt = d["tries"] + int(d["status"] != "open")
    # A refused start may leave no actual try. Keep every request in its own folder.
    base = Path(root) / task / str(attempt)
    if base.exists():
        base.rename(base.with_name(f"{attempt}-prior-{time.time_ns()}"))
    trace = Trajectory(root, task, attempt, defer_images=True)
    trace.log(
        "opening",
        task=task,
        brief=d.get("brief"),
        attempt=attempt,
        challenge={
            k: d[k]
            for k in (
                "id",
                "title",
                "specimen",
                "answer",
                "scoring",
                "start",
                "timing",
                "clock",
                "tries",
                "attempts_left",
            )
            if k in d
        },
        budget=d["budget"],
        answer_format=d["answer_format"],
        locked=d["locked"],
    )
    with recording(trace):
        return _execute(client, task, d, attempts, trace, attempt, records)


def _execute(client, task, d, attempts, trace, attempt, records):
    correct = False
    sid = None
    scope = None
    try:
        sid = open_trial(client, task, d, attempts, trace)
        s = owned(client, task)
        if s is None or s.id != sid:
            raise RuntimeError("Practice identity mismatch")
        now = retry(client.challenge, task, read=True)
        contract(now, task)
        if (
            now["tries"] != attempt
            or now["session"] != s.id
            or now["attempts_left"] != now["budget"]["attempts"]
        ):
            raise RuntimeError("Unexpected run state")
        trace.log("opened", tries=now["tries"])
        scope = Instrument(s, task, trace)
        target = solve(task, scope)
        stage("Answer check")
        result = scope.submit(now, target)
        correct = result["correct"]
    except (TwinError, httpx.TransportError, NoTarget) as e:
        trace.log(
            "stopped",
            error=type(e).__name__,
            status=getattr(e, "status", None),
            code=getattr(e, "code", None),
            reason=str(e) if isinstance(e, NoTarget) else None,
        )
        print(
            type(e).__name__,
            getattr(e, "status", None),
            str(e) if isinstance(e, NoTarget) else "",
            flush=True,
        )
    except Exception as error:
        trace.log("interrupted", error=type(error).__name__)
        raise
    finally:
        if scope is not None:
            scope.close()
        stage("Cleanup")
        try:
            try:
                summary = close_trial(client, task, sid)
            except Exception as error:
                trace.log(
                    "cleanup_failed",
                    error=type(error).__name__,
                    code=getattr(error, "code", None),
                )
                raise
            trace.log("detached" if summary["status"] == "open" else "closed", **summary)
            print(task, summary, flush=True)
        finally:
            trace.flush()
        if records is not None:
            records.append(summarize(trace.path, verify_images=False))
    return correct and summary["status"] == "solved"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--task", choices=TASKS)
    mode.add_argument("--all", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--attempts",
        type=int,
        default=4,
        help="maximum attempts to open a session after explicit refusals",
    )
    args = parser.parse_args(argv)
    if min(args.attempts, args.repeats) < 1:
        parser.error("counts must be positive")
    cv2.setNumThreads(1)
    client = connect()
    try:
        if args.probe:
            return 0 if readiness(client, args.attempts) else 1
        audit(client)
        if args.audit:
            return 0
        reports = {}
        try:
            for task in TASKS if args.all else (args.task,):
                reports[task] = []
                for _ in range(args.repeats):
                    run_one(client, task, "runs", args.attempts, reports[task])
        finally:
            cards = {k: scorecard(rows) for k, rows in reports.items()}
            print(json.dumps(cards), flush=True)
            audit(client)
        if any(row["infrastructure"] for row in cards.values()):
            return 2
        return 0 if all(row["correct"] == args.repeats for row in cards.values()) else 1
    except (TwinError, httpx.TransportError, RuntimeError, ValueError) as e:
        print(
            type(e).__name__,
            getattr(e, "status", None),
            getattr(e, "code", None),
            file=sys.stderr,
        )
        return 2
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
