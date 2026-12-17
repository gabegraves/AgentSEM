"""Preview SEM scoring offline. A live start and answer require one named task twice."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

import cv2
import httpx

from . import practice
from .decisions import recording, stage
from .episode import TASK_TOLERANCE_M, Instrument, Trajectory, budget
from .server import MEASURE, TASKS, connect, retry

SCORE_ROOT = Path.home() / ".local" / "share" / "agentsem" / "scoring"

# Closed set: adding a practice solver does not authorize another scoring task.
_MEASUREMENT_ERROR = {
    "try-hunt-particle-size": 0.04,
    "try-hunt-patch-unetched": 0.03,
    "try-hunt-cone-angle": 0.10,
}
_SOLVERS = {
    "hunt-particle-find": "try-hunt-particle-find",
    "hunt-particle-size": "try-hunt-particle-size",
    "hunt-pad-crack": "try-hunt-pad-crack",
    "hunt-gap-particle": "try-hunt-gap-particle",
    "hunt-track-crack": "try-hunt-track-crack",
    "hunt-track-short": "try-hunt-track-short",
    "hunt-patch-etched": "try-hunt-patch-etched",
    "hunt-patch-unetched": "try-hunt-patch-unetched",
    "hunt-cone-angle": "try-hunt-cone-angle",
}
_LIMITS = {"time": 600, "actions": 150, "attempts": 1, "dose": None}


def _plan(task):
    if _SOLVERS.get(task) not in TASKS:
        raise ValueError("Unknown scoring task")
    solver = _SOLVERS[task]
    measure = solver in MEASURE
    return {
        "task": task,
        "solver": solver,
        "budget": _LIMITS,
        "answer": "measure" if measure else "locate",
        "unit": MEASURE.get(solver, "m"),
        "tolerance": _MEASUREMENT_ERROR[solver]
        if measure
        else TASK_TOLERANCE_M[solver],
        "tolerance_unit": "relative" if measure else "m",
    }


def _contract(row, task, sid=None):
    plan = _plan(task)
    fmt = row["answer_format"]
    expected = (
        [("value", "SI")] if plan["answer"] == "measure" else [("x", "m"), ("y", "m")]
    )
    if (
        row["id"] != task
        or row.get("playtest")
        or row["restart"] is not False
        or row["budget"] != _LIMITS
        or row["timing"] != "wall"
        or row["clock"]["mode"] != "simulated"
        or row["scoring"]["custom"] is not False
        or row["scoring"]["base"] != 1000
        or not row["scoring"]["formula"]
        or row["scoring"]["formula"] == "0"
        or row["answer"] != plan["answer"]
        or fmt["type"] != plan["answer"]
        or [(f["name"], f["unit"]) for f in fmt["fields"]] != expected
        or fmt["tolerance"] != plan["tolerance"]
        or fmt["tolerance_unit"] != plan["tolerance_unit"]
        or row["status"] != ("available" if sid is None else "open")
        or row.get("session") != sid
        or row["tries"] != int(sid is not None)
        or row["attempts_left"] != 1
    ):
        raise ValueError("Unexpected scoring contract or attempt state")


def _check_open(client, task, sid):
    _contract(retry(client.challenge, task, attempts=3, read=True), task, sid)
    sessions = retry(client.sessions, attempts=3, read=True)
    if len(sessions) != 1 or sessions[0].id != sid or sessions[0].challenge != task:
        raise RuntimeError("Scoring session mismatch")
    return sessions[0]


class _ScoreTrace(Trajectory):
    _tasks = _SOLVERS


class _ScoreInstrument(Instrument):
    """Keep the real session identity on every request, bypassing practice retries."""

    def __init__(self, session, task, trace, *, use_stream=True):
        self._sid = session.id
        super().__init__(session, task, trace, use_stream=False)
        if self.state["run"]["actions_used"] != 0:
            raise RuntimeError("Scoring session already used")
        if use_stream:
            self._start_stream()

    def _verify_session(self, session, task):
        if task not in _SOLVERS or session.challenge != task or session.id != self._sid:
            raise ValueError("Wrong scoring session")

    def _call(self, fn, *args, read=False, **kwargs):
        self._verify_session(self.session, self.task)
        if read:
            return retry(fn, *args, attempts=3, read=True, **kwargs)
        budget(self.state, submitting=True)  # waits cost time but no action
        return fn(*args, **kwargs)


def _execute(client, task, root, *, confirm):
    plan = _plan(task)
    if confirm != task:
        raise ValueError("Confirm exactly one named scoring task")
    me = client.me()
    event = me["competition"]
    if (
        me["kind"] != "agent"
        or event["slug"] != "sem-defect-hunt"
        or event["state"] != "open"
    ):
        raise ValueError("Expected an agent in the open SEM Defect Hunt")
    row = client.challenge(task)
    _contract(row, task)
    if client.sessions():
        raise RuntimeError("Operator already in use")

    # Exclusive directory creation happens before the first POST. Never rotate or
    # overwrite it, even if start timed out and the server still looks available.
    trace = _ScoreTrace(root, task, 1, defer_images=True)
    trace.log(
        "opening",
        **plan,
        attempt=1,
        answer_format=row["answer_format"],
        scoring=row["scoring"],
    )
    scope = None
    with recording(trace):
        try:
            trace.log("request", action="start")
            started = client.start(task)
            sid = started.id
            if (
                not isinstance(sid, str)
                or not sid
                or started.challenge["id"] != task
                or started.challenge.get("playtest")
                or started.challenge.get("restart")
                or started.clock != row["clock"]
            ):
                raise RuntimeError("Unexpected start response")
            session = _check_open(client, task, sid)
            trace.log("opened", tries=1)
            scope = _ScoreInstrument(session, task, trace)
            target = practice.solve(plan["solver"], scope)
            stage("Answer check")
            _check_open(client, task, sid)
            answer, state = scope._checked_answer(plan["solver"], target)
            stage("Submission")
            trace.log("submit", answer=answer, **state)
            result = session.submit(**answer)
            verdict = {
                k: result[k]
                for k in ("correct", "score", "reason", "status", "attempts_left")
            }
            trace.log("verdict", **verdict)
            receipt = {"task": task, "answer": answer, **verdict}
            (trace.path / "receipt.json").write_text(
                json.dumps(receipt, allow_nan=False) + "\n"
            )
            if verdict["attempts_left"] != 0 or verdict["status"] != (
                "solved" if verdict["correct"] else "failed"
            ):
                raise RuntimeError("Unexpected scoring receipt")
            return receipt
        except Exception as error:
            trace.log(
                "stopped",
                error=type(error).__name__,
                status=getattr(error, "status", None),
            )
            raise
        finally:
            if scope is not None:
                scope.close()
            trace.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", choices=_SOLVERS, action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="offline preview (default)"
    )
    mode.add_argument(
        "--start-and-submit",
        choices=_SOLVERS,
        action="append",
        metavar="TASK",
        help="irreversible, only with explicit owner approval for this exact --task",
    )
    args = parser.parse_args(argv)
    if args.task and len(args.task) != 1:
        parser.error("Name only one task")
    if not args.start_and_submit:
        print(
            json.dumps(
                {"dry_run": True, "plans": [_plan(t) for t in args.task or _SOLVERS]}
            )
        )
        return 0
    if args.start_and_submit != args.task:
        parser.error("Repeat the single --task ID with --start-and-submit")
    cv2.setNumThreads(1)
    try:
        with closing(connect()) as client:
            receipt = _execute(
                client,
                args.task[0],
                SCORE_ROOT,
                confirm=args.start_and_submit[0],
            )
        print(json.dumps(receipt))
        return 0 if receipt["correct"] else 1
    except (httpx.TransportError, RuntimeError, ValueError, KeyError, OSError) as error:
        print(
            type(error).__name__, "Check the run record. Do not retry.", file=sys.stderr
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
