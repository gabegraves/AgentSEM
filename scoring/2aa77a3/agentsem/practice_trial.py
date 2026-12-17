"""One fresh zero-point practice trial via the Harbor sidecar only."""

import os
import time
from contextlib import closing
from pathlib import Path

import cv2
import httpx
from semtwin import Client, TwinError

from .decisions import recording, stage
from .episode import Instrument, Trajectory
from .model import NoTarget
from .optics import align_column
from .practice import solve_aligned
from .server import TASKS, contract, owned, retry


def run(client, task, root):
    if task not in TASKS:
        raise ValueError("Practice only")
    before = retry(client.challenge, task, read=True)
    contract(before, task)
    if (
        before.get("session")
        or before["status"] == "open"
        or retry(client.sessions, read=True)
    ):
        raise RuntimeError("Practice session already in use")
    attempt = before["tries"] + 1
    trace = Trajectory(root, task, attempt, defer_images=True)
    trace.log("opening", task=task, attempt=attempt, brief=before["brief"])
    scope = None
    with recording(trace):
        try:
            # A proxy start allocates one fresh practice try, even after a solved run.
            # Only retry an explicit refusal. Never retry an ambiguous start or answer.
            started = retry(client.start, task, attempts=2)
            session = owned(client, task)
            desc = retry(client.challenge, task, read=True)
            contract(desc, task)
            if (
                session is None
                or started.id != session.id
                or desc["session"] != session.id
                or desc["tries"] != attempt
                or desc["attempts_left"] != desc["budget"]["attempts"]
            ):
                raise RuntimeError("Practice ownership or attempt mismatch")
            trace.log("opened", tries=attempt)
            # Harbor sidecar proxies HTTP only and rejects /stream; keep streaming off here.
            scope = Instrument(session, task, trace, use_stream=False)
            stage("Joint alignment")
            aligned = align_column(scope.tick)
            target = solve_aligned(task, scope, aligned)
            stage("Answer check")
            start = time.monotonic()
            answer, current = scope._checked_answer(task, target)
            stage("Submission")
            trace.log("submit", answer=answer, **current)
            result = session.submit(**answer)
            duration = time.monotonic() - start
            trace.log(
                "verdict",
                **{
                    key: result.get(key)
                    for key in ("correct", "reason", "score", "status", "attempts_left")
                },
                time_upper_s=current["run"]["time_used"] + duration,
            )
        except NoTarget as exc:
            trace.log("stopped", error=type(exc).__name__, reason=str(exc))
        except (TwinError, httpx.TransportError) as exc:
            status = getattr(exc, "status", None)
            trace.log(
                "stopped",
                error=type(exc).__name__,
                status=status,
                code=getattr(exc, "code", None),
            )
            if status != 403:
                raise
        finally:
            if scope is not None:
                scope.close()
            # The sidecar separately finalizes, signs and closes only its own trial.
            trace.flush()


def main():
    task = os.environ["SEM_TASK"]
    endpoint = os.environ["SEM_PROXY_URL"]
    if endpoint != "http://sem-proxy:8090" or os.getuid() == 0:
        raise RuntimeError("Expected non-root Harbor trial")
    if any(
        os.environ.get(k)
        for k in ("SEM_VERIFIER_HMAC_KEY", "SEMTWIN_KEY", "SEMTWIN_UPSTREAM_KEY")
    ):
        raise RuntimeError("Unexpected credentials inside agent")
    root = Path("/logs/agent/practice")
    root.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(1)
    with closing(Client(endpoint, "local-sidecar", timeout=155)) as client:
        run(client, task, root)


if __name__ == "__main__":
    main()
