"""Offline observations and first-answer evaluations. No service calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .model import Frame


def events(path):
    with (Path(path) / "events.jsonl").open() as handle:
        for line in handle:
            yield json.loads(line)


def observation(row):
    """Only fields available to the operator at this point in the trajectory."""
    return {k: row[k] for k in ("controls", "readouts", "run", "image") if k in row}


def frames(path):
    for row in events(path):
        if row["event"] != "frame":
            continue
        with Image.open(Path(path) / row["image"]) as im:
            pixels = np.array(im)
        if pixels.shape != (768, 1024) or pixels.dtype != np.uint16:
            raise ValueError(f"Invalid SEM frame {row['image']}")
        yield Frame(pixels, {k: row[k] for k in ("controls", "readouts", "run")})


def transitions(path):
    """Yield state/action/next-state triples. None means no subsequent observation."""
    obs = action = None
    for row in events(path):
        kind = row["event"]
        if kind in ("initial", "applied", "ticked", "frame"):
            after = observation(row)
            if action is not None:
                yield obs, action, after
            obs, action = after, None
        elif kind in ("set", "wait", "submit"):
            payload = {"set": "values", "wait": "seconds", "submit": "answer"}[kind]
            action = {"type": kind, payload: row[payload]}
            if kind == "submit":
                # The overlay is a policy output and never an observation.
                obs = {**obs, **observation(row)}
    if action is not None:
        yield obs, action, None


def summarize(path, *, verify_images=True):
    rows = list(events(path))
    result = summarize_events(rows)
    if verify_images:
        result["frames"] = sum(1 for _ in frames(path))
    return result


def summarize_events(rows):
    initial = rows[0]
    by_name = {r["event"]: r for r in rows}
    last = next((r["run"] for r in reversed(rows) if "run" in r), {})
    verdict = next((r for r in rows if r["event"] == "verdict"), None)
    closed = by_name.get("closed", by_name.get("detached", {}))
    stopped = by_name.get("stopped", {})
    status = closed.get("status")
    observed = by_name.get("opened", {}).get("tries")
    allocated = sorted(
        {
            r["tries"]
            for r in rows
            if r["event"] in {"reconcile", "opened", "closed", "detached"}
            and r["tries"] >= initial["attempt"]
        }
    )
    if verdict is not None:
        outcome = "correct" if verdict["correct"] else "wrong"
    elif (
        (status or "").startswith("budget-")
        or stopped.get("code") == "budget_spent"
        or stopped.get("error") == "BudgetExhausted"
    ):
        outcome = "budget"
    elif stopped.get("error") == "NoTarget":
        outcome = "abstained"
    elif (
        (closed and not observed)
        or stopped
        or "reconcile" in by_name
        or status in {"lost", "stopped"}
    ):
        outcome = "infrastructure"
    else:
        outcome = "incomplete"
    return {
        "task": initial["task"],
        "trace_id": initial.get("trace_id"),
        "requested_try": initial["attempt"],
        "attempt": observed,
        "server_try_at_close": closed.get("tries"),
        "allocated_tries": allocated,
        "frames": sum(r["event"] == "frame" for r in rows),
        "elapsed": rows[-1]["elapsed"],
        "outcome": outcome,
        "status": status,
        "submitted": "submit" in by_name,
        "correct": verdict["correct"] if verdict else None,
        "reward": int(verdict["correct"]) if verdict else None,
        "score": verdict["score"] if verdict else None,
        "reason": (verdict or stopped).get("reason")
        or stopped.get("code")
        or stopped.get("error"),
        "last_counters": last,
    }


def scorecard(records):
    """Report first responses per opened try and count connection failures separately."""
    counts = Counter(r["outcome"] for r in records)
    tries = {r["attempt"] for r in records if r["attempt"] is not None}
    labels = {}
    for row in records:
        if row["attempt"] is not None and row["correct"] is not None:
            labels.setdefault(row["attempt"], row["correct"])
    return {
        "invocations": len(records),
        "server_try_ids_seen": sorted(
            {i for r in records for i in r["allocated_tries"]}
        ),
        "opened_tries": len(tries),
        "first_verdicts": len(labels),
        "correct": sum(labels.values()),
        "wrong": len(labels) - sum(labels.values()),
        "accuracy_on_verdicts": sum(labels.values()) / len(labels) if labels else None,
        **{
            k: counts[k]
            for k in ("infrastructure", "abstained", "budget", "incomplete")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs"))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    results = {}
    for log in sorted(args.root.rglob("events.jsonl")):
        row = summarize(log.parent)
        results.setdefault(row["task"], []).append(row)
        if not args.summary:
            print(json.dumps(row))
    if args.summary:
        print(
            json.dumps(
                {key: scorecard(rows) for key, rows in results.items()}, indent=2
            )
        )
