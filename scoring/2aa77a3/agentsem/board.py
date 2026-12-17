"""Local experiment log. Specialists can request practice but cannot trigger it here."""

import argparse
import json
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

from .replay import scorecard
from .server import TASKS

SLUGS = tuple(k.removeprefix("try-hunt-") for k in TASKS)
KINDS = (
    "assigned",
    "started",
    "result",
    "discovery",
    "blocked",
    "review",
    "request",
    "merged",
)
FAMILIES = (
    "Particles",
    "Particles",
    "MEMS",
    "MEMS",
    "ASIC",
    "ASIC",
    "Metalens",
    "Metalens",
    "Metalens",
)


def connect(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / ".experiments.sqlite3", timeout=15)
    db.row_factory = sqlite3.Row
    db.executescript("""
    CREATE TABLE IF NOT EXISTS messages(
      id INTEGER PRIMARY KEY, utc REAL, task TEXT, kind TEXT, message TEXT,
      evidence TEXT, revision TEXT, recipient TEXT);
    CREATE TABLE IF NOT EXISTS queue(
      id INTEGER PRIMARY KEY REFERENCES messages, task TEXT, revision TEXT,
      state TEXT, started REAL, finished REAL, tested TEXT, trace TEXT, reason TEXT);
    CREATE UNIQUE INDEX IF NOT EXISTS one_operator ON queue(state) WHERE state='running';
    CREATE UNIQUE INDEX IF NOT EXISTS pending ON queue(task,revision) WHERE state='waiting';
    """)
    return db


def post(root, task, kind, message, *, revision="", evidence="", recipient=""):
    if task not in SLUGS or kind not in KINDS or recipient not in (*SLUGS, "", "all"):
        raise ValueError("Unknown task, event or destination")
    if not message.strip() or len(message) > 1600 or len(evidence) > 600:
        raise ValueError("Use a short message and a local evidence reference")
    if kind == "request" and not revision:
        raise ValueError("Practice requests need a committed candidate")
    with closing(connect(root)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if kind == "request":
            prior = db.execute(
                "SELECT id FROM queue WHERE task=? AND revision=? AND state IN ('waiting','running')",
                (task, revision),
            ).fetchone()
            if prior:
                return prior[0]
        mid = db.execute(
            "INSERT INTO messages(utc,task,kind,message,evidence,revision,recipient) VALUES (?,?,?,?,?,?,?)",
            (time.time(), task, kind, message.strip(), evidence, revision, recipient),
        ).lastrowid
        if kind == "request":
            db.execute(
                "INSERT INTO queue(id,task,revision,state) VALUES(?,?,?,'waiting')",
                (mid, task, revision),
            )
        return mid


def snapshot(root):
    from .review_store import Store

    with closing(connect(root)) as db:
        messages = [
            dict(m) for m in db.execute("SELECT * FROM messages ORDER BY id DESC")
        ]
        queue = [dict(q) for q in db.execute("SELECT * FROM queue ORDER BY id")]
    runs = Store(root).runs()
    tested = {q["trace"]: q["tested"] for q in queue if q["trace"]}
    tasks = []
    for slug, family in zip(SLUGS, FAMILIES, strict=True):
        matching = [r for r in runs if r.summary["task"] == "try-hunt-" + slug]
        results = [
            r.summary
            for r in matching
            if any(
                e["event"] in {"closed", "detached", "cleanup_failed"} for e in r.rows
            )
        ]
        accepted = [r for r in matching if r.summary["correct"] is True]
        fastest = min(
            accepted,
            key=lambda r: r.summary["last_counters"].get("time_used", float("inf")),
            default=None,
        )
        activity = [
            m
            for m in messages
            if m["task"] == slug and m["kind"] not in ("discovery", "review")
        ]
        sample = next((r for r in matching if r.summary["frames"]), None)
        tasks.append(
            {
                "task": slug,
                "family": family,
                "activity": activity[0] if activity else None,
                "stats": scorecard(results),
                "frames": sum(r.summary["frames"] for r in matching),
                "trace": sample.id if sample else None,
                "fastest": {
                    "trace": fastest.id,
                    "revision": tested.get(fastest.id),
                    "counters": fastest.summary["last_counters"],
                }
                if fastest
                else None,
            }
        )
    pilot = Path(root) / "pilot"
    matrix = pilot / "matrix.json"
    cells = []
    if matrix.is_file():
        for c in json.loads(matrix.read_text())["cells"]:
            task, model = c["task"], c["model"]
            marked = (pilot / "receipts" / task / (model + ".json")).is_file()
            scored = (pilot / "evaluation" / task / model / "evaluated.json").is_file()
            cells.append(
                {
                    "task": task,
                    "model": model,
                    "state": "evaluated"
                    if scored
                    else "received"
                    if marked
                    else "pending",
                }
            )
    return {"tasks": tasks, "messages": messages, "queue": queue, "cells": cells}


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    cmds = parser.add_subparsers(dest="command", required=True)
    msg = cmds.add_parser("post")
    msg.add_argument("task", choices=SLUGS)
    msg.add_argument("kind", choices=KINDS)
    msg.add_argument("message")
    msg.add_argument("--evidence", default="")
    msg.add_argument("--to", choices=(*SLUGS, "all"), default="")
    read = cmds.add_parser("read")
    read.add_argument("task", choices=SLUGS, nargs="?")
    read.add_argument("--after", type=int, default=0)
    args = parser.parse_args()
    if args.command == "post":
        print(
            post(
                args.root,
                args.task,
                args.kind,
                args.message,
                revision=head(),
                evidence=args.evidence,
                recipient=args.to,
            )
        )
    else:
        data = snapshot(args.root)
        if args.task:
            data["tasks"] = [t for t in data["tasks"] if t["task"] == args.task]
            data["messages"] = [
                m
                for m in data["messages"]
                if args.task in (m["task"], m["recipient"]) or m["recipient"] == "all"
            ]
        data["messages"] = [m for m in data["messages"] if m["id"] > args.after]
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
