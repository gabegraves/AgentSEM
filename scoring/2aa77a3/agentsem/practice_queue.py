"""Single-operator practice queue. A dry run makes no network requests."""

import argparse
import time
from contextlib import closing
from pathlib import Path

from .board import SLUGS, connect, head
from .practice import run_one
from .server import audit
from .server import connect as instrument


def select(root, revision):
    with closing(connect(root)) as db:
        return db.execute(
            "SELECT * FROM queue WHERE state='waiting' AND revision=? ORDER BY id LIMIT 1",
            (revision,),
        ).fetchone()


def claim(root, job, revision):
    with closing(connect(root)) as db, db:
        return (
            db.execute(
                """UPDATE queue SET state='running', started=?, tested=?
         WHERE id=? AND state='waiting' AND revision=?
         AND NOT EXISTS(SELECT 1 FROM queue WHERE state='running')""",
                (time.time(), revision, job, revision),
            ).rowcount
            == 1
        )


def finish(root, job, outcome, reason=None, trace=None):
    with closing(connect(root)) as db, db:
        db.execute(
            "UPDATE queue SET state=?, finished=?, reason=?, trace=? WHERE id=? AND state='running'",
            (outcome, time.time(), reason, trace, job),
        )


def dispatch(root, revision, client, run=run_one):
    job = select(root, revision)
    if not job or job["task"] not in SLUGS or not claim(root, job["id"], revision):
        return "idle"
    records = []
    outcome = "unknown"
    try:
        run(client, "try-hunt-" + job["task"], root, 1, records)
        outcome = records[0]["outcome"]
        return outcome
    finally:
        record = records[0] if records else {}
        finish(root, job["id"], outcome, record.get("reason"), record.get("trace_id"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run-one", action="store_true")
    args = p.parse_args()
    root = Path("runs")
    revision = head()
    job = select(root, revision)
    print("Next for current revision:", job["task"] if job else "none")
    if args.dry_run or not job:
        return
    with closing(instrument()) as client:
        if audit(client)["sessions"]:
            raise SystemExit("Operator in use")
        try:
            print(dispatch(root, revision, client))
        finally:
            audit(client)


if __name__ == "__main__":
    main()
