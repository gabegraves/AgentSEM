"""Practice records on disk are authoritative. Labels and sync receipts live separately."""

import hashlib
import io
import json
import logging
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from semtwin import view8

from .replay import summarize_events
from .server import TASKS

LOG = logging.getLogger(__name__)
EMPTY = {"label": None, "notes": "", "step": None, "revision": 0}
PRIVATE = {
    "authorization",
    "password",
    "headers",
    "cookie",
    "secret",
    "apikey",
    "session",
    "sessionid",
    "teamcode",
    "key",
    "token",
    "accesstoken",
    "semtwinkey",
    "semtwinteamcode",
    "langfusesecretkey",
    "langfusepublickey",
}


def public_fields(x):
    if isinstance(x, dict):
        return {
            k: public_fields(v)
            for k, v in x.items()
            if re.sub("[^a-z0-9]", "", k.lower()) not in PRIVATE
        }
    if isinstance(x, list):
        return [public_fields(v) for v in x]
    return x


def image_name(row):
    if row["event"] == "proposal":
        return "target.png"
    if row["event"] == "frame":
        name = row["image"]
        if not re.fullmatch(r"[0-9]+\.png", name):
            raise ValueError("Unexpected frame name")
        return name


def preview(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode == "RGB":
            return raw
        buf = io.BytesIO()
        Image.fromarray(view8(np.asarray(image))[0]).save(buf, format="PNG")
        return buf.getvalue()


@dataclass
class Run:
    path: Path
    rows: list
    id: str
    summary: dict
    digest: str

    @classmethod
    def read(cls, path):
        data = (path / "events.jsonl").read_bytes()
        # A recorder can still be writing the final line.
        complete = data[: data.rfind(b"\n") + 1]
        rows = [public_fields(json.loads(line)) for line in complete.splitlines()]
        if (
            not rows
            or rows[0]["event"] != "opening"
            or rows[0]["task"] != path.parent.name
        ):
            raise ValueError("No valid opening record")
        first = rows[0]
        # Folders are renamed when the service refuses a restart. Keep review links stable.
        tid = (
            first.get("trace_id")
            or hashlib.sha256(complete.split(b"\n", 1)[0]).hexdigest()[:32]
        )
        if not re.fullmatch("[0-9a-f]{32}", tid):
            raise ValueError("Invalid trace ID")
        stage = "Connection"
        for row in rows:
            stage = row.setdefault(
                "stage",
                {
                    "initial": "Calibration",
                    "alignment": "Survey",
                    "check": "Answer check",
                    "proposal": "Answer check",
                    "submit": "Submission",
                    "closed": "Cleanup",
                    "detached": "Cleanup",
                }.get(row["event"], stage),
            )
            image_name(row)
        return cls(
            path,
            rows,
            tid,
            summarize_events(rows),
            hashlib.sha256(complete).hexdigest(),
        )

    def image(self, index):
        name = image_name(self.rows[index])
        if not name or (self.path / name).is_symlink():
            raise FileNotFoundError
        return (self.path / name).read_bytes()

    def describe(self, label, url, full=False):
        d = {k: self.summary[k] for k in ("task", "attempt", "outcome", "frames")}
        d.update(
            id=self.id, started=self.rows[0]["utc"], annotation=label, langfuse=url
        )
        if full:
            d.update(
                events=[], summary=self.summary, brief=self.rows[0].get("brief") or ""
            )
            for i, row in enumerate(self.rows):
                item = dict(row)
                if image_name(row):
                    base = f"/api/traces/{self.id}/images/{i}/"
                    item.update(preview=base + "preview", raw=base + "raw")
                d["events"].append(item)
        return d


class Conflict(Exception):
    pass


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / ".reviews.sqlite3"
        self.cache = {}
        self.lock = threading.Lock()
        with closing(self.connect()) as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS reviews(
                id TEXT, revision INTEGER, label TEXT, notes TEXT, step INTEGER, saved REAL,
                PRIMARY KEY(id,revision));
              CREATE TABLE IF NOT EXISTS synced(
                id TEXT PRIMARY KEY, digest TEXT, revision INTEGER, url TEXT, count INTEGER);
            """)

    def connect(self):
        db = sqlite3.connect(self.db)
        db.row_factory = sqlite3.Row
        return db

    def runs(self):
        with self.lock:
            current = {}
            for task in TASKS:
                for file in (self.root / task).glob("*/events.jsonl"):
                    try:
                        if file.resolve() != file:
                            continue
                        stat = file.stat()
                        key = (file, stat.st_mtime_ns, stat.st_size)
                        run = self.cache.get(key) or Run.read(file.parent)
                        current[key] = run
                    except (ValueError, OSError, KeyError, TypeError) as e:
                        LOG.warning("Unable to read %s (%s)", file, type(e).__name__)
            self.cache = current
            return sorted(
                current.values(), key=lambda r: r.rows[0]["utc"], reverse=True
            )

    def annotation(self, tid):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT revision,label,notes,step FROM reviews WHERE id=? ORDER BY revision DESC LIMIT 1",
                (tid,),
            ).fetchone()
            return dict(row or EMPTY)

    def save(self, run, data):
        rev, label, notes, step = (
            data.get("revision"),
            data.get("label"),
            data.get("notes"),
            data.get("step"),
        )
        if (
            type(rev) is not int
            or rev < 0
            or label not in (None, "pass", "fail", "defer")
            or not isinstance(notes, str)
            or (
                step is not None
                and (type(step) is not int or not 0 <= step < len(run.rows))
            )
        ):
            raise ValueError("Invalid review")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            latest = db.execute(
                "SELECT coalesce(max(revision),0) FROM reviews WHERE id=?", (run.id,)
            ).fetchone()[0]
            if latest != rev:
                raise Conflict
            db.execute(
                "INSERT INTO reviews VALUES(?,?,?,?,?,?)",
                (run.id, rev + 1, label, notes, step, time.time()),
            )
        return {"label": label, "notes": notes, "step": step, "revision": rev + 1}

    def receipt(self, tid):
        with closing(self.connect()) as db:
            return dict(
                db.execute("SELECT * FROM synced WHERE id=?", (tid,)).fetchone() or {}
            )

    def mark(self, run, rev, url):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO synced VALUES(?,?,?,?,?)",
                (run.id, run.digest, rev, url, len(run.rows)),
            )
