"""Recompute controller decisions on observed practice paths, entirely offline."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .decisions import recording
from .episode import _controls_match, drift_limit, validate
from .fast_start import solve
from .model import Frame, parse_charge_drift_m
from .tasks import TASKS

DATA = Path(__file__).resolve().parents[1] / "practice"
NAMES = tuple(t.removeprefix("try-hunt-") for t in TASKS)


class RecordedScope:
    """Return the next recorded observation only for a matching request."""

    def __init__(self, name):
        if name not in NAMES:
            raise ValueError(name)
        self.directory = DATA / name
        self.rows = json.loads((self.directory / "observations.json").read_text())
        self.task = "try-hunt-" + name
        self.index = self.frames = self.alarms = 0
        self.state = self.latest = None
        self.trace = self
        self.decisions = {}

    def log(self, kind, **fields):
        if kind == "decision":
            self.decisions[fields["name"]] = fields["output"]

    def _next(self, image, settings):
        if self.index == len(self.rows):
            raise ValueError("Requested an extra observation")
        row = self.rows[self.index]
        if image != ("image" in row):
            raise ValueError(f"Unexpected acquisition type at observation {self.index + 1}")
        if not _controls_match(row["controls"], settings):
            changed = {k: (v, row["controls"].get(k)) for k, v in settings.items()
                       if not _controls_match(row["controls"], {k: v})}
            raise ValueError(f"Requested and recorded controls differ at {self.index + 1}: {changed}")
        self.index += 1
        self.alarms += int(row["readouts"]["touchAlarm"])
        self.state = row
        return row

    def tick(self, seconds, **settings):
        return self._next(False, settings)

    def capture(self, *, settle_seconds=0, **settings):
        row = self._next(True, settings)
        self.frames += 1
        name = f"{self.frames:02d}.png"
        if row["image"] != name:
            raise ValueError("Out of order images")
        pixels = cv2.imread(str(self.directory / name), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.shape != (768, 1024) or pixels.dtype != np.uint16:
            raise ValueError(f"Expected a 16-bit SEM frame at {name}")
        self.latest = Frame(pixels, row)
        return self.latest

    def clear_charging(self, tolerance):
        if self.state["readouts"]["charging"] or (
            parse_charge_drift_m(self.state) > drift_limit(self.task, tolerance)
        ):
            raise ValueError("No recorded charge recovery available")
        return False


def replay(name):
    scope = RecordedScope(name)
    with recording(scope):
        target = solve(scope.task, scope, "crossover", wires=name.startswith("track-"))
    if scope.index != len(scope.rows) or target.frame is not scope.latest:
        raise ValueError("The solver did not finish on the final exposure")
    return validate(scope.task, target, scope.state, scope.alarms), scope


def check(actual, scope, record):
    expected = record["answer"]
    if scope.frames != record["frames"] or actual.keys() != expected.keys() or not all(
        math.isclose(actual[k], v, rel_tol=1e-8, abs_tol=1e-12) for k, v in expected.items()
    ):
        raise ValueError(f"Replay mismatch for {scope.task}: {actual} vs {record}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=NAMES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    names = (args.task,) if args.task else NAMES
    results = {name: replay(name) for name in names}
    records = json.loads((DATA / "answers.json").read_text())
    total = accepted = 0
    for name, (answer, scope) in results.items():
        check(answer, scope, records[name])
        accepted += records[name]["first_accepted"]
        total += scope.frames
        print(f"{name:16} {scope.frames:2} frames  {answer}")
        if name == "track-crack":
            d = scope.decisions
            x, y = (d["asic.wide_proposal"][k] for k in ("x", "y"))
            shift = math.hypot(x - answer["x"], y - answer["y"]) * 1e9
            print(f"  Minimum initial wire signal/noise {min(d['asic.wires']['snr_y']):.2f}")
            before = d["asic.wires"]["snr_y"][:2]
            after = d["asic.pair"]["snr_y"]
            for offset, low, high in zip((-45, 45), before, after, strict=True):
                print(f"  Fine wires at {offset:+} µm, initial {low:.2f}, adjusted {high:.2f}")
            print(f"  Wide to final displacement {shift:.2f} nm")
    print(f"{len(results)} {'answer' if len(results) == 1 else 'answers'} reproduced from {total} frames.")
    print(f"Recorded practice first answers accepted: {accepted}/{len(results)}. No new grading.")


if __name__ == "__main__":
    main()
