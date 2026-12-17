"""Budgeted, serial instrument I/O and local practice trajectory."""

import hashlib
import json
import math
import platform
import time
import uuid
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from semtwin import view8

from .decisions import stage
from .model import Frame, NoTarget, parse_charge_drift_m
from .optics import align_gun, quality
from .server import MEASURE, TASKS, contract, retry, verify_session
from .stream import StreamReceiver


class BudgetExhausted(NoTarget):
    """No first-answer writes or insufficient time left."""


TASK_TOLERANCE_M = {
    TASKS[0]: 2.0e-6,   # particle-find
    TASKS[2]: 1.5e-6,   # pad-crack
    TASKS[3]: 0.45e-6,  # gap-particle
    TASKS[4]: 0.6e-6,   # track-crack
    TASKS[5]: 0.6e-6,   # track-short
    TASKS[6]: 3.0e-6,   # patch-etched
}

def drift_limit(task, tolerance_m):
    # Four archived pad views still moved >1.8 µm with 220–255 nm reported drift.
    return (0.10 if task == TASKS[2] else 0.25) * tolerance_m


_RES_PIXELS = {
    "128x96": 128 * 96,
    "256x192": 256 * 192,
    "512x384": 512 * 384,
    "1024x768": 1024 * 768,
}


def estimate_frame_time(res, dwell):
    """Real Virtual SEM simulated frameTime law (saves redundant GET /state round-trips)."""
    px = _RES_PIXELS.get(res)
    if px is None or not (isinstance(dwell, (int, float)) and dwell > 0):
        return None
    val = (px / (1024.0 * 768.0)) * (1.300 + 0.4777 * math.log(float(dwell) / 1e-6))
    return max(0.015, val)


def _is_resolution_stuck(image, step):
    """Detect a stale raster whose pixel blockiness disagrees with controls.res."""
    if image.shape != (768, 1024):
        return False
    if step >= 2:
        diffs = np.abs(image[:, 0::2].astype(np.int32) - image[:, 1::2].astype(np.int32))
        return float(np.median(diffs)) > 1.0 and float((diffs > 0).mean()) > 0.50
    return (
        np.array_equal(image[:, 0::2], image[:, 1::2])
        and np.array_equal(image[0::2, :], image[1::2, :])
        and float(image.std()) > 50.0
    )


def _ordered_settings(settings):
    # A detector can be refused if the panel has not yet applied the
    # vacuum change, even with both fields present in the same request.
    if "lowVac" in settings and "detector" in settings:
        return {"lowVac": settings["lowVac"], **settings}
    return settings


def _controls_match(actual, requested):
    return not any(
        actual.get(k) != v
        and not (
            isinstance(v, (float, int))
            and isinstance(actual.get(k), (float, int))
            and math.isclose(actual[k], v, abs_tol=1e-12)
        )
        for k, v in requested.items()
    )


def budget(state, submitting=False):
    run = state["run"]
    if not (
        0 <= run["time_used"] < 580
        and 0 <= run["actions_used"] < (150 if submitting else 149)
        and run["attempts_used"] == 0
    ):
        raise BudgetExhausted("No remaining first-answer budget")
    if state["readouts"]["touchAlarm"]:
        raise NoTarget("Stage alarm")


def proposal(task, target):
    if task in MEASURE:
        return {"value": float(target.value)} if target.value is not None else {}
    x, y = target.xy
    return {"x": x, "y": y}


def validate(task, target, state, alarms=0):
    if task not in TASKS:
        raise ValueError("Practice only")
    budget(state, submitting=True)
    f = target.frame
    ro = state["readouts"]
    c = state["controls"]
    if (
        alarms
        or f.ro["touchAlarm"]
        or not ro["beam"]
        or ro["scan"]["frozen"]
        or ro["scan"]["frame"] != f.ro["scan"]["frame"]
        or f.state["controls"] != c
        or c["reduced"]
        or c["tvScan"]
        or c["wobble"]
        or c.get("xover")
        or ro["stage"] != f.ro["stage"]
    ):
        raise NoTarget("Unsafe or stale final image")
    if not (math.isfinite(target.width) and target.width >= 15 * f.step):
        raise NoTarget("Target below 15 sampled pixels")
    if not (
        target.width / 2 <= target.u <= 1024 - target.width / 2
        and target.width / 2 <= target.v <= 768 - target.width / 2
    ):
        raise NoTarget("Target extends past image frame bounds")
    min_q = 3.0 if c.get("lowVac") else 100.0
    if not quality(target) > min_q:
        raise NoTarget("Insufficient local edge sharpness")
    answer = proposal(task, target)
    if task in MEASURE:
        limit = math.pi / 2 if MEASURE[task] == "rad" else 0.0013
        if not 0 < answer.get("value", 0) < limit:
            raise NoTarget("Measurement outside SI bounds")
    elif math.hypot(target.u - 512, target.v - 384) > max(12, target.width / 4):
        raise NoTarget("Target has not been centred")
    return answer


def clean_state(state):
    return {k: state[k] for k in ("controls", "readouts", "run")}


def controller():
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    return {
        "sha256": source.hexdigest(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("semtwin", "numpy", "opencv-python-headless", "scipy")
        },
    }


class Trajectory:
    _tasks = TASKS

    def __init__(self, root, task, attempt, *, defer_images=False):
        if task not in self._tasks or not isinstance(attempt, int) or attempt < 1:
            raise ValueError("Invalid practice path")
        self.path = Path(root) / task / str(attempt)
        self.path.mkdir(parents=True, exist_ok=False)
        self.start = time.monotonic()
        self.frames = 0
        self.stage = "Connection"
        self._defer_images = bool(defer_images)
        self._pending_images: list[tuple[str, np.ndarray]] = []
        self._pending_overlay: tuple[np.ndarray, float, float, float] | None = None

    def log(self, event, **fields):
        if event == "opening":
            fields.update(trace_id=uuid.uuid4().hex, controller=controller())
        if event == "decision" and self.frames:
            fields["last_image"] = f"{self.frames:03}.png"
        row = dict(
            event=event,
            stage=self.stage,
            elapsed=time.monotonic() - self.start,
            utc=time.time(),
            **fields,
        )
        with (self.path / "events.jsonl").open("a") as out:
            print(
                json.dumps(row, allow_nan=False, default=lambda x: x.item()), file=out
            )
        print(f"{self.path} +{row['elapsed']:.1f}s {event}", flush=True)

    def _write_overlay(self, arr, x, y, w):
        image = Image.fromarray(view8(arr)[0]).convert("RGB")
        draw = ImageDraw.Draw(image)
        if all(map(math.isfinite, (x, y, w))) and w > 0:
            draw.ellipse(
                (x - w / 2, y - w / 2, x + w / 2, y + w / 2), outline="red", width=2
            )
            draw.line((512, 384, x, y), fill="yellow", width=2)
        image.save(self.path / "target.png")

    def flush(self):
        """Write any buffered frame PNGs and target overlay to disk (idempotent)."""
        pending, self._pending_images = self._pending_images, []
        for name, arr in pending:
            Image.fromarray(arr).save(self.path / name)
        overlay, self._pending_overlay = self._pending_overlay, None
        if overlay is not None:
            self._write_overlay(*overlay)

    def image(self, frame, *, sample_bits=16):
        if frame.image.shape != (768, 1024) or frame.image.dtype != np.uint16:
            raise NoTarget("Invalid acquisition")
        self.frames += 1
        name = f"{self.frames:03}.png"
        if self._defer_images:
            self._pending_images.append((name, frame.image.copy()))
        else:
            Image.fromarray(frame.image).save(self.path / name)
        self.log(
            "frame", image=name, sample_bits=sample_bits, **clean_state(frame.state)
        )

    def overlay(self, target, answer):
        x, y, w = map(float, (target.u, target.v, target.width))
        if self._defer_images:
            self._pending_overlay = (target.frame.image.copy(), x, y, w)
        else:
            self._write_overlay(target.frame.image, x, y, w)
        self.log(
            "proposal",
            image=f"{self.frames:03}.png",
            u=x,
            v=y,
            width=w,
            sampled_width=w / target.frame.step,
            quality=quality(target),
            answer=answer,
        )


class Instrument:
    _overlap_controls = False
    _verify_session = staticmethod(verify_session)
    _call = staticmethod(retry)

    def __init__(
        self, session, task, trace, *, use_stream=True, opening=None, stream_depth=16
    ):
        self._verify_session(session, task)
        self.session = session
        self.task = task
        self.trace = trace
        self.alarms = 0
        self.latest = None
        self._gun_aligned = False
        self._realigning_gun = False
        self.stream_depth = stream_depth
        self.stream_hits = 0
        self.stream_fallbacks = 0
        self._stream_late = False
        self._stream = None
        if opening is None:
            self.state = self.read()
            trace.log("initial", **self.state)
        else:
            # A fresh practice allocation can start with a crossover probe.
            # The first wait returns the full instrument state including the
            # clock. Never synthesize a state or assume starting controls.
            contract(opening, task)
            if not (
                self._overlap_controls
                and opening["session"] == session.id
                and opening["status"] == "open"
                and opening["attempts_left"] == opening["budget"]["attempts"] == 3
                and opening["budget"]["actions"] >= 2
            ):
                raise ValueError("Expected a fresh practice allocation")
            self.state = None
        if use_stream:
            self._start_stream()

    def _start_stream(self):
        if self._stream is None:
            self._stream = StreamReceiver.from_session(
                self.session, depth=self.stream_depth
            )

    def close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def _fetch_image(self, prev_frame, after, stream_mark, *, require_stream=False):
        if self._stream is not None:
            scan = after["readouts"]["scan"]
            img = self._stream.get_image(
                prev_frame=prev_frame,
                target_frame=scan["frame"],
                target_progress=scan.get("progress"),
                controls=after["controls"],
                min_seq=stream_mark,
                timeout=0.20 if self._stream_late else 0.35,
            )
            if img is not None:
                self._stream_late = False
                self.stream_hits += 1
                self._image_bits = self.stream_depth
                return img
            if require_stream:
                return None
            self._stream_late = True
            self.stream_fallbacks += 1
        self._image_bits = 16
        self.trace.log("http_image")
        return self._call(self.session.image, read=True)

    def observe(self, state):
        self.alarms += int(state["readouts"]["touchAlarm"])
        self.state = clean_state(state)
        gt = self.state["readouts"].get("gunTransmission")
        if gt is not None and float(gt) >= 0.90:
            self._gun_aligned = True
        return self.state

    def read(self):
        return self.observe(self._call(self.session.state, read=True))

    def probe(self, **settings):
        self._verify_session(self.session, self.task)
        budget(self.state)
        settings = _ordered_settings(settings)
        self.trace.log("set", values=settings)
        result = self._call(self.session.set, **settings)
        state = self.read()
        self.trace.log(
            "applied",
            applied=result["applied"],
            response={k: result[k] for k in ("ok", "applied", "errors") if k in result},
            **state,
        )
        if not result["ok"] or not _controls_match(state["controls"], settings):
            raise NoTarget("Settings refused, clamped or not applied")
        if self.alarms:
            raise NoTarget("Stage alarm")
        return state

    def _apply_without_read(self, settings):
        self._verify_session(self.session, self.task)
        budget(self.state)
        settings = _ordered_settings(settings)
        self.trace.log("set", values=settings)
        result = self._call(self.session.set, **settings)
        if not result["ok"]:
            state = self.read()
            self.trace.log(
                "applied",
                applied=result.get("applied", {}),
                response={k: result[k] for k in ("ok", "applied", "errors") if k in result},
                **state,
            )
            raise NoTarget("Settings refused, clamped or not applied")
        merged = {
            **self.state,
            "controls": {**self.state["controls"], **result.get("applied", {})},
        }
        self.trace.log(
            "applied",
            applied=result["applied"],
            response={k: result[k] for k in ("ok", "applied", "errors") if k in result},
            **merged,
        )
        return merged

    def _step(self, settings, seconds, *, ordered=False):
        if settings:
            self._apply_without_read(settings)
        return self._exposure(seconds)

    def _exposure(self, seconds, **context):
        # A repeated wait must advance beyond the stale response and its stream rows.
        frame = self.state["readouts"]["scan"]["frame"] if self.state else None
        mark = self._stream.mark() if self._stream is not None else 0
        self.trace.log("wait", seconds=seconds, **context)
        return self._call(self.session.wait, seconds), frame, mark

    def tick(self, seconds=0.1, **settings):
        """Advance simulated clock without downloading a PNG (refreshes apMeta/scMeta/drift)."""
        w, _, _ = self._step(settings, seconds)
        after = self.observe(w)
        self.trace.log("ticked", live=w.get("live"), **after)
        if settings and not _controls_match(after["controls"], settings):
            raise NoTarget("Settings refused, clamped or not applied")
        if self.alarms:
            raise NoTarget("Stage alarm")
        return after

    def act(self, name):
        """Invoke a panel action (e.g. beamOff/beamOn) on the session."""
        self._verify_session(self.session, self.task)
        budget(self.state)
        self.trace.log("act", name=name)
        result = self._call(self.session.act, name)
        self.latest = None
        self.trace.log("acted", name=name, response=result)
        return result

    def clear_charging(self, tol_m):
        """Decay active specimen charging/drift via high-pressure LoVac + spot=1 at current resolution."""
        ro = self.state.get("readouts") or {}
        drift = parse_charge_drift_m(self.state)
        if not ro.get("charging") and drift <= drift_limit(self.task, tol_m):
            return False
        controls = self.state.get("controls") or {}
        if "lowVac" not in controls or "pres" not in controls:
            return False
        stage("Charging recovery")
        orig_hv = float(controls.get("hv", 10000.0))
        orig_det = controls.get("detector", "etd")
        orig_spot = int(controls.get("spot", 4))
        orig_dwell = float(controls.get("dwell", 1e-6))
        orig_res = controls.get("res", "1024x768")
        target_drift = 0.10 * tol_m
        # Live-verified: keep orig_res unchanged at dwell=9.9e-6 (~10 frames per 25s at 1024x768 instead of
        # 42 at 512x384), preventing 126-168 stale 512x384 frames and 4-5 resolution_backlog retries on restore.
        cfg: dict[str, object] = {
            "lowVac": True,
            "pres": 150,
            "spot": 1,
        }
        if "dwell" in controls:
            cfg["dwell"] = 9.9e-6
        self.tick(25.0, **cfg)
        for _ in range(5):
            ro = self.state.get("readouts") or {}
            cur_drift = parse_charge_drift_m(self.state)
            if not ro.get("charging") and cur_drift <= target_drift:
                break
            prev_drift = cur_drift
            self.tick(25.0)
            next_drift = parse_charge_drift_m(self.state)
            if not (self.state.get("readouts") or {}).get("charging") and (
                next_drift <= target_drift
                or (next_drift <= drift_limit(self.task, tol_m) and next_drift >= prev_drift * 0.97)
            ):
                break
        restore: dict[str, object] = {
            "pres": 45,
            "spot": min(4, orig_spot),
        }
        if "dwell" in controls:
            restore["dwell"] = orig_dwell
        # Low-kV (<4 kV) + LoVac creates ~26% gas beam skirt; restore clean HiVac ETD once discharged.
        if orig_hv < 4000.0 and orig_det == "etd" and not (self.state.get("readouts") or {}).get("charging"):
            restore["lowVac"] = False
            restore["detector"] = "etd"
        # Wait >=4s (>=2 restored frames) in free simulated time so 150->45 Pa pressure & dwell=9.9us flush cleanly.
        ft_restore = estimate_frame_time(orig_res, orig_dwell) or 2.0
        self.tick(max(4.0, 2.0 * ft_restore), **restore)
        return True

    def capture(self, *, settle_seconds=0.0, ordered=False, **settings):
        prev_ctrl = self.state["controls"]
        pending = settings
        if settings:
            new_ctrl = {**prev_ctrl, **settings}
            if ("res" in settings and settings["res"] != prev_ctrl.get("res")) or (
                "dwell" in settings and settings["dwell"] != prev_ctrl.get("dwell")
            ):
                ft = estimate_frame_time(new_ctrl.get("res"), new_ctrl.get("dwell"))
                if ft is None:
                    self._apply_without_read(settings)
                    pending = {}
                    ft = self.read()["readouts"]["frameTime"]
            else:
                ft = float(self.state["readouts"]["frameTime"])
        else:
            ft = float(self.state["readouts"]["frameTime"])

        scan = self.state["readouts"].get("scan") or {}
        mode_changed = any(
            k in settings and settings[k] != prev_ctrl.get(k)
            for k in ("hv", "detector", "lowVac", "mag")
        )
        if "progress" in scan:
            # Clear partial in-flight raster + 1 full clean frame (plus settle margin on mode/mag shifts).
            prog = float(scan.get("progress") or 0.0)
            base_wait = ft * (1.0 - prog) + ft + (0.35 if mode_changed else 0.02)
            seconds = min(55.0, max(ft + 0.05, 2.0 * ft + 0.25 if mode_changed else base_wait, base_wait))
        else:
            seconds = ft + 0.15

        # A change of chamber pressure can outlast a complete raster.
        # Wait on the wide field instead of irradiating the zoomed site.
        w, prev_frame, stream_mark = self._step(
            pending, max(seconds, settle_seconds), ordered=ordered
        )
        wait_prev_frame = prev_frame
        after = self.observe(w)
        if (
            not w.get("live")
            and after["readouts"]["scan"]["frame"] <= prev_frame
            and not self.alarms
        ):
            extra = min(55.0, ft + 0.15)
            self.trace.log("wait", seconds=extra)
            w = self._call(self.session.wait, extra)
            after = self.observe(w)
        self.trace.log("acquired", live=w.get("live"), **after)
        if settings and not _controls_match(after["controls"], settings):
            raise NoTarget("Settings refused, clamped or not applied")
        if (
            w.get("live")
            or after["readouts"]["scan"]["frame"] <= prev_frame
            or self.alarms
        ):
            raise NoTarget("Incomplete or unstable acquisition")
        # Rescue rare mid-episode server gun-perturbation events (e.g. gunTransmission drops to ~1%).
        if (
            self._gun_aligned
            and float(after["readouts"].get("gunTransmission", 1.0)) < 0.85
            and not self._realigning_gun
            and all(k in after["controls"] for k in ("gtX", "gtY", "gsX", "gsY"))
        ):
            self._realigning_gun = True
            try:
                align_gun(self.probe, after)
                realign_prev = self.state["readouts"]["scan"]["frame"]
                wait_prev_frame = realign_prev
                stream_mark = self._stream.mark() if self._stream is not None else 0
                extra = min(55.0, max(ft, 0.35) + 0.15)
                self.trace.log("wait", seconds=extra, reason="gun_realign")
                w = self._call(self.session.wait, extra)
                after = self.observe(w)
                self.trace.log("acquired", live=w.get("live"), **after)
                if (
                    w.get("live")
                    or after["readouts"]["scan"]["frame"] <= realign_prev
                    or self.alarms
                ):
                    raise NoTarget("Incomplete or unstable acquisition")
            finally:
                self._realigning_gun = False
        # A control read-back alone cannot prove the previous exposure used
        # those settings. A direct PNG can still show the old magnification.
        # If paired writes lost row metadata, scan once more after the writer
        # has completed. The second wait never replays the control request.
        image = self._fetch_image(
            wait_prev_frame,
            after,
            stream_mark,
            require_stream=(
                self._overlap_controls and not self._stream_late and bool(pending)
            ),
        )
        for attempt in range(7):
            if image is not None:
                frame = Frame(image, after)
                if not _is_resolution_stuck(image, frame.step):
                    break
            if attempt == 6:
                raise NoTarget("Stale resolution backlog did not clear")
            reason = "stream_unverified" if image is None else "resolution_backlog"
            extra = min(55.0, max(2 * ft, 0.35) + 0.15)
            w, prev, mark = self._exposure(extra, reason=reason)
            after = self.observe(w)
            self.trace.log("acquired", live=w.get("live"), **after)
            if (
                w.get("live")
                or after["readouts"]["scan"]["frame"] <= prev
                or self.alarms
                or not _controls_match(after["controls"], settings)
            ):
                raise NoTarget("Incomplete or unstable acquisition")
            image = self._fetch_image(prev, after, mark)
        self.trace.image(frame, sample_bits=self._image_bits)
        self.latest = frame
        return frame

    def _checked_answer(self, task, target):
        if target.frame is not self.latest:
            raise NoTarget("Answer must refer to last acquisition")
        answer = proposal(task, target)
        if not all(
            math.isfinite(x)
            for x in (target.u, target.v, target.width, *answer.values())
        ):
            raise NoTarget("Nonfinite answer or target")
        # On the simulated clock only a wait advances imaging. Its response
        # already contains the full state. Reuse it only for the exact last
        # capture and mark the counter source for the timing audit.
        from_wait = (
            self._overlap_controls
            and target.frame.state is self.state
            and (getattr(self.session, "clock", None) or {}).get("mode") == "simulated"
        )
        current = self.state if from_wait else self.read()
        self.trace.log("check", alarms=self.alarms, from_wait=from_wait, **current)
        self.trace.overlay(target, answer)
        return validate(task, target, current, self.alarms), current

    def submit(self, description, target):
        contract(description, self.task)
        self._verify_session(self.session, self.task)
        answer, current = self._checked_answer(self.task, target)
        stage("Submission")
        self.trace.log("submit", answer=answer, **current)
        # No automatic replay of an answer after an uncertain network response.
        verdict = self.session.submit(**answer)
        self.trace.log(
            "verdict",
            **{
                k: verdict[k]
                for k in ("correct", "reason", "status", "score", "attempts_left")
            },
        )
        self.trace.flush()
        return verdict
