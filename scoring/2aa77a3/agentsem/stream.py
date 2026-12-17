"""Receive 16-bit SEM scans or the explicit high-byte feed at the same spatial resolution.

The canvas always uses detector units. Every delivered row must match the requested
precision, current scan, and public capture settings.
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any

import numpy as np

try:
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect as ws_connect
except ImportError:  # pragma: no cover - optional inside HTTP-only Harbor container
    WebSocketException = OSError  # type: ignore[assignment,misc]
    ws_connect = None  # type: ignore[assignment]

_RES_STEP = {
    "1024x768": 1,
    "512x384": 2,
    "256x192": 4,
    "128x96": 8,
    "64x48": 16,
    "32x24": 32,
    "16x12": 64,
}


def _settings_match(chunk_settings: dict[str, Any], controls: dict[str, Any], step: int) -> bool:
    """Verify streamed chunk metadata matches the requested controls."""
    if not chunk_settings:
        return False
    expected_res = controls.get("res")
    if expected_res in _RES_STEP and step != _RES_STEP[expected_res]:
        return False
    for key in ("detector", "lowVac", "bdOn", "reduced", "tvScan", "coat"):
        if key in controls and key in chunk_settings and chunk_settings[key] != controls[key]:
            return False
    for key, tol in (
        ("mag", 1e-3),
        ("hv", 1e-2),
        ("focus", 1e-8),
        ("stigX", 1e-5),
        ("stigY", 1e-5),
        ("stageX", 1e-9),
        ("stageY", 1e-9),
        ("wd", 1e-8),
        ("rot", 1e-4),
        ("tilt", 1e-4),
        ("srot", 1e-4),
        ("bias", 1e-3),
        ("pres", 1e-2),
        ("spot", 1e-6),
        ("dwell", 1e-9),
        ("contrast", 1e-3),
        ("brightness", 1e-3),
        ("gtX", 1e-5),
        ("gtY", 1e-5),
        ("gsX", 1e-5),
        ("gsY", 1e-5),
        ("apX", 1e-5),
        ("apY", 1e-5),
        ("scX", 1e-5),
        ("scY", 1e-5),
    ):
        if key in controls and key in chunk_settings:
            try:
                if not math.isclose(
                    float(chunk_settings[key]),
                    float(controls[key]),
                    rel_tol=1e-5,
                    abs_tol=tol,
                ):
                    return False
            except (TypeError, ValueError):
                return False
    return True


def parse_sem1_chunk(msg: bytes, *, depth: int = 16) -> tuple[dict[str, Any], np.ndarray] | None:
    """Decode one binary SEM1 WebSocket packet into (header, expanded uint16 tile)."""
    if not isinstance(msg, bytes) or len(msg) < 8 or msg[:4] != b"SEM1":
        return None
    n = int.from_bytes(msg[4:8], "little")
    if len(msg) < 8 + n:
        return None
    hdr = json.loads(msg[8 : 8 + n].decode("utf-8"))
    # The 8-bit feed still reports a 16-bit ADC. Only depth describes
    # the actual payload, and a mode change can have older rows in flight.
    if (
        depth not in (8, 16)
        or int(hdr.get("depth", 16)) != depth
        or int(hdr.get("bits", 16)) != 16
    ):
        return None
    step = max(1, int(hdr.get("step", 1)))
    rows = int(hdr["rows"])
    width = int(hdr["width"])
    expected_h = rows // step
    expected_w = width // step
    payload = msg[8 + n :]
    if (
        rows % step
        or width % step
        or len(payload) != expected_h * expected_w * (depth // 8)
    ):
        return None
    px = np.frombuffer(payload, dtype="<u2" if depth == 16 else "u1").reshape(
        expected_h, expected_w
    )
    if depth == 8:
        px = px.astype(np.uint16) << 8
    if step > 1:
        px = px.repeat(step, axis=0).repeat(step, axis=1)
    return hdr, px


class StreamReceiver:
    """Background WebSocket reader for a single semtwin.Session."""

    def __init__(
        self, ws_url: str, api_key: str, *, open_timeout: float = 8.0, depth: int = 16
    ) -> None:
        if depth not in (8, 16):
            raise ValueError("Expected an 8- or 16-bit stream")
        self.depth = depth
        self._ws_url = ws_url
        self._api_key = api_key
        self._open_timeout = float(open_timeout)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._cond = threading.Condition()
        self._canvas = np.zeros((768, 1024), dtype=np.uint16)
        self._row_frame = np.full(768, -1, dtype=np.int64)
        self._row_seq = np.zeros(768, dtype=np.int64)
        self._row_step = np.zeros(768, dtype=np.int32)
        self._row_settings: list[dict[str, Any] | None] = [None] * 768
        self._col_full = np.zeros(768, dtype=bool)
        self._seq = 0
        self._max_frame = -1
        self._error: str | None = None
        self._ws: Any = None
        self._thread = threading.Thread(
            target=self._run, name="agentsem-wss-stream", daemon=True
        )
        self._thread.start()

    @classmethod
    def from_session(
        cls, session: Any, *, open_timeout: float = 8.0, depth: int = 16
    ) -> StreamReceiver | None:
        if ws_connect is None:
            return None
        client = getattr(session, "client", None)
        url = getattr(client, "url", None)
        key = getattr(client, "key", None)
        base = getattr(session, "base", None)
        if not (
            isinstance(url, str) and isinstance(key, str) and isinstance(base, str)
        ):
            return None
        if not url.startswith(("http://", "https://")):
            return None
        ws_url = url.replace("http", "ws", 1) + base + "/stream"
        return cls(ws_url, key, open_timeout=open_timeout, depth=depth)

    def wait_ready(self, timeout: float = 4.0) -> bool:
        return self._ready.wait(timeout=timeout) and self._error is None

    def mark(self) -> int:
        """Snapshot the chunk sequence counter right before a wait() call."""
        with self._cond:
            return self._seq

    def _apply_chunk(self, hdr: dict[str, Any], px: np.ndarray) -> None:
        y0 = int(hdr["row0"])
        x0 = int(hdr["col0"])
        h, w = px.shape
        if y0 < 0 or x0 < 0 or y0 + h > 768 or x0 + w > 1024:
            return
        frame_num = int(hdr["frame"])
        step = max(1, int(hdr.get("step", 1)))
        settings = hdr.get("settings") or {}
        with self._cond:
            self._seq += 1
            seq = self._seq
            self._canvas[y0 : y0 + h, x0 : x0 + w] = px
            self._row_frame[y0 : y0 + h] = frame_num
            self._row_seq[y0 : y0 + h] = seq
            self._row_step[y0 : y0 + h] = step
            is_full_width = x0 == 0 and w == 1024
            for y in range(y0, y0 + h):
                self._row_settings[y] = settings
                self._col_full[y] = is_full_width
            self._max_frame = max(self._max_frame, frame_num)
            self._cond.notify_all()

    def _run(self) -> None:
        try:
            with ws_connect(
                self._ws_url, open_timeout=self._open_timeout, max_size=8 * 2**20
            ) as ws:
                self._ws = ws
                ws.send(json.dumps({"key": self._api_key}))
                if self.depth == 8:
                    ws.send(json.dumps({"depth": 8}))
                self._ready.set()
                while not self._stop.is_set():
                    try:
                        msg = ws.recv(timeout=0.1)
                    except TimeoutError:
                        continue
                    parsed = parse_sem1_chunk(msg, depth=self.depth)
                    if parsed is not None:
                        self._apply_chunk(*parsed)
        except (OSError, RuntimeError, ValueError, WebSocketException) as exc:
            with self._cond:
                self._error = f"{type(exc).__name__}: {exc}"
                self._ready.set()
                self._cond.notify_all()
        finally:
            self._ws = None

    def _rows_complete_locked(
        self,
        *,
        prev_frame: int,
        target_frame: int,
        target_progress: float | None,
        controls: dict[str, Any],
        min_seq: int,
    ) -> bool:
        if not bool(self._col_full.all()):
            return False
        if int(self._row_seq.min()) <= min_seq:
            return False
        step = _RES_STEP.get(controls.get("res"), 1)
        req_rows = (
            (int(min(1.0, float(target_progress)) * 768) // step) * step
            if target_progress is not None
            else None
        )
        if req_rows == 0:
            # Fewer than one scan step of target_frame has painted; all 768 rows belong to >= target_frame - 1.
            req_frame = max(prev_frame, target_frame - 1)
            if int(self._row_frame.min()) < req_frame:
                return False
        else:
            if self._max_frame < target_frame:
                return False
            if int(self._row_frame.min()) < max(prev_frame, target_frame - 1):
                return False
            if req_rows is not None and int(self._row_frame[:req_rows].min()) < target_frame:
                return False
        return True

    def _settings_match_locked(self, controls):
        # Verify the unique settings dicts referenced across rows match target controls.
        checked_ids: set[int] = set()
        for y in range(768):
            st = self._row_settings[y]
            if st is None:
                return False
            sid = id(st)
            if sid not in checked_ids:
                checked_ids.add(sid)
                if not _settings_match(st, controls, int(self._row_step[y])):
                    return False
        return True

    def get_image(
        self,
        *,
        prev_frame: int,
        target_frame: int,
        controls: dict[str, Any],
        target_progress: float | None = None,
        min_seq: int = 0,
        timeout: float = 0.35,
    ) -> np.ndarray | None:
        """Return a verified raster in uint16 detector units or None."""
        if not self._ready.is_set() or self._error is not None or controls.get("reduced"):
            return None
        deadline = time.monotonic() + float(timeout)
        with self._cond:
            while not self._rows_complete_locked(
                prev_frame=prev_frame,
                target_frame=target_frame,
                target_progress=target_progress,
                controls=controls,
                min_seq=min_seq,
            ):
                if self._error is not None:
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=rem)
            # A full raster with wrong control tags requires a fresh
            # exposure. Waiting for the stream deadline cannot fix it.
            if self._error is not None or not self._settings_match_locked(controls):
                return None
            return self._canvas.copy()

    def close(self) -> None:
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except (OSError, RuntimeError, WebSocketException):
                self._error = self._error or "closed"
        self._thread.join(timeout=1.5)
