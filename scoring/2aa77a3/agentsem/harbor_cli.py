"""Minimal, modality-native SEM operator CLI for Harbor agent containers.

Talks strictly to the local `sem-proxy` sidecar (`SEM_PROXY_URL`, default
`http://sem-proxy:8090`). Holds zero upstream credentials and zero simulator/grader code.

Commands:
  sem-brief                  Show the assigned task brief, units, tolerance, and official budget.
  sem-start                  Start the assigned practice session and persist its session ID.
  sem-schema                 Show unlocked controls (SI ranges) and actions for the open session.
  sem-state                  Show current controls, readouts, and remaining official budget.
  sem-set '<json>'           Apply one batch of SI control values (costs 1 write).
  sem-action <name>          Trigger an unlocked panel action (costs 1 write).
  sem-wait <seconds>         Advance simulated instrument clock (0 < s <= 60).
  sem-acquire [options]      Wait 1 full frame, save raw 16-bit + stretched 8-bit PNGs, print telemetry.
  sem-submit [--x X --y Y | --value V]  Submit ONE final answer and save the signed proxy receipt.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image
from semtwin import view8

STATE_FILE = Path("/app/.sem_session.json")
SUBMITTED_FILE = Path("/app/.sem_submitted")
FRAMES_DIR = Path("/app/frames")
FRAMES_META_FILE = FRAMES_DIR / ".frames_meta.json"
ARTIFACTS_DIR = Path("/app/artifacts")
DEFAULT_CLI_DEADLINE_S = 145.0
DEFAULT_REQUEST_TIMEOUT_S = 140.0
_CHARGE_DRIFT_RE = re.compile(r"charge\s+drift\s+([0-9]+(?:\.[0-9]+)?)\s*(nm|[µu]m|mm)", re.IGNORECASE)
_DRIFT_UNIT_SCALE = {"nm": 1e-9, "µm": 1e-6, "um": 1e-6, "mm": 1e-3}
_WOBBLE_PX_RE = re.compile(r"image\s+swing\s*[≈~:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*px", re.IGNORECASE)
_BEAM_SKIRT_RE = re.compile(r"beam\s+skirt\s+([0-9]+(?:\.[0-9]+)?)\s*%", re.IGNORECASE)
_PROBE_NM_RE = re.compile(r"probe\s*[≈~:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*(nm|[µu]m)", re.IGNORECASE)


class SemCliError(RuntimeError):
    """Catchable error for Python callers; translated to stderr + exit code 2 by the CLI."""


def _proxy_url() -> str:
    return os.environ.get("SEM_PROXY_URL", "http://sem-proxy:8090").rstrip("/")


def _task_id() -> str:
    task = os.environ.get("SEM_TASK", "").strip()
    if not task:
        raise SystemExit("SEM_TASK environment variable is not set")
    return task


def _client(timeout_s: float) -> httpx.Client:
    return httpx.Client(base_url=_proxy_url(), timeout=max(2.0, float(timeout_s)))


def _parse_retry_after(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return val if math.isfinite(val) and val > 0 else None


def _is_explicit_busy(resp: httpx.Response) -> bool:
    if resp.status_code not in (429, 503):
        return False
    try:
        body = resp.json()
    except ValueError:
        return resp.status_code == 429
    code = str(body.get("code") or "").lower()
    msg = str(body.get("message") or body.get("detail") or "").lower()
    return code in ("busy", "rate_limited", "overloaded") or "busy" in msg or resp.status_code == 429


def _req(
    method: str,
    path: str,
    *,
    retry_busy: bool = True,
    deadline: float | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """Send a proxy request under one shared remaining deadline.

    - Safe reads (`GET`) retry transient 429/502/503/504 and transport errors.
    - Non-submit writes/waits retry ONLY explicit busy/429 refusals (never uncertain transport drops).
    - `POST /submit` NEVER retries.
    """
    is_submit = path.endswith("/submit")
    is_safe_read = method.upper() == "GET"
    if deadline is None:
        budget_s = float(os.environ.get("SEM_CLI_DEADLINE_S", str(DEFAULT_CLI_DEADLINE_S)))
        deadline = time.monotonic() + max(5.0, budget_s)

    backoff = (1.5, 3.0, 5.0, 8.0)
    attempt = 0
    r: httpx.Response | None = None
    last_exc: Exception | None = None

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break
        try:
            with _client(min(remaining, DEFAULT_REQUEST_TIMEOUT_S)) as c:
                r = c.request(method, path, **kwargs)
            last_exc = None
        except httpx.TransportError as exc:
            last_exc = exc
            if is_submit or not retry_busy or not is_safe_read or attempt >= len(backoff):
                raise SemCliError(f"Transport error on {method} {path}: {exc}") from exc
            wait_s = min(backoff[attempt], max(0.0, deadline - time.monotonic() - 2.0))
            if wait_s <= 0.0:
                raise SemCliError(f"Deadline exhausted after transport error on {method} {path}: {exc}") from exc
            time.sleep(wait_s)
            attempt += 1
            continue

        should_retry = (
            retry_busy
            and not is_submit
            and attempt < len(backoff)
            and (
                (is_safe_read and r.status_code in (429, 502, 503, 504))
                or (not is_safe_read and _is_explicit_busy(r))
            )
        )
        if should_retry:
            ra = _parse_retry_after(r.headers.get("Retry-After"))
            wait_s = ra if ra is not None else backoff[attempt]
            max_sleep = deadline - time.monotonic() - 2.0
            if max_sleep <= 0.2:
                break
            time.sleep(min(wait_s, max_sleep))
            attempt += 1
            continue
        break

    if r is None:
        raise SemCliError(f"Request deadline exhausted on {method} {path}: {last_exc}")
    if r.status_code >= 400:
        raise SemCliError(f"HTTP {r.status_code}: {r.text[:500]}")
    return r


def _load_sid() -> str:
    if STATE_FILE.is_file():
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if data.get("sid"):
            return str(data["sid"])
    # Check if proxy already has an open session
    r = _req("GET", "/v1/sessions").json()
    sessions = r.get("sessions") or []
    if sessions:
        sid = str(sessions[0]["id"])
        STATE_FILE.write_text(json.dumps({"sid": sid, "frame_idx": 0, "pending_write": True}), encoding="utf-8")
        return sid
    raise SemCliError("No open SEM session. Run `sem-start` first.")


def _next_frame_idx() -> int:
    data = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}
    idx = int(data.get("frame_idx", 0)) + 1
    data["frame_idx"] = idx
    STATE_FILE.write_text(json.dumps(data), encoding="utf-8")
    return idx


def _image_telemetry(img16: np.ndarray) -> dict[str, Any]:
    """Objective, non-cheating image statistics (contrast, sharpness, horizontal banding)."""
    arr = img16.astype(np.float32)
    p05, p50, p95 = np.percentile(arr, (5.0, 50.0, 95.0))
    norm = np.clip((arr - float(p05)) / max(float(p95 - p05), 1.0), 0.0, 1.0).astype(np.float32)
    lap = cv2.Laplacian(norm, cv2.CV_32F)
    row_means = arr.mean(axis=1)
    row_diff = float(np.std(np.diff(row_means)))
    total_std = float(np.std(arr))
    return {
        "shape": [int(img16.shape[0]), int(img16.shape[1])],
        "dtype": str(img16.dtype),
        "p05": round(float(p05), 1),
        "p50": round(float(p50), 1),
        "p95": round(float(p95), 1),
        "std": round(total_std, 1),
        "laplacian_var_norm": round(float(np.var(lap)), 6),
        "row_banding_ratio": round(row_diff / max(total_std, 1.0), 4),
    }


def _parse_panel_metrics(st: dict[str, Any]) -> dict[str, float | None]:
    """Extract numeric panel readouts from organizers' `readouts.panel` strings; unknown stays None."""
    ro = st.get("readouts") or {}
    panel = ro.get("panel") if isinstance(ro.get("panel"), dict) else {}
    wobble_px: float | None = None
    ap_meta = panel.get("apMeta")
    if isinstance(ap_meta, str):
        m = _WOBBLE_PX_RE.search(ap_meta)
        if m:
            val = float(m.group(1))
            if math.isfinite(val):
                wobble_px = round(val, 3)

    beam_skirt_pct: float | None = None
    det_meta = panel.get("detMeta")
    if isinstance(det_meta, str):
        m = _BEAM_SKIRT_RE.search(det_meta)
        if m:
            val = float(m.group(1))
            if math.isfinite(val):
                beam_skirt_pct = round(val, 2)

    probe_nm: float | None = None
    spot_meta = panel.get("spotMeta")
    if isinstance(spot_meta, str):
        m = _PROBE_NM_RE.search(spot_meta)
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            if math.isfinite(val):
                probe_nm = round(val * (1000.0 if unit in ("µm", "um") else 1.0), 3)

    drift_m = _parse_charge_drift_m(st)
    return {
        "wobble_px": wobble_px,
        "beam_skirt_pct": beam_skirt_pct,
        "probe_nm": probe_nm,
        "charge_drift_m": round(drift_m, 10) if drift_m is not None else None,
    }


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _build_optics_snapshot(st: dict[str, Any], metrics: dict[str, float | None]) -> dict[str, Any]:
    ro = st.get("readouts") or {}
    ctrl = st.get("controls") or {}
    beam = ro.get("beam") if isinstance(ro.get("beam"), bool) else None
    gun_tx = _finite_float(ro.get("gunTransmission"))
    snap: dict[str, Any] = {
        "beam": beam,
        "gun_tx": round(gun_tx, 6) if gun_tx is not None else None,
        "wobble_px": metrics["wobble_px"],
        "beam_skirt_pct": metrics["beam_skirt_pct"],
        "probe_nm": metrics["probe_nm"],
        "charge_drift_m": metrics["charge_drift_m"],
        "stigX": round(v, 4) if (v := _finite_float(ctrl.get("stigX"))) is not None else None,
        "stigY": round(v, 4) if (v := _finite_float(ctrl.get("stigY"))) is not None else None,
        "focus": round(v, 7) if (v := _finite_float(ctrl.get("focus") if ctrl.get("focus") is not None else ro.get("focus"))) is not None else None,
        "spot": round(v, 2) if (v := _finite_float(ctrl.get("spot") if ctrl.get("spot") is not None else ro.get("spot"))) is not None else None,
        "hv": round(v, 1) if (v := _finite_float(ctrl.get("hv") if ctrl.get("hv") is not None else ro.get("hv"))) is not None else None,
        "lowVac": ctrl.get("lowVac") if isinstance(ctrl.get("lowVac"), bool) else None,
        "pres": round(v, 2) if (v := _finite_float(ctrl.get("pres"))) is not None else None,
        "detector": str(ro.get("detector") or ctrl.get("detector") or "") or None,
    }
    return snap


def _persist_session_budget(
    *,
    time_used: float | None = None,
    actions_used: int | None = None,
    submitted: bool | None = None,
    synced_utc: float | None = None,
    optics: dict[str, Any] | None = None,
) -> None:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}
        if not isinstance(data, dict):
            data = {}
        if time_used is not None:
            data["time_used"] = round(float(time_used), 4)
            data["budget_synced_utc"] = round(float(synced_utc if synced_utc is not None else time.time()), 3)
        if actions_used is not None:
            data["actions_used"] = int(actions_used)
        if submitted is not None:
            data["submitted"] = bool(submitted)
        if optics is not None:
            prev_peak = _finite_float(data.get("peak_gun_tx"))
            beam = optics.get("beam")
            gun_tx = _finite_float(optics.get("gun_tx"))
            peak = prev_peak
            if beam is True and gun_tx is not None and 0.0 <= gun_tx <= 1.0:
                peak = gun_tx if peak is None else max(peak, gun_tx)
                data["peak_gun_tx"] = round(peak, 6)
            collapsed = bool(
                beam is True
                and gun_tx is not None
                and peak is not None
                and peak >= 0.30
                and (gun_tx <= peak - 0.25 or gun_tx <= 0.5 * peak)
            )
            snap = dict(optics)
            snap["peak_gun_tx"] = round(peak, 6) if peak is not None else None
            snap["gun_tx_collapsed"] = collapsed
            data["optics"] = snap
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(STATE_FILE)
    except (OSError, ValueError):
        pass


def _compact_state(
    st: dict[str, Any],
    *,
    synced_utc: float | None = None,
    update_optics: bool = True,
) -> dict[str, Any]:
    ro = st.get("readouts") or {}
    run = st.get("run") or {}
    time_used = float(run.get("time_used", 0.0))
    actions_used = int(run.get("actions_used", 0))
    panel_metrics = _parse_panel_metrics(st)
    optics_snap = _build_optics_snapshot(st, panel_metrics) if update_optics else None
    _persist_session_budget(
        time_used=time_used,
        actions_used=actions_used,
        synced_utc=synced_utc,
        optics=optics_snap,
    )
    out: dict[str, Any] = {
        "official_budget_remaining": {
            "time_s": round(max(0.0, 600.0 - time_used), 2),
            "writes": max(0, 150 - actions_used),
            "answers": max(0, 1 - int(run.get("attempts_used", 0))),
        },
        "run": run,
        "readouts": {
            k: ro.get(k)
            for k in (
                "t",
                "beam",
                "mag",
                "hfw",
                "pixel",
                "focus",
                "spot",
                "hv",
                "dwell",
                "frameTime",
                "detector",
                "stage",
                "touchAlarm",
                "charging",
                "gunTransmission",
                "scan",
                "panel",
            )
            if k in ro
        },
        "controls": st.get("controls") or {},
    }
    for key in ("charge_drift_m", "wobble_px", "beam_skirt_pct", "probe_nm"):
        if panel_metrics[key] is not None:
            out[key] = panel_metrics[key]
    return out


def cmd_brief() -> None:
    task = _task_id()
    d = _req("GET", f"/v1/challenges/{task}").json()
    out = {
        "id": d.get("id"),
        "title": d.get("title"),
        "specimen": d.get("specimen"),
        "brief": d.get("brief"),
        "answer": d.get("answer"),
        "answer_format": d.get("answer_format"),
        "locked": d.get("locked"),
        "official_limits_enforced": {
            "time_s": 600.0,
            "writes_including_submit": 150,
            "answers": 1,
        },
    }
    print(json.dumps(out, indent=2))


def _set_pending_write(pending: bool) -> None:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}
        if not isinstance(data, dict):
            data = {}
        data["pending_write"] = bool(pending)
        if pending:
            # Invalidate stale panel/optics snapshot on any control or action write while preserving peak_gun_tx
            data.pop("optics", None)
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(STATE_FILE)
    except (OSError, ValueError):
        pass


def _has_pending_write() -> bool:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}
        return bool(isinstance(data, dict) and data.get("pending_write"))
    except (OSError, ValueError):
        return False


def cmd_start(restart: bool = False) -> None:
    task = _task_id()
    action = "restart" if restart else "start"
    r = _req("POST", f"/v1/challenges/{task}/{action}").json()
    sid = str(r["id"])
    STATE_FILE.write_text(json.dumps({"sid": sid, "frame_idx": 0, "pending_write": True}), encoding="utf-8")
    st = _req("GET", f"/v1/sessions/{sid}/state").json()
    print(json.dumps({"sid": sid, **_compact_state(st)}, indent=2))


def cmd_schema() -> None:
    sid = _load_sid()
    print(json.dumps(_req("GET", f"/v1/sessions/{sid}/schema").json(), indent=2))


def _parse_charge_drift_m(st: dict[str, Any]) -> float | None:
    """Extract charge drift magnitude in metres from `readouts.panel.stageMeta`."""
    ro = st.get("readouts") or {}
    panel = ro.get("panel") or {}
    if not isinstance(panel, dict):
        return None
    stage_meta = panel.get("stageMeta")
    if not isinstance(stage_meta, str):
        return None
    m = _CHARGE_DRIFT_RE.search(stage_meta)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    scale = _DRIFT_UNIT_SCALE.get(unit)
    if scale is None or not math.isfinite(val):
        return None
    return val * scale


def _fmt_drift(drift_m: float) -> str:
    if drift_m >= 1e-6:
        return f"{drift_m * 1e6:.2f} µm"
    return f"{drift_m * 1e9:.0f} nm"


def _state_data() -> dict[str, Any]:
    sid = _load_sid()
    st = _req("GET", f"/v1/sessions/{sid}/state").json()
    return _compact_state(st)


def _set_data(values: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(values, dict) or not values:
        raise ValueError("Provide a non-empty dict of SI control key/value pairs")
    sid = _load_sid()
    applied = _req("POST", f"/v1/sessions/{sid}/controls", json={"values": values}).json()
    _set_pending_write(True)
    st = _req("GET", f"/v1/sessions/{sid}/state").json()
    out: dict[str, Any] = {
        "set_result": applied,
        "panel_stale_until_acquire": True,
        "panel_note": "Panel telemetry (apMeta/scMeta/stageMeta) updates only on sem-acquire; acquire a fresh frame before reading panel readouts.",
        **_compact_state(st, update_optics=False),
    }
    wd_val = values.get("wd")
    tilt_val = (st.get("controls") or {}).get("tilt", 0.0)
    if (
        isinstance(wd_val, (int, float))
        and not isinstance(wd_val, bool)
        and math.isfinite(float(wd_val))
        and float(wd_val) < 0.007
        and isinstance(tilt_val, (int, float))
        and not isinstance(tilt_val, bool)
        and abs(float(tilt_val)) < 0.05
    ):
        out["warnings"] = [
            "wd set below 7 mm at near-zero tilt; verify focus and touchAlarm clearance on your next sem-acquire."
        ]
    return out


def _action_data(name: str) -> dict[str, Any]:
    sid = _load_sid()
    action_name = name.strip()
    if not action_name:
        raise ValueError("Provide a non-empty unlocked action name (e.g. beamOn, zeroStig, resume)")
    res = _req("POST", f"/v1/sessions/{sid}/actions", json={"name": action_name}).json()
    _set_pending_write(True)
    st = _req("GET", f"/v1/sessions/{sid}/state").json()
    return {"action_result": res, **_compact_state(st, update_optics=False)}


def _wait_data(seconds: float) -> dict[str, Any]:
    deadline = time.monotonic() + max(5.0, float(os.environ.get("SEM_CLI_DEADLINE_S", str(DEFAULT_CLI_DEADLINE_S))))
    sid = _load_sid()
    before_st = _req("GET", f"/v1/sessions/{sid}/state", deadline=deadline).json()
    res = _req("POST", f"/v1/sessions/{sid}/wait", json={"seconds": float(seconds)}, deadline=deadline).json()
    out = _compact_state(res)
    ro_after = res.get("readouts") or {}
    beam_on = bool(ro_after.get("beam"))
    charging_after = bool(ro_after.get("charging"))
    drift_before = _parse_charge_drift_m(before_st)
    drift_after = _parse_charge_drift_m(res)
    drift_stalled = (
        drift_after is not None
        and drift_after >= 1e-6
        and (drift_before is None or drift_after >= 0.98 * drift_before)
    )
    charging_stalled = charging_after and (
        drift_before is None or drift_after is None or drift_after >= 0.98 * drift_before
    )
    if beam_on and (drift_stalled or charging_stalled):
        if drift_before is not None and drift_after is not None:
            drift_note = f" ({_fmt_drift(drift_before)} -> {_fmt_drift(drift_after)})"
        elif drift_after is not None:
            drift_note = f" ({_fmt_drift(drift_after)})"
        else:
            drift_note = ""
        out["warnings"] = [
            (
                f"Beam is ON during sem-wait; charge drift did not decay{drift_note}. "
                "Waiting with beam ON adds dose and worsens charging; use lowVac=true, lower hv/spot, "
                "or run `sem-action beamOff` -> `sem-wait` -> `sem-action beamOn`."
            )
        ]
    return out


def state() -> dict[str, Any]:
    """Read current controls, readouts, numeric charge drift, and remaining budget (0 writes)."""
    return _state_data()


def set_controls(values: dict[str, Any]) -> dict[str, Any]:
    """Apply one batch of SI control values (1 write) and persist pending-write state."""
    return _set_data(values)


def action(name: str) -> dict[str, Any]:
    """Trigger one unlocked panel action (1 write) and persist pending-write state."""
    return _action_data(name)


def wait(seconds: float) -> dict[str, Any]:
    """Advance simulated instrument time (0 < s <= 60) with beam-on charge-drift warnings."""
    return _wait_data(seconds)


def acquire(
    set_values: dict[str, Any] | None = None,
    *,
    no_wait: bool = False,
    crop: tuple[int, int, int, int] | str | None = None,
    max_size: int = 768,
    out: str | None = None,
    out_raw: str | None = None,
) -> dict[str, Any]:
    """Acquire one clean full frame using Harbor's rolling-scan wait, saving raw16/view8 PNGs and metadata.

    Reuses the exact same session state and proxy endpoints as `sem-acquire` without subprocess overhead.
    Keep final single-shot answer submission on the `sem-submit` CLI.
    """
    sid = _load_sid()
    set_json = json.dumps(set_values) if set_values is not None else None
    crop_str = ",".join(str(int(v)) for v in crop) if isinstance(crop, (tuple, list)) else crop
    result, _ = _do_acquire(
        sid,
        set_json=set_json,
        no_wait=no_wait,
        crop_str=crop_str,
        max_size=max_size,
        out_view=out,
        out_raw=out_raw,
    )
    return result


def cmd_state() -> None:
    print(json.dumps(_state_data(), indent=2))


def cmd_set(raw_json: str) -> None:
    values = json.loads(raw_json)
    if not isinstance(values, dict) or not values:
        raise SystemExit("Provide a non-empty JSON object of SI control key/value pairs")
    print(json.dumps(_set_data(values), indent=2))


def cmd_action(name: str) -> None:
    if not name.strip():
        raise SystemExit("Provide a non-empty unlocked action name (e.g. beamOn, zeroStig, resume)")
    print(json.dumps(_action_data(name), indent=2))


def cmd_wait(seconds: float) -> None:
    print(json.dumps(_wait_data(seconds), indent=2))


def _update_frames_meta(
    *,
    idx: int,
    raw_path: Path,
    view_path: Path,
    latest_raw: Path,
    latest_view: Path,
    raw_shape: list[int],
    view_shape: list[int],
    crop: list[int] | None,
    binning: int,
    st: dict[str, Any],
) -> None:
    meta: dict[str, Any] = {"latest_frame_index": idx, "by_path": {}}
    if FRAMES_META_FILE.is_file():
        try:
            loaded = json.loads(FRAMES_META_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            pass
    ro = st.get("readouts") or {}
    entry = {
        "frame_index": idx,
        "raw_path": str(raw_path),
        "view8_path": str(view_path),
        "raw_shape": raw_shape,
        "view8_shape": view_shape,
        "crop": crop,
        "binning": binning,
        "pixel_m": ro.get("pixel"),
        "mag": ro.get("mag"),
        "stage": ro.get("stage"),
        "gun_transmission": ro.get("gunTransmission"),
    }
    by_path = meta.setdefault("by_path", {})
    for key in (str(raw_path), str(view_path), str(latest_raw), str(latest_view), "latest"):
        by_path[key] = entry
    meta["latest_frame_index"] = idx
    meta["latest"] = entry
    tmp = FRAMES_META_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp.replace(FRAMES_META_FILE)


def _acquire_wait_seconds(st: dict[str, Any], *, controls_changed: bool) -> float:
    """Compute simulated wait time needed for one uncorrupted full frame.

    When controls/actions changed mid-scan and `scan.progress` is reported, finish
    the remaining partial frame `(1 - progress) * ft` plus one complete fresh frame
    `ft` plus 0.15 s margin (capped at the 60 s server wait limit). When controls
    changed and `scan.progress` is unavailable, fall back conservatively to `2 * ft + 0.15`.
    """
    ro = st.get("readouts") or {}
    ft_raw = ro.get("frameTime", 1.0)
    ft = float(ft_raw) if (isinstance(ft_raw, (int, float)) and not isinstance(ft_raw, bool) and math.isfinite(float(ft_raw)) and float(ft_raw) > 0.0) else 1.0
    if controls_changed:
        scan = ro.get("scan")
        prog = scan.get("progress") if isinstance(scan, dict) else None
        if isinstance(prog, (int, float)) and not isinstance(prog, bool) and math.isfinite(float(prog)):
            p = min(1.0, max(0.0, float(prog)))
            return min((1.0 - p) * ft + ft + 0.15, 60.0)
        return min(2.0 * ft + 0.15, 60.0)
    return min(ft + 0.15, 60.0)


def _do_acquire(
    sid: str,
    *,
    set_json: str | None = None,
    no_wait: bool = False,
    crop_str: str | None = None,
    max_size: int = 768,
    out_view: str | None = None,
    out_raw: str | None = None,
    deadline: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if deadline is None:
        deadline = time.monotonic() + max(5.0, float(os.environ.get("SEM_CLI_DEADLINE_S", str(DEFAULT_CLI_DEADLINE_S))))
    controls_changed = (set_json is not None) or _has_pending_write()
    if set_json is not None:
        if not set_json.strip():
            raise ValueError("Provide a non-empty JSON object for --set")
        values = json.loads(set_json)
        if not isinstance(values, dict) or not values:
            raise ValueError("Provide a non-empty JSON object for --set")
        _req("POST", f"/v1/sessions/{sid}/controls", json={"values": values}, deadline=deadline)
        _set_pending_write(True)
    st = _req("GET", f"/v1/sessions/{sid}/state", deadline=deadline).json()
    state_synced_utc = time.time()
    if not no_wait:
        dt = _acquire_wait_seconds(st, controls_changed=controls_changed)
        st = _req("POST", f"/v1/sessions/{sid}/wait", json={"seconds": dt}, deadline=deadline).json()
        state_synced_utc = time.time()
    # Persist updated budget & optics immediately with its true measurement timestamp (before image GET can fail or lag)
    run_info = st.get("run") or {}
    pre_img_optics = _build_optics_snapshot(st, _parse_panel_metrics(st))
    _persist_session_budget(
        time_used=float(run_info["time_used"]) if isinstance(run_info, dict) and run_info.get("time_used") is not None else None,
        actions_used=int(run_info["actions_used"]) if isinstance(run_info, dict) and run_info.get("actions_used") is not None else None,
        synced_utc=state_synced_utc,
        optics=pre_img_optics,
    )
    img_bytes = _req("GET", f"/v1/sessions/{sid}/image", deadline=deadline).content
    img16 = np.asarray(Image.open(io.BytesIO(img_bytes)), dtype=np.uint16)
    if not no_wait:
        _set_pending_write(False)

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    idx = _next_frame_idx()
    raw_path = Path(out_raw) if out_raw else FRAMES_DIR / f"f{idx:03d}_raw16.png"
    view_path = Path(out_view) if out_view else FRAMES_DIR / f"f{idx:03d}_view8.png"
    latest_raw = FRAMES_DIR / "latest_raw16.png"
    latest_view = FRAMES_DIR / "latest_view8.png"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    view_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img16).save(raw_path)

    crop = None
    if crop_str:
        crop = tuple(int(v) for v in crop_str.split(","))
    v8, k = view8(img16, stretch="auto", crop=crop, max_size=max_size)
    Image.fromarray(v8).save(view_path)

    # Atomic latest aliases so scripts and view_image never accidentally inspect stale frames
    tmp_raw = latest_raw.with_suffix(".tmp.png")
    tmp_view = latest_view.with_suffix(".tmp.png")
    tmp_raw.write_bytes(raw_path.read_bytes())
    tmp_raw.replace(latest_raw)
    tmp_view.write_bytes(view_path.read_bytes())
    tmp_view.replace(latest_view)

    raw_shape = [int(img16.shape[0]), int(img16.shape[1])]
    view_shape = [int(v8.shape[0]), int(v8.shape[1])]
    _update_frames_meta(
        idx=idx,
        raw_path=raw_path,
        view_path=view_path,
        latest_raw=latest_raw,
        latest_view=latest_view,
        raw_shape=raw_shape,
        view_shape=view_shape,
        crop=list(crop) if crop is not None else None,
        binning=int(k),
        st=st,
    )

    out = {
        "frame_index": idx,
        "raw16_path": str(raw_path),
        "view8_path": str(view_path),
        "latest_raw16_path": str(latest_raw),
        "latest_view8_path": str(latest_view),
        "raw_shape": raw_shape,
        "view8_shape": view_shape,
        "crop": list(crop) if crop is not None else None,
        "view8_binning": int(k),
        "telemetry": _image_telemetry(img16),
        **_compact_state(st, synced_utc=state_synced_utc),
    }
    return out, st


def cmd_acquire(args: argparse.Namespace) -> None:
    sid = _load_sid()
    out, _ = _do_acquire(
        sid,
        set_json=args.set_json,
        no_wait=args.no_wait,
        crop_str=args.crop,
        max_size=args.max_size,
        out_view=args.out,
        out_raw=args.out_raw,
    )
    print(json.dumps(out, indent=2))


def cmd_submit(args: argparse.Namespace) -> None:
    answer: dict[str, float] = {}
    if args.value is not None:
        if not math.isfinite(args.value):
            raise SystemExit("value must be finite")
        answer = {"value": float(args.value)}
    elif args.x is not None and args.y is not None:
        if not (math.isfinite(args.x) and math.isfinite(args.y)):
            raise SystemExit("x and y must be finite")
        answer = {"x": float(args.x), "y": float(args.y)}
    else:
        raise SystemExit("Pass either --x X --y Y (locate) or --value V (measure)")

    if args.set_json is not None and not args.fresh:
        raise SystemExit("--set on sem-submit requires --fresh")

    deadline = time.monotonic() + max(5.0, float(os.environ.get("SEM_CLI_DEADLINE_S", str(DEFAULT_CLI_DEADLINE_S))))
    sid = _load_sid()
    acq_out: dict[str, Any] | None = None
    if args.fresh:
        acq_out, st = _do_acquire(sid, set_json=args.set_json, deadline=deadline)
        ro = st.get("readouts") or {}
        if ro.get("beam") is not True:
            reason = "beam_off" if ro.get("beam") is False else "missing_beam_telemetry"
            print(
                json.dumps(
                    {
                        "submitted": False,
                        "aborted_reason": reason,
                        "message": "Aborted sem-submit --fresh: beam is not confirmed ON. Run `sem-action beamOn` and confirm before submitting.",
                        "fresh_acquire": acq_out,
                    },
                    indent=2,
                )
            )
            sys.exit(2)
        if ro.get("touchAlarm") is not False:
            reason = "touch_alarm" if ro.get("touchAlarm") is True else "missing_touch_alarm_telemetry"
            print(
                json.dumps(
                    {
                        "submitted": False,
                        "aborted_reason": reason,
                        "message": "Aborted sem-submit --fresh: touchAlarm is not confirmed clear. Verify stage clearance before submitting.",
                        "fresh_acquire": acq_out,
                    },
                    indent=2,
                )
            )
            sys.exit(2)

    res = _req("POST", f"/v1/sessions/{sid}/submit", json={"answer": answer}, deadline=deadline).json()
    res.pop("proxy_receipt", None)
    _persist_session_budget(submitted=True)
    SUBMITTED_FILE.parent.mkdir(parents=True, exist_ok=True)
    SUBMITTED_FILE.write_text("1\n", encoding="utf-8")
    payload: dict[str, Any] = {"verdict": res, "submitted": True}
    if acq_out is not None:
        payload = {"fresh_acquire": acq_out, **payload}
    print(json.dumps(payload, indent=2))


def _normalize_negative_numeric_flags(argv: list[str]) -> list[str]:
    """Allow `--x -1.2e-5` without argparse treating scientific notation as a flag."""
    out: list[str] = []
    i = 0
    numeric_flags = {"--x", "--y", "--value"}
    while i < len(argv):
        tok = argv[i]
        if tok in numeric_flags and i + 1 < len(argv):
            nxt = argv[i + 1]
            if nxt.startswith("-"):
                try:
                    float(nxt)
                except ValueError:
                    out.append(tok)
                    i += 1
                    continue
                out.append(f"{tok}={nxt}")
                i += 2
                continue
        out.append(tok)
        i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harbor SEM operator CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("brief")
    p_start = sub.add_parser("start")
    p_start.add_argument("--restart", action="store_true")
    sub.add_parser("schema")
    sub.add_parser("state")
    p_set = sub.add_parser("set")
    p_set.add_argument("values_json")
    p_act = sub.add_parser("action")
    p_act.add_argument("name")
    p_wait = sub.add_parser("wait")
    p_wait.add_argument("seconds", type=float)
    p_acq = sub.add_parser("acquire")
    p_acq.add_argument("--set", dest="set_json", default=None)
    p_acq.add_argument("--no-wait", action="store_true")
    p_acq.add_argument("--crop", default=None, help="x0,y0,w,h")
    p_acq.add_argument("--max-size", type=int, default=768)
    p_acq.add_argument("--out", default=None)
    p_acq.add_argument("--out-raw", default=None)
    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--x", type=float, default=None)
    p_sub.add_argument("--y", type=float, default=None)
    p_sub.add_argument("--value", type=float, default=None)
    p_sub.add_argument(
        "--fresh",
        action="store_true",
        help="Acquire one fresh frame, verify beam==true and touchAlarm==false, then submit in one command.",
    )
    p_sub.add_argument(
        "--set",
        dest="set_json",
        default=None,
        help="Optional JSON controls to apply immediately before fresh acquire + submit (requires --fresh).",
    )

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(_normalize_negative_numeric_flags(raw_argv))
    try:
        if args.cmd == "brief":
            cmd_brief()
        elif args.cmd == "start":
            cmd_start(restart=args.restart)
        elif args.cmd == "schema":
            cmd_schema()
        elif args.cmd == "state":
            cmd_state()
        elif args.cmd == "set":
            cmd_set(args.values_json)
        elif args.cmd == "action":
            cmd_action(args.name)
        elif args.cmd == "wait":
            cmd_wait(args.seconds)
        elif args.cmd == "acquire":
            cmd_acquire(args)
        elif args.cmd == "submit":
            cmd_submit(args)
    except (SemCliError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
