"""Deterministic CPU detector for ASIC M4 wire breaks and M3 conductive bridges."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from scipy.ndimage import (
    label,
    uniform_filter,
    uniform_filter1d,
)

from .decisions import decision
from .model import OBLIQUE, Frame, NoTarget, Target, parse_charge_drift_m
from .optics import (
    peak,
    periodic_sharpness,
    quality,
    sharpness_stats,
)

TASKS = ("try-hunt-track-crack", "try-hunt-track-short")
_STAGE_LIMIT = 0.000595
_HFW_AT_1X = 0.127


def _frame_id(frame: Frame) -> int | None:
    scan = frame.ro.get("scan")
    return scan.get("frame") if isinstance(scan, dict) else None


@dataclass(frozen=True)
class WindowBox:
    u0: float
    u1: float
    v0: float
    v1: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def u_center(self) -> float:
        return 0.5 * (self.u0 + self.u1)

    @property
    def v_center(self) -> float:
        return 0.5 * (self.v0 + self.v1)

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def width_m(self) -> float:
        return self.x_max - self.x_min

    @property
    def height_m(self) -> float:
        return self.y_max - self.y_min


@dataclass
class Terrace:
    index: int
    u0: float
    u1: float
    orientation: str  # "H" (horizontal tracks) or "V" (vertical tracks)
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    pitch_m: float | None = None
    line_width_m: float | None = None
    gap_width_m: float | None = None

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x_min + self.x_max)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def width_m(self) -> float:
        return self.x_max - self.x_min

    @property
    def height_m(self) -> float:
        return self.y_max - self.y_min


@dataclass
class Candidate:
    x: float
    y: float
    width_m: float
    score: float
    kind: str  # "crack" or "short"
    terrace_index: int
    track_pitch_m: float
    u: float = 512.0
    v: float = 384.0
    metrics: dict[str, float | bool] = field(default_factory=dict)


def _clamp_stage(x: float, y: float) -> tuple[float, float]:
    return (
        float(np.clip(x, -_STAGE_LIMIT, _STAGE_LIMIT)),
        float(np.clip(y, -_STAGE_LIMIT, _STAGE_LIMIT)),
    )


def _validate_frame(frame: Frame) -> None:
    if frame.image.shape != (768, 1024) or frame.image.dtype != np.uint16:
        raise NoTarget("Expected 768x1024 uint16 SEM frame")
    if frame.pixel <= 0 or not math.isfinite(frame.pixel):
        raise NoTarget("Invalid pixel scale in frame readouts")


def _adc_median(data: np.ndarray) -> float:
    """Exact even/odd median from the 16-bit code histogram."""
    hist = cv2.calcHist([data], [0], None, [65536], [0, 65536]).ravel()
    left, right = np.searchsorted(
        hist.cumsum(), [(data.size + 1) // 2, data.size // 2 + 1]
    )
    return (float(left) + float(right)) / 2


def _noise_sigma(img: np.ndarray) -> float:
    """Estimate shot-noise sigma along the quieter axis so stripes do not inflate it."""
    if min(img.shape) < 4:
        return 1000.0
    if img.dtype == np.uint16:
        dx = _adc_median(cv2.absdiff(img[:, 1:], img[:, :-1]))
        dy = _adc_median(cv2.absdiff(img[1:], img[:-1]))
        return max(min(dx, dy) * 1.4826 / math.sqrt(2.0), 1.0)
    dx = np.abs(np.diff(img, axis=1))
    dy = np.abs(np.diff(img, axis=0))
    sx = float(np.median(dx)) * 1.4826 / math.sqrt(2.0)
    sy = float(np.median(dy)) * 1.4826 / math.sqrt(2.0)
    return max(min(sx, sy), 1.0)


def despike_rows(img: np.ndarray) -> np.ndarray:
    """Suppress 1-row horizontal scan-line streaks & EMI spikes while preserving tracks."""
    out = img.astype(np.float32, copy=True)
    if out.shape[0] < 3 or out.shape[1] < 16:
        return out
    up = out[:-2]
    cur = out[1:-1]
    dn = out[2:]
    mid = cv2.addWeighted(up, 0.5, dn, 0.5, 0)
    diff = cv2.absdiff(cur, mid)
    nbr = cv2.absdiff(up, dn)
    sigma = _noise_sigma(img if img.dtype == np.uint16 else out)
    thr_full = max(5.5 * sigma, 3000.0)
    bad_full = (diff > thr_full) & (nbr < 0.45 * diff)

    # Localized 1-row EMI impulse spikes (2-12 px wide) jump against BOTH vertical and horizontal neighbors.
    same_sign = ((cur > up) & (cur > dn)) | ((cur < up) & (cur < dn))
    jump = cv2.min(cv2.absdiff(cur, up), cv2.absdiff(cur, dn))
    h_mid = 0.5 * (np.roll(cur, 8, axis=1) + np.roll(cur, -8, axis=1))
    bad_emi = (
        same_sign
        & (jump > max(2.6 * sigma, 2200.0))
        & (np.abs(cur - h_mid) > max(2.2 * sigma, 1800.0))
    )
    bad = bad_full | bad_emi
    cv2.copyTo(mid, bad.view(np.uint8), cur)
    return out


def _native(frame: Frame, despike: bool = True) -> tuple[np.ndarray, float]:
    _validate_frame(frame)
    step = max(1, int(frame.step))
    raw = frame.image[::step, ::step]
    arr = despike_rows(raw) if despike else raw.astype(np.float32)
    return arr, float(frame.pixel * step)


def _stage_to_native(frame: Frame, x: float, y: float) -> tuple[float, float]:
    st = frame.ro["stage"]
    step = max(1, int(frame.step))
    u = 512.0 + (float(st["x"]) - x) / float(frame.pixel)
    v = 384.0 + (float(st["y"]) - y) / float(frame.pixel)
    return u / step, v / step


def _native_to_expanded(frame: Frame, col: float, row: float) -> tuple[float, float]:
    step = max(1, int(frame.step))
    return (col + 0.5 * (step - 1) / step) * step, (
        row + 0.5 * (step - 1) / step
    ) * step


def find_window(overview: Frame) -> WindowBox:
    """Locate the stepped decapsulation window in a 100x BSE overview frame."""
    nat, nat_px = _native(overview, despike=True)
    h, w = nat.shape
    border = max(2, round(32e-6 / nat_px))
    interior = nat[border : h - border, border : w - border]
    if interior.size == 0:
        decision(
            "asic.find_window",
            inputs={
                "frame_id": _frame_id(overview),
                "pixel_m": float(overview.pixel),
                "step": int(overview.step),
            },
            outputs={"found": False, "reason": "overview_too_small"},
        )
        raise NoTarget("Overview frame too small for ASIC window search")

    bg = float(np.median(interior))
    mad = max(float(np.median(np.abs(interior - bg))) * 1.4826, 200.0)
    hi = np.maximum(0.0, nat - (bg + 3.5 * mad))
    hi[:border, :] = 0.0
    hi[h - border :, :] = 0.0
    hi[:, :border] = 0.0
    hi[:, w - border :] = 0.0

    k = max(5, round(16e-6 / nat_px) | 1)
    hi_smooth = uniform_filter(hi, size=k)
    peak = float(hi_smooth.max())
    if peak < 1.5 * mad:
        decision(
            "asic.find_window",
            inputs={
                "frame_id": _frame_id(overview),
                "pixel_m": float(overview.pixel),
                "bg": round(bg, 1),
                "mad": round(mad, 1),
                "peak": round(peak, 1),
            },
            outputs={"found": False, "reason": "low_peak_contrast"},
        )
        raise NoTarget("No high-contrast stepped window found in overview")

    mask = hi_smooth > max(1.5 * mad, 0.18 * peak)
    kx = max(3, round(22e-6 / nat_px) | 1)
    ky = max(3, round(16e-6 / nat_px) | 1)
    # Match SciPy's false exterior for both erosion and dilation.
    mask = cv2.morphologyEx(
        mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((ky, kx), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ko = max(3, round(12e-6 / nat_px) | 1)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((ko, ko), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    lbl, n = label(mask)
    best_score = -1.0
    best_bounds: tuple[int, int, int, int] | None = None
    comp_summaries: list[dict[str, float | bool]] = []
    n_passing = 0
    for idx in range(1, n + 1):
        comp = lbl == idx
        ys, xs = np.where(comp)
        w_m = (xs.max() - xs.min() + 1) * nat_px
        h_m = (ys.max() - ys.min() + 1) * nat_px
        area_m2 = float(xs.size) * nat_px * nat_px
        fill = float(xs.size) / float(
            (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        )
        ok_size = (
            45e-6 <= w_m <= 650e-6
            and 60e-6 <= h_m <= 800e-6
            and area_m2 >= 6000e-12
            and fill >= 0.35
        )
        if not ok_size:
            if len(comp_summaries) < 6:
                comp_summaries.append(
                    {
                        "w_m": float(w_m),
                        "h_m": float(h_m),
                        "area_m2": float(area_m2),
                        "fill": round(fill, 3),
                        "passed": False,
                    }
                )
            continue
        n_passing += 1
        score = float(hi[comp].sum())
        if len(comp_summaries) < 6:
            comp_summaries.append(
                {
                    "w_m": float(w_m),
                    "h_m": float(h_m),
                    "area_m2": float(area_m2),
                    "fill": round(fill, 3),
                    "score": round(score, 1),
                    "passed": True,
                }
            )
        if score > best_score:
            best_score = score
            best_bounds = (
                int(xs.min()),
                int(xs.max()) + 1,
                int(ys.min()),
                int(ys.max()) + 1,
            )

    if best_bounds is None:
        decision(
            "asic.find_window",
            inputs={
                "frame_id": _frame_id(overview),
                "pixel_m": float(overview.pixel),
                "bg": round(bg, 1),
                "mad": round(mad, 1),
                "peak": round(peak, 1),
                "n_components": int(n),
            },
            outputs={
                "found": False,
                "reason": "no_component_matching_physical_size",
                "components": comp_summaries,
            },
        )
        raise NoTarget(
            "No stepped ASIC window matching physical size found in overview"
        )

    c0, c1, r0, r1 = best_bounds
    # Tighten bounds against outer dark margin added by smoothing/closing
    sub_hi = hi[r0:r1, c0:c1]
    col_p = sub_hi.mean(axis=0)
    row_p = sub_hi.mean(axis=1)
    good_c = np.where(col_p > 0.15 * float(col_p.max()))[0]
    good_r = np.where(row_p > 0.15 * float(row_p.max()))[0]
    if good_c.size >= 4:
        c0, c1 = c0 + int(good_c[0]), c0 + int(good_c[-1]) + 1
    if good_r.size >= 4:
        r0, r1 = r0 + int(good_r[0]), r0 + int(good_r[-1]) + 1

    step = max(1, int(overview.step))
    u0, u1 = float(c0 * step), float(c1 * step)
    v0, v1 = float(r0 * step), float(r1 * step)
    x_a, y_a = overview.stage_at(u0, v0)
    x_b, y_b = overview.stage_at(u1, v1)
    box = WindowBox(
        u0=u0,
        u1=u1,
        v0=v0,
        v1=v1,
        x_min=min(x_a, x_b),
        x_max=max(x_a, x_b),
        y_min=min(y_a, y_b),
        y_max=max(y_a, y_b),
    )
    decision(
        "asic.find_window",
        inputs={
            "frame_id": _frame_id(overview),
            "pixel_m": float(overview.pixel),
            "bg": round(bg, 1),
            "mad": round(mad, 1),
            "peak": round(peak, 1),
            "n_components": int(n),
        },
        outputs={
            "found": True,
            "n_passing": n_passing,
            "score": round(best_score, 1),
            "u_box": [u0, u1],
            "v_box": [v0, v1],
            "x_range_m": [box.x_min, box.x_max],
            "y_range_m": [box.y_min, box.y_max],
            "width_m": box.width_m,
            "height_m": box.height_m,
        },
    )
    return box


def _split_wide_band(
    col_mean: np.ndarray, s: int, e: int, bg: float, nat_px: float
) -> list[tuple[int, int]]:
    """Split an unusually wide single-orientation band at deep step troughs if present."""
    if (e - s) * nat_px <= 72e-6:
        return [(s, e)]
    seg = col_mean[s:e]
    hi = float(np.percentile(seg, 85))
    thr = bg + 0.25 * max(hi - bg, 1.0)
    trough = seg < thr
    min_run = max(2, round(2.0e-6 / nat_px))
    cuts = []
    padded = np.concatenate([[False], trough, [False]])
    ts = np.where(~padded[:-1] & padded[1:])[0]
    te = np.where(padded[:-1] & ~padded[1:])[0]
    for a, b in zip(ts, te):
        if (
            b - a >= min_run
            and a > round(12e-6 / nat_px)
            and (len(seg) - b) > round(12e-6 / nat_px)
        ):
            cuts.append((s + int(a), s + int(b)))
    if not cuts:
        return [(s, e)]
    out = []
    cur = s
    for a, b in cuts:
        if (a - cur) * nat_px >= 12e-6:
            out.append((cur, a))
        cur = b
    if (e - cur) * nat_px >= 12e-6:
        out.append((cur, e))
    return out or [(s, e)]


def segment_terraces(zoom: Frame, window: WindowBox | None = None) -> list[Terrace]:
    """Segment striped metal terraces inside a zoomed BSE window frame."""
    nat, nat_px = _native(zoom, despike=True)
    h, _w = nat.shape

    if window is not None:
        _, r_a = _stage_to_native(zoom, window.x_center, window.y_max)
        _, r_b = _stage_to_native(zoom, window.x_center, window.y_min)
        margin_r = max(2, round(4e-6 / nat_px))
        r0 = max(0, round(min(r_a, r_b)) + margin_r)
        r1 = min(h, round(max(r_a, r_b)) - margin_r)
        if r1 - r0 < max(16, round(20e-6 / nat_px)):
            r0, r1 = 0, h
    else:
        r0, r1 = 0, h

    roi = nat[r0:r1, :]
    bg = float(np.percentile(roi, 20))
    low_pix = roi[roi <= np.percentile(roi, 45)]
    mad = (
        max(float(np.median(np.abs(low_pix - bg))) * 1.4826, 200.0)
        if low_pix.size
        else 500.0
    )

    col_mean = roi.mean(axis=0)
    dy = np.abs(np.diff(roi, axis=0)).mean(axis=0)
    dx = np.pad(np.abs(np.diff(roi, axis=1)).mean(axis=0), (0, 1), mode="edge")
    bg_dy = float(np.percentile(dy, 25))
    bg_dx = float(np.percentile(dx, 25))

    ks = max(3, round(3.5e-6 / nat_px) | 1)
    h_sc = uniform_filter1d(np.maximum(0.0, dy - bg_dy), size=ks)
    v_sc = uniform_filter1d(np.maximum(0.0, dx - bg_dx), size=ks)
    m_sc = uniform_filter1d(np.maximum(0.0, col_mean - bg), size=ks)

    grad_max = max(float(h_sc.max()), float(v_sc.max()))
    m_max = float(m_sc.max())
    seg_inputs = {
        "frame_id": _frame_id(zoom),
        "pixel_m": float(zoom.pixel),
        "has_window": window is not None,
        "roi_rows": [int(r0), int(r1)],
        "bg": round(bg, 1),
        "mad": round(mad, 1),
        "m_max": round(m_max, 1),
        "grad_max": round(grad_max, 1),
    }
    if m_max < 2.0 * mad or grad_max < 1.0 * mad:
        decision(
            "asic.segment_terraces",
            inputs=seg_inputs,
            outputs={"count": 0, "reason": "low_contrast_or_gradient", "terraces": []},
        )
        return []

    grad_thr = max(1.0 * mad, 0.12 * grad_max)
    bright = m_sc > max(2.0 * mad, 0.20 * m_max)
    is_h = bright & (h_sc >= v_sc)
    is_v = bright & (v_sc > h_sc)

    raw_bands: list[tuple[int, int, str]] = []
    min_w_px = max(4, round(12e-6 / nat_px))
    for ori, mask1d in (("H", is_h), ("V", is_v)):
        padded = np.concatenate([[False], mask1d, [False]])
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        for s, e in zip(starts, ends):
            if int(e - s) >= min_w_px:
                for a, b in _split_wide_band(col_mean, int(s), int(e), bg, nat_px):
                    if (
                        float(np.percentile(np.maximum(h_sc[a:b], v_sc[a:b]), 75))
                        > grad_thr
                    ):
                        raw_bands.append((a, b, ori))

    raw_bands.sort(key=lambda item: item[0])
    step = max(1, int(zoom.step))

    if window is not None:
        y_min, y_max = window.y_min, window.y_max
    else:
        _, ya = zoom.stage_at(512.0, float(r0 * step))
        _, yb = zoom.stage_at(512.0, float(r1 * step))
        y_min, y_max = min(ya, yb), max(ya, yb)

    terraces: list[Terrace] = []
    for idx, (s, e, ori) in enumerate(raw_bands):
        u0, u1 = float(s * step), float(e * step)
        xa, _ = zoom.stage_at(u0, 384.0)
        xb, _ = zoom.stage_at(u1, 384.0)
        terraces.append(
            Terrace(
                index=idx,
                u0=u0,
                u1=u1,
                orientation=ori,
                x_min=min(xa, xb),
                x_max=max(xa, xb),
                y_min=y_min,
                y_max=y_max,
            )
        )

    # Pre-tune astigmatism at 350x can blur one of the 4 equal ~45 um terraces below stripe threshold.
    # Fill any >=30 um unsegmented gap inside the stepped window so identify_layers probes all 4 layers.
    if window is not None and 1 <= len(terraces) < 4 and window.width_m >= 130e-6:
        terraces.sort(key=lambda t: t.x_max, reverse=True)
        filled: list[Terrace] = []
        cursor_x = window.x_max

        def _append_gap(hi_x: float, lo_x: float, neighbor_ori: str) -> None:
            gap_w = hi_x - lo_x
            if gap_w < 30e-6:
                return
            n_slots = max(1, round(gap_w / 46e-6))
            slot_w = gap_w / n_slots
            cur_ori = "V" if neighbor_ori == "H" else "H"
            for k in range(n_slots):
                sx_hi = hi_x - k * slot_w
                sx_lo = sx_hi - slot_w
                cu0, _ = _stage_to_native(zoom, sx_hi, window.y_center)
                cu1, _ = _stage_to_native(zoom, sx_lo, window.y_center)
                filled.append(
                    Terrace(
                        index=0,
                        u0=float(min(cu0, cu1) * step),
                        u1=float(max(cu0, cu1) * step),
                        orientation=cur_ori,
                        x_min=sx_lo,
                        x_max=sx_hi,
                        y_min=y_min,
                        y_max=y_max,
                    )
                )
                cur_ori = "V" if cur_ori == "H" else "H"

        for t in terraces:
            _append_gap(cursor_x, t.x_max, t.orientation)
            filled.append(t)
            cursor_x = min(cursor_x, t.x_min)
        _append_gap(cursor_x, window.x_min, terraces[-1].orientation)
        for new_idx, t in enumerate(filled):
            t.index = new_idx
        terraces = filled

    decision(
        "asic.segment_terraces",
        inputs=seg_inputs,
        outputs={
            "count": len(terraces),
            "terraces": [
                {
                    "index": t.index,
                    "orientation": t.orientation,
                    "u_box": [t.u0, t.u1],
                    "x_range_m": [t.x_min, t.x_max],
                    "width_m": t.width_m,
                }
                for t in terraces
            ],
        },
    )
    return terraces


def _roi_for_terrace(
    frame: Frame,
    terrace: Terrace,
    nat: np.ndarray,
    nat_px: float,
    inset_x_m: float = 2.5e-6,
    inset_y_m: float = 2.5e-6,
) -> tuple[int, int, int, int] | None:
    """Return (r0, r1, c0, c1) native slice overlapping terrace, inset from walls."""
    h, w = nat.shape
    c_a, r_a = _stage_to_native(
        frame, terrace.x_max - inset_x_m, terrace.y_max - inset_y_m
    )
    c_b, r_b = _stage_to_native(
        frame, terrace.x_min + inset_x_m, terrace.y_min + inset_y_m
    )
    c0 = max(0, math.ceil(min(c_a, c_b)))
    c1 = min(w, math.floor(max(c_a, c_b)))
    r0 = max(0, math.ceil(min(r_a, r_b)))
    r1 = min(h, math.floor(max(r_a, r_b)))
    min_span = max(12, round(6e-6 / nat_px))
    if c1 - c0 < min_span or r1 - r0 < min_span:
        return None
    return r0, r1, c0, c1


def _estimate_pitch_1d(
    prof: np.ndarray, nat_px: float
) -> tuple[float, float, float] | None:
    """Measure fundamental (pitch_m, line_width_m, gap_width_m) from a 1D track profile."""
    n = prof.size
    if n < 16:
        return None
    lo = float(np.percentile(prof, 15))
    hi = float(np.percentile(prof, 85))
    if hi - lo < 2500.0:
        return None

    # Remove slow illumination/charging slope so low-frequency drift cannot masquerade as pitch.
    if n >= 24:
        k_hp = min(n // 2 | 1, max(9, round(8.0e-6 / nat_px) | 1))
        sig = prof - uniform_filter1d(prof, size=k_hp, mode="nearest")
    else:
        sig = prof - float(np.mean(prof))
    norm = float(np.dot(sig, sig))
    if norm <= 0.0:
        return None
    ac = np.correlate(sig, sig, mode="full")[n - 1 :] / norm
    max_lag = min(n // 2, max(12, round(12e-6 / nat_px)))

    # Find first negative trough, then the first strong positive peak after it.
    neg_idx = np.where(ac[1:max_lag] < -0.15)[0]
    start_lag = int(neg_idx[0]) + 2 if neg_idx.size else 2

    best_lag: float | None = None
    for lag in range(max(2, start_lag), max_lag - 1):
        if ac[lag] > 0.30 and ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1]:
            denom = ac[lag - 1] - 2.0 * ac[lag] + ac[lag + 1]
            delta = 0.5 * (ac[lag - 1] - ac[lag + 1]) / denom if denom < -1e-9 else 0.0
            best_lag = float(lag) + float(np.clip(delta, -0.5, 0.5))
            break

    if best_lag is None:
        # Fallback to FFT dominant frequency
        fft = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(n, d=1.0)
        fft[:2] = 0.0
        k = int(np.argmax(fft))
        if freqs[k] <= 0.0:
            return None
        best_lag = 1.0 / float(freqs[k])

    # Guard against 2x harmonic aliasing: if half-lag also has a strong positive autocorrelation peak, use it.
    if best_lag >= 6.0:
        half_lag = round(best_lag / 2.0)
        if 2 <= half_lag < max_lag - 1:
            win = ac[max(2, half_lag - 1) : min(max_lag, half_lag + 2)]
            if win.size and float(win.max()) > 0.30:
                best_lag = best_lag / 2.0

    # Weak, slowly varying bands can yield a spurious long pitch. Require
    # enough of the measured contrast to repeat one period later.
    if (hi - lo) * ac[round(best_lag)] < 2500.0:
        return None
    pitch_m = best_lag * nat_px
    duty = float(np.clip(np.mean(prof > 0.5 * (lo + hi)), 0.2, 0.8))
    return pitch_m, pitch_m * duty, pitch_m * (1.0 - duty)


def measure_terrace_pitch(
    frame: Frame, terrace: Terrace
) -> tuple[float, float, float, str] | None:
    """Measure unaliased pitch, line width, gap width, and orientation on a high-res BSE frame."""
    nat, nat_px = _native(frame, despike=True)
    sl = _roi_for_terrace(
        frame, terrace, nat, nat_px, inset_x_m=2.5e-6, inset_y_m=2.5e-6
    )
    if sl is None:
        return None
    r0, r1, c0, c1 = sl
    roi = nat[r0:r1, c0:c1]

    # Scan-line noise can dominate the raw gradients even on vertical tracks.
    best, contrast = None, 0.0
    for ori, canon in (("H", roi), ("V", roi.T)):
        prof = np.median(canon, axis=1)
        est = _estimate_pitch_1d(prof, nat_px)
        if est is not None:
            span = float(np.ptp(np.percentile(prof, (15, 85))))
            if span > contrast:
                best, contrast = (*est, ori), span
    return best


def _extract_tracks(
    canon: np.ndarray,
) -> tuple[np.ndarray, float, float, list[tuple[int, int]], list[tuple[int, int]]]:
    """Extract canonical defect-free row profile, (I_diel, I_metal), tracks, and gaps."""
    row_med = np.median(canon, axis=1).astype(np.float32)
    i_diel = float(np.percentile(row_med, 15))
    i_metal = float(np.percentile(row_med, 85))
    span = i_metal - i_diel
    if span < 3500.0:
        return row_med, i_diel, i_metal, [], []

    mid = i_diel + 0.5 * span
    h = row_med.size
    prof_for_mask = (
        uniform_filter1d(row_med, size=3, mode="nearest") if h >= 24 else row_med
    )
    is_metal = prof_for_mask > mid

    def runs(mask: np.ndarray) -> list[tuple[int, int]]:
        padded = np.concatenate([[False], mask, [False]])
        s = np.where(~padded[:-1] & padded[1:])[0]
        e = np.where(padded[:-1] & ~padded[1:])[0]
        raw = [
            (int(a), int(b)) for a, b in zip(s, e) if a > 0 and b < h and (b - a) >= 2
        ]
        if len(raw) >= 4:
            widths = [b - a for a, b in raw]
            min_w = max(2, int(0.35 * float(np.percentile(widths, 75))))
            raw = [(a, b) for a, b in raw if (b - a) >= min_w]
        return raw

    return row_med, i_diel, i_metal, runs(is_metal), runs(~is_metal)


def _remove_slow_col_drift(
    canon: np.ndarray, tracks: list[tuple[int, int]], nat_px: float
) -> np.ndarray:
    """Remove slow horizontal illumination/charging drift across metal tracks."""
    if not tracks or canon.shape[1] < 24:
        return canon
    metal_rows = np.concatenate([np.arange(a, b) for a, b in tracks])
    if metal_rows.size == 0:
        return canon
    col_med = np.median(canon[metal_rows, :], axis=0)
    k = max(15, round(14e-6 / nat_px) | 1)
    if k >= col_med.size:
        return canon
    drift = uniform_filter1d(
        col_med - float(np.median(col_med)), size=k, mode="nearest"
    )
    return canon - drift[None, :]


def _connected_top_to_bottom(mask: np.ndarray) -> bool:
    """Return True if an 8-connected path in mask connects row 0 to row -1."""
    if mask.size == 0 or not mask[0].any() or not mask[-1].any():
        return False
    lbl, _ = label(mask, structure=np.ones((3, 3), dtype=int))
    top_ids = set(np.unique(lbl[0])) - {0}
    bot_ids = set(np.unique(lbl[-1])) - {0}
    return bool(top_ids & bot_ids)


def _connected_left_to_right(mask: np.ndarray) -> bool:
    """Return True if an 8-connected path in mask connects col 0 to col -1."""
    return _connected_top_to_bottom(mask.T)


def _canon_to_frame(
    frame: Frame,
    r0: int,
    c0: int,
    ori: str,
    r_c: float,
    c_c: float,
) -> tuple[float, float, float, float]:
    """Map canonical (r_c, c_c) inside ROI (r0, c0) back to (u, v, x, y)."""
    if ori == "H":
        nat_row = r0 + r_c
        nat_col = c0 + c_c
    else:
        nat_row = r0 + c_c
        nat_col = c0 + r_c
    u, v = _native_to_expanded(frame, nat_col, nat_row)
    x, y = frame.stage_at(u, v)
    return u, v, x, y


def _dedupe_candidates(
    cands: list[Candidate], radius_m: float = 2.0e-6
) -> list[Candidate]:
    kept: list[Candidate] = []
    for cand in sorted(cands, key=lambda c: c.score, reverse=True):
        if all(
            math.hypot(cand.x - prev.x, cand.y - prev.y) > radius_m for prev in kept
        ):
            kept.append(cand)
    return kept


def _identify_layers(
    terraces: list[Terrace],
    capture: Callable[..., Frame],
) -> tuple[list[Terrace], list[Frame]]:
    """Probe pairs of adjacent terraces at high mag to measure unaliased pitches."""
    probe_frames: list[Frame] = []
    i = 0
    while i < len(terraces):
        if i + 1 < len(terraces):
            t_a, t_b = terraces[i], terraces[i + 1]
            x_mid = 0.5 * (t_a.x_center + t_b.x_center)
            y_mid = 0.5 * (t_a.y_center + t_b.y_center)
            span_x = abs(t_a.x_center - t_b.x_center)
            hfw_need = max(span_x * 1.65, 64e-6)
            mag = int(np.clip(round(_HFW_AT_1X / hfw_need / 50.0) * 50, 1000, 2000))
            sx, sy = _clamp_stage(x_mid, y_mid)
            frame = capture(
                stageX=sx, stageY=sy, mag=mag, detector="bse", hv=15000,
                srot=0.0, res="1024x768",
            )
            probe_frames.append(frame)
            for t in (t_a, t_b):
                est = measure_terrace_pitch(frame, t)
                if est is not None:
                    t.pitch_m, t.line_width_m, t.gap_width_m, t.orientation = est
            i += 2
        else:
            t_a = terraces[i]
            sx, sy = _clamp_stage(t_a.x_center, t_a.y_center)
            mag = int(
                np.clip(
                    round(_HFW_AT_1X / max(t_a.width_m * 1.4, 60e-6) / 50.0) * 50,
                    1200,
                    2200,
                )
            )
            frame = capture(
                stageX=sx, stageY=sy, mag=mag, detector="bse", hv=15000,
                srot=0.0, res="1024x768",
            )
            probe_frames.append(frame)
            est = measure_terrace_pitch(frame, t_a)
            if est is not None:
                t_a.pitch_m, t_a.line_width_m, t_a.gap_width_m, t_a.orientation = est
            i += 1

    measured = [t for t in terraces if t.pitch_m is not None]
    ordered = sorted(measured, key=lambda t: float(t.pitch_m or 0.0), reverse=True)
    decision(
        "asic.identify_layers",
        inputs={
            "n_terraces": len(terraces),
            "probe_frame_ids": [_frame_id(f) for f in probe_frames],
        },
        outputs={
            "measured_count": len(ordered),
            "unmeasured_indices": [t.index for t in terraces if t.pitch_m is None],
            "ordered": [
                {
                    "index": t.index,
                    "orientation": t.orientation,
                    "pitch_m": t.pitch_m,
                    "line_width_m": t.line_width_m,
                    "gap_width_m": t.gap_width_m,
                    "x_center": t.x_center,
                    "width_m": t.width_m,
                }
                for t in ordered
            ],
        },
    )
    return ordered + [t for t in terraces if t.pitch_m is None], probe_frames


def _terrace_search_order(layers: list[Terrace], task: str) -> list[Terrace]:
    """Rank candidate terraces for M4 (crack) or M3 (short) from coarsest to finest pitch."""
    ordered_desc = [t for t in layers if t.pitch_m is not None]
    n = len(ordered_desc)
    if task == "try-hunt-track-crack":
        # M4 can be on either edge. The sweep can recover pitch from local
        # tracks even when the original paired probe was too blurred.
        outer = max((t.index for t in layers), default=0)
        missing = [t for t in layers if t.pitch_m is None and t.index in (0, outer)]
        if n >= 5:
            return [ordered_desc[1], ordered_desc[0], ordered_desc[2], *missing]
        return ordered_desc[:2] + missing
    # try-hunt-track-short (M3)
    if n >= 5:
        return [ordered_desc[2], ordered_desc[1], ordered_desc[3]]
    if n >= 3:
        return [ordered_desc[1], ordered_desc[2], ordered_desc[0]]
    if n == 2:
        return [ordered_desc[1], ordered_desc[0]]
    return ordered_desc


def _hv_sharpness(image: np.ndarray) -> float:
    """2-axis geometric-mean (H * V) sharpness with p50 normalization & saturation masking.

    Rejects 1D line-focus astigmatism (zero if either H or V blurs) and resists carbon
    contamination darkening across consecutive pre-tune frames.
    """
    import cv2

    a = image.astype(np.float32)
    if min(a.shape) < 16:
        return 0.0
    unsat = a < 65000.0
    if float(np.mean(unsat)) < 0.5:
        return 0.0
    p50 = float(np.median(a[unsat]))
    a_n = a * (30000.0 / max(p50, 2000.0))
    b = cv2.GaussianBlur(a_n, (0, 0), 1.4)
    gx = cv2.Sobel(b, -1, 1, 0) / 8.0
    gy = cv2.Sobel(b, -1, 0, 1) / 8.0
    valid = cv2.erode(unsat.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if float(np.mean(valid)) < 0.25:
        valid = unsat
    dx = float(np.median(np.abs(np.diff(a_n, axis=1)))) * 1.4826 / math.sqrt(2.0)
    dy = float(np.median(np.abs(np.diff(a_n, axis=0)))) * 1.4826 / math.sqrt(2.0)
    noise = min(dx, dy)
    sx = max(0.0, float(np.percentile(np.abs(gx[valid]), 90)) - 0.14 * noise)
    sy = max(0.0, float(np.percentile(np.abs(gy[valid]), 90)) - 0.14 * noise)
    return float((sx * sy) / 100.0)


def _ensure_asic_sharp(
    zoom: Frame,
    terraces: list[Terrace],
    capture: Callable[..., Frame],
) -> bool:
    """Pre-tune stigX/Y & focus on an H/V terrace boundary before pitch measurement."""
    controls = zoom.state.get("controls") or {}
    if (
        not terraces
        or "focus" not in controls
        or "stigX" not in controls
        or "stigY" not in controls
    ):
        return False

    # Aim at the boundary between two adjacent orthogonal terraces so BOTH H and V tracks constrain stigX/Y.
    pair = None
    mid_idx = len(terraces) // 2
    for i in sorted(range(len(terraces) - 1), key=lambda k: abs(k + 0.5 - mid_idx)):
        if terraces[i].orientation != terraces[i + 1].orientation:
            pair = (terraces[i], terraces[i + 1])
            break
    if pair is not None:
        sx, sy = _clamp_stage(
            0.5 * (pair[0].x_center + pair[1].x_center),
            0.5 * (pair[0].y_center + pair[1].y_center),
        )
        ref_t = pair[1]
    else:
        ref_t = terraces[min(len(terraces) - 1, mid_idx)]
        sx, sy = _clamp_stage(ref_t.x_center, ref_t.y_center)

    nat_z, nat_px_z = _native(zoom, despike=True)
    sl_z = _roi_for_terrace(zoom, ref_t, nat_z, nat_px_z)
    probe_q, probe_ratio = (
        sharpness_stats(nat_z[sl_z[0] : sl_z[1], sl_z[2] : sl_z[3]])
        if sl_z is not None
        else sharpness_stats(nat_z)
    )
    # On real Virtual SEM ("lowVac" in controls), hidden astigmatism/defocus is randomized per run;
    # always pre-tune before _identify_layers so fine M3 tracks never alias.
    if "lowVac" not in controls and probe_q >= 180.0 and probe_ratio >= 1.35:
        return False

    extra: dict[str, object] = {}
    if "lowVac" in controls and "pres" in controls:
        extra["lowVac"] = True
        extra["pres"] = 80
        extra["dwell"] = controls.get("dwell", 1e-6)

    def score_frame(fr: Frame) -> float:
        if fr.ro.get("charging") and "lowVac" in (fr.state.get("controls") or {}):
            extra["lowVac"] = True
            extra["pres"] = 80
        nat, _ = _native(fr, despike=True)
        # On an H+V terrace boundary, consistently use 2-axis geometric-mean sharpness
        # (never mix scales with periodic_sharpness, which rewards 1D line focus).
        if pair is not None:
            return _hv_sharpness(nat)
        return periodic_sharpness(nat)[0]

    # Step along the vertical H/V boundary between sweeps on real SEM so carbon contamination
    # from earlier frames never depresses scores and freezes best_q on an early suboptimal setting.
    if pair is not None and "lowVac" in controls:
        ov_ymin = max(pair[0].y_min, pair[1].y_min) + 20e-6
        ov_ymax = min(pair[0].y_max, pair[1].y_max) - 20e-6
        if ov_ymax - ov_ymin >= 50e-6:
            y_probe = float(np.clip(sy - 25e-6, ov_ymin, ov_ymax))
            y_stig = float(np.clip(sy, ov_ymin, ov_ymax))
            y_focus = float(np.clip(sy + 25e-6, ov_ymin, ov_ymax))
        else:
            y_probe = y_stig = y_focus = sy
    else:
        y_probe = y_stig = y_focus = sy

    cur_y = y_probe

    def grab(**kw: object) -> Frame:
        return capture(
            stageX=sx,
            stageY=cur_y,
            mag=2200,
            srot=0.0,
            detector="bse",
            hv=15000,
            spot=3,
            res="512x384",
            **extra,
            **kw,
        )

    focus = float(controls["focus"])
    stig_x = float(controls["stigX"])
    stig_y = float(controls["stigY"])
    base_fr = grab(focus=focus, stigX=stig_x, stigY=stig_y)
    best_q = score_frame(base_fr)

    # 5-point 2D corner probe breaks dual-axis astigmatism masking when baseline sharpness is low.
    knobs = {"stigX": stig_x, "stigY": stig_y}
    corner_moved = False
    if best_q < 2500.0:
        for sx0, sy0 in ((-0.35, -0.35), (-0.35, 0.35), (0.35, -0.35), (0.35, 0.35)):
            q_c = score_frame(grab(focus=focus, stigX=sx0, stigY=sy0))
            if q_c > best_q * 1.04:
                best_q = q_c
                knobs["stigX"], knobs["stigY"] = sx0, sy0
                corner_moved = True

    # Move to a fresh spot along the boundary and refresh best_q before stigX/stigY refinement.
    if y_stig != cur_y:
        cur_y = y_stig
        best_q = score_frame(grab(focus=focus, **knobs))

    # Refine hidden column astigmatism (+-0.24 then +-0.10) so BOTH H and V tracks are crisp.
    for axis in ("stigX", "stigY"):
        for step in (0.24, 0.10):
            origin = knobs[axis]
            cands = [(best_q, origin)]
            for sign in (-1, 1):
                val = float(np.clip(origin + step * sign, -1.0, 1.0))
                q_s = score_frame(grab(focus=focus, **{**knobs, axis: val}))
                cands.append((q_s, val))
            new_q, new_v = max(cands, key=lambda item: item[0])
            if new_v != origin and new_q > best_q * 1.04:
                knobs[axis] = new_v
                best_q = new_q
                if step == 0.24:
                    ext = float(np.clip(new_v + (new_v - origin), -1.0, 1.0))
                    if not math.isclose(ext, new_v, abs_tol=1e-9):
                        eq = score_frame(grab(focus=focus, **{**knobs, axis: ext}))
                        if eq > best_q * 1.02:
                            knobs[axis] = ext
                            best_q = eq
            elif step == 0.24 and not corner_moved:
                break

    # Move to a fresh spot along the boundary and refresh best_q before focus hill-climb.
    if y_focus != cur_y:
        cur_y = y_focus
        best_q = score_frame(grab(focus=focus, **knobs))

    # Coarse-to-fine focus hill-climb (covers +-140 um specimen height offset)
    for step_f, max_ext in ((45e-6, 2), (12e-6, 1)):
        lo_f = float(np.clip(focus - step_f, 0.0015, 0.040))
        hi_f = float(np.clip(focus + step_f, 0.0015, 0.040))
        q_lo = score_frame(grab(focus=lo_f, **knobs))
        q_hi = score_frame(grab(focus=hi_f, **knobs))
        if max(q_lo, q_hi) > best_q * 1.03:
            direction = -1.0 if q_lo >= q_hi else 1.0
            cur_f = lo_f if direction < 0 else hi_f
            cur_q = max(q_lo, q_hi)
            prev_q = best_q
            for _ in range(max_ext):
                nxt_f = float(np.clip(cur_f + direction * step_f, 0.0015, 0.040))
                if math.isclose(nxt_f, cur_f, abs_tol=1e-9):
                    break
                nxt_q = score_frame(grab(focus=nxt_f, **knobs))
                if nxt_q > cur_q * 1.02:
                    prev_q, cur_q, cur_f = cur_q, nxt_q, nxt_f
                else:
                    if direction < 0:
                        delta = peak(nxt_q, cur_q, prev_q, step_f)
                    else:
                        delta = peak(prev_q, cur_q, nxt_q, step_f)
                    cur_f = float(np.clip(cur_f + delta, 0.0015, 0.040))
                    break
            focus = cur_f
            best_q = cur_q

    # Apply tuned column state once
    grab(focus=focus, **knobs)
    decision(
        "asic.pre_tune",
        inputs={
            "terrace_index": ref_t.index,
            "probe_q": round(probe_q, 2),
            "probe_ratio": round(probe_ratio, 3),
        },
        outputs={
            "focus": focus,
            "stigX": round(knobs["stigX"], 3),
            "stigY": round(knobs["stigY"], 3),
            "best_q": round(best_q, 2),
            "lowVac": bool(extra.get("lowVac", False)),
        },
    )
    return True


def _request_early(cand: Candidate) -> bool:
    feature = "disconnected" if cand.kind == "crack" else "strict_connected"
    return cand.score >= 1.6 and bool(cand.metrics.get(feature))


def _sweep_terrace(
    terrace: Terrace,
    task: str,
    capture: Callable[..., Frame],
    cached_frames: list[Frame],
    *,
    wire_focus: dict[str, float] | None = None,
) -> list[Candidate] | Target:
    """Sweep the full height of one terrace with minimal overlapping tiles."""
    from .track_crack import detect_cracks_in_roi
    from .track_short import detect_shorts_in_roi

    pitch_m = terrace.pitch_m or 1.2e-6
    if task == "try-hunt-track-short":
        px_target = min(pitch_m / 8.5, 0.085e-6)
    else:
        px_target = min(pitch_m / 7.0, 0.10e-6)
    mag = int(np.clip(round(_HFW_AT_1X / (1024.0 * px_target) / 50.0) * 50, 1000, 2600))
    hfw = _HFW_AT_1X / mag
    vfw = 0.75 * hfw

    # Choose 1 column when terrace fits in HFW, else 2 columns
    if terrace.width_m <= hfw * 0.88:
        xs = [terrace.x_center]
    else:
        stride_x = hfw * 0.85
        nx = max(2, math.ceil(terrace.width_m / stride_x))
        xs = list(
            np.linspace(terrace.x_min + hfw * 0.45, terrace.x_max - hfw * 0.45, nx)
        )

    # Horizontal M3 wires can carry a sphere up to the top wall. Include
    # that wall in both the survey and its subsequent strict close-up.
    edge_short = task == TASKS[1] and terrace.orientation == "H"
    margin = 0.0 if edge_short else 3e-6
    inset = -1.5e-6 if edge_short else 2.5e-6
    y_span = max(0.0, terrace.height_m - 2 * margin)
    if y_span <= vfw * 0.92:
        ys = [terrace.y_center]
    else:
        offset = margin + (0.47 if edge_short else 0.48) * vfw
        y_lo = terrace.y_min + offset
        y_hi = terrace.y_max - offset
        # >7 µm overlap at 1450x leaves room for an unclipped bridge
        # without another exposure just because the edge moved outwards.
        steps = (
            (y_hi - y_lo) / (vfw * 0.88)
            if edge_short
            else (y_span - vfw) / (vfw * 0.85)
        )
        ny = max(2, 1 + math.ceil(steps))
        if y_lo >= y_hi:
            ys = [terrace.y_center]
        else:
            ys = list(np.linspace(y_hi, y_lo, ny))

    detect = (
        detect_cracks_in_roi if task == "try-hunt-track-crack" else detect_shorts_in_roi
    )
    import cv2

    def _survey_img(nat_arr: np.ndarray) -> np.ndarray:
        if task == "try-hunt-track-crack":
            # Mild Gaussian denoising suppresses BSE shot noise in survey tiles without blurring M4 breaks.
            return cv2.GaussianBlur(nat_arr.astype(np.float32), (0, 0), 1.3)
        return nat_arr

    cands: list[Candidate] = []
    tiles_acquired = 0
    tiles_skipped_cached = 0

    # A tilted confirmation cannot cover a level pitch survey.
    cached_frames = [f for f in cached_frames if not f.angle]
    for frame in cached_frames:
        nat, nat_px = _native(frame, despike=True)
        sl = _roi_for_terrace(frame, terrace, nat, nat_px, 2.5e-6, inset)
        if sl is not None:
            cands.extend(
                detect(frame, terrace, _survey_img(nat), nat_px, sl, strict=False)
            )

    # Preserve full coverage. Cracks cluster in the central span and shorts
    # at the start of the sweep. Search order never supplies a coordinate.
    if wire_focus and task == TASKS[0]:
        ys.sort(key=lambda y: abs(y - terrace.y_center))
    tried = None
    for col_idx, x_t in enumerate(xs):
        y_seq = ys if col_idx % 2 == 0 else list(reversed(ys))
        for y_t in y_seq:
            # Skip tile if a cached frame already fully covers this (x_t, y_t) at >= scan mag
            covered = False
            for cf in cached_frames:
                st = cf.ro["stage"]
                cf_hfw = float(cf.pixel) * 1024.0
                cf_vfw = float(cf.pixel) * 768.0
                if (
                    cf.pixel <= (_HFW_AT_1X / (1024.0 * mag)) * 1.15
                    and abs(float(st["x"]) - x_t) + 0.42 * terrace.width_m
                    <= 0.48 * cf_hfw
                    and abs(float(st["y"]) - y_t) + 0.35 * vfw <= 0.48 * cf_vfw
                ):
                    covered = True
                    break
            if covered:
                tiles_skipped_cached += 1
                continue

            sx, sy = _clamp_stage(x_t, y_t)
            sweep_kw: dict[str, object] = {
                "stageX": sx,
                "stageY": sy,
                "mag": mag,
                "detector": "bse",
                "hv": 15000,
                "spot": 4,
                "res": "1024x768",
            }
            if wire_focus:
                # The next tile restores exposure after a rejected close-up.
                sweep_kw.update(wire_focus)
                sweep_kw["dwell"] = 1e-6
            if task == TASKS[1]:
                sweep_kw["dwell"] = 2e-6
            sweep_kw["srot"] = 0.0
            frame = capture(**sweep_kw)
            tiles_acquired += 1
            nat, nat_px = _native(frame, despike=True)
            sl = _roi_for_terrace(frame, terrace, nat, nat_px, 2.5e-6, inset)
            if sl is None:
                continue
            local = detect(frame, terrace, _survey_img(nat), nat_px, sl, strict=False)
            cands.extend(local)
            if (
                wire_focus
                and tried is None
                and local
                and tiles_acquired < len(xs) * len(ys)
                and _request_early(local[0])
            ):
                tried = local[0]
                target = _verify_candidate(
                    task, terrace, tried, capture, pre_tuned=True
                )
                decision(
                    "asic.early",
                    inputs={"score": tried.score, "tile": tiles_acquired},
                    outputs={
                        "accepted": target is not None,
                        "saved": len(xs) * len(ys) - tiles_acquired if target else 0,
                    },
                )
                if target is not None:
                    return target
    radius = max(1.5e-6, pitch_m * 1.2)
    dedup = _dedupe_candidates(cands, radius_m=radius)
    if tried is not None:
        # A rejected speculative check must not displace an ordinary slot.
        dedup = [c for c in dedup if math.hypot(c.x - tried.x, c.y - tried.y) > radius]
    decision(
        "asic.sweep_terrace",
        inputs={
            "task": task,
            "terrace_index": terrace.index,
            "orientation": terrace.orientation,
            "pitch_m": pitch_m,
            "mag": mag,
            "grid": [len(xs), len(ys)],
            "tiles_acquired": tiles_acquired,
            "tiles_skipped_cached": tiles_skipped_cached,
        },
        outputs={
            "raw_count": len(cands),
            "dedup_count": len(dedup),
            "top_candidates": [
                {
                    "x": c.x,
                    "y": c.y,
                    "u": round(c.u, 2),
                    "v": round(c.v, 2),
                    "width_m": c.width_m,
                    "score": round(c.score, 4),
                    "metrics": c.metrics,
                }
                for c in dedup[:5]
            ],
        },
    )
    return dedup


def _closeup_mag(cand: Candidate) -> int:
    """Choose close-up mag so defect is ~32-44 native pixels wide with neighbor tracks visible."""
    px_for_width = max(cand.width_m, 0.45e-6) / 36.0
    px_for_pitch = cand.track_pitch_m / 20.0
    px_target = min(px_for_width, px_for_pitch)
    return int(
        np.clip(round(_HFW_AT_1X / (1024.0 * px_target) / 100.0) * 100, 3000, 8000)
    )


def _surface_target(bse_target: Target, surface: Frame) -> Target:
    """Project between two full-resolution, 2 µs detector images."""
    if not surface.angle:
        return bse_target.at(surface)
    # Rotate physical sample centers. Converting back to array coordinates
    # keeps a rejected symmetry fit on the original measured BSE point.
    t = replace(bse_target, sample_offset=(0.5, 0.5)).at(surface)
    return replace(t, u=t.u - 0.5, v=t.v - 0.5)


def _symmetric_surface(target, image):
    """Locate the center of a confirmed sphere or pair of opposing wire ends.

    Compare the local surface with its half turn. The displacement is
    twice the center offset. Keep the backscatter result on weak evidence.
    """
    r = round(0.74 * target.width)
    if not 10 <= r <= 120 or math.hypot(target.u - 512, target.v - 384) > 1.0:
        return target
    # Surface confirmation is centered on the backscatter position.
    h = round(0.36 * r)
    R = r + h + 4
    crop = image[384 - R : 385 + R, 512 - R : 513 + R].astype(np.float32)
    crop = cv2.GaussianBlur(crop, (0, 0), 1.2)[4:-4, 4:-4]
    lo, hi = np.percentile(crop, (1, 99.5))
    if hi - lo < 1500:
        return target
    np.clip(crop, lo, hi, out=crop)
    template = np.ascontiguousarray(crop[h:-h, h:-h][::-1, ::-1])
    score = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
    _, cc, _, (x, y) = cv2.minMaxLoc(score)
    if cc < 0.85 or min(x, y, 2 * h - x, 2 * h - y) < 1:
        return target
    u = 512 + 0.5 * (x - h + peak(*map(float, score[y, x - 1 : x + 2]), 1.0))
    v = 384 + 0.5 * (y - h + peak(*map(float, score[y - 1 : y + 2, x]), 1.0))
    if math.hypot(u - 512, v - 384) > 0.1 * target.width:
        return target
    x, y = target.frame.detector_point(u, v)
    decision(
        "asic.symmetry",
        inputs={"width": target.width},
        outputs={"score": cc, "u": x, "v": y},
    )
    return replace(target, u=x, v=y)


def _verify_candidate(
    task: str,
    terrace: Terrace,
    cand: Candidate,
    capture: Callable[..., Frame],
    *,
    pre_tuned: bool = False,
) -> Target | None:
    """Confirm with BSE and a low-voltage surface image from ETD or LVD."""
    from .track_crack import _etd_check_crack, detect_cracks_in_roi
    from .track_short import _etd_check_short, detect_shorts_in_roi

    mag = _closeup_mag(cand)
    sx, sy = _clamp_stage(cand.x, cand.y)
    bse = capture(
        stageX=sx,
        stageY=sy,
        mag=mag,
        detector="bse",
        srot=0.0,
        hv=15000,
        spot=4,
        dwell=2e-6,
        res="1024x768",
    )
    nat, nat_px = _native(bse, despike=True)
    near_wall = task == TASKS[1] and terrace.orientation == "H"
    sl = _roi_for_terrace(
        bse, terrace, nat, nat_px, inset_x_m=1.5e-6, inset_y_m=-1.5e-6 if near_wall else 1.5e-6
    )
    if sl is None:
        sl = (0, nat.shape[0], 0, nat.shape[1])

    detect = (
        detect_cracks_in_roi if task == "try-hunt-track-crack" else detect_shorts_in_roi
    )
    refined_list = detect(bse, terrace, nat, nat_px, sl, strict=True)
    search_r = max(4.0e-6, cand.track_pitch_m * 3.0)
    verify_inputs = {
        "task": task,
        "terrace_index": terrace.index,
        "orientation": terrace.orientation,
        "cand_xy": [cand.x, cand.y],
        "cand_score": round(cand.score, 4),
        "cand_width_m": cand.width_m,
        "closeup_mag": mag,
        "bse_frame_id": _frame_id(bse),
        "search_r_m": search_r,
    }
    near = [
        c for c in refined_list if math.hypot(c.x - cand.x, c.y - cand.y) <= search_r
    ]
    if not near:
        decision(
            "asic.verify_candidate",
            inputs=verify_inputs,
            outputs={
                "accepted": False,
                "stage": "bse_strict",
                "reason": "no_strict_match_within_radius",
                "refined_total": len(refined_list),
                "near_count": 0,
            },
        )
        return None
    best = near[0]

    # Low-kV surface-sensitive SE confirmation (ETD in HiVac, LVD in LowVac) at refined coordinates
    rx, ry = _clamp_stage(best.x, best.y)
    se_det = "lvd" if (bse.state.get("controls") or {}).get("lowVac") else "etd"
    # Slant the existing second view so a straight metal edge spans
    # several subpixel phases. The strict backscatter detection is unchanged.
    oblique = pre_tuned and se_det == "lvd" and not parse_charge_drift_m(bse.state)
    etd = capture(
        stageX=rx,
        srot=OBLIQUE if oblique else 0.0,
        stageY=ry,
        mag=mag,
        detector=se_det,
        hv=5000,
        spot=4,
        dwell=2e-6,
        res="1024x768",
    )
    surface = replace(etd, image=etd.aligned_image()) if etd.angle else etd
    if task == "try-hunt-track-crack":
        ok, etd_snr = _etd_check_crack(surface, best, terrace.orientation)
    else:
        ok, etd_snr = _etd_check_short(surface, best, terrace.orientation)
    if not ok:
        decision(
            "asic.verify_candidate",
            inputs=verify_inputs,
            outputs={
                "accepted": False,
                "stage": "etd_check",
                "reason": (
                    "etd_rejected_scratch"
                    if task == "try-hunt-track-crack"
                    else "etd_rejected_buried_crossing"
                ),
                "etd_frame_id": _frame_id(etd),
                "etd_snr": round(float(etd_snr), 4),
                "refined_xy": [best.x, best.y],
                "refined_score": round(best.score, 4),
                "refined_metrics": best.metrics,
            },
        )
        return None

    bse_target = Target(
        bse, best.u, best.v, float(best.width_m / bse.pixel), pre_tuned=pre_tuned
    )
    etd_target = _surface_target(bse_target, etd)
    if etd.angle and not parse_charge_drift_m(etd.state):
        etd_target = _symmetric_surface(etd_target, surface.image)
    q_bse = quality(bse_target)
    q_etd = quality(etd_target)
    # Prefer low-kV SE (5 kV LVD/ETD -> ~38 nm drift vs 585 nm at 15 kV BSE) whenever well-resolved.
    if q_etd >= 500.0 or (q_etd >= 140.0 and q_etd >= 0.55 * q_bse):
        decision(
            "asic.verify_candidate",
            inputs=verify_inputs,
            outputs={
                "accepted": True,
                "chosen_detector": se_det,
                "etd_frame_id": _frame_id(etd),
                "final_frame_id": _frame_id(etd),
                "etd_snr": round(float(etd_snr), 4),
                "q_bse": round(float(q_bse), 2),
                "q_etd": round(float(q_etd), 2),
                "refined_xy": [best.x, best.y],
                "refined_score": round(best.score, 4),
                "refined_metrics": best.metrics,
                "target_uv": [round(etd_target.u, 2), round(etd_target.v, 2)],
                "target_width_px": round(etd_target.width, 2),
            },
        )
        return etd_target

    # Recenter in high-contrast BSE if ETD has lower local edge contrast
    final_bse = capture(
        stageX=rx,
        stageY=ry,
        mag=mag,
        detector="bse",
        srot=0.0,
        hv=15000,
        spot=4,
        dwell=2e-6,
        res="1024x768",
    )
    final_target = bse_target.at(final_bse)
    decision(
        "asic.verify_candidate",
        inputs=verify_inputs,
        outputs={
            "accepted": True,
            "chosen_detector": "bse_recentered",
            "etd_frame_id": _frame_id(etd),
            "final_frame_id": _frame_id(final_bse),
            "etd_snr": round(float(etd_snr), 4),
            "q_bse": round(float(q_bse), 2),
            "q_etd": round(float(q_etd), 2),
            "refined_xy": [best.x, best.y],
            "refined_score": round(best.score, 4),
            "refined_metrics": best.metrics,
            "target_uv": [round(final_target.u, 2), round(final_target.v, 2)],
            "target_width_px": round(final_target.width, 2),
        },
    )
    return final_target


def _right_seam(line, width):
    # A row average suppresses horizontal tracks but retains vertical tracks.
    # Both pairs have a seam, so select the rightmost supported group.
    indices = np.arange(width + 1, len(line) - width)
    seam = indices[:, None]
    left = line[seam + np.arange(4 - width, -3)]
    right = line[seam + np.arange(4, width - 4)]
    edge = line[seam + np.arange(-2, 1)]
    noise = left.std(1)
    score = np.minimum(left.mean(1) - edge.mean(1), right.std(1) - noise) / (
        noise + 160
    )
    good = np.flatnonzero(score > 3)
    if not len(good):
        return None
    group = good[good > good[-1] - width // 2]
    return int(indices[group[np.argmax(score[group])]])


def _wire_rows(strip, lo, hi):
    # Correlate each row with the observed metal profile. Ignore small holes.
    ref = strip[lo:hi].mean(0)
    ref -= ref.mean()
    response = uniform_filter1d(strip @ ref / max(float(ref @ ref), 1.0), 5)
    threshold = 0.5 * (np.percentile(response, 15) + np.percentile(response, 85))
    rows = np.flatnonzero(response > threshold)
    if not len(rows):
        return 0, 0
    run = max(np.split(rows, np.flatnonzero(np.diff(rows) > 12) + 1), key=len)
    return int(run[0]), int(run[-1]) + 1


def quick_pair(overview):
    """Locate M3/M4 across the full raster, including split bright masks."""
    _validate_frame(overview)
    # Approximate physical terrace width, then validate both pitches on probes.
    width = round(47e-6 / overview.pixel)
    if overview.step != 1 or not 15 <= width <= 80:
        return None
    image = overview.image
    u = _right_seam(image.mean(0, dtype=np.float32), width)
    if u is None:
        return None
    lo, hi = _wire_rows(
        image[:, u + 4 : u + width - 4].astype(np.float32), 0, len(image)
    )
    if hi - lo < 5 * width:
        return None
    # Refine the seam using rows known to cross the exposed window. For the
    # final height estimate pool all layers to tolerate aliasing of one layer.
    u = _right_seam(image[lo + width : hi - width].mean(0, dtype=np.float32), width)
    if u is None or u < 3 * width:
        return None
    strip = image[:, u - 3 * width + 4 : u + width - 4].astype(np.float32)
    lo, hi = _wire_rows(strip, lo + width, hi - width)
    if not 7 * width < hi - lo < 10 * width:
        return None
    if (
        max(
            abs(overview.ro["stage"]["x"] - (i - 512) * overview.pixel)
            for i in (u - width + 1, u + width - 1)
        )
        > 0.0006
    ):
        return None
    _, y_max = overview.stage_at(512, lo)
    _, y_min = overview.stage_at(512, hi)
    decision(
        "asic.seam",
        inputs={"width_px": width, "frame_id": _frame_id(overview)},
        outputs={"u": u, "rows": [lo, hi], "usable": True},
    )

    def terrace(i, start, ori):
        a, b = start + 1, start + width - 1
        return Terrace(
            i,
            a,
            b,
            ori,
            overview.stage_at(b, 384)[0],
            overview.stage_at(a, 384)[0],
            y_min,
            y_max,
        )

    return terrace(2, u - width, "H"), terrace(3, u, "V")


def layout(overview: Frame, capture: Callable[..., Frame]):
    window = find_window(overview)
    # 2. Zoom onto the stepped window and segment its striped terraces (1 scan)
    hfw_zoom = max(window.width_m * 1.95, 340e-6)
    mag_zoom = int(np.clip(round(_HFW_AT_1X / hfw_zoom / 10.0) * 10, 220, 450))
    zx, zy = _clamp_stage(window.x_center, window.y_center)
    zoom = capture(
        stageX=zx, stageY=zy, mag=mag_zoom, detector="bse", hv=15000, res="1024x768"
    )
    terraces = segment_terraces(zoom, window=window)
    if not terraces:
        raise NoTarget("No striped metal terraces segmented in ASIC window")

    return zoom, terraces


def _wide_proposal(task, overview, region, settings, capture):
    """Request one early strict verification. Never submit a survey coordinate."""
    from . import chip_survey

    pitch = region.pitch_m
    if task == TASKS[1]:
        if overview.step != 1 or overview.ro["mag"] != 100:
            return None
        a, b = _stage_to_native(overview, region.x_max, region.y_max)
        c, d = _stage_to_native(overview, region.x_min, region.y_min)
        hit = chip_survey.bright_spot(
            overview.image, (round(b), round(d), round(a), round(c))
        )
        if hit is None:
            return None
        u, v, score = hit
        x, y = overview.stage_at(u, v)
        # The topology and width are measured again at the ordinary close-up.
        width = 1.8 * pitch
        candidate = Candidate(x, y, width, score, "short", region.index, pitch, u, v)
    else:
        if not 0.0 < region.height_m <= 405e-6:
            return None
        mag = 650
        edge = 0.46 * 0.75 * _HFW_AT_1X / mag
        for y in (region.y_center, region.y_max - edge, region.y_min + edge):
            x0, y0 = _clamp_stage(region.x_center, y)
            frame = capture(
                stageX=x0,
                stageY=y0,
                mag=mag,
                srot=0.0,
                hv=15000,
                spot=4,
                detector="bse",
                # Keep two-row gaps visible above the wide survey noise.
                dwell=2.0e-6,
                res="1024x768",
                **settings,
            )
            window = _roi_for_terrace(frame, region, frame.image, frame.pixel)
            if window is None:
                continue
            top, bottom, left, right = window
            hit = chip_survey.crack(frame.image[top:bottom, left:right], frame.pixel)
            if hit:
                col, row, score = hit
                u, v = col + left, row + top
                x, y = frame.stage_at(u, v)
                candidate = Candidate(
                    x, y, 0.42 * pitch, score, "crack", region.index, pitch, u, v
                )
                break
        else:
            return None
    decision(
        "asic.wide_proposal",
        inputs={"task": task},
        outputs={
            "u": u,
            "v": v,
            "x": x,
            "y": y,
            "score": score,
            "width": candidate.width_m,
        },
    )

    def centered(**kw):
        return capture(**kw, **settings)

    return _verify_candidate(task, region, candidate, centered, pre_tuned=True)


def wire_target(
    task: str, zoom: Frame, terraces: list[Terrace], capture: Callable[..., Frame]
) -> Target | None:
    """Use the four wire probes for focus, pitch, and selection of the correct layer."""
    from .wire_focus import measure

    if task not in TASKS:
        raise ValueError("Practice ASIC tasks only")
    if len(terraces) not in (2, 4):
        decision(
            "asic.wires", inputs={"layers": len(terraces)}, outputs={"usable": False}
        )
        return None

    horizontal, vertical = (replace(t) for t in terraces[-2:])
    fit = measure(zoom, horizontal, vertical, capture)
    if fit is None:
        return None
    cfg, pitch_x, pitch_y = fit
    vertical.orientation, vertical.pitch_m = "V", pitch_x
    horizontal.orientation, horizontal.pitch_m = "H", pitch_y
    region = vertical if task == TASKS[0] else horizontal
    quick = _wide_proposal(task, zoom, region, cfg, capture)
    if quick is not None:
        return quick
    result = _sweep_terrace(region, task, capture, [], wire_focus=cfg)
    if isinstance(result, Target):
        return result
    for cand in result[:4]:
        target = _verify_candidate(task, region, cand, capture, pre_tuned=True)
        if target is not None:
            return target
    return None


def solve(task: str, overview: Frame, capture: Callable[..., Frame]) -> Target:
    """Locate a complete M4 wire break or M3 metal bridge on the ASIC specimen."""
    if task not in TASKS:
        raise ValueError(f"Unsupported ASIC task: {task}")
    _validate_frame(overview)

    zoom, terraces = layout(overview, capture)
    return search_layers(task, zoom, terraces, capture)


def search_layers(task, zoom, terraces, capture):
    # 3. Pre-tune column astigmatism & focus BEFORE pitch probes on real SEM (hidden stig/defocus),
    # or fall back to post-probe check on synthetic frames without lowVac controls.
    has_real_controls = "lowVac" in (zoom.state.get("controls") or {})
    pre_tuned = (
        _ensure_asic_sharp(zoom, terraces, capture) if has_real_controls else False
    )

    # 4. Measure unaliased pitches across terraces (1-2 scans)
    ordered, probe_frames = _identify_layers(terraces, capture)

    # 5. Sweep ranked target terraces and confirm top candidates via BSE + ETD
    search_order = _terrace_search_order(ordered, task)
    decision(
        "asic.terrace_search_order",
        inputs={
            "task": task,
            "n_measured": sum(t.pitch_m is not None for t in ordered),
            "ordered_pitches_m": [t.pitch_m for t in ordered if t.pitch_m is not None],
        },
        outputs={
            "selected_order": [
                {
                    "index": t.index,
                    "orientation": t.orientation,
                    "pitch_m": t.pitch_m,
                }
                for t in search_order
            ]
        },
    )
    if not pre_tuned and search_order:
        # Check high-mag probe frames on synthetic/HiVac-only runs where zoom was too coarse.
        probe_q, probe_ratio = -1.0, 0.0
        for pf in probe_frames:
            nat_p, nat_px_p = _native(pf, despike=True)
            sl_p = _roi_for_terrace(pf, search_order[0], nat_p, nat_px_p)
            if sl_p is not None:
                qp, rp = sharpness_stats(nat_p[sl_p[0] : sl_p[1], sl_p[2] : sl_p[3]])
                if qp > probe_q:
                    probe_q, probe_ratio = qp, rp
        if probe_q < 180.0 or probe_ratio < 1.35:
            pre_tuned = _ensure_asic_sharp(zoom, terraces, capture)
    for terrace in search_order:
        cands = _sweep_terrace(terrace, task, capture, probe_frames)
        for cand in cands[:4]:
            target = _verify_candidate(
                task, terrace, cand, capture, pre_tuned=pre_tuned
            )
            if target is not None:
                return target

    defect = (
        "M4 wire break" if task == "try-hunt-track-crack" else "M3 conductive bridge"
    )
    decision(
        "asic.no_confirmed_target",
        inputs={
            "task": task,
            "terraces_searched": [t.index for t in search_order],
        },
        outputs={"accepted": False, "reason": "no_confirmed_defect_in_ranked_terraces"},
    )
    raise NoTarget(f"No confirmed {defect} found in ASIC stepped window")
