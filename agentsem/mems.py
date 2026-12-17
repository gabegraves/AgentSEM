"""Deterministic CPU detectors for SOI MEMS tasks (pad-crack and gap-particle)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

from .decisions import decision
from .model import Frame, NoTarget, Target

_HFW_AT_1X = 0.127  # metres at mag=1
_STAGE_LIMIT = 0.000595  # stay safely inside +/-0.0006 m travel


def _frame_id(frame: Frame) -> int | None:
    scan = frame.ro.get("scan")
    return scan.get("frame") if isinstance(scan, dict) else None


def _safe_stage_at(frame: Frame, u: float, v: float) -> list[float] | None:
    try:
        x, y = frame.stage_at(u, v)
        return [float(x), float(y)]
    except NoTarget:
        return None


@dataclass(frozen=True)
class _CrackCand:
    frame: Frame
    u: float
    v: float
    length_px: float
    length_um: float
    score: float
    z_peak: float
    aspect: float


@dataclass(frozen=True)
class _ParticleCand:
    frame: Frame
    u: float
    v: float
    width_px: float
    diam_um: float
    score: float
    z_peak: float


def solve(task: str, overview: Frame, capture: Callable[..., Frame]) -> Target:
    """Locate the target for SOI MEMS tasks ('try-hunt-pad-crack' or 'try-hunt-gap-particle')."""
    from .gap_particle import _solve_gap_particle
    from .pad_crack import _solve_pad_crack

    if task == "try-hunt-pad-crack":
        return _solve_pad_crack(overview, capture)
    if task == "try-hunt-gap-particle":
        return _solve_gap_particle(overview, capture)
    raise ValueError(f"Unsupported MEMS task: {task!r}")


# ---------------------------------------------------------------------------
# Shared geometry & image utilities
# ---------------------------------------------------------------------------


def _native(frame: Frame) -> tuple[np.ndarray, int, float]:
    """Return (native_f32, step, um_per_native_px) removing repeated scan blocks."""
    img = np.asarray(frame.image)
    step = max(1, int(getattr(frame, "step", 1)))
    if step > 1 and img.shape[0] % step == 0 and img.shape[1] % step == 0:
        h, w = img.shape
        nat = (
            img.reshape(h // step, step, w // step, step)
            .mean(axis=(1, 3))
            .astype(np.float32)
        )
    else:
        step = 1
        nat = img.astype(np.float32)
    px_um = float(frame.pixel) * step * 1e6
    return nat, step, px_um


def _to_expanded(u_nat: float, v_nat: float, step: int) -> tuple[float, float]:
    offset = 0.5 * (step - 1)
    return float(u_nat * step + offset), float(v_nat * step + offset)


def _clamp_stage(x: float, y: float) -> tuple[float, float]:
    return (
        float(min(_STAGE_LIMIT, max(-_STAGE_LIMIT, x))),
        float(min(_STAGE_LIMIT, max(-_STAGE_LIMIT, y))),
    )


def _stage_to_expanded(frame: Frame, x: float, y: float) -> tuple[float, float]:
    st = frame.ro["stage"]
    px = float(frame.pixel)
    return 512.0 + (float(st["x"]) - x) / px, 384.0 + (float(st["y"]) - y) / px


def _stage_box_from_nat(
    frame: Frame, step: int, x0: float, y0: float, x1: float, y1: float
) -> tuple[float, float, float, float]:
    """Convert native pixel box [x0, x1] x [y0, y1] to sorted stage box (xmin, ymin, xmax, ymax)."""
    u0, v0 = _to_expanded(x0, y0, step)
    u1, v1 = _to_expanded(x1, y1, step)
    st = frame.ro["stage"]
    px = float(frame.pixel)
    sx0 = float(st["x"]) - (u0 - 512.0) * px
    sy0 = float(st["y"]) - (v0 - 384.0) * px
    sx1 = float(st["x"]) - (u1 - 512.0) * px
    sy1 = float(st["y"]) - (v1 - 384.0) * px
    return (min(sx0, sx1), min(sy0, sy1), max(sx0, sx1), max(sy0, sy1))


def _nat_box_from_stage(
    frame: Frame, step: int, box: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Convert stage box (xmin, ymin, xmax, ymax) to sorted native pixel box."""
    u0, v0 = _stage_to_expanded(frame, box[0], box[1])
    u1, v1 = _stage_to_expanded(frame, box[2], box[3])
    offset = 0.5 * (step - 1)
    nx0, ny0 = (u0 - offset) / step, (v0 - offset) / step
    nx1, ny1 = (u1 - offset) / step, (v1 - offset) / step
    return (min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))


def _robust_stats(values: np.ndarray) -> tuple[float, float]:
    flat = np.asarray(values, dtype=np.float32).ravel()
    if flat.size == 0:
        return 0.0, 1.0
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med)))
    sigma = 1.4826 * mad
    if sigma < 1e-3:
        sigma = float(np.std(flat))
    return med, max(sigma, 1e-3)


def _rolling_row_median(img: np.ndarray, win_px: int) -> np.ndarray:
    """Fast 1D horizontal rolling median along each row."""
    h, w = img.shape
    win = max(5, int(win_px) | 1)
    if win >= w:
        return np.broadcast_to(np.median(img, axis=1, keepdims=True), (h, w)).astype(
            np.float32
        )
    ds = max(1, win // 11)
    if ds > 1 and w // ds >= 12:
        small_w = w // ds
        trimmed = img[:, : small_w * ds].reshape(h, small_w, ds).mean(axis=2)
        k = max(5, (win // ds) | 1)
        med_s = ndimage.median_filter(trimmed, size=(1, k), mode="nearest")
        return cv2.resize(
            med_s.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
        )
    return ndimage.median_filter(img, size=(1, win), mode="nearest").astype(np.float32)


def _find_mems_cavity(
    img: np.ndarray, px_um: float
) -> tuple[int, int, int, int] | None:
    """Locate the etched central MEMS cavity [x0, y0, x1, y1] in native pixels."""
    h, w = img.shape
    mx = max(2, round(0.06 * w))
    my = max(2, round(0.04 * h))
    inner = img[my : h - my, mx : w - mx]
    if inner.size == 0:
        return None
    med, sigma = _robust_stats(inner)
    p99 = float(np.percentile(inner, 99))
    bright_thr = med + max(3.5 * sigma, 0.35 * max(0.0, p99 - med))
    dark_thr = max(min(med - 2.2 * sigma, med * 0.65), med * 0.45)

    bright = (img > bright_thr).astype(np.float32)
    dark = (img < dark_thr).astype(np.float32)
    bright[:, :mx] = 0.0
    bright[:, w - mx :] = 0.0
    dark[:, :mx] = 0.0
    dark[:, w - mx :] = 0.0

    k_big = max(5, round(90.0 / px_um) | 1)
    bd = cv2.blur(bright, (k_big, k_big)) * cv2.blur(dark, (k_big, k_big))
    max_bd = float(bd.max())
    if max_bd < 0.004:
        return None

    ys_h, xs_h = np.where(bd >= 0.25 * max_bd)
    cx_p, cy_p = float(xs_h.mean()), float(ys_h.mean())

    k_med = max(3, round(28.0 / px_um) | 1)
    d_med = cv2.blur(dark, (k_med, k_med))
    b_med = cv2.blur(bright, (k_med, k_med))
    d_big = cv2.blur(dark, (k_big, k_big))
    active = (d_med > 0.14) | ((b_med > 0.14) & (d_big > 0.08))

    yy, xx = np.ogrid[:h, :w]
    roi = (np.abs(xx - cx_p) * px_um <= 310.0) & (np.abs(yy - cy_p) * px_um <= 310.0)
    mask = (active & roi).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    min_comp_area = (40.0 / px_um) ** 2
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_comp_area]
    if not keep:
        keep = [1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    cx0 = min(int(stats[i, cv2.CC_STAT_LEFT]) for i in keep)
    cy0 = min(int(stats[i, cv2.CC_STAT_TOP]) for i in keep)
    cx1 = max(
        int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]) for i in keep
    )
    cy1 = max(
        int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]) for i in keep
    )
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw * px_um < 180.0 or ch * px_um < 180.0:
        return None
    pad = k_med // 2
    x0 = max(mx, cx0 + pad)
    y0 = max(0, cy0 + pad)
    x1 = min(w - mx, cx1 - pad)
    y1 = min(h, cy1 - pad)
    if x1 <= x0 + 10 or y1 <= y0 + 10:
        return None
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Task 1: try-hunt-pad-crack
# ---------------------------------------------------------------------------


def _segment_pads(
    frame: Frame,
    cavity_stage_box: tuple[float, float, float, float] | None = None,
    prefer_bse: bool = False,
) -> list[tuple[float, float, float, float]]:
    """Segment solid square/rectangular gold contact pads as stage boxes (m)."""
    img, step, px_um = _native(frame)
    _h, w = img.shape
    mx = max(2, round(0.035 * w))
    inner = img[:, mx : w - mx]
    med, sigma = _robust_stats(inner)
    p99 = float(np.percentile(inner, 99))
    if p99 - med < 2.5 * sigma:
        return []

    sm = cv2.GaussianBlur(img, (3, 3), 0.8)
    if prefer_bse:
        # Gold (Z=79) stands far above Si (Z=14) in BSE; use midpoint / high-sigma threshold
        thr = med + max(3.0 * sigma, 0.28 * (p99 - med))
    else:
        thr = med + max(2.2 * sigma, 0.12 * (p99 - med))

    mask = (sm > thr).astype(np.uint8)
    mask[:, :mx] = 0
    mask[:, w - mx :] = 0

    # Stitch narrow trenches in the *pad mask* before the opening. A
    # through-line can otherwise remove both halves of its own contact.
    # The detector still sees the original, unmodified intensity values.
    if prefer_bse and step == 1:
        k_close = max(3, round(3.0 / px_um) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))

    # Morphological opening (~32 um) detaches narrow ~15 um traces, fingers, and dust
    k_open = max(3, round(32.0 / px_um) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    cav_px: tuple[float, float, float, float] | None = None
    if cavity_stage_box is not None:
        cav_px = _nat_box_from_stage(frame, step, cavity_stage_box)

    n, _, stats, _ = cv2.connectedComponentsWithStats(opened)
    pads: list[tuple[float, float, float, float]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        w_um, h_um = bw * px_um, bh * px_um
        if not (35.0 <= w_um <= 200.0 and 35.0 <= h_um <= 200.0):
            continue
        aspect = max(w_um, h_um) / max(1e-3, min(w_um, h_um))
        rect_fill = float(area) / max(1.0, float(bw * bh))
        if aspect > 1.85 or rect_fill < 0.62:
            continue
        if cav_px is not None:
            cx, cy = x + 0.5 * bw, y + 0.5 * bh
            if cav_px[0] <= cx <= cav_px[2] and cav_px[1] <= cy <= cav_px[3]:
                continue
        sub = img[y : y + bh, x : x + bw]
        dark_in = float((sub < med * 0.55).mean())
        if dark_in > 0.06:
            continue
        pads.append(_stage_box_from_nat(frame, step, x, y, x + bw, y + bh))

    pads.sort(key=lambda b: (round((b[0] + b[2]) * 5e3), (b[1] + b[3])))
    return pads


def _pack_boxes_into_tiles(
    boxes: list[tuple[float, float, float, float]],
    mag: float,
    margin_frac: float = 0.14,
) -> list[tuple[float, float, list[tuple[float, float, float, float]]]]:
    """Greedily pack stage bounding boxes into minimal FOVs at magnification `mag`."""
    hfw = _HFW_AT_1X / mag
    vfh = 0.75 * hfw
    max_w = hfw * (1.0 - margin_frac)
    max_h = vfh * (1.0 - margin_frac)

    remaining = list(boxes)
    tiles: list[tuple[float, float, list[tuple[float, float, float, float]]]] = []

    while remaining:
        seed = remaining.pop(0)
        group = [seed]
        x0, y0, x1, y1 = seed
        changed = True
        while changed:
            changed = False
            best_idx = -1
            best_dist = float("inf")
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            for idx, b in enumerate(remaining):
                nx0, ny0 = min(x0, b[0]), min(y0, b[1])
                nx1, ny1 = max(x1, b[2]), max(y1, b[3])
                if (nx1 - nx0) <= max_w and (ny1 - ny0) <= max_h:
                    d = math.hypot(0.5 * (b[0] + b[2]) - cx, 0.5 * (b[1] + b[3]) - cy)
                    if d < best_dist:
                        best_dist = d
                        best_idx = idx
            if best_idx >= 0:
                b = remaining.pop(best_idx)
                group.append(b)
                x0, y0 = min(x0, b[0]), min(y0, b[1])
                x1, y1 = max(x1, b[2]), max(y1, b[3])
                changed = True

        sx, sy = _clamp_stage(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        tiles.append((sx, sy, group))
    return tiles


# ---------------------------------------------------------------------------
# Task 2: try-hunt-gap-particle
# ---------------------------------------------------------------------------


def _find_comb_banks(
    overview: Frame,
) -> tuple[list[tuple[float, float, float, float]], str]:
    """Locate the two SOI MEMS electrode finger banks and orientation ('horizontal'|'vertical')."""
    img, step, px_um = _native(overview)
    cav = _find_mems_cavity(img, px_um)
    if cav is None:
        decision(
            "mems.comb_banks",
            inputs={"frame_id": _frame_id(overview), "px_um": round(px_um, 4)},
            outputs={"found": False, "reason": "no_cavity", "bank_count": 0},
        )
        return [], "horizontal"
    x0, y0, x1, y1 = cav
    # Trim ~12 um outer cavity boundary walls so rim lines do not distort profiles
    trim = max(2, round(12.0 / px_um))
    ix0, iy0 = min(x1 - 4, x0 + trim), min(y1 - 4, y0 + trim)
    ix1, iy1 = max(ix0 + 4, x1 - trim), max(iy0 + 4, y1 - trim)
    sub = img[iy0:iy1, ix0:ix1]
    if sub.size == 0:
        decision(
            "mems.comb_banks",
            inputs={
                "frame_id": _frame_id(overview),
                "px_um": round(px_um, 4),
                "cavity_nat_box": list(cav),
            },
            outputs={
                "found": False,
                "reason": "empty_cavity_interior",
                "bank_count": 0,
            },
        )
        return [], "horizontal"

    mx = max(2, round(0.06 * img.shape[1]))
    med, sigma = _robust_stats(img[:, mx : img.shape[1] - mx])
    dark = (sub < max(med * 0.50, med - 2.2 * sigma)).astype(np.float32)
    bright = (sub > med + 3.0 * sigma).astype(np.float32)

    gx = np.abs(cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3))

    k_long = max(5, round(55.0 / px_um) | 1)
    k_short = max(3, round(14.0 / px_um) | 1)

    comb_h = (
        np.maximum(0.0, cv2.blur(gy - 1.35 * gx, (k_short, k_long)))
        * (cv2.blur(dark, (k_short, k_long)) > 0.12)
        * (cv2.blur(bright, (k_short, k_long)) > 0.06)
    )
    comb_v = (
        np.maximum(0.0, cv2.blur(gx - 1.35 * gy, (k_long, k_short)))
        * (cv2.blur(dark, (k_long, k_short)) > 0.12)
        * (cv2.blur(bright, (k_long, k_short)) > 0.06)
    )

    comb_h_max = float(comb_h.max())
    comb_v_max = float(comb_v.max())
    orientation = "vertical" if comb_v_max > 1.25 * comb_h_max else "horizontal"
    comb = comb_v.T if orientation == "vertical" else comb_h
    if float(comb.max()) <= 0.0:
        decision(
            "mems.comb_banks",
            inputs={
                "frame_id": _frame_id(overview),
                "px_um": round(px_um, 4),
                "cavity_nat_box": list(cav),
                "comb_h_max": round(comb_h_max, 2),
                "comb_v_max": round(comb_v_max, 2),
            },
            outputs={
                "found": False,
                "reason": "zero_comb_response",
                "orientation": orientation,
                "bank_count": 0,
            },
        )
        return [], orientation

    def _peak_run(prof: np.ndarray, frac: float) -> tuple[int, int] | None:
        if prof.size == 0 or float(prof.max()) <= 0.0:
            return None
        peak = int(np.argmax(prof))
        thr = frac * float(prof[peak])
        lo = peak
        while lo > 0 and prof[lo - 1] >= thr:
            lo -= 1
        hi = peak + 1
        while hi < prof.size and prof[hi] >= thr:
            hi += 1
        return lo, hi

    ch, cw = comb.shape
    vy0, vy1 = int(0.20 * ch), int(0.80 * ch)
    x_prof = comb[vy0:vy1, :].mean(axis=0)
    mid_x = cw // 2
    banks: list[tuple[float, float, float, float]] = []

    for sx0, sx1 in ((0, mid_x), (mid_x, cw)):
        seg = x_prof[sx0:sx1]
        x_run = _peak_run(seg, 0.45)
        if x_run is None:
            continue
        bx0, bx1 = sx0 + x_run[0], sx0 + x_run[1]
        y_prof = comb[:, bx0:bx1].mean(axis=1)
        y_run = _peak_run(y_prof, 0.35)
        if y_run is None:
            continue
        by0, by1 = y_run
        # Add modest padding (4 um) so outer fingers/tips are safely covered
        pad_px = max(1, round(4.0 / px_um))
        bx0, bx1 = max(0, bx0 - pad_px), min(cw, bx1 + pad_px)
        by0, by1 = max(0, by0 - pad_px), min(ch, by1 + pad_px)
        if orientation == "horizontal":
            box = _stage_box_from_nat(
                overview, step, ix0 + bx0, iy0 + by0, ix0 + bx1, iy0 + by1
            )
        else:
            box = _stage_box_from_nat(
                overview, step, ix0 + by0, iy0 + bx0, ix0 + by1, iy0 + bx1
            )
        banks.append(box)

    decision(
        "mems.comb_banks",
        inputs={
            "frame_id": _frame_id(overview),
            "px_um": round(px_um, 4),
            "cavity_nat_box": list(cav),
            "comb_h_max": round(comb_h_max, 2),
            "comb_v_max": round(comb_v_max, 2),
        },
        outputs={
            "found": len(banks) > 0,
            "orientation": orientation,
            "bank_count": len(banks),
            "banks_stage": [list(b) for b in banks],
        },
    )
    return banks, orientation


def _tile_comb_banks(
    banks: list[tuple[float, float, float, float]],
    mag: float = 1000.0,
    overlap: float = 0.16,
) -> list[tuple[float, float]]:
    """Generate minimal overlapping stage centers covering all electrode finger banks."""
    hfw = _HFW_AT_1X / mag
    vfh = 0.75 * hfw
    step_x = hfw * (1.0 - overlap)
    step_y = vfh * (1.0 - overlap)
    margin = 10e-6

    centers: list[tuple[float, float]] = []
    for x0, y0, x1, y1 in banks:
        span_x = (x1 - x0) + 2.0 * margin
        span_y = (y1 - y0) + 2.0 * margin
        nx = (
            max(1, math.ceil(max(0.0, span_x - hfw) / step_x) + 1)
            if span_x > hfw * 0.92
            else 1
        )
        ny = (
            max(1, math.ceil(max(0.0, span_y - vfh) / step_y) + 1)
            if span_y > vfh * 0.92
            else 1
        )

        if nx == 1:
            xs = [0.5 * (x0 + x1)]
        else:
            half_span = (
                0.5 * (nx - 1) * min(step_x, max(1e-6, (span_x - hfw) / max(1, nx - 1)))
            )
            cx = 0.5 * (x0 + x1)
            xs = list(np.linspace(cx - half_span, cx + half_span, nx))

        if ny == 1:
            ys = [0.5 * (y0 + y1)]
        else:
            half_span = (
                0.5 * (ny - 1) * min(step_y, max(1e-6, (span_y - vfh) / max(1, ny - 1)))
            )
            cy = 0.5 * (y0 + y1)
            ys = list(np.linspace(cy - half_span, cy + half_span, ny))

        for ix, sx in enumerate(xs):
            row_ys = ys if ix % 2 == 0 else list(reversed(ys))
            for sy in row_ys:
                centers.append(_clamp_stage(float(sx), float(sy)))
    return centers
