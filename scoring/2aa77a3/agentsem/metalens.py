"""Deterministic CPU detectors for the three metalens SEM Defect Hunt tasks.

Tasks:
- try-hunt-patch-etched (locate, 3 um): centre of a pillarless square missing both film and pillars.
- try-hunt-patch-unetched (measure, 3%): side length [m] of a pillarless flat-film square.
- try-hunt-cone-angle (measure, 10%): single sidewall taper angle from vertical [rad] of test-array pillars (h = 0.6 um).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import convolve1d, map_coordinates

from .decisions import decision
from .model import OBLIQUE, Frame, NoTarget, Target
from .optics import isotropic_sharpness, peak, sharpness_stats

PILLAR_HEIGHT_M = 0.6e-6
MAX_STAGE_M = 0.0006
MIN_MAG = 100.0
MAX_MAG = 500000.0
MAX_TILT_RAD = 0.785  # strictly below pi/4 (~0.785398)
SAFE_TILT_WD_M = 0.010


def _frame_id(frame: Frame) -> int | None:
    scan = frame.ro.get("scan")
    return scan.get("frame") if isinstance(scan, dict) else None


@dataclass(frozen=True)
class LensLayout:
    lens_u: float
    lens_v: float
    lens_r: float
    test_u: float | None
    test_v: float | None
    test_size: float | None


@dataclass(frozen=True)
class PatchCandidate:
    u: float
    v: float
    w: float
    h: float
    angle_rad: float
    side_m: float
    aspect: float
    rfill: float
    flat_ratio: float
    f_sub: float
    i_in: float
    i_ring: float
    edge_strength: float


@dataclass(frozen=True)
class SquareFit:
    u: float
    v: float
    side_px: float
    l1_px: float
    l2_px: float
    angle_rad: float
    aspect: float
    inlier_min: float
    flat_ratio: float
    f_sub: float
    i_in: float
    i_ring: float


def _parse_task(task: str) -> str:
    suffix = task.removeprefix("try-hunt-")
    if not task.startswith("try-hunt-") or suffix not in (
        "patch-etched",
        "patch-unetched",
        "cone-angle",
    ):
        raise ValueError(f"Unsupported metalens task: {task!r}")
    return suffix


def _target_quality_stats(
    frame: Frame,
    u: float,
    v: float,
    width: float,
    stride_override: int | None = None,
) -> tuple[float, float]:
    step = frame.step if stride_override is None else int(stride_override)
    r = max(14, int(width * 0.82))
    ui, vi = round(u), round(v)
    crop = frame.image[
        max(0, vi - r) : vi + r + 1 : step, max(0, ui - r) : ui + r + 1 : step
    ]
    return sharpness_stats(crop)


def _target_quality(frame: Frame, u: float, v: float, width: float) -> float:
    return _target_quality_stats(frame, u, v, width)[0]


def _native_view(frame: Frame) -> tuple[np.ndarray, int]:
    step = frame.step
    img = frame.image[::step, ::step].astype(np.float32)
    return img, step


def _clamp_stage(x: float, y: float) -> tuple[float, float]:
    lim = MAX_STAGE_M - 1e-9
    return float(np.clip(x, -lim, lim)), float(np.clip(y, -lim, lim))


def _clamp_mag(mag: float) -> float:
    return float(np.clip(round(float(mag), 1), MIN_MAG, MAX_MAG))


def _base_imaging_settings(frame: Frame) -> dict:
    """Keep low-voltage ETD and level axes unless already set."""
    controls = frame.state.get("controls", {})
    settings: dict = {}
    if controls.get("detector", "etd") != "etd":
        settings["detector"] = "etd"
    if abs(float(controls.get("hv", 1500.0)) - 1500.0) > 100.0:
        settings["hv"] = 1500.0
    if controls.get("tvScan"):
        settings["tvScan"] = False
    if controls.get("reduced"):
        settings["reduced"] = False
    if controls.get("wobble"):
        settings["wobble"] = False
    return settings


def _ensure_sharp(
    frame: Frame,
    capture: Callable[..., Frame],
    u: float,
    v: float,
    width: float,
    min_quality: float = 125.0,
    allow_stig: bool = True,
    final_res: str = "1024x768",
    final_dwell: float | None = 3e-6,
) -> Frame:
    """Contrast-invariant focus & stig check: triggers only when quality is weak or edges show blur."""
    q0, ratio0 = _target_quality_stats(frame, u, v, width)
    sharp_inputs = {
        "frame_id": _frame_id(frame),
        "u": round(u, 2),
        "v": round(v, 2),
        "width_px": round(width, 2),
        "min_quality": min_quality,
        "q0": round(q0, 2),
        "ratio0": round(ratio0, 3),
    }
    mag0 = float(frame.ro.get("mag", (frame.state.get("controls") or {}).get("mag", 1000.0)))
    if q0 >= min_quality and (ratio0 >= 1.40 or (mag0 < 5000.0 and q0 >= 1000.0)):
        decision(
            "metalens.ensure_sharp",
            inputs=sharp_inputs,
            outputs={"refocused": False, "reason": "already_sharp"},
        )
        return frame
    controls = frame.state.get("controls", {})
    focus0 = float(controls.get("focus", frame.ro.get("focus", 0.009915)))
    stig_x = float(controls.get("stigX", 0.0))
    stig_y = float(controls.get("stigY", 0.0))
    mag = float(frame.ro.get("mag", controls.get("mag", 1000.0)))
    tilt = abs(float((frame.ro.get("stage") or {}).get("tilt", controls.get("tilt", 0.0))))
    step_f = float(np.clip(80e-6 * (1000.0 / max(mag, 100.0)), 4e-6, 55e-6))

    # Compare all points at matched stride=2 (512x384) so sharpness scales identically.
    use_periodic = mag >= 5000.0
    q_mid_s, _ = _target_quality_stats(frame, u, v, width, stride_override=2)
    q_mid = (
        isotropic_sharpness(frame.image[::2, ::2])
        if use_periodic
        else q_mid_s
    )
    extra: dict[str, object] = {}
    if frame.ro.get("charging") and "lowVac" in controls:
        extra["lowVac"] = True
        extra["pres"] = 45

    # Tune periodic pillar arrays at 12kX (35 px/pitch resolution, low dose, 0.32s frameTime).
    tune_mag = 12000.0 if use_periodic else mag
    use_wide_focus = use_periodic or (q_mid_s < 30.0) or (tilt > 0.05 and q_mid_s < min_quality)

    def _probe_q(**kw: object) -> float:
        probe_extra = dict(extra)
        if "dwell" in controls:
            probe_extra["dwell"] = 1e-6
        fr = capture(mag=tune_mag, res="512x384", **probe_extra, **kw)
        if fr.ro.get("charging") and "lowVac" in (fr.state.get("controls") or {}):
            extra["lowVac"] = True
            extra["pres"] = 45
        if use_periodic:
            return isotropic_sharpness(fr.image[:: fr.step, :: fr.step])
        return _target_quality(fr, u, v, width)

    f_opt = focus0
    q_lo = q_mid
    q_hi = q_mid
    improved = False
    stig_improved = False
    skipped_stig = False

    def _tune_stig(
        cur_f: float,
        cur_q: float,
        fine_only: bool = False,
    ) -> tuple[float, float, float, bool]:
        nonlocal stig_x, stig_y
        if not (
            allow_stig
            and (use_periodic or q0 < min_quality or ratio0 < 0.90)
            and "stigX" in controls
            and "stigY" in controls
        ):
            return stig_x, stig_y, cur_q, False
        knobs = {"stigX": stig_x, "stigY": stig_y}
        changed = False

        def _sweep_axis(axis: str, steps: tuple[float, ...], break_on_coarse: bool) -> bool:
            nonlocal cur_q, changed
            axis_moved = False
            for step in steps:
                origin = knobs[axis]
                cands = [(cur_q, origin)]
                for sign in (-1, 1):
                    val = float(np.clip(origin + step * sign, -1.0, 1.0))
                    cands.append((_probe_q(focus=cur_f, **{**knobs, axis: val}), val))
                new_q, new_v = max(cands, key=lambda item: item[0])
                if new_v != origin and new_q > cur_q * 1.03:
                    knobs[axis] = new_v
                    cur_q = new_q
                    changed = True
                    axis_moved = True
                    if step >= 0.25:
                        ext = float(np.clip(new_v + (new_v - origin), -1.0, 1.0))
                        if not math.isclose(ext, new_v, abs_tol=1e-9):
                            eq = _probe_q(focus=cur_f, **{**knobs, axis: ext})
                            if eq > cur_q * 1.02:
                                knobs[axis] = ext
                                cur_q = eq
                elif break_on_coarse and step >= 0.25:
                    break
            return axis_moved

        if fine_only:
            for axis in ("stigX", "stigY"):
                _sweep_axis(axis, (0.06,), break_on_coarse=False)
        elif use_periodic:
            # 5-point 2D corner probe breaks dual-axis astigmatism masking where 1D sweeps see pure noise.
            best_q, best_sx, best_sy = cur_q, knobs["stigX"], knobs["stigY"]
            for sx0, sy0 in (
                (-0.35, -0.35),
                (-0.35, 0.35),
                (0.35, -0.35),
                (0.35, 0.35),
            ):
                q_c = _probe_q(focus=cur_f, stigX=sx0, stigY=sy0)
                if q_c > best_q * 1.03:
                    best_q, best_sx, best_sy = q_c, sx0, sy0
                    changed = True
            knobs["stigX"], knobs["stigY"], cur_q = best_sx, best_sy, best_q
            for step in (0.20, 0.08, 0.04):
                for axis in ("stigX", "stigY"):
                    _sweep_axis(axis, (step,), break_on_coarse=False)
        else:
            # Single 1-pass parabolic stig search (+-0.30 with 1 extension if rising, else log-parabola peak)
            # avoids 10-14 frame carbon contamination & time blowup on patch-unetched (#36/#38).
            stig_deferred: dict[str, float] = {}
            for axis in ("stigX", "stigY"):
                step = 0.30
                origin = knobs[axis]
                vl = float(np.clip(origin - step, -1.0, 1.0))
                vh = float(np.clip(origin + step, -1.0, 1.0))
                ql = _probe_q(focus=cur_f, **{**knobs, axis: vl})
                qh = _probe_q(focus=cur_f, **{**knobs, axis: vh})
                if max(ql, qh) > cur_q * 1.03:
                    direction = -1.0 if ql >= qh else 1.0
                    new_v = vl if direction < 0 else vh
                    new_q = max(ql, qh)
                    prev_q = cur_q
                    knobs[axis] = new_v
                    cur_q = new_q
                    changed = True
                    ext = float(np.clip(new_v + direction * step, -1.0, 1.0))
                    if not math.isclose(ext, new_v, abs_tol=1e-9):
                        eq = _probe_q(focus=cur_f, **{**knobs, axis: ext})
                        if eq > cur_q * 1.02:
                            knobs[axis] = ext
                            cur_q = eq
                        elif (
                            prev_q > 0.0
                            and new_q > 0.0
                            and eq > 0.0
                            and 2.0 * math.log(new_q) > math.log(prev_q) + math.log(eq)
                        ):
                            q_l, q_r = (eq, prev_q) if direction < 0 else (prev_q, eq)
                            delta = peak(
                                math.log(q_l),
                                math.log(new_q),
                                math.log(q_r),
                                step,
                            )
                            stig_deferred[axis] = float(np.clip(new_v + delta, -1.0, 1.0))
                elif (
                    ql > 0.0
                    and cur_q > 0.0
                    and qh > 0.0
                    and 2.0 * math.log(cur_q) > math.log(ql) + math.log(qh)
                ):
                    delta = peak(
                        math.log(ql),
                        math.log(cur_q),
                        math.log(qh),
                        step,
                    )
                    if abs(delta) > 0.03:
                        stig_deferred[axis] = float(np.clip(origin + delta, -1.0, 1.0))
                        changed = True
            knobs.update(stig_deferred)

        stig_x, stig_y = knobs["stigX"], knobs["stigY"]
        return stig_x, stig_y, cur_q, changed

    if use_wide_focus:
        best_q = _probe_q(focus=f_opt, stigX=stig_x, stigY=stig_y) if tune_mag != mag else q_mid
        # When hidden astigmatism is large on periodic pillar arrays, remove stig FIRST so focus peak is crisp.
        if use_periodic and allow_stig:
            stig_x, stig_y, best_q, stig_improved = _tune_stig(f_opt, best_q)
        focus_sched = (
            ((max(step_f, 40e-6), 3), (max(6e-6, step_f), 3), (2e-6, 1))
            if use_periodic
            else ((max(step_f, 40e-6), 3), (max(6e-6, step_f), 1))
        )
        for sf, max_ext in focus_sched:
            f_l = float(np.clip(f_opt - sf, 0.0015, 0.040))
            f_h = float(np.clip(f_opt + sf, 0.0015, 0.040))
            ql = _probe_q(focus=f_l, stigX=stig_x, stigY=stig_y)
            qh = _probe_q(focus=f_h, stigX=stig_x, stigY=stig_y)
            if sf >= 35e-6:
                q_lo, q_hi = ql, qh
            if max(ql, qh) > best_q * 1.02:
                improved = True
                direction = -1.0 if ql >= qh else 1.0
                cur_f = f_l if direction < 0 else f_h
                cur_q = max(ql, qh)
                prev_q = best_q
                for _ in range(max_ext):
                    nxt_f = float(np.clip(cur_f + direction * sf, 0.0015, 0.040))
                    if math.isclose(nxt_f, cur_f, abs_tol=1e-9):
                        break
                    nxt_q = _probe_q(focus=nxt_f, stigX=stig_x, stigY=stig_y)
                    if nxt_q > cur_q * 1.02:
                        prev_q, cur_q, cur_f = cur_q, nxt_q, nxt_f
                    else:
                        if direction < 0:
                            delta = peak(nxt_q, cur_q, prev_q, sf)
                        else:
                            delta = peak(prev_q, cur_q, nxt_q, sf)
                        cur_f = float(np.clip(cur_f + delta, 0.0015, 0.040))
                        break
                f_opt, best_q = cur_f, cur_q
            elif ql < best_q and qh < best_q and sf <= 10e-6:
                delta = peak(ql, best_q, qh, sf)
                if abs(delta) > 0.2e-6:
                    f_opt = float(np.clip(f_opt + delta, 0.0015, 0.040))
                    improved = True
        if not use_periodic and allow_stig:
            stig_x, stig_y, best_q, stig_improved = _tune_stig(f_opt, best_q)
        elif use_periodic and allow_stig and abs(f_opt - focus0) > 10e-6:
            stig_x, stig_y, best_q, s2 = _tune_stig(f_opt, best_q, fine_only=True)
            stig_improved = stig_improved or s2
    else:
        f_lo = float(np.clip(focus0 - step_f, 0.0015, 0.040))
        f_hi = float(np.clip(focus0 + step_f, 0.0015, 0.040))
        fr_lo = capture(focus=f_lo, res="512x384", **extra)
        q_lo = _target_quality(fr_lo, u, v, width)
        fr_hi = capture(focus=f_hi, res="512x384", **extra)
        q_hi = _target_quality(fr_hi, u, v, width)
        if max(q_lo, q_hi) > q_mid * 1.02:
            delta = peak(q_lo, q_mid, q_hi, step_f)
            f_opt = float(np.clip(focus0 + delta, 0.0015, 0.040))
            best_q = max(q_lo, q_hi)
            improved = True
        else:
            f_opt = focus0
            best_q = q_mid
            improved = False
        # Tentatively skip stig sweep only when focus clearly lifted half-res quality (>1.35x and >=3x bar);
        # we still verify full-resolution sharpness on `result` below and fall back to _tune_stig if needed.
        if (
            allow_stig
            and (q0 < min_quality or ratio0 < 0.90)
            and "stigX" in controls
            and "stigY" in controls
            and best_q >= 3.0 * min_quality
            and best_q > q_mid * 1.35
        ):
            skipped_stig = True
        else:
            stig_x, stig_y, best_q, stig_improved = _tune_stig(f_opt, best_q)

    def _capture_final() -> Frame:
        final_kw: dict[str, object] = {"focus": f_opt, "res": final_res, **extra}
        if tune_mag != mag:
            final_kw["mag"] = mag
        if (allow_stig or stig_improved or use_wide_focus) and "stigX" in controls and "stigY" in controls:
            final_kw["stigX"] = stig_x
            final_kw["stigY"] = stig_y
        if final_dwell is not None and "dwell" in controls:
            final_kw["dwell"] = final_dwell
        return capture(**final_kw)

    result = _capture_final()
    if skipped_stig:
        q_res, ratio_res = _target_quality_stats(result, u, v, width)
        if q_res < min_quality or (ratio_res < 1.15 and q_res < 500.0):
            stig_x, stig_y, best_q, stig_improved = _tune_stig(f_opt, best_q)
            # Always re-acquire final frame after _tune_stig so scope.latest is restored to final_res/dwell/stig.
            result = _capture_final()
    decision(
        "metalens.ensure_sharp",
        inputs=sharp_inputs,
        outputs={
            "refocused": True,
            "improved": improved or stig_improved,
            "focus0": focus0,
            "step_f": step_f,
            "q_lo": round(q_lo, 2),
            "q_mid": round(q_mid, 2),
            "q_hi": round(q_hi, 2),
            "focus_chosen": f_opt,
            "stig_chosen": [round(stig_x, 3), round(stig_y, 3)],
            "result_frame_id": _frame_id(result),
        },
    )
    return result


def _downsample_to_grid(
    img: np.ndarray, step: int, target_w: int = 256
) -> tuple[np.ndarray, float]:
    """Block-average native image down to approximately target_w columns."""
    h, w = img.shape
    factor = max(1, w // target_w)
    if factor > 1:
        hh = (h // factor) * factor
        ww = (w // factor) * factor
        small = (
            img[:hh, :ww]
            .reshape(hh // factor, factor, ww // factor, factor)
            .mean(axis=(1, 3))
        )
    else:
        small = img
    return small.astype(np.float32), float(step * factor)


def _segment_circle_from_mask(comp_mask: np.ndarray) -> tuple[float, float, float]:
    """Fit robust circle center and radius from a binary component mask."""
    cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise NoTarget("Empty metalens contour")
    cnt = max(cnts, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(np.float64)
    # Initial center from enclosing circle, refined by least squares with outlier trim.
    (cx, cy), r0 = cv2.minEnclosingCircle(cnt)
    for _ in range(2):
        d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        med = float(np.median(d))
        mad = float(1.4826 * np.median(np.abs(d - med))) + 1.0
        keep = np.abs(d - med) <= 2.5 * mad
        p = pts[keep] if keep.sum() >= 12 else pts
        # Linear least squares: 2*x*cx + 2*y*cy + c = x^2 + y^2
        A = np.column_stack([2.0 * p[:, 0], 2.0 * p[:, 1], np.ones(len(p))])
        b = p[:, 0] ** 2 + p[:, 1] ** 2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        r0 = float(np.median(np.hypot(p[:, 0] - cx, p[:, 1] - cy)))
    return cx, cy, r0


def locate_metalens_and_test_array(overview: Frame) -> LensLayout:
    """Locate the circular metalens and the separate square test array from the 100x overview."""
    native, step = _native_view(overview)
    work, scale = _downsample_to_grid(native, step, target_w=256)
    h_w, w_w = work.shape
    px_work = float(overview.pixel) * scale

    blur = cv2.GaussianBlur(work, (0, 0), 1.0)
    bg = float(np.median(blur))
    mad = float(1.4826 * np.median(np.abs(blur - bg)))
    if mad < 1e-6:
        mad = float(np.std(blur)) * 0.25 + 1.0
    z = (blur - bg) / max(mad, 1.0)
    hi = float(np.percentile(blur, 98.5))
    # Prevent low-threshold Gaussian tail bridging between the lens and nearby test array at high SNR.
    thr_val = max(bg + 2.5 * mad, bg + 0.32 * max(0.0, hi - bg))
    mask = (blur > thr_val).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    used_soft = False
    if clean.sum() < 40:
        used_soft = True
        thr_soft = max(bg + 1.8 * mad, bg + 0.22 * max(0.0, hi - bg))
        mask = (blur > thr_soft).astype(np.uint8)
        clean = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )

    # Fill internal holes so dark etched patches inside the lens keep the circle intact.
    cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)

    n_cc, labels, stats, _centroids = cv2.connectedComponentsWithStats(filled)
    lens_best = None
    lens_best_score = -1.0

    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 80 or bh > 0.85 * h_w or bw > 0.85 * w_w:
            continue
        diam_m = 2.0 * math.sqrt(area / math.pi) * px_work
        if not (80e-6 <= diam_m <= 800e-6):
            continue
        comp = (labels == i).astype(np.uint8)
        ccnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not ccnts:
            continue
        (_, _), er = cv2.minEnclosingCircle(ccnts[0])
        cfill = area / (math.pi * er * er + 1e-6)
        asp = min(bw, bh) / max(bw, bh, 1)
        zmean = float(z[labels == i].mean())
        if asp < 0.72 or cfill < 0.68 or zmean < 1.8:
            continue
        score = area * cfill * min(zmean, 15.0)
        if score > lens_best_score:
            lens_best_score = score
            cx, cy, r_fit = _segment_circle_from_mask(comp)
            lens_best = (cx, cy, r_fit)

    layout_inputs = {
        "frame_id": _frame_id(overview),
        "pixel_m": float(overview.pixel),
        "bg": round(bg, 1),
        "mad": round(mad, 1),
        "hi": round(hi, 1),
        "used_soft_thresh": used_soft,
    }
    if lens_best is None:
        decision(
            "metalens.locate_layout",
            inputs=layout_inputs,
            outputs={
                "lens_found": False,
                "reason": "circular_metalens_not_found",
                "n_components": int(n_cc - 1),
            },
        )
        raise NoTarget("Circular metalens not found in overview")

    lx_w, ly_w, lr_w = lens_best
    offset = 0.5 * (scale - 1.0)
    lens_u = lx_w * scale + offset
    lens_v = ly_w * scale + offset
    lens_r = lr_w * scale

    # Search for the separate square test array outside the circular metalens.
    thr_t = max(bg + 2.2 * mad, bg + 0.28 * max(0.0, hi - bg))
    mask_t = (blur > thr_t).astype(np.uint8)
    clean_t = cv2.morphologyEx(
        mask_t, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    # Mask out the circular lens (dilated slightly).
    yy, xx = np.ogrid[:h_w, :w_w]
    lens_excl = (xx - lx_w) ** 2 + (yy - ly_w) ** 2 <= (lr_w * 1.08 + 2.0) ** 2
    clean_t[lens_excl] = 0

    def _find_test_candidate(bin_img: np.ndarray) -> tuple[float, float, float] | None:
        nc, lab, st, cent = cv2.connectedComponentsWithStats(bin_img)
        best = None
        best_sc = -1.0
        lens_diam_m = 2.0 * lr_w * px_work
        for idx in range(1, nc):
            area = int(st[idx, cv2.CC_STAT_AREA])
            bw = int(st[idx, cv2.CC_STAT_WIDTH])
            bh = int(st[idx, cv2.CC_STAT_HEIGHT])
            x0 = int(st[idx, cv2.CC_STAT_LEFT])
            y0 = int(st[idx, cv2.CC_STAT_TOP])
            if area < 25 or bh > 0.7 * h_w or bw > 0.7 * w_w:
                continue
            # Reject components hugging frame borders (like corner crosses / die edges).
            if x0 <= 2 or y0 <= 2 or (x0 + bw) >= w_w - 2 or (y0 + bh) >= h_w - 2:
                continue
            side_m = math.sqrt(area) * px_work
            if not (22e-6 <= side_m <= min(200e-6, 0.70 * lens_diam_m)):
                continue
            cx_c, cy_c = float(cent[idx][0]), float(cent[idx][1])
            dist = math.hypot(cx_c - lx_w, cy_c - ly_w)
            if not (1.02 * lr_w <= dist <= 3.6 * lr_w):
                continue
            comp = (lab == idx).astype(np.uint8)
            ccnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not ccnts:
                continue
            rect = cv2.minAreaRect(ccnts[0])
            rw, rh = float(rect[1][0]) + 1.0, float(rect[1][1]) + 1.0
            asp = min(rw, rh) / max(rw, rh, 1e-6)
            rfill = area / (rw * rh + 1e-6)
            zmean = float(z[lab == idx].mean())
            if asp < 0.70 or rfill < 0.65 or zmean < 2.0:
                continue
            # Prefer square, filled, bright regions close to the metalens rim.
            prox = 1.0 / (1.0 + abs(dist / max(lr_w, 1.0) - 1.55))
            sc = area * asp * rfill * min(zmean, 12.0) * prox
            if sc > best_sc:
                best_sc = sc
                best = (
                    cx_c * scale + offset,
                    cy_c * scale + offset,
                    0.5 * (rw + rh) * scale,
                )
        return best

    test_hit = _find_test_candidate(clean_t)
    test_fallback = False
    if test_hit is None:
        test_fallback = True
        thr_t2 = max(bg + 1.8 * mad, bg + 0.20 * max(0.0, hi - bg))
        clean_t2 = cv2.morphologyEx(
            (blur > thr_t2).astype(np.uint8),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )
        clean_t2[lens_excl] = 0
        test_hit = _find_test_candidate(clean_t2)

    layout = LensLayout(
        lens_u=lens_u,
        lens_v=lens_v,
        lens_r=lens_r,
        test_u=None if test_hit is None else test_hit[0],
        test_v=None if test_hit is None else test_hit[1],
        test_size=None if test_hit is None else test_hit[2],
    )
    decision(
        "metalens.locate_layout",
        inputs=layout_inputs,
        outputs={
            "lens_found": True,
            "lens_u": round(lens_u, 2),
            "lens_v": round(lens_v, 2),
            "lens_r_px": round(lens_r, 2),
            "lens_diam_m": 2.0 * lens_r * float(overview.pixel),
            "lens_score": round(lens_best_score, 2),
            "test_found": test_hit is not None,
            "test_u": None if test_hit is None else round(test_hit[0], 2),
            "test_v": None if test_hit is None else round(test_hit[1], 2),
            "test_size_px": None if test_hit is None else round(test_hit[2], 2),
            "test_used_fallback_thresh": test_fallback,
        },
    )
    return layout


def _local_texture(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Fast local standard deviation map capturing pillar high-frequency texture."""
    mean = cv2.boxFilter(img, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    sq_mean = cv2.boxFilter(
        img * img, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT
    )
    var = np.maximum(0.0, sq_mean - mean * mean)
    return np.sqrt(var)


def _segment_lens_in_survey(
    frame: Frame,
) -> tuple[float, float, float, float, float, float]:
    """Segment the circular metalens on a full-lens survey frame and measure substrate stats.

    Returns (cx, cy, R, I_sub, sigma_sub, T_sub) in expanded 1024x768 coordinates.
    """
    native, step = _native_view(frame)
    work, scale = _downsample_to_grid(native, step, target_w=256)
    h_w, w_w = work.shape

    blur = cv2.GaussianBlur(work, (0, 0), 1.5)
    # Substrate is in the four corners outside the centered circular lens.
    corners = np.concatenate(
        [
            blur[: h_w // 5, : w_w // 5].ravel(),
            blur[: h_w // 5, -w_w // 5 :].ravel(),
            blur[-h_w // 5 :, : w_w // 5].ravel(),
            blur[-h_w // 5 :, -w_w // 5 :].ravel(),
        ]
    )
    bg = float(np.median(corners))
    mad = float(1.4826 * np.median(np.abs(corners - bg))) + 1.0
    hi = float(np.percentile(blur, 95.0))
    thr_val = max(bg + 2.5 * mad, bg + 0.30 * max(0.0, hi - bg))
    mask = (blur > thr_val).astype(np.uint8)
    clean = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, cnts, -1, 1, cv2.FILLED)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(filled)
    best = None
    best_area = 0
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 400:
            continue
        asp = min(bw, bh) / max(bw, bh, 1)
        if asp < 0.72:
            continue
        if area > best_area:
            best_area = area
            best = (labels == i).astype(np.uint8)
    survey_inputs = {
        "frame_id": _frame_id(frame),
        "pixel_m": float(frame.pixel),
        "bg": round(bg, 1),
        "mad": round(mad, 1),
        "hi": round(hi, 1),
    }
    if best is None:
        decision(
            "metalens.survey_lens",
            inputs=survey_inputs,
            outputs={"found": False, "reason": "lens_circle_lost"},
        )
        raise NoTarget("Metalens circle lost in full-lens survey")

    cx_w, cy_w, r_w = _segment_circle_from_mask(best)
    offset = 0.5 * (scale - 1.0)
    cx = cx_w * scale + offset
    cy = cy_w * scale + offset
    r = r_w * scale

    # Measure bare glass substrate in annular ring outside the circle on native pixels.
    hn, wn = native.shape
    cx_n = (cx - 0.5 * (step - 1)) / step
    cy_n = (cy - 0.5 * (step - 1)) / step
    r_n = r / step
    yy, xx = np.ogrid[:hn, :wn]
    rr = np.hypot(xx - cx_n, yy - cy_n)
    ring = (rr >= r_n * 1.08) & (rr <= r_n * 1.30)
    if ring.sum() < 200:
        ring = rr >= r_n * 1.06
    if ring.sum() < 100:
        decision(
            "metalens.survey_lens",
            inputs=survey_inputs,
            outputs={
                "found": False,
                "reason": "insufficient_substrate_margin",
                "ring_px": int(ring.sum()),
            },
        )
        raise NoTarget("Insufficient bare substrate margin outside metalens")
    ring_vals = native[ring]
    # Exclude bright test-array intrusion or dust by taking lower 75% of ring pixels.
    q75 = float(np.percentile(ring_vals, 75.0))
    sub_mask = ring & (native <= q75 + 1e-3)
    sub_vals = native[sub_mask]
    i_sub = float(np.median(sub_vals))
    sigma_sub = float(1.4826 * np.median(np.abs(sub_vals - i_sub)))
    tex_map = _local_texture(native, ksize=5)
    t_sub = float(np.median(tex_map[sub_mask]))
    sigma_out = max(sigma_sub, 1.0)
    t_out = max(t_sub, 1.0)
    decision(
        "metalens.survey_lens",
        inputs=survey_inputs,
        outputs={
            "found": True,
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "r_px": round(r, 2),
            "i_sub": round(i_sub, 1),
            "sigma_sub": round(sigma_out, 2),
            "t_sub": round(t_out, 2),
            "ring_px": int(ring.sum()),
        },
    )
    return cx, cy, r, i_sub, sigma_out, t_out


def _radial_median_map(
    field: np.ndarray,
    rr: np.ndarray,
    r_lens: float,
    bin_w: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-radius median (and MAD) inside the lens, guarding small central rings."""
    max_bin = math.ceil(r_lens / bin_w) + 2
    meds = np.zeros(max_bin, dtype=np.float32)
    mads = np.ones(max_bin, dtype=np.float32)
    r_core = max(30.0, 0.16 * r_lens)
    inside = rr <= 0.96 * r_lens
    g_med = float(np.median(field[inside])) if inside.any() else float(np.median(field))
    g_mad = (
        float(1.4826 * np.median(np.abs(field[inside] - g_med)))
        if inside.any()
        else 1.0
    )

    idx = np.clip((rr / bin_w).astype(np.int32), 0, max_bin - 1)
    core_bin = min(max_bin - 1, int(r_core / bin_w))
    for b in range(max_bin):
        if b < core_bin:
            meds[b] = g_med
            mads[b] = max(g_mad, 1.0)
            continue
        m = idx == b
        if int(m.sum()) < 40:
            meds[b] = meds[b - 1] if b > 0 else g_med
            mads[b] = mads[b - 1] if b > 0 else max(g_mad, 1.0)
        else:
            vals = field[m]
            mv = float(np.median(vals))
            meds[b] = mv
            mads[b] = max(float(1.4826 * np.median(np.abs(vals - mv))), 1.0)

    # Blend the core cleanly from the first reliable ring if available.
    if core_bin < max_bin:
        meds[:core_bin] = meds[core_bin]
        mads[:core_bin] = mads[core_bin]

    return meds[idx], mads[idx]


def find_patch_candidates(
    lens_frame: Frame,
) -> tuple[list[PatchCandidate], float, float, float, float]:
    """Find pillarless square patch candidates inside the circular metalens.

    Returns (candidates, I_sub, sigma_sub, I_pil, T_pil).
    """
    cx, cy, r_lens, i_sub, sigma_sub, t_sub = _segment_lens_in_survey(lens_frame)
    native, step = _native_view(lens_frame)
    hn, wn = native.shape
    cx_n = (cx - 0.5 * (step - 1)) / step
    cy_n = (cy - 0.5 * (step - 1)) / step
    r_n = r_lens / step
    px_n = float(lens_frame.pixel) * step

    yy, xx = np.indices((hn, wn), dtype=np.float32)
    rr = np.hypot(xx - cx_n, yy - cy_n)
    interior_lens = rr <= 0.94 * r_n

    smooth = cv2.GaussianBlur(native, (0, 0), 1.5)
    tex_raw = _local_texture(native, ksize=5)
    tex = cv2.GaussianBlur(tex_raw, (0, 0), 2.0)

    i_pil = float(np.median(smooth[interior_lens]))
    t_pil = float(np.median(tex[interior_lens]))

    # Subtract radial medians to erase normal concentric Fresnel pitch rings.
    i_rad, i_rad_mad = _radial_median_map(smooth, rr, r_n, bin_w=max(3.0, 4.0 / step))
    t_rad, t_rad_mad = _radial_median_map(tex, rr, r_n, bin_w=max(3.0, 4.0 / step))

    # Map A: low-texture drop (catches BOTH etched and unetched patches even if iso-bright).
    t_denom = np.maximum(t_rad - t_sub, np.maximum(t_rad_mad * 2.0, 1.0))
    drop_t = (t_rad - tex) / t_denom

    # Map B: dark substrate-like intensity (catches etched patches even if pillars are sub-pixel).
    i_denom = np.maximum(i_rad - i_sub, max(sigma_sub * 2.0, 1.0))
    dark_score = (i_rad - smooth) / i_denom

    # Map C: signed intensity deviation from local radial pillar median (catches darker or brighter flat film).
    int_dev = np.abs(smooth - i_rad) / np.maximum(i_rad_mad, max(sigma_sub, 1.0))

    masks = []
    if t_pil > t_sub * 1.25:
        masks.append((drop_t > 0.48) & interior_lens)
        masks.append((drop_t > 0.65) & interior_lens)
    masks.append((dark_score > 0.52) & interior_lens)
    masks.append((int_dev > 2.6) & interior_lens)
    # Also combine mild texture drop + mild intensity deviation for subtle unetched patches.
    if t_pil > t_sub * 1.15:
        masks.append(((drop_t > 0.30) & (int_dev > 1.8)) & interior_lens)

    raw_cands: list[PatchCandidate] = []
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0) / 8.0
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1) / 8.0
    grad_mag = cv2.magnitude(gx, gy)

    offset = 0.5 * (step - 1)
    for m_bool in masks:
        m_u8 = m_bool.astype(np.uint8)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k3)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k3)
        nc, lab, st, _ = cv2.connectedComponentsWithStats(m_u8)
        for idx in range(1, nc):
            area = int(st[idx, cv2.CC_STAT_AREA])
            if area < 36:
                continue
            comp = (lab == idx).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            rect = cv2.minAreaRect(cnts[0])
            (rcx, rcy), (rw0, rh0), angle_deg = rect
            rw, rh = float(rw0) + 1.0, float(rh0) + 1.0
            side_px_n = math.sqrt(rw * rh)
            side_m = side_px_n * px_n
            if not (3.5e-6 <= side_m <= 130e-6):
                continue
            asp = min(rw, rh) / max(rw, rh, 1e-6)
            rfill = area / (rw * rh + 1e-6)
            if asp < 0.68 or rfill < 0.62:
                continue

            # Measure eroded interior vs surrounding ring inside the lens.
            erode_r = max(1, round(0.16 * min(rw, rh)))
            k_er = cv2.getStructuringElement(
                cv2.MORPH_RECT, (2 * erode_r + 1, 2 * erode_r + 1)
            )
            inner = cv2.erode(comp, k_er) > 0
            if int(inner.sum()) < 9:
                inner = comp > 0
            dil_r1 = max(2, round(0.12 * side_px_n))
            dil_r2 = max(dil_r1 + 4, round(0.45 * side_px_n))
            d1 = cv2.dilate(
                comp,
                cv2.getStructuringElement(
                    cv2.MORPH_RECT, (2 * dil_r1 + 1, 2 * dil_r1 + 1)
                ),
            )
            d2 = cv2.dilate(
                comp,
                cv2.getStructuringElement(
                    cv2.MORPH_RECT, (2 * dil_r2 + 1, 2 * dil_r2 + 1)
                ),
            )
            ring_m = (d2 > 0) & (d1 == 0) & interior_lens
            if int(ring_m.sum()) < 30:
                continue

            i_in = float(np.median(native[inner]))
            i_ring = float(np.median(native[ring_m]))
            t_in = float(np.median(tex_raw[inner]))
            t_ring = float(np.median(tex_raw[ring_m]))
            flat_ratio = t_in / max(t_ring, 1e-3)
            f_sub = (i_in - i_sub) / max(i_ring - i_sub, sigma_sub * 2.0, 1.0)

            # Edge gradient strength along the component perimeter.
            perim = (cv2.dilate(comp, k3) - cv2.erode(comp, k3)) > 0
            edge_str = (
                float(np.median(grad_mag[perim])) / max(sigma_sub, 1.0)
                if perim.any()
                else 0.0
            )

            raw_cands.append(
                PatchCandidate(
                    u=float(rcx) * step + offset,
                    v=float(rcy) * step + offset,
                    w=rw * step,
                    h=rh * step,
                    angle_rad=math.radians(float(angle_deg)),
                    side_m=side_m,
                    aspect=asp,
                    rfill=rfill,
                    flat_ratio=flat_ratio,
                    f_sub=f_sub,
                    i_in=i_in,
                    i_ring=i_ring,
                    edge_strength=edge_str,
                )
            )

    # Dedup priority weights by sqrt(side_m) so tiny 4 um flecks never swallow real 25-50 um patches.
    dedup: list[PatchCandidate] = []
    for c in sorted(
        raw_cands,
        key=lambda x: x.aspect * x.rfill * (1.0 + x.edge_strength) * math.sqrt(x.side_m * 1e6),
        reverse=True,
    ):
        if any(
            math.hypot(c.u - d.u, c.v - d.v) < 0.55 * max(c.w, c.h, d.w, d.h)
            for d in dedup
        ):
            continue
        dedup.append(c)

    return dedup, i_sub, sigma_sub, i_pil, t_pil


def _fit_line_angle_robust(pts: np.ndarray) -> float | None:
    """Fit a robust 2D line orientation angle (direction along the edge) to Nx2 points."""
    if len(pts) < 6:
        return None
    # Iterative reweighted PCA / Huber weights on perpendicular residuals.
    w = np.ones(len(pts), dtype=np.float64)
    angle = 0.0
    for _ in range(5):
        wsum = float(w.sum())
        if wsum <= 1e-6:
            return None
        mu = (pts * w[:, None]).sum(axis=0) / wsum
        d = pts - mu
        cov = (d.T * w) @ d / wsum
        _eigvals, eigvecs = np.linalg.eigh(cov)
        tangent = eigvecs[:, 1]  # principal axis
        normal = eigvecs[:, 0]
        angle = math.atan2(float(tangent[1]), float(tangent[0]))
        resid = np.abs(d @ normal)
        scale = float(1.4826 * np.median(resid)) + 0.5
        w = 1.0 / np.maximum(1.0, resid / (1.5 * scale))
    return angle


def _circular_median_mod_pi2(angles: list[float]) -> float:
    """Circular median of edge angles modulo pi/2 (since a square has 4-fold symmetry)."""
    if not angles:
        return 0.0
    # Map modulo pi/2 onto the unit circle via 4*theta.
    z = np.mean([complex(math.cos(4.0 * a), math.sin(4.0 * a)) for a in angles])
    base = 0.25 * math.atan2(z.imag, z.real)
    # Refine by median of wrapped residuals around base.
    wrapped = []
    for a in angles:
        diff = (a - base + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi
        wrapped.append(base + diff)
    return float(np.median(wrapped))


def _profile_edges(
    profiles: np.ndarray,
    grid: np.ndarray,
    i_in: float,
    sigma_in: float,
    i_out: float,
    use_step: bool,
) -> np.ndarray:
    """Locate the first outward crossing of each scanline. NaN marks a miss."""
    count, n = profiles.shape
    if not count:
        return np.empty(0)
    rows = np.arange(count)
    ds = grid[1] - grid[0]
    start, end = max(2, int(0.15 * n)), min(n - 3, int(0.90 * n))

    def crossing(z, level):
        # Both contrast directions are expressed as increasing outwards.
        above = z[:, start : end + 1] > level
        hits = ~above[:, :-1] & above[:, 1:]
        return start + hits.argmax(axis=1), hits.any(axis=1)

    def interpolate(z, idx, level):
        left = z[rows, idx]
        slope = np.maximum(z[rows, idx + 1] - left, 1e-9)
        return grid[idx] + ds * (level - left) / slope

    values = profiles.astype(np.float64)
    if not use_step:
        dev = convolve1d(abs(values - i_in), np.full(7, 1 / 7), mode="constant")
        inside = np.median(dev[:, : max(5, int(0.30 * n))], axis=1)
        outside = np.percentile(dev[:, int(0.65 * n) :], 75, axis=1)
        level = inside + 0.45 * (outside - inside)
        idx, valid = crossing(dev, level[:, None])
        valid &= outside > np.maximum(1.6 * inside, 1.4 * sigma_in)
        return np.where(valid, interpolate(dev, idx, level), np.nan)

    sign = 1.0 if i_out > i_in else -1.0
    amplitude = abs(i_out - i_in)
    z = sign * convolve1d(values, [0.06, 0.24, 0.40, 0.24, 0.06], mode="constant")
    mid = sign * (i_in + 0.5 * (i_out - i_in))
    idx, valid = crossing(z, mid)
    # Find the steepest transition near the first crossing, not a distant halo.
    grad = np.gradient(z, ds, axis=1)
    window = np.clip(idx[:, None] + np.arange(-5, 6), 2, n - 3)
    peak = window[rows, grad[rows[:, None], window].argmax(axis=1)]
    left, top, right = (grad[rows, peak + delta] for delta in (-1, 0, 1))
    curvature = left + right - 2 * top
    offset = np.divide(
        0.5 * (left - right), curvature, out=np.zeros(count), where=curvature < -1e-9
    )
    result = np.where(
        top > 0.04 * amplitude / max(ds, 0.25),
        grid[peak] + np.clip(offset, -0.5, 0.5) * ds,
        interpolate(z, idx, mid),
    )
    # A weak or absent crossing can still contain a clear step.
    global_peak = start + grad[:, start:end].argmax(axis=1)
    strong = grad[rows, global_peak] > 0.02 * amplitude
    result[~valid] = np.where(strong, grid[global_peak], np.nan)[~valid]
    if i_in > i_out:
        # On sharp raised mesas the 56.8% drop follows the bevel foot.
        # For broadened edges retain the blur-invariant gradient estimate.
        first, ok_first = crossing(z, -(i_in + 0.2 * (i_out - i_in)))
        last, ok_last = crossing(z, -(i_in + 0.8 * (i_out - i_in)))
        level = -(i_in + 0.568 * (i_out - i_in))
        idx, hit = crossing(z, level)
        sharp = (
            ok_first & ok_last & hit & (last >= first) & ((last - first) * ds <= 4.5)
        )
        result[sharp] = interpolate(z, idx, level)[sharp]
    return result


def fit_square_patch(
    frame: Frame,
    approx_u: float,
    approx_v: float,
    approx_side_px: float,
    approx_angle_rad: float,
    i_sub: float,
    sigma_sub: float,
) -> SquareFit:
    """Segment and sub-pixel fit the 4 orthogonal edges of a square patch on a close-up frame."""
    img = frame.image.astype(np.float32)
    h_im, w_im = img.shape

    # Stage 1: Refine rough oriented square directly from the close-up around (approx_u, approx_v).
    tex = _local_texture(img, ksize=7)
    tex_s = cv2.GaussianBlur(tex, (0, 0), 2.5)
    smooth = cv2.GaussianBlur(img, (0, 0), 2.0)

    # Sample core interior (inner 25% of expected patch) and outer pillar ring (1.1x..1.6x).
    yy, xx = np.indices((h_im, w_im), dtype=np.float32)
    dist = np.hypot(xx - approx_u, yy - approx_v)
    r_core = max(8.0, 0.25 * approx_side_px)
    core_m = dist <= r_core
    ring_m = (dist >= 0.85 * approx_side_px) & (dist <= 1.45 * approx_side_px)
    if int(core_m.sum()) < 25 or int(ring_m.sum()) < 100:
        raise NoTarget("Close-up crop too small for patch fitting")

    i_core = float(np.median(img[core_m]))
    sig_core = max(float(1.4826 * np.median(np.abs(img[core_m] - i_core))), 1.0)
    i_core_s = float(np.median(smooth[core_m]))
    sig_core_s = max(float(1.4826 * np.median(np.abs(smooth[core_m] - i_core_s))), 1.0)
    t_core = float(np.median(tex[core_m]))
    i_ring0 = float(np.median(img[ring_m]))
    i_ring0_s = float(np.median(smooth[ring_m]))
    t_ring0 = float(np.median(tex[ring_m]))

    # Build a combined flat-interior mask inside the close-up to obtain a tight minAreaRect seed.
    # On real shot-noise frames, smoothed SNR separates true flat-step contrast from pixel noise.
    step_snr_raw = abs(i_ring0 - i_core) / max(sig_core, sigma_sub, 1.0)
    step_snr_sm = (
        abs(i_ring0_s - i_core_s) / max(sig_core_s, sigma_sub / 4.0, 1.0)
        if abs(i_ring0 - i_core) >= 1.5 * sigma_sub
        else 0.0
    )
    step_snr0 = max(step_snr_raw, step_snr_sm)
    tex_ratio0 = t_ring0 / max(t_core, 1.0)
    roi_m = dist <= 1.35 * approx_side_px

    if step_snr0 >= 3.0:
        # An exposed patch can touch a dark Fresnel band. Keep the
        # initial mask inside the trough and fit the original pixels below.
        fraction = 0.35 if i_core < i_ring0 else 0.5
        mid_i = i_core + fraction * (i_ring0 - i_core)
        seg = (smooth < mid_i) if i_core < i_ring0 else (smooth > mid_i)
        if tex_ratio0 >= 1.8:
            mid_t = t_core + 0.55 * (t_ring0 - t_core)
            seg = seg & (tex_s < mid_t)
    elif tex_ratio0 >= 1.5:
        mid_t = t_core + 0.45 * (t_ring0 - t_core)
        seg = tex_s < mid_t
    else:
        raise NoTarget("No flat pillarless interior contrast in close-up")

    seg_u8 = (seg & roi_m).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    seg_u8 = cv2.morphologyEx(seg_u8, cv2.MORPH_CLOSE, k5)
    seg_u8 = cv2.morphologyEx(seg_u8, cv2.MORPH_OPEN, k5)

    # Pick the connected component containing (or closest to) (approx_u, approx_v).
    nc, lab, st, cent = cv2.connectedComponentsWithStats(seg_u8)
    seed_label = int(
        lab[
            int(np.clip(round(approx_v), 0, h_im - 1)),
            int(np.clip(round(approx_u), 0, w_im - 1)),
        ]
    )
    if seed_label == 0 or st[seed_label, cv2.CC_STAT_AREA] < 100:
        best_l, best_d = 0, 1e9
        for idx in range(1, nc):
            if st[idx, cv2.CC_STAT_AREA] < 100:
                continue
            d = math.hypot(
                float(cent[idx][0]) - approx_u, float(cent[idx][1]) - approx_v
            )
            if d < best_d:
                best_d, best_l = d, idx
        seed_label = best_l
    if seed_label == 0:
        raise NoTarget("Patch interior segmentation failed on close-up")

    comp = (lab == seed_label).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise NoTarget("Empty patch contour on close-up")
    rect = cv2.minAreaRect(cnts[0])
    (cx0, cy0), (rw0, rh0), ang0_deg = rect
    rw0, rh0 = float(rw0) + 1.0, float(rh0) + 1.0
    L0 = 0.5 * (rw0 + rh0)
    theta0 = math.radians(float(ang0_deg))
    if min(rw0, rh0) / max(rw0, rh0, 1e-6) < 0.70 or L0 < 20.0:
        raise NoTarget("Close-up feature is not square")

    # Re-measure clean eroded interior and exterior ring stats using the segmented mask.
    er_r = max(3, round(0.14 * L0))
    inner_m = (
        cv2.erode(
            comp,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2 * er_r + 1, 2 * er_r + 1)),
        )
        > 0
    )
    if int(inner_m.sum()) < 40:
        inner_m = comp > 0
    d_in = max(4, round(0.08 * L0))
    d_out = max(d_in + 12, round(0.35 * L0))
    ring_ext = (
        cv2.dilate(
            comp,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2 * d_out + 1, 2 * d_out + 1)),
        )
        > 0
    ) & (
        cv2.dilate(
            comp,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2 * d_in + 1, 2 * d_in + 1)),
        )
        == 0
    )
    if int(ring_ext.sum()) < 100:
        raise NoTarget("Patch touches frame border; insufficient exterior ring")

    i_in = float(np.median(img[inner_m]))
    sig_in = max(float(1.4826 * np.median(np.abs(img[inner_m] - i_in))), 1.0)
    i_in_s = float(np.median(smooth[inner_m]))
    sig_in_s = max(float(1.4826 * np.median(np.abs(smooth[inner_m] - i_in_s))), 1.0)
    i_ring = float(np.median(img[ring_ext]))
    i_ring_s = float(np.median(smooth[ring_ext]))
    t_in = float(np.median(tex[inner_m]))
    t_ring = float(np.median(tex[ring_ext]))
    flat_ratio = t_in / max(t_ring, 1e-3)
    f_sub = (i_in - i_sub) / max(i_ring - i_sub, sigma_sub * 2.0, 1.0)
    use_step = abs(i_ring - i_in) / max(sig_in, 1.0) >= 2.8 or (
        flat_ratio > 0.65
        and abs(i_ring - i_in) >= 1.5 * sigma_sub
        and abs(i_ring_s - i_in_s) / max(sig_in_s, 1.0) >= 3.5
    )

    # Stage 2: Sub-pixel perpendicular scanline edge extraction on all 4 sides (2 iterations).
    cx, cy, theta = float(cx0), float(cy0), float(theta0)
    half_0, half_1 = 0.5 * rw0, 0.5 * rh0
    inlier_fracs = [0.0, 0.0, 0.0, 0.0]

    for _it in range(2):
        u_ax = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        v_ax = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        # Four sides: (+u_ax, -u_ax, +v_ax, -v_ax)
        sides_spec = [
            (u_ax, v_ax, half_0, half_1),
            (-u_ax, -v_ax, half_0, half_1),
            (v_ax, -u_ax, half_1, half_0),
            (-v_ax, u_ax, half_1, half_0),
        ]
        n_lines = 56
        strip_offsets = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64)
        span = max(14.0, 0.24 * max(half_0, half_1) * 2.0)
        ds = 0.5
        s_grid = np.arange(-span, span + 0.5 * ds, ds, dtype=np.float64)

        side_pts: list[np.ndarray] = []
        side_angles: list[float] = []
        inlier_fracs = []

        for normal, tangent, h_norm, h_tang in sides_spec:
            t_vals = np.linspace(-0.70 * h_tang, 0.70 * h_tang, n_lines)
            # Keep the four-sample mean and bilinear interpolation identical
            # across the side. Batch all 56 scanlines in one interpolation.
            base = np.array([cx, cy]) + h_norm * normal + t_vals[:, None] * tangent
            xy = (
                base.T[:, :, None, None]
                + normal[:, None, None, None] * s_grid
                + tangent[:, None, None, None] * strip_offsets[:, None]
            )
            u, v = xy
            valid = (
                (u.min((1, 2)) >= 2)
                & (u.max((1, 2)) <= w_im - 3)
                & (v.min((1, 2)) >= 2)
                & (v.max((1, 2)) <= h_im - 3)
            )
            src = smooth if use_step and sig_in > 2.0 * sig_in_s else img
            samples = map_coordinates(src, xy[::-1], order=1, mode="nearest")
            distances = _profile_edges(
                samples.mean(axis=1), s_grid, i_in, sig_in, i_ring, use_step
            )
            valid &= np.isfinite(distances)
            arr = base[valid] + distances[valid, None] * normal
            side_pts.append(arr)
            inlier_fracs.append(len(arr) / float(n_lines))
            ang_i = _fit_line_angle_robust(arr)
            if ang_i is not None:
                side_angles.append(ang_i)

        if len(side_angles) < 3 or min(inlier_fracs) < 0.30:
            raise NoTarget("Could not fit all four straight edges of patch")

        # Consensus square orientation modulo pi/2, then strictly perpendicular projections.
        theta = _circular_median_mod_pi2(side_angles)
        n0 = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
        n1 = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)

        # Pair each side_pts group to the axis it is most perpendicular to.
        # Sides 0 & 1 are opposite along the first axis; sides 2 & 3 along the second axis.
        # Check which normal aligns with (mean(side_0) - mean(side_1)).
        diff01 = side_pts[0].mean(axis=0) - side_pts[1].mean(axis=0)
        if abs(float(diff01 @ n1)) > abs(float(diff01 @ n0)):
            n0, n1 = n1, -n0
            theta = math.atan2(float(n0[1]), float(n0[0]))

        p0_pos = side_pts[0] @ n0
        p0_neg = side_pts[1] @ n0
        p1_pos = side_pts[2] @ n1
        p1_neg = side_pts[3] @ n1
        d0_pos = float(np.median(p0_pos))
        d0_neg = float(np.median(p0_neg))
        d1_pos = float(np.median(p1_pos))
        d1_neg = float(np.median(p1_neg))

        l1 = abs(d0_pos - d0_neg)
        l2 = abs(d1_pos - d1_neg)
        center = 0.5 * (d0_pos + d0_neg) * n0 + 0.5 * (d1_pos + d1_neg) * n1
        cx, cy = float(center[0]), float(center[1])
        half_0, half_1 = 0.5 * l1, 0.5 * l2
        mad_0 = max(
            float(np.median(np.abs(p0_pos - d0_pos))),
            float(np.median(np.abs(p0_neg - d0_neg))),
        )
        mad_1 = max(
            float(np.median(np.abs(p1_pos - d1_pos))),
            float(np.median(np.abs(p1_neg - d1_neg))),
        )

    # Weight orthogonal axes inversely by edge scatter when one axis suffers heavy blur.
    if max(mad_0, mad_1) > 2.0 * max(min(mad_0, mad_1), 0.25):
        w1 = 1.0 / (mad_0 * mad_0 + 0.25)
        w2 = 1.0 / (mad_1 * mad_1 + 0.25)
        side_px = (w1 * l1 + w2 * l2) / (w1 + w2)
    else:
        side_px = 0.5 * (l1 + l2)
    aspect = min(l1, l2) / max(l1, l2, 1e-6)
    if aspect < 0.85 or side_px < 15.0:
        raise NoTarget(
            f"Fitted edges are not a valid square (aspect={aspect:.2f}, side={side_px:.1f}px)"
        )

    return SquareFit(
        u=cx,
        v=cy,
        side_px=side_px,
        l1_px=l1,
        l2_px=l2,
        angle_rad=theta,
        aspect=aspect,
        inlier_min=min(inlier_fracs),
        flat_ratio=flat_ratio,
        f_sub=f_sub,
        i_in=i_in,
        i_ring=i_ring,
    )


def _rank_patch_candidates(
    candidates: list[PatchCandidate],
    kind: str,
    sigma_sub: float,
    i_sub: float,
) -> list[PatchCandidate]:
    """Rank square patch candidates for either etched (exposed substrate) or unetched (flat film)."""
    if not candidates:
        return []

    # Keep flat squares, strong-contrast squares, AND large (>12 um) moderate-contrast squares
    # so noisy overview etched patches (e.g. flat_ratio=0.86, dI=-0.75*sigma) are never dropped.
    flat_cands = [
        c
        for c in candidates
        if (
            c.flat_ratio < 0.82
            or abs(c.i_in - c.i_ring) > 1.5 * sigma_sub
            or (
                c.side_m >= 12e-6
                and c.aspect >= 0.85
                and c.flat_ratio < 0.92
                and abs(c.i_in - c.i_ring) > 0.5 * sigma_sub
            )
        )
    ]
    pool = flat_cands if flat_cands else candidates

    def score_etched(c: PatchCandidate) -> float:
        # Strongly prefer intensity matching bare glass substrate (f_sub near 0) and darker than pillars.
        sub_pen = abs(c.f_sub)
        if c.i_in < c.i_ring - 1.5 * sigma_sub:
            dark_bonus = 1.0
        elif c.i_in < c.i_ring - 0.5 * sigma_sub:
            dark_bonus = 0.3
        else:
            dark_bonus = -2.0
        flat_bonus = max(0.0, 1.0 - c.flat_ratio)
        size_bonus = 0.6 if c.side_m >= 10e-6 else 0.0
        geom = c.aspect * c.rfill
        return (
            dark_bonus
            + 2.5 * max(0.0, 1.0 - 2.0 * sub_pen)
            + 1.2 * flat_bonus
            + size_bonus
            + geom
        )

    def score_unetched(c: PatchCandidate) -> float:
        # Prefer flat pillarless square whose intensity is strictly ABOVE bare glass substrate.
        above_sub = c.i_in - i_sub
        film_ok = 1.0 if (c.f_sub >= 0.18 and above_sub > 1.5 * sigma_sub) else -2.5
        # Prefer intermediate-to-bright intact film (not dark exposed glass).
        film_score = min(max(c.f_sub, 0.0), 1.2)
        flat_bonus = max(0.0, 1.0 - c.flat_ratio)
        size_bonus = 0.6 if c.side_m >= 10e-6 else 0.0
        geom = c.aspect * c.rfill
        return film_ok + 2.0 * film_score + 1.8 * flat_bonus + size_bonus + geom

    key_fn = score_etched if kind == "patch-etched" else score_unetched
    return sorted(pool, key=key_fn, reverse=True)


def _solve_patch(
    kind: str, overview: Frame, capture: Callable[..., Frame], *, compact: bool = False
) -> Target:
    if compact:
        # The overview often resolves the flat patch as well as the outer rim.
        # Always check the film and edges on a new close-up before accepting.
        try:
            survey = find_patch_candidates(overview)
        except NoTarget:
            survey = None
        if survey:
            best = _inspect_patches(kind, overview, overview, survey, capture, compact=True)
            if isinstance(best, Target):
                return best
    layout = locate_metalens_and_test_array(overview)
    base_cfg = _base_imaging_settings(overview)
    if compact:
        base_cfg.update(dwell=1e-6, contrast=50, srot=0.)

    # Scan 1: Full-lens survey at 1024x768 with bare glass margin around the circular lens.
    lens_diam_m = 2.0 * layout.lens_r * float(overview.pixel)
    vfw_want = max(lens_diam_m * 1.26, lens_diam_m + 55e-6)
    mag_lens = _clamp_mag(0.75 * 0.127 / vfw_want)
    sx, sy = _clamp_stage(*overview.stage_at(layout.lens_u, layout.lens_v))
    lens_frame = capture(stageX=sx, stageY=sy, mag=mag_lens, res="1024x768", **base_cfg)

    survey = find_patch_candidates(lens_frame)
    result = _inspect_patches(kind, overview, lens_frame, survey, capture, compact=compact)
    if isinstance(result, Target):
        return result
    raise NoTarget(f"Metalens {kind} failed: {result}")


def _inspect_patches(kind, overview, lens_frame, survey, capture, *, compact):
    mag_lens = lens_frame.ro["mag"]
    cands, i_sub, sigma_sub, _i_pil, t_pil = survey
    ranked = _rank_patch_candidates(cands, kind, sigma_sub, i_sub)
    max_checks = min(1 if lens_frame is overview else 4, len(ranked))
    decision(
        "metalens.patch_candidates",
        inputs={
            "kind": kind,
            "lens_frame_id": _frame_id(lens_frame),
            "mag_lens": mag_lens,
            "i_sub": round(i_sub, 1),
            "sigma_sub": round(sigma_sub, 2),
            "t_pil": round(t_pil, 2),
        },
        outputs={
            "candidate_count": len(cands),
            "ranked_count": len(ranked),
            "max_checks": max_checks,
            "top_candidates": [
                {
                    "u": round(c.u, 2),
                    "v": round(c.v, 2),
                    "side_m": c.side_m,
                    "aspect": round(c.aspect, 3),
                    "rfill": round(c.rfill, 3),
                    "flat_ratio": round(c.flat_ratio, 3),
                    "f_sub": round(c.f_sub, 3),
                    "edge_strength": round(c.edge_strength, 3),
                }
                for c in ranked[:5]
            ],
        },
    )
    if not ranked:
        return f"No flat square patch candidate found inside metalens for {kind}"

    # Inspect top candidate (and runner-up only if #1 fails close-up film-state verification).
    # A smaller field fraction gives more depth of focus for location.
    # Retain the higher sampling for side-length measurements.
    if kind == "patch-etched":
        target_px = 160.0 if compact else 280.0
    else:
        target_px = 260.0 if compact else 340.0
    last_err = "Candidate failed close-up verification"

    for c_idx, cand in enumerate(ranked[:max_checks]):
        cx_m, cy_m = _clamp_stage(*lens_frame.stage_at(cand.u, cand.v))
        mag_zoom = _clamp_mag((0.127 / 1024.0) * target_px / max(cand.side_m, 2e-6))
        mag_zoom = float(np.clip(mag_zoom, 350.0, 20000.0))
        close_kw: dict[str, object] = {"stageX": cx_m, "stageY": cy_m, "mag": mag_zoom, "res": "1024x768"}
        if kind == "patch-unetched" and "lowVac" in (overview.state.get("controls") or {}):
            close_kw["contrast"] = 35
        if compact:
            close_kw["dwell"] = 5e-6
            if kind == "patch-etched":
                close_kw["srot"] = OBLIQUE
        close = capture(**close_kw)
        verify_inputs = {
            "kind": kind,
            "cand_index": c_idx,
            "compact": compact,
            "from_overview": lens_frame is overview,
            "cand_stage_xy": [cx_m, cy_m],
            "mag_zoom": mag_zoom,
            "approx_side_m": cand.side_m,
            "closeup_frame_id": _frame_id(close),
        }

        approx_side_px = cand.side_m / float(close.pixel)
        try:
            fit = fit_square_patch(
                close,
                approx_u=512.0,
                approx_v=384.0,
                approx_side_px=approx_side_px,
                approx_angle_rad=cand.angle_rad,
                i_sub=i_sub,
                sigma_sub=sigma_sub,
            )
        except NoTarget as exc:
            last_err = str(exc)
            decision(
                "metalens.patch_verify",
                inputs=verify_inputs,
                outputs={"accepted": False, "stage": "fit", "reason": last_err},
            )
            continue

        # Verify flat pillarless interior when surrounding pillars show real texture,
        # unless a crisp high-contrast square intensity step is already confirmed (aspect>=0.90,
        # inlier_min>=0.75, |I_ring - I_in| > 2.2*sigma_sub): at ~1000x pillars are sub-pixel
        # and shot noise makes raw flat_ratio ~0.85-0.97 even on genuine pillarless patches.
        strong_square_step = (
            abs(fit.i_ring - fit.i_in) > 1.8 * sigma_sub
            and fit.aspect >= 0.90
            and fit.inlier_min >= 0.75
        )
        max_flat = 0.88 if abs(fit.i_ring - fit.i_in) > 1.5 * sigma_sub else 0.78
        if not strong_square_step and fit.flat_ratio > max_flat and t_pil > sigma_sub * 1.4:
            last_err = f"Candidate interior is not pillarless (flat_ratio={fit.flat_ratio:.2f})"
            decision(
                "metalens.patch_verify",
                inputs=verify_inputs,
                outputs={
                    "accepted": False,
                    "stage": "flatness",
                    "reason": last_err,
                    "flat_ratio": round(fit.flat_ratio, 4),
                    "f_sub": round(fit.f_sub, 4),
                    "aspect": round(fit.aspect, 4),
                    "inlier_min": round(fit.inlier_min, 3),
                },
            )
            continue

        if kind == "patch-etched":
            from .patch_etched import verify
        else:
            from .patch_unetched import verify
        result = verify(close, fit, capture, i_sub, sigma_sub, verify_inputs)
        if isinstance(result, Target):
            return result
        last_err = result

    decision(
        "metalens.patch_no_target",
        inputs={"kind": kind, "checked_count": max_checks},
        outputs={"accepted": False, "reason": last_err},
    )
    return last_err


def solve(task: str, overview: Frame, capture: Callable[..., Frame]) -> Target:
    """Solve one of the three metalens tasks from a centered 100x ETD 1.5 kV overview."""
    from .cone_angle import _solve_cone_angle

    kind = _parse_task(task)
    if kind == "cone-angle":
        return _solve_cone_angle(overview, capture)
    return _solve_patch(kind, overview, capture)
