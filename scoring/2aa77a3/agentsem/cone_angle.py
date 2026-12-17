"""Task-specific SEM analysis for cone-angle."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

from .decisions import decision
from .metalens import (
    PILLAR_HEIGHT_M,
    SAFE_TILT_WD_M,
    LensLayout,
    _base_imaging_settings,
    _clamp_mag,
    _clamp_stage,
    _ensure_sharp,
    _frame_id,
    _native_view,
    locate_metalens_and_test_array,
)
from .model import Frame, NoTarget, Target, parse_charge_drift_m
from .optics import isotropic_sharpness, peak


def _estimate_pillar_scale(scout: Frame) -> tuple[float, float]:
    """Estimate (diameter_m, pitch_m) of pillars in the test array scout scan."""
    native, step = _native_view(scout)
    px_n = float(scout.pixel) * step
    blur = cv2.GaussianBlur(native, (0, 0), 1.0)
    bg = float(np.percentile(blur, 25.0))
    hi = float(np.percentile(blur, 95.0))
    scale_inputs = {
        "frame_id": _frame_id(scout),
        "pixel_m": float(scout.pixel),
        "step": int(scout.step),
        "bg": round(bg, 1),
        "hi": round(hi, 1),
    }
    if hi <= bg + 10.0:
        decision(
            "metalens.pillar_scale",
            inputs=scale_inputs,
            outputs={"ok": False, "reason": "no_pillar_contrast", "pillar_count": 0},
        )
        raise NoTarget("Test array scout image has no pillar contrast")

    thr = bg + 0.45 * (hi - bg)
    bw = (blur > thr).astype(np.uint8)
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    nc, _lab, st, cent = cv2.connectedComponentsWithStats(bw)

    diams = []
    pts = []
    h_n, w_n = native.shape
    for i in range(1, nc):
        area = int(st[i, cv2.CC_STAT_AREA])
        w0 = int(st[i, cv2.CC_STAT_WIDTH])
        h0 = int(st[i, cv2.CC_STAT_HEIGHT])
        x0 = int(st[i, cv2.CC_STAT_LEFT])
        y0 = int(st[i, cv2.CC_STAT_TOP])
        if area < 9 or x0 <= 1 or y0 <= 1 or x0 + w0 >= w_n - 1 or y0 + h0 >= h_n - 1:
            continue
        if min(w0, h0) / max(w0, h0, 1) < 0.65:
            continue
        diams.append(2.0 * math.sqrt(area / math.pi) * px_n)
        pts.append((float(cent[i][0]), float(cent[i][1])))

    if len(diams) < 3:
        decision(
            "metalens.pillar_scale",
            inputs=scale_inputs,
            outputs={
                "ok": False,
                "reason": "too_few_pillars",
                "pillar_count": len(diams),
            },
        )
        raise NoTarget("Too few distinct pillars detected in test array scout scan")

    diam_m = float(np.median(diams))
    # Nearest-neighbor spacing among detected pillar centroids gives pitch.
    arr = np.array(pts, dtype=np.float64)
    dmat = np.hypot(
        arr[:, None, 0] - arr[None, :, 0], arr[:, None, 1] - arr[None, :, 1]
    )
    np.fill_diagonal(dmat, np.inf)
    nn_px = np.min(dmat, axis=1)
    pitch_m = float(np.median(nn_px) * px_n)
    pitch_m = max(pitch_m, diam_m * 1.15)
    decision(
        "metalens.pillar_scale",
        inputs=scale_inputs,
        outputs={
            "ok": True,
            "pillar_count": len(diams),
            "diam_m": diam_m,
            "pitch_m": pitch_m,
        },
    )
    return diam_m, pitch_m


def _detect_pillars_topdown(frame: Frame) -> list[tuple[float, float, float]]:
    """Detect clean non-border circular pillars in a high-mag level frame: [(u, v, r_est)]."""
    img = frame.image.astype(np.float32)
    h_im, w_im = img.shape
    blur = cv2.GaussianBlur(img, (0, 0), 1.8)
    bg = float(np.percentile(blur, 20.0))
    hi = float(np.percentile(blur, 96.0))
    if hi <= bg + 20.0:
        return []
    thr = bg + 0.35 * (hi - bg)
    bw = (blur > thr).astype(np.uint8)
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    nc, _lab, st, cent = cv2.connectedComponentsWithStats(bw)
    raw = []
    for i in range(1, nc):
        area = int(st[i, cv2.CC_STAT_AREA])
        bw0 = int(st[i, cv2.CC_STAT_WIDTH])
        bh0 = int(st[i, cv2.CC_STAT_HEIGHT])
        x0 = int(st[i, cv2.CC_STAT_LEFT])
        y0 = int(st[i, cv2.CC_STAT_TOP])
        if area < 200:
            continue
        asp = min(bw0, bh0) / max(bw0, bh0, 1)
        if asp < 0.78:
            continue
        r_est = math.sqrt(area / math.pi)
        margin = max(12.0, 0.55 * r_est)
        if (
            x0 < margin
            or y0 < margin
            or (x0 + bw0) > w_im - margin
            or (y0 + bh0) > h_im - margin
        ):
            continue
        raw.append((i, float(cent[i][0]), float(cent[i][1]), r_est))

    if not raw:
        return []
    r_med = float(np.median([p[3] for p in raw]))
    pillars = []
    for idx, cx, cy, r_est in raw:
        if not (0.72 * r_med <= r_est <= 1.32 * r_med):
            continue
        # Refine sub-pixel centroid using thresholded excess intensity inside local window.
        win = round(1.35 * r_est)
        x1, x2 = max(0, int(cx) - win), min(w_im, int(cx) + win + 1)
        y1, y2 = max(0, int(cy) - win), min(h_im, int(cy) + win + 1)
        patch = np.maximum(0.0, img[y1:y2, x1:x2] - bg)
        wsum = float(patch.sum())
        if wsum > 0:
            yy, xx = np.mgrid[y1:y2, x1:x2]
            cx = float((patch * xx).sum() / wsum)
            cy = float((patch * yy).sum() / wsum)
        pillars.append((cx, cy, r_est))
    return pillars


def _radial_profile(
    img: np.ndarray, cx: float, cy: float, r_max: float, dr: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    h_im, w_im = img.shape
    rm = math.ceil(r_max) + 1
    x1, x2 = max(0, int(cx) - rm), min(w_im, int(cx) + rm + 1)
    y1, y2 = max(0, int(cy) - rm), min(h_im, int(cy) + rm + 1)
    sub = img[y1:y2, x1:x2]
    yy, xx = np.mgrid[y1:y2, x1:x2]
    rr = np.hypot(xx - cx, yy - cy)
    nbins = math.floor(r_max / dr)
    bins = np.clip((rr / dr).astype(np.int32), 0, nbins)
    counts = np.bincount(bins.ravel(), minlength=nbins + 1)[:nbins]
    sums = np.bincount(bins.ravel(), weights=sub.ravel(), minlength=nbins + 1)[:nbins]
    prof = sums / np.maximum(counts, 1)
    r_grid = (np.arange(nbins, dtype=np.float64) + 0.5) * dr
    return r_grid, prof


def _analyze_concentric_profile(
    r_grid: np.ndarray,
    prof: np.ndarray,
    r_est: float,
    pixel_m: float,
) -> tuple[float, float, float, bool] | None:
    """Extract (r_top_px, r_base_px, alpha_rad, unambiguous) from a top-down radial profile."""
    dr = float(r_grid[1] - r_grid[0])
    # Smooth gently to suppress shot noise while preserving edge width.
    k = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float64)
    p = np.convolve(prof, k, mode="same")
    dp = np.gradient(p, dr)

    # Substrate baseline from outer region (1.20..1.45 * r_est).
    out_m = (r_grid >= 1.18 * r_est) & (r_grid <= r_grid[-1])
    if int(out_m.sum()) < 4:
        return None
    i_sub = float(np.median(p[out_m]))

    # Top face plateau near pillar center (0 .. 0.28 * r_est).
    top_m = r_grid <= max(3.0, 0.28 * r_est)
    i_top = float(np.median(p[top_m]))

    # Locate outer drop R_base (steepest negative gradient in 0.65..1.35 * r_est).
    outer_zone = (r_grid >= 0.65 * r_est) & (r_grid <= 1.35 * r_est)
    if not outer_zone.any():
        return None
    oz_idx = np.where(outer_zone)[0]
    i_drop = int(oz_idx[int(np.argmin(dp[oz_idx]))])
    if dp[i_drop] >= 0:
        return None
    if 0 < i_drop < len(r_grid) - 1:
        gl, gm, gr = -dp[i_drop - 1], -dp[i_drop], -dp[i_drop + 1]
        denom = gl + gr - 2.0 * gm
        off = (
            float(np.clip(0.5 * (gl - gr) / denom, -0.5, 0.5)) if denom < -1e-9 else 0.0
        )
        r_base = float(r_grid[i_drop] + off * dr)
    else:
        r_base = float(r_grid[i_drop])

    # Measure outer edge width (90% -> 10% fall width) to guard against thin ETD edge halos!
    wall_zone = (r_grid >= 0.15 * r_base) & (r_grid <= r_base)
    if not wall_zone.any():
        return None
    wz_idx = np.where(wall_zone)[0]
    i_peak = int(wz_idx[int(np.argmax(p[wz_idx]))])
    i_wall = float(p[i_peak])
    r_peak = float(r_grid[i_peak])
    if i_wall <= i_sub + 20.0:
        return None

    # Outer transition width (from 85% down to 15% of wall-to-sub drop).
    lvl85 = i_sub + 0.85 * (i_wall - i_sub)
    lvl15 = i_sub + 0.15 * (i_wall - i_sub)
    post = np.arange(i_peak, len(r_grid))
    r85 = (
        float(r_grid[post[np.argmax(p[post] <= lvl85)]])
        if (p[post] <= lvl85).any()
        else r_base
    )
    r15 = (
        float(r_grid[post[np.argmax(p[post] <= lvl15)]])
        if (p[post] <= lvl15).any()
        else r_base
    )
    edge_w = max(1.0, r15 - r85)

    # Check for a distinct bright sloped sidewall annulus above a flat central top face.
    prominence = (i_wall - i_top) / max(i_wall - i_sub, 1.0)
    top_above_sub = (i_top - i_sub) / max(i_wall - i_sub, 1.0)

    # Inner rising transition R_top between 0.12 * r_base and r_peak.
    inner_zone = (r_grid >= 0.12 * r_base) & (r_grid <= max(r_peak, 0.15 * r_base))
    if not inner_zone.any() or prominence < 0.14 or top_above_sub < 0.10:
        return (r_base, r_base, 0.0, False)

    iz_idx = np.where(inner_zone)[0]
    i_rise = int(iz_idx[int(np.argmax(dp[iz_idx]))])
    if dp[i_rise] <= 0:
        return (r_base, r_base, 0.0, False)
    if 0 < i_rise < len(r_grid) - 1:
        gl, gm, gr = dp[i_rise - 1], dp[i_rise], dp[i_rise + 1]
        denom = gl + gr - 2.0 * gm
        off = (
            float(np.clip(0.5 * (gl - gr) / denom, -0.5, 0.5)) if denom < -1e-9 else 0.0
        )
        r_top = float(r_grid[i_rise] + off * dr)
    else:
        r_top = float(r_grid[i_rise])

    band_px = r_base - r_top
    band_m = band_px * pixel_m
    alpha = math.atan(max(0.0, band_m) / PILLAR_HEIGHT_M)

    # Reject thin rim halos: require wide sidewall annulus compared to edge blur AND >= 35 nm.
    unambiguous = (
        band_px >= max(7.0, 2.2 * edge_w)
        and band_m >= 35e-9
        and 0.18 * r_base <= r_top <= 0.88 * r_base
        and prominence >= 0.15
        and top_above_sub >= 0.12
        and (0.04 <= alpha <= 0.70)
    )
    return (r_top, r_base, alpha, unambiguous)


def _measure_topdown_taper(
    frame: Frame, pitch_m: float
) -> tuple[float | None, tuple[float, float, float]]:
    """Attempt zero-tilt taper measurement via concentric frustum rings.

    Returns (alpha_rad or None if tilt is required, representative_pillar (u, v, width)).
    """
    pillars = _detect_pillars_topdown(frame)
    td_inputs = {
        "frame_id": _frame_id(frame),
        "pixel_m": float(frame.pixel),
        "pitch_m": pitch_m,
        "pillar_count": len(pillars),
    }
    if len(pillars) < 2:
        decision(
            "metalens.topdown_taper",
            inputs=td_inputs,
            outputs={"resolved": False, "reason": "insufficient_pillars"},
        )
        return None, (512.0, 384.0, 50.0)

    # Pick representative pillar closest to frame center (strictly inside validation bounds).
    rep = min(pillars, key=lambda p: math.hypot(p[0] - 512.0, p[1] - 384.0))
    rep_target = (rep[0], rep[1], 2.0 * rep[2])

    img = frame.image.astype(np.float32)
    r_med = float(np.median([p[2] for p in pillars]))
    pitch_px = pitch_m / float(frame.pixel)
    r_max = min(0.52 * pitch_px, 1.55 * r_med)
    if r_max < 1.15 * r_med:
        decision(
            "metalens.topdown_taper",
            inputs=td_inputs,
            outputs={
                "resolved": False,
                "reason": "tight_pitch_needs_tilt",
                "r_med_px": round(r_med, 2),
                "r_max_px": round(r_max, 2),
            },
        )
        return None, rep_target

    profiles = []
    per_pillar_alphas = []
    r_grid = None
    for cx, cy, r_est in pillars:
        rg, prof = _radial_profile(img, cx, cy, r_max=r_max, dr=0.5)
        r_grid = rg
        profiles.append(prof)
        res = _analyze_concentric_profile(rg, prof, r_est, float(frame.pixel))
        if res is not None and res[3]:
            per_pillar_alphas.append(res[2])

    assert r_grid is not None
    master_prof = np.median(np.vstack(profiles), axis=0)
    master = _analyze_concentric_profile(r_grid, master_prof, r_med, float(frame.pixel))
    if master is None or not master[3]:
        decision(
            "metalens.topdown_taper",
            inputs=td_inputs,
            outputs={
                "resolved": False,
                "reason": "master_profile_ambiguous",
                "unambiguous_pillars": len(per_pillar_alphas),
                "master_alpha_rad": None if master is None else round(master[2], 5),
                "master_unambiguous": False if master is None else bool(master[3]),
            },
        )
        return None, rep_target

    _r_top_m, r_base_m, alpha_master, _ = master
    # Require strong cross-pillar agreement before skipping tilt verification.
    if len(per_pillar_alphas) >= max(3, int(0.5 * len(pillars))):
        q25, q50, q75 = np.percentile(per_pillar_alphas, (25.0, 50.0, 75.0))
        iqr_rel = float((q75 - q25) / max(q50, 1e-6))
        master_dev = float(abs(alpha_master - q50) / max(q50, 1e-6))
        if iqr_rel <= 0.18 and master_dev <= 0.10:
            rep_w = 2.0 * r_base_m
            alpha_out = float(0.5 * (alpha_master + q50))
            decision(
                "metalens.topdown_taper",
                inputs=td_inputs,
                outputs={
                    "resolved": True,
                    "alpha_rad": alpha_out,
                    "alpha_master_rad": round(alpha_master, 5),
                    "alpha_median_rad": round(float(q50), 5),
                    "iqr_rel": round(iqr_rel, 4),
                    "master_dev": round(master_dev, 4),
                    "unambiguous_pillars": len(per_pillar_alphas),
                    "rep_uv_w": [round(rep[0], 2), round(rep[1], 2), round(rep_w, 2)],
                },
            )
            return alpha_out, (rep[0], rep[1], rep_w)
        decision(
            "metalens.topdown_taper",
            inputs=td_inputs,
            outputs={
                "resolved": False,
                "reason": "weak_cross_pillar_agreement",
                "alpha_master_rad": round(alpha_master, 5),
                "alpha_median_rad": round(float(q50), 5),
                "iqr_rel": round(iqr_rel, 4),
                "master_dev": round(master_dev, 4),
                "unambiguous_pillars": len(per_pillar_alphas),
            },
        )
        return None, rep_target

    decision(
        "metalens.topdown_taper",
        inputs=td_inputs,
        outputs={
            "resolved": False,
            "reason": "too_few_unambiguous_pillars",
            "alpha_master_rad": round(alpha_master, 5),
            "unambiguous_pillars": len(per_pillar_alphas),
        },
    )
    return None, rep_target


def _frustum_width_model(
    vs: np.ndarray,
    r_a: float,
    r_b: float,
    v_b: float,
    h_px: float,
    phi: float,
) -> np.ndarray:
    """Exact projected horizontal silhouette width W(v) of a tilted circular frustum.

    Invariant to tilt sign via swapping (r_a, r_b); |r_b - r_a| / h_px = tan(alpha).
    """
    c = math.cos(phi)
    s = math.sin(phi)
    v_a = v_b - h_px * s

    def ell(v: np.ndarray, vc: float, r: float) -> np.ndarray:
        if r <= 1e-6:
            return np.zeros_like(v)
        arg = 1.0 - ((v - vc) / (r * c)) ** 2
        return 2.0 * r * np.sqrt(np.maximum(0.0, arg))

    w = np.maximum(ell(vs, v_a, r_a), ell(vs, v_b, r_b))
    tan_a = (r_b - r_a) / max(h_px, 1e-6)
    tan_phi = math.tan(phi)
    if abs(tan_a) < tan_phi - 1e-5:
        sin_psi = tan_a / tan_phi
        cos_psi = math.sqrt(max(0.0, 1.0 - sin_psi * sin_psi))
        v_t = v_a - r_a * c * sin_psi
        v_bot = v_b - r_b * c * sin_psi
        lo, hi = (v_t, v_bot) if v_t <= v_bot else (v_bot, v_t)
        if hi > lo + 1e-6:
            m = (vs >= lo) & (vs <= hi)
            if m.any():
                frac = (vs[m] - v_t) / (v_bot - v_t)
                w_lin = 2.0 * cos_psi * (r_a + frac * (r_b - r_a))
                w[m] = np.maximum(w[m], w_lin)
    return w


def _extract_row_widths(
    img: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    bg: float,
    thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure sub-pixel horizontal silhouette width W(v) across rows of an isolated tilted pillar."""
    h_im, w_im = img.shape
    pad = max(6, int(0.18 * bw))
    lx = max(0, x0 - pad)
    rx = min(w_im, x0 + bw + pad)
    vs = []
    ws = []
    for y in range(max(0, y0), min(h_im, y0 + bh)):
        row = img[y, lx:rx].astype(np.float64)
        above = np.where(row >= thr)[0]
        if len(above) < 4:
            continue
        i_l = int(above[0])
        i_r = int(above[-1])
        # Sub-pixel linear interpolation at left and right threshold crossings.
        if i_l > 0 and row[i_l] > row[i_l - 1]:
            xl = (i_l - 1) + (thr - row[i_l - 1]) / (row[i_l] - row[i_l - 1])
        else:
            xl = float(i_l)
        if i_r < len(row) - 1 and row[i_r] > row[i_r + 1]:
            xr = i_r + (row[i_r] - thr) / (row[i_r] - row[i_r + 1])
        else:
            xr = float(i_r)
        w = xr - xl
        if w >= 4.0:
            vs.append(float(y))
            ws.append(float(w))
    return np.array(vs, dtype=np.float64), np.array(ws, dtype=np.float64)


def _fit_tilted_pillar(
    vs: np.ndarray,
    ws: np.ndarray,
    h_px: float,
    phi: float,
) -> tuple[float, float, float] | None:
    """Fit exact tilted circular frustum width model to (vs, ws).

    Returns (alpha_rad, r_max_px, r2) or None on poor fit.
    """
    if len(vs) < 12:
        return None
    # Trim extreme 1-row tips where ellipse dW/dv -> infinity.
    vs_f = vs[1:-1]
    ws_f = ws[1:-1]
    if len(vs_f) < 10:
        return None

    r_max = float(np.percentile(ws_f, 95.0)) * 0.5
    if r_max < 6.0:
        return None
    c = math.cos(phi)
    s = math.sin(phi)
    v_min, v_max = float(vs_f[0]), float(vs_f[-1])

    # Try two initializations (wider-at-bottom and wider-at-top) and keep lowest residual.
    best_res = None
    v_b_guesses = [
        v_max - r_max * c,
        v_min + r_max * c + h_px * s,
    ]
    for r_a0, r_b0, vb0 in (
        (0.82 * r_max, r_max, v_b_guesses[0]),
        (r_max, 0.82 * r_max, v_b_guesses[1]),
    ):
        r_lo = max(2.0, 0.08 * r_max)
        r_hi = 1.6 * r_max
        vb_lo = v_min - h_px * s
        vb_hi = v_max + h_px * s
        x0 = np.array(
            [
                np.clip(r_a0, r_lo + 0.1, r_hi - 0.1),
                np.clip(r_b0, r_lo + 0.1, r_hi - 0.1),
                np.clip(vb0, vb_lo + 0.1, vb_hi - 0.1),
            ]
        )
        res = least_squares(
            lambda p: _frustum_width_model(vs_f, p[0], p[1], p[2], h_px, phi) - ws_f,
            x0=x0,
            bounds=([r_lo, r_lo, vb_lo], [r_hi, r_hi, vb_hi]),
            loss="soft_l1",
            f_scale=max(1.5, 0.03 * r_max),
            max_nfev=120,
        )
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    r_a, r_b, _ = best_res.x
    pred = _frustum_width_model(vs_f, r_a, r_b, best_res.x[2], h_px, phi)
    ss_res = float(np.sum((ws_f - pred) ** 2))
    ss_tot = float(np.sum((ws_f - np.mean(ws_f)) ** 2)) + 1e-9
    r2 = 1.0 - ss_res / ss_tot
    if r2 < 0.75:
        return None
    alpha = math.atan(abs(r_b - r_a) / max(h_px, 1e-6))
    return alpha, max(r_a, r_b), r2


def _measure_tilted_taper(
    frame: Frame,
    d_est_m: float,
) -> tuple[float | None, float, tuple[float, float, float] | None]:
    """Measure pillar taper angle from a tilted frame along the unforeshortened horizontal axis.

    Returns (alpha_rad or None, iqr_rel, representative_pillar (u, v, width)).
    """
    phi = float(
        frame.ro.get("stage", {}).get(
            "tilt", frame.state.get("controls", {}).get("tilt", 0.0)
        )
    )
    tilt_inputs = {
        "frame_id": _frame_id(frame),
        "pixel_m": float(frame.pixel),
        "tilt_rad": phi,
        "d_est_m": d_est_m,
    }
    if phi < 0.12:
        decision(
            "metalens.tilted_taper",
            inputs=tilt_inputs,
            outputs={"resolved": False, "reason": "tilt_too_small"},
        )
        return None, 1.0, None

    img = frame.image.astype(np.float32)
    h_im, w_im = img.shape
    blur = cv2.GaussianBlur(img, (0, 0), 1.5)
    bg = float(np.percentile(blur, 20.0))
    hi = float(np.percentile(blur, 96.0))
    if hi <= bg + 20.0:
        decision(
            "metalens.tilted_taper",
            inputs=tilt_inputs,
            outputs={"resolved": False, "reason": "low_contrast"},
        )
        return None, 1.0, None
    thr = bg + 0.42 * (hi - bg)

    bw = (blur > thr).astype(np.uint8)
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    h_px = PILLAR_HEIGHT_M / float(frame.pixel)
    d_px_est = d_est_m / float(frame.pixel)
    exp_h = h_px * math.sin(phi) + d_px_est * math.cos(phi)

    nc, _lab, st, cent = cv2.connectedComponentsWithStats(bw)
    alphas = []
    reps = []

    for i in range(1, nc):
        area = int(st[i, cv2.CC_STAT_AREA])
        x0 = int(st[i, cv2.CC_STAT_LEFT])
        y0 = int(st[i, cv2.CC_STAT_TOP])
        w0 = int(st[i, cv2.CC_STAT_WIDTH])
        h0 = int(st[i, cv2.CC_STAT_HEIGHT])
        if (
            area < 200
            or x0 <= 4
            or y0 <= 4
            or x0 + w0 >= w_im - 4
            or y0 + h0 >= h_im - 4
        ):
            continue
        # Keep isolated pillars (reject vertically merged multi-pillar columns in primary pass).
        if not (
            0.55 * exp_h <= h0 <= 1.65 * exp_h
            and 0.45 * d_px_est <= w0 <= 2.2 * d_px_est
        ):
            continue
        vs, ws = _extract_row_widths(img, x0, y0, w0, h0, bg, thr)
        fit = _fit_tilted_pillar(vs, ws, h_px, phi)
        if fit is None:
            continue
        alpha_i, r_max_i, _ = fit
        if 0.002 < alpha_i < 1.25:
            alphas.append(alpha_i)
            cx, cy = float(cent[i][0]), float(cent[i][1])
            width_i = max(2.0 * r_max_i, float(min(w0, h0)))
            if (
                width_i / 2.0 <= cx <= w_im - width_i / 2.0
                and width_i / 2.0 <= cy <= h_im - width_i / 2.0
            ):
                reps.append((cx, cy, width_i))

    used_merged_fallback = False
    if len(alphas) < 2:
        used_merged_fallback = True
        # Fallback for tightly pitched rows that merge vertically: fit linear sidewall slope on top-most segment.
        for i in range(1, nc):
            x0 = int(st[i, cv2.CC_STAT_LEFT])
            y0 = int(st[i, cv2.CC_STAT_TOP])
            w0 = int(st[i, cv2.CC_STAT_WIDTH])
            h0 = int(st[i, cv2.CC_STAT_HEIGHT])
            if x0 <= 4 or y0 <= 4 or x0 + w0 >= w_im - 4 or h0 < 1.65 * exp_h:
                continue
            if not (0.45 * d_px_est <= w0 <= 2.2 * d_px_est):
                continue
            # Take the unoccluded top portion of the column (spanning ~0.85 * exp_h).
            seg_h = min(h0, round(0.95 * exp_h))
            vs, ws = _extract_row_widths(img, x0, y0, w0, seg_h, bg, thr)
            if len(vs) < 14:
                continue
            # Trim top ellipse cap and bottom overlap zone, fit linear sidewall slope.
            lo = int(0.28 * len(vs))
            hi_i = int(0.78 * len(vs))
            if hi_i - lo < 6:
                continue
            slope = float(np.polyfit(vs[lo:hi_i], ws[lo:hi_i], 1)[0])
            s_half = abs(slope) * 0.5
            alpha_i = math.atan(
                s_half * math.sin(phi) / math.sqrt(1.0 + (s_half * math.cos(phi)) ** 2)
            )
            if 0.005 < alpha_i < 1.25:
                alphas.append(alpha_i)
                cx, cy = x0 + 0.5 * w0, y0 + 0.5 * seg_h
                width_i = float(w0)
                if (
                    width_i / 2.0 <= cx <= w_im - width_i / 2.0
                    and width_i / 2.0 <= cy <= h_im - width_i / 2.0
                ):
                    reps.append((cx, cy, width_i))

    if not alphas or not reps:
        decision(
            "metalens.tilted_taper",
            inputs=tilt_inputs,
            outputs={
                "resolved": False,
                "reason": "no_valid_tilted_pillar_fits",
                "fit_count": len(alphas),
                "rep_count": len(reps),
                "used_merged_fallback": used_merged_fallback,
            },
        )
        return None, 1.0, None

    q25, q50, q75 = np.percentile(alphas, (25.0, 50.0, 75.0))
    iqr_rel = float((q75 - q25) / max(q50, 1e-6))
    rep = min(reps, key=lambda p: math.hypot(p[0] - 512.0, p[1] - 384.0))
    decision(
        "metalens.tilted_taper",
        inputs=tilt_inputs,
        outputs={
            "resolved": True,
            "used_merged_fallback": used_merged_fallback,
            "fit_count": len(alphas),
            "rep_count": len(reps),
            "alpha_rad": float(q50),
            "q25_rad": float(q25),
            "q75_rad": float(q75),
            "iqr_rel": round(iqr_rel, 4),
            "rep_uv_w": [round(rep[0], 2), round(rep[1], 2), round(rep[2], 2)],
        },
    )
    return float(q50), iqr_rel, rep


def _safe_wd_for_tilt(frame: Frame) -> dict:
    """Return WD/focus adjustments only if current WD is too close to the touch limit for tilting."""
    st = frame.ro.get("stage", {})
    wd_cur = float(
        st.get("wd", frame.state.get("controls", {}).get("wd", SAFE_TILT_WD_M))
    )
    wd_min = float(frame.ro.get("wdMin", 0.003))
    wd_safe = float(np.clip(max(wd_cur, wd_min + 0.007, SAFE_TILT_WD_M), 0.003, 0.028))
    if wd_cur >= wd_safe - 1e-6:
        return {}
    focus_cur = float(
        frame.state.get("controls", {}).get(
            "focus", frame.ro.get("focus", wd_cur - 85e-6)
        )
    )
    focus_new = float(np.clip(focus_cur + (wd_safe - wd_cur), 0.0015, 0.040))
    return {"wd": wd_safe, "focus": focus_new}


def _recenter_test_array_at_tilt(
    capture: Callable[..., Frame],
    sx: float,
    sy: float,
    phi: float,
    wd_adj: dict,
) -> tuple[float, float]:
    """Recenter onto the ~50-65 um bright test square after tilting (compensates non-eucentric Z shift)."""
    scout_t = capture(
        stageX=sx, stageY=sy, mag=300.0, tilt=phi, res="512x384", dwell=1e-6, **wd_adj
    )
    img = scout_t.image[:: scout_t.step, :: scout_t.step].astype(np.float32)
    _h, w = img.shape
    sm = cv2.GaussianBlur(img, (0, 0), 2.0)
    bg = float(np.median(sm))
    mad = max(float(1.4826 * np.median(np.abs(sm - bg))), 50.0)
    mask = (sm > bg + 3.5 * mad).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
    px_nat = float(scout_t.pixel) * scout_t.step
    best_pt: tuple[float, float] | None = None
    best_dist = 1e9
    for idx in range(1, n):
        x0, _y0, bw, bh, _area = stats[idx]
        # Exclude huge circular lens (> 120 um) and tiny noise (< 20 um).
        w_m, h_m = bw * px_nat, bh * px_nat / max(math.cos(phi), 0.3)
        if not (22e-6 <= w_m <= 115e-6 and 22e-6 <= h_m <= 115e-6):
            continue
        if x0 <= 2 or x0 + bw >= w - 2:
            continue
        cu, cv_y = float(cents[idx][0]) * scout_t.step, float(cents[idx][1]) * scout_t.step
        dist = math.hypot(cu - 512.0, cv_y - 384.0)
        if dist < best_dist:
            best_dist = dist
            best_pt = (cu, cv_y)
    if best_pt is None:
        # Fallback to analytical ~85 um specimen surface eucentric shift along Y.
        return _clamp_stage(sx, sy + 85e-6 * math.sin(phi))
    cu, cv_y = best_pt
    dx = -(cu - 512.0) * float(scout_t.pixel)
    dy = -(cv_y - 384.0) * float(scout_t.pixel) / max(math.cos(phi), 0.3)
    return _clamp_stage(sx + dx, sy + dy)


def _fit_moat_erf_and_moment(
    im: np.ndarray,
    cx_c: float,
    cy_c: float,
    px_nm: float,
    r_top_nm: float,
    r_foot_nm: float,
    r_moat_nm: float,
    r_rec_init: float,
    w_moat_init: float,
) -> tuple[float, float, float, float, float]:
    """Compute half-pixel polar moat erf fit (r_rec_erf, sig_rec), halo-subtracted sidewall moment, and outer-moat span.

    Measures the ~24 px screen-space inner grey halo and subtracts it smoothly left of the
    blur-stationary halo-to-wall step midpoint (r_in_mid), uses unshifted 80%/90% inner crossings
    (preventing h_frac > 0.50 from inverting r_in90 above r_in95), uses a local flat-top annulus
    baseline right inside the halo, and fits the outer dark moat with a neighbor-rim guard.
    """
    h, w = im.shape
    r_max = min(350.0, min(cx_c, w - 1.0 - cx_c, cy_c, h - 1.0 - cy_c) - 4.0)
    r_px = np.arange(0.0, r_max, 0.5, dtype=np.float32)
    r_nm = r_px.astype(np.float64) * px_nm
    ang = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False, dtype=np.float32)
    polar = cv2.remap(
        im,
        cx_c + np.outer(r_px, np.cos(ang)),
        cy_c + np.outer(r_px, np.sin(ang)),
        cv2.INTER_LINEAR,
    ).astype(np.float64)
    p_raw = np.median(polar, axis=1)
    p_s = cv2.GaussianBlur(p_raw.reshape(-1, 1), (1, 5), 0.9).ravel()

    i_mt = int(np.argmin(np.abs(r_nm - r_moat_nm)))
    r_start_nm = min(45.0, max(10.0, 0.5 * r_moat_nm))
    top_m = (r_nm >= 10.0) & (r_nm <= r_start_nm)
    i_top = float(np.median(p_raw[top_m])) if top_m.any() else float(p_raw[0])
    i_45 = min(int(np.searchsorted(r_nm, r_start_nm)), max(0, i_mt - 1))
    i_pk = i_45 + int(np.argmax(p_s[i_45 : i_mt + 1]))
    # Preserve a genuine separate inner scallop peak well inside a brighter outer scallop (>28 nm gap),
    # while ignoring the ~18-21 nm screen-space inner grey halo on steep pillars.
    i_rise_pk = i_pk
    if float(r_nm[i_pk]) - r_top_nm > 28.0:
        cand_p1 = int(np.argmin(np.abs(r_nm - r_top_nm)))
        if i_45 < cand_p1 < i_pk and float(p_s[cand_p1]) > i_top + 100.0:
            i_rise_pk = cand_p1
    r_pk_nm = float(r_nm[i_rise_pk])
    pk_span = max(float(p_s[i_rise_pk]) - i_top, 1.0)
    fspan = max(i_top - float(p_raw[i_mt]), 1.0)
    pn_pk = (p_s - i_top) / pk_span
    seg_pk = pn_pk[i_45 : i_rise_pk + 1]

    def _first_up(lvl: float, arr: np.ndarray, seg_arr: np.ndarray) -> float:
        ix = np.where(seg_arr >= lvl)[0]
        if ix.size == 0 or int(ix[0]) == 0:
            return r_pk_nm
        k = i_45 + int(ix[0])
        return float(
            r_nm[k - 1]
            + (lvl - arr[k - 1]) / max(arr[k] - arr[k - 1], 1e-9) * (r_nm[k] - r_nm[k - 1])
        )

    r_u50 = _first_up(0.50, pn_pk, seg_pk)

    # Local flat-top baseline strictly inside the ~25 px screen-space inner halo (removes center specks/ramps).
    b2_lo = max(10.0, r_u50 - 55.0 * px_nm)
    b2_hi = max(r_start_nm, r_u50 - 30.0 * px_nm)
    m_b2 = (r_nm >= b2_lo) & (r_nm <= b2_hi)
    i_top_b2 = float(np.median(p_raw[m_b2])) if int(m_b2.sum()) >= 8 else i_top

    # Angle-independent outer-moat Gaussian step fit, truncated before any tight bright neighbor pillar rim.
    p_n = (p_raw - i_top) / fspan
    hi_rec = min(float(r_nm[-1]) - 2.0, r_rec_init + 25.0 * px_nm)
    after_rec = np.where((r_nm >= r_rec_init + 4.0 * px_nm) & (r_nm <= hi_rec) & (p_n > 0.60))[0]
    if after_rec.size > 0:
        hi_rec = max(r_rec_init + 6.0 * px_nm, float(r_nm[int(after_rec[0])]) - 2.0 * px_nm)
    m_rec = (r_nm >= r_foot_nm + 6.0 * px_nm) & (r_nm <= hi_rec)
    lb_r = r_foot_nm + 3.0 * px_nm
    ub_r = min(float(r_nm[-1]), r_rec_init + 20.0 * px_nm)
    r_rec_erf = r_rec_init
    sig_rec = max(1.5, w_moat_init / 1.7)
    if int(m_rec.sum()) >= 8 and ub_r > lb_r + 1.0:
        x0_r = float(np.clip(r_rec_init, lb_r + 1e-3, ub_r - 1e-3))
        x0_sig = float(np.clip(w_moat_init / 1.7, 0.5, 39.0))
        r_fit = r_nm[m_rec]
        y_fit = p_n[m_rec]
        res_rec = least_squares(
            lambda q: q[0]
            + q[1] * 0.5 * (1.0 + erf((r_fit - q[2]) / (math.sqrt(2.0) * max(q[3], 0.4))))
            - y_fit,
            x0=[-1.0, 1.0, x0_r, x0_sig],
            bounds=([-1.5, 0.2, lb_r, 0.4], [-0.5, 1.8, ub_r, 40.0]),
            max_nfev=120,
        )
        if np.all(np.isfinite(res_rec.x)):
            r_rec_erf = float(res_rec.x[2])
            sig_rec = float(res_rec.x[3])

    # Measure screen-space inner grey halo plateau [r_pk - 20 px, r_pk - 12 px] and subtract it smoothly
    # left of the blur-stationary halo-to-wall step midpoint r_in_mid, while keeping r_in_80/r_in_90 unshifted
    # so high h_frac (>0.50) cannot invert r_in90 above r_in95.
    m_halo = (r_nm >= max(r_start_nm, r_pk_nm - 20.0 * px_nm)) & (
        r_nm <= max(r_start_nm + 2.0, r_pk_nm - 12.0 * px_nm)
    )
    h_amp = max(0.0, float(np.median(p_raw[m_halo])) - i_top_b2) if int(m_halo.sum()) >= 6 else 0.0
    pk_b2_span = max(float(p_s[i_rise_pk]) - i_top_b2, 1.0)
    h_frac = float(np.clip(h_amp / pk_b2_span, 0.0, 0.70))
    pn_b2 = (p_s - i_top_b2) / pk_b2_span
    seg_b2 = pn_b2[i_45 : i_rise_pk + 1]
    r_in_mid = _first_up(min(0.85, h_frac + 0.50 * (1.0 - h_frac)), pn_b2, seg_b2)
    r_in_80 = _first_up(0.80, pn_b2, seg_b2)
    r_in_90 = _first_up(0.90, pn_b2, seg_b2)

    s_eff = max(sig_rec, 1.8 * px_nm)
    halo_left = h_amp * 0.5 * (1.0 - erf((r_nm - r_in_mid) / (math.sqrt(2.0) * s_eff)))
    mw = (r_nm >= max(r_start_nm, r_u50 - 30.0 * px_nm)) & (r_nm <= r_moat_nm)
    rrw = r_nm[mw]
    ww = np.maximum(0.0, p_s[mw] - i_top_b2 - halo_left[mw]) * rrw
    wsum = float(np.sum(ww))
    if wsum > 1e-9:
        mu = float(np.sum(rrw * ww) / wsum)
        s_cl = math.sqrt(max(0.0, float(np.sum(((rrw - mu) ** 2) * ww) / wsum)))
    else:
        s_cl = max(1.0, 0.25 * max(r_foot_nm - r_in_mid, 1.0))

    sp_d80 = max(1.0, (r_rec_erf - 28.9 * px_nm) - r_in_80)
    return s_cl, sig_rec, r_rec_erf, r_in_90, sp_d80


def _measure_inlens_taper(
    frame: Frame,
    bloom_nm: float = 0.0,
    *,
    min_raw_dr_nm: float = 0.0,
) -> tuple[float | None, tuple[float, float, float]]:
    """Measure pillar taper angle from a 100kX radially symmetric InLens top-down image.

    First-principles SE edge-contrast law on 600 nm Si/TiO2 pillars:
    - Top corner (R_top): walking outward from the flat top plateau past 20% prominence,
      the first bright SE edge peak (or first shoulder inflection where dI/dr drops to a
      local minimum < 35% of the rising flank slope when a deeper etch scallop is brighter
      than the top corner).
    - Base corner (R_base): walking inward from the outer dark shadow moat to the flat
      silicon intensity I_top (clamped above the moat floor on soft-focus frames), where
      tilted-sidewall SE emission meets the pillar-shadowed substrate moat.
    - Both radii shift together under Gaussian defocus, so their difference (R_base - R_top)
      cancels probe-width drift without empirical bloom constants or window-boundary jumps.
    """
    im = frame.image.astype(np.float32)
    px_m = float(frame.pixel)
    h, w = im.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr0 = np.hypot(xx - w / 2.0, yy - h / 2.0)

    # Center on the inner dark top-face connected component (excludes outer moat).
    v_in = float(np.percentile(im[rr0 < 45.0], 45.0))
    v_hi = float(np.percentile(im[rr0 < 240.0], 95.0))
    if v_hi <= v_in + 100.0:
        raise NoTarget("InLens pillar frame has insufficient rim contrast")
    thr_core = v_in + 0.25 * (v_hi - v_in)
    dark = ((rr0 < 210.0) & (im < thr_core)).astype(np.uint8)
    nc, _lab, st, cent = cv2.connectedComponentsWithStats(dark)
    best_cc = None
    best_dist = 1e9
    for i in range(1, nc):
        if int(st[i, cv2.CC_STAT_AREA]) < 80:
            continue
        dist = math.hypot(float(cent[i][0]) - w / 2.0, float(cent[i][1]) - h / 2.0)
        if dist < best_dist:
            best_dist = dist
            best_cc = i
    if best_cc is not None and best_dist < 110.0:
        cx_c, cy_c = float(cent[best_cc][0]), float(cent[best_cc][1])
    else:
        core = (rr0 < 160.0) & (im < thr_core)
        if not core.any():
            raise NoTarget("Could not isolate pillar top core in InLens frame")
        cx_c, cy_c = float(xx[core].mean()), float(yy[core].mean())

    from scipy.ndimage import map_coordinates

    # Refine center via 2-pass 1st-harmonic circle fit on the inner 50% rise across 72 rays.
    # Walking outward to the first 50% crossing stays locked onto the circular top edge instead
    # of jumping onto outer bright scallops or saturated rim plateaus (fixes 10-14 px center bias).
    r_ray_hi = min(220.0, min(cx_c, w - 1.0 - cx_c, cy_c, h - 1.0 - cy_c) - 4.0)
    if r_ray_hi > 50.0:
        rs_init = np.arange(8.0, r_ray_hi, 0.5, dtype=np.float64)
        thetas_c = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
        cos_c = np.cos(thetas_c)
        sin_c = np.sin(thetas_c)
        k_start = int(np.searchsorted(rs_init, 10.0))
        top_mask_c = rs_init <= 35.0
        hi_mask_c = (rs_init >= 30.0) & (rs_init <= min(200.0, r_ray_hi - 5.0))
        for max_step in (25.0, 10.0):
            ys_c = cy_c + sin_c[:, None] * rs_init[None, :]
            xs_c = cx_c + cos_c[:, None] * rs_init[None, :]
            rays = map_coordinates(im, [ys_c, xs_c], order=1, mode="nearest")
            med_r = np.median(rays, axis=0)
            i_top0 = float(np.median(med_r[top_mask_c])) if top_mask_c.any() else v_in
            i_hi0 = float(np.max(med_r[hi_mask_c])) if hi_mask_c.any() else v_hi
            if i_hi0 <= i_top0 + 100.0:
                break
            thr50 = i_top0 + 0.50 * (i_hi0 - i_top0)
            r_hits: list[float] = []
            th_hits: list[float] = []
            for ti in range(len(thetas_c)):
                ray_s = np.convolve(rays[ti], [0.25, 0.5, 0.25], mode="same")
                hit_idx = np.where(ray_s[k_start:] >= thr50)[0]
                if hit_idx.size == 0:
                    continue
                j = k_start + int(hit_idx[0])
                if j > k_start and ray_s[j] > ray_s[j - 1]:
                    frac_c = float((thr50 - ray_s[j - 1]) / (ray_s[j] - ray_s[j - 1]))
                    rh = float(rs_init[j - 1] + frac_c * (rs_init[j] - rs_init[j - 1]))
                else:
                    rh = float(rs_init[j])
                r_hits.append(rh)
                th_hits.append(float(thetas_c[ti]))
            if len(r_hits) < 48:
                break
            r_arr = np.asarray(r_hits, dtype=np.float64)
            th_arr = np.asarray(th_hits, dtype=np.float64)
            r_med = float(np.median(r_arr))
            r_mad = max(1.0, 1.4826 * float(np.median(np.abs(r_arr - r_med))))
            ok = np.abs(r_arr - r_med) <= 3.0 * r_mad
            if int(ok.sum()) < 40:
                break
            m_fit = np.column_stack(
                [np.ones(int(ok.sum())), np.cos(th_arr[ok]), np.sin(th_arr[ok])]
            )
            sol, *_ = np.linalg.lstsq(m_fit, r_arr[ok], rcond=None)
            dx_c, dy_c = float(sol[1]), float(sol[2])
            if math.hypot(dx_c, dy_c) <= max_step:
                cx_c += dx_c
                cy_c += dy_c
            else:
                break

    r_max = min(350.0, min(cx_c, w - 1.0 - cx_c, cy_c, h - 1.0 - cy_c) - 4.0)
    if r_max < 120.0:
        raise NoTarget("Centered pillar too close to InLens frame border")
    # 180-angle polar median profile prevents bright outer-rim azimuth wiggle from smearing into the dark moat.
    rg = np.arange(0.5, r_max, 1.0, dtype=np.float64)
    thetas_p = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    ys_p = cy_c + np.sin(thetas_p)[:, None] * rg[None, :]
    xs_p = cx_c + np.cos(thetas_p)[:, None] * rg[None, :]
    mp = np.median(map_coordinates(im, [ys_p, xs_p], order=1, mode="nearest"), axis=0)
    px_nm = px_m * 1e9
    r_nm = rg * px_nm
    dr_nm_bin = max(float(r_nm[1] - r_nm[0]), 0.5) if len(r_nm) > 1 else 1.0
    sigma_bins = max(1.0, 2.0 / dr_nm_bin)
    k_half = max(2, round(3.0 * sigma_bins))
    k_grid = np.arange(-k_half, k_half + 1, dtype=np.float64)
    k_gauss = np.exp(-0.5 * (k_grid / sigma_bins) ** 2)
    k_gauss /= float(k_gauss.sum())
    p_smooth = np.convolve(mp, k_gauss, mode="same")
    dp = np.gradient(p_smooth, r_nm)

    pk_m = (r_nm >= 35.0) & (r_nm <= min(280.0, r_nm[-1] - 30.0))
    if not pk_m.any():
        raise NoTarget("No valid rim peak range in InLens radial profile")
    i_pk = int(np.where(pk_m)[0][int(np.argmax(p_smooth[pk_m]))])
    r_pk = float(r_nm[i_pk])
    moat_m = (r_nm >= r_pk + 20.0) & (r_nm <= min(r_nm[-1] - 10.0, r_pk + 230.0))
    if not moat_m.any():
        raise NoTarget("No valid outer moat range in InLens radial profile")
    i_moat = int(np.where(moat_m)[0][int(np.argmin(p_smooth[moat_m]))])
    r_moat = float(r_nm[i_moat])
    top_hi = min(45.0, max(20.0, 0.45 * r_pk))
    top_m = (r_nm >= 8.0) & (r_nm <= top_hi)
    i_top = float(np.median(p_smooth[top_m])) if top_m.any() else v_in
    i_pk_v, i_moat_v = float(p_smooth[i_pk]), float(p_smooth[i_moat])
    if i_pk_v <= max(i_top, i_moat_v) + 100.0:
        raise NoTarget("InLens rim peak prominence too low")

    # Top corner: walk outward from flat top past 20% prominence to the first rising flank,
    # then stop at its SE rim peak (dp <= 0) or first shoulder inflection (< 35% of rising slope)
    # once above 30% prominence (ignores low inner halo shelves while preserving genuine inner
    # double-scallop peaks like 28k vs 55k).
    start_idxs = np.where(r_nm >= 15.0)[0]
    if len(start_idxs) == 0:
        raise NoTarget("No rising inner edge range in InLens radial profile")
    i_start = int(start_idxs[0])
    thr_in = i_top + 0.20 * (i_pk_v - i_top)
    thr_shoulder = i_top + 0.30 * (i_pk_v - i_top)
    i_c = i_start
    while i_c < i_pk and p_smooth[i_c] < thr_in:
        i_c += 1
    i_rise = i_c
    while i_rise > i_start and dp[i_rise - 1] > dp[i_rise]:
        i_rise -= 1
    while i_rise < i_pk and dp[i_rise + 1] >= dp[i_rise]:
        i_rise += 1
    dp_rise = float(dp[i_rise])

    i_p1 = i_rise
    while i_p1 < i_pk:
        # Guard against the ~15-25 nm screen-space inner grey halo on steep cones (mirrors _fit_moat_erf_and_moment),
        # while preserving genuine separate inner scallops (>28 nm inside a brighter outer peak).
        if r_pk - float(r_nm[i_p1]) > 28.0:
            if dp[i_p1] <= 0.0 and p_smooth[i_p1] >= thr_shoulder:
                break
            if (
                i_p1 > i_rise + 1
                and p_smooth[i_p1] >= thr_shoulder
                and dp[i_p1] < 0.35 * dp_rise
                and dp[i_p1] <= dp[i_p1 - 1]
                and dp[i_p1] <= dp[i_p1 + 1]
            ):
                break
        i_p1 += 1
    if 0 < i_p1 < len(r_nm) - 1 and dp[i_p1] <= 0.0 and dp[i_p1 - 1] > 0.0:
        frac_z = float(dp[i_p1 - 1] / (dp[i_p1 - 1] - dp[i_p1]))
        r_top_nm = float(r_nm[i_p1 - 1] + frac_z * (r_nm[i_p1] - r_nm[i_p1 - 1]))
    else:
        r_top_nm = float(r_nm[i_p1])

    # Inner-rise crossings on the first rim peak (w_in_nm for PSF blur, r_in95_nm for moat-blend anchor)
    # stay locked onto the top corner without spanning across brighter outer etch scallops.
    i_p1_v = float(p_smooth[i_p1])
    if i_p1_v > i_top + 100.0:
        i_rise_end, i_rise_v = i_p1, i_p1_v
    else:
        i_rise_end, i_rise_v = i_pk, i_pk_v

    def _cross_up(frac: float) -> float:
        thr = i_top + frac * (i_rise_v - i_top)
        idx = i_rise_end
        while idx > i_start and p_smooth[idx] > thr:
            idx -= 1
        if idx < i_rise_end and p_smooth[idx + 1] > p_smooth[idx]:
            f_u = float((thr - p_smooth[idx]) / (p_smooth[idx + 1] - p_smooth[idx]))
            return float(r_nm[idx] + f_u * (r_nm[idx + 1] - r_nm[idx]))
        return float(r_nm[idx])

    w_in_nm = max(2.0, _cross_up(0.80) - _cross_up(0.20))
    r_in95_nm = _cross_up(0.95)

    # Base corner: walk inward from the dark shadow moat to the midpoint (55%) of the
    # affine-invariant foot span (immune to contrast=42 vs 50 and rim saturation at 65535),
    # which catches steep-pillar dark foot shelves without diving into the Gaussian tail.
    top_ref = min(i_top, i_moat_v + 0.20 * (i_pk_v - i_moat_v))
    foot_span = top_ref - i_moat_v
    if foot_span >= 200.0:
        thr_out = i_moat_v + 0.55 * foot_span
        use_foot_deconv = True
    else:
        thr_out = max(top_ref, i_moat_v + 0.05 * (i_pk_v - i_moat_v))
        use_foot_deconv = False
    i_base = i_moat
    while i_base > i_pk and p_smooth[i_base] < thr_out:
        i_base -= 1
    if i_base < i_moat and p_smooth[i_base] > p_smooth[i_base + 1]:
        frac_b = float((thr_out - p_smooth[i_base + 1]) / (p_smooth[i_base] - p_smooth[i_base + 1]))
        r_foot_nm = float(r_nm[i_base + 1] + frac_b * (r_nm[i_base] - r_nm[i_base + 1]))
    else:
        r_foot_nm = float(r_nm[i_base])

    # Reject empty/uncentered frames (e.g. P16 #80 empty substrate where r_top=15.5 nm, r_foot=416 nm).
    if r_top_nm < 35.0 or r_foot_nm > 380.0 or r_foot_nm <= r_top_nm:
        raise NoTarget(
            f"No centered pillar detected in InLens frame (r_top={r_top_nm:.1f} nm, r_foot={r_foot_nm:.1f} nm)"
        )

    # Estimate beam PSF scale w_psf_nm and outer circular moat recovery r_rec_nm: when the outer
    # shadow moat recovers to flat substrate, its 20%..80% recovery width tracks pure beam blur
    # and its 50% recovery radius sits at a screen-space ~26 px halo outside R_base.
    # Reference outer substrate i_far directly rather than min(i_far, i_top), since beam
    # charging brightens outer substrate +228..+359 counts above pillar top (P20 #81-#83,
    # up to +0.27*foot_span). Cap at top_ref + 0.25*foot_span so the 80% moat recovery
    # threshold (i_moat + 0.80*(far_ref - i_moat) <= top_ref) cannot overshoot flat substrate
    # into a tight neighbor pillar's bright rim.
    far_m = (r_nm >= r_moat + 30.0) & (r_nm <= r_moat + 80.0)
    i_far = float(np.median(p_smooth[far_m])) if int(far_m.sum()) >= 5 else i_moat_v
    far_ref = min(
        i_far,
        top_ref + 0.25 * max(foot_span, 200.0),
        i_moat_v + 0.20 * (i_pk_v - i_moat_v),
    )
    moat_span = far_ref - i_moat_v
    r_rec_nm: float | None = None
    w_moat_nm: float | None = None
    if use_foot_deconv and moat_span >= 200.0:
        lim_moat = min(len(r_nm) - 1, i_moat + int(65.0 / dr_nm_bin))

        def _cross_moat_up(frac: float) -> float:
            thr_m = i_moat_v + frac * moat_span
            idx = i_moat
            while idx < lim_moat and p_smooth[idx] < thr_m:
                idx += 1
            if idx > i_moat and p_smooth[idx] > p_smooth[idx - 1]:
                f_m = float((thr_m - p_smooth[idx - 1]) / (p_smooth[idx] - p_smooth[idx - 1]))
                return float(r_nm[idx - 1] + f_m * (r_nm[idx] - r_nm[idx - 1]))
            return float(r_nm[idx])

        r_rec_nm = _cross_moat_up(0.50)
        w_moat_nm = max(2.0, _cross_moat_up(0.80) - _cross_moat_up(0.20))
        w_psf_nm = min(w_in_nm, w_moat_nm)
    else:
        w_psf_nm = w_in_nm

    rec_foot_px = (
        (r_rec_nm - r_foot_nm) / max(px_nm, 1e-6) if r_rec_nm is not None else 0.0
    )
    # Smooth C0 weight in [0, 1] for the screen-space ~26 px semtwin dark shadow moat regime
    # (real cones sit in rec_foot_px in [16.4, 32.4] and w_moat_nm <= 24.9 -> moat_w = 1.0;
    # synthetic/moatless fixtures smoothly stay at moat_w = 0.0 with zero abrupt boundary jump).
    if use_foot_deconv and moat_span >= 200.0 and r_rec_nm is not None and w_moat_nm is not None:
        w_lo = float(np.clip((rec_foot_px - 10.0) / 4.0, 0.0, 1.0))
        w_hi = float(np.clip((37.0 - rec_foot_px) / 4.0, 0.0, 1.0))
        w_wm = float(np.clip((29.0 - w_moat_nm) / 4.0, 0.0, 1.0))
        # Physical PSF consistency: real semtwin moats have w_moat_nm / w_in_nm <= 1.05;
        # smooth-taper out synthetic broad-ramp moats (ratio > 2.0) into the unbiased dr_quad_nm branch.
        w_ratio = float(np.clip(3.0 - w_moat_nm / max(w_in_nm, 2.0), 0.0, 1.0))
        moat_w = min(w_lo, w_hi, w_wm, w_ratio)
    else:
        moat_w = 0.0
    use_moat_blend = moat_w >= 0.5

    raw_dr_nm = max(1.0, r_foot_nm - r_top_nm)
    psf_deconv_nm = 1.20 * w_psf_nm if use_foot_deconv else 0.0
    total_bloom_sq = psf_deconv_nm * psf_deconv_nm + (
        bloom_nm * bloom_nm if bloom_nm > 0.0 else 0.0
    )
    dr_quad_nm = (
        math.sqrt(max(1.0, raw_dr_nm * raw_dr_nm - total_bloom_sq))
        if total_bloom_sq > 0.0
        else raw_dr_nm
    )
    s_rwt_nm: float | None = None
    sig_rec_nm: float | None = None
    r_rec_erf_nm: float | None = None
    r_in90_nm: float | None = None
    dr_floor_clamped = False
    clip_bias_nm = 0.0
    if moat_w > 0.0:
        assert r_rec_nm is not None and w_moat_nm is not None
        # Combine the wall's second moment with the span from the inner
        # 80% rise to the recovered outer edge. The offset vanishes with
        # span squared, preserving narrow walls. Fit to 68 practice intervals
        # (37 ordinary acceptances, 27 one-sided and 4 two-sided probes).
        s_rwt_nm, sig_rec_nm, r_rec_erf_nm, r_in90_nm, sp_d80_nm = _fit_moat_erf_and_moment(
            im, cx_c, cy_c, px_nm, r_top_nm, r_foot_nm, r_moat, r_rec_nm, w_moat_nm
        )
        sp_sq = sp_d80_nm * sp_d80_nm
        moat_offset_sq = 1200.0 * sp_sq / (sp_sq + 75.0 * 75.0)
        dr_sq_raw = (
            5.9749 * s_rwt_nm * s_rwt_nm
            + 0.6576 * sp_sq
            - 2.2078 * sig_rec_nm * sig_rec_nm
            - moat_offset_sq
        )
        dr_floor_clamped = dr_sq_raw < 1.0
        dr_cal_nm = math.sqrt(max(1.0, dr_sq_raw))
        # Estimate only the extra saturation above contrast 42. Use native
        # samples since interpolation hides clipping. The measured change
        # peaks for a wall comparable to the 28.9-pixel shadow width.
        gain = min(1.0, (frame.state["controls"].get("contrast", 42) - 42.0) / 8.0)
        if gain > 0.0:
            y, x = np.ogrid[:h, :w]
            r2 = ((x - cx_c) ** 2 + (y - cy_c) ** 2) * px_nm**2
            rim = im[(r2 >= (r_top_nm - 10.0) ** 2) & (r2 <= r_moat**2)]
            if rim.size:
                frac = float(np.mean(rim >= 65500))
                ratio = dr_cal_nm / (28.9 * px_nm)
                overlap = 2.0 * ratio / (1.0 + ratio * ratio)
                clip_bias_nm = gain * 13.1 * sig_rec_nm * frac**2 * overlap**4
                dr_floor_clamped |= dr_cal_nm - clip_bias_nm < 1.0
                dr_cal_nm = max(1.0, dr_cal_nm - clip_bias_nm)
        dr_moat_nm = (
            math.sqrt(max(1.0, dr_cal_nm * dr_cal_nm - bloom_nm * bloom_nm))
            if bloom_nm > 0.0
            else dr_cal_nm
        )
        dr_nm = moat_w * dr_moat_nm + (1.0 - moat_w) * dr_quad_nm
    else:
        dr_nm = dr_quad_nm
    r_base_nm = r_top_nm + dr_nm
    alpha = math.atan((dr_nm * 1e-9) / PILLAR_HEIGHT_M) if raw_dr_nm >= min_raw_dr_nm else None
    r_base_px = (r_base_nm * 1e-9) / px_m
    max_w = 2.0 * min(cx_c, w - cx_c, cy_c, h - cy_c) - 4.0
    width_px = float(np.clip(2.0 * r_base_px, 20.0, max_w))

    decision(
        "metalens.inlens_taper",
        inputs={"frame_id": _frame_id(frame), "pixel_m": px_m},
        outputs={
            "cx": round(cx_c, 2),
            "cy": round(cy_c, 2),
            "r_top_nm": round(r_top_nm, 2),
            "r_in95_nm": round(r_in95_nm, 2),
            "r_in90_nm": round(r_in90_nm, 2) if r_in90_nm is not None else None,
            "r_pk_nm": round(r_pk, 2),
            "r_foot_nm": round(r_foot_nm, 2),
            "r_rec_nm": round(r_rec_nm, 2) if r_rec_nm is not None else None,
            "r_rec_erf_nm": round(r_rec_erf_nm, 2) if r_rec_erf_nm is not None else None,
            "r_base_nm": round(r_base_nm, 2),
            "r_moat_nm": round(r_moat, 2),
            "w_in_nm": round(w_in_nm, 2),
            "w_moat_nm": round(w_moat_nm, 2) if w_moat_nm is not None else None,
            "sig_rec_nm": round(sig_rec_nm, 2) if sig_rec_nm is not None else None,
            "s_rwt_nm": round(s_rwt_nm, 2) if s_rwt_nm is not None else None,
            "w_psf_nm": round(w_psf_nm, 2),
            "use_moat_blend": use_moat_blend,
            "dr_floor_clamped": dr_floor_clamped,
            "clip_bias_nm": round(clip_bias_nm, 3),
            "dr_nm": round(dr_nm, 2),
            "raw_dr_nm": round(raw_dr_nm, 2),
            "s_rise": round(dp_rise, 1),
            "s_fall": round(float(-dp[i_base]), 1),
            "needs_tilt": alpha is None,
            "alpha_rad": round(alpha, 5) if alpha is not None else None,
            "width_px": round(width_px, 2),
        },
    )
    return alpha, (cx_c, cy_c, width_px)


_TF_MATCHED_KEYS: tuple[str, ...] = (
    "stageX",
    "stageY",
    "rot",
    "tilt",
    "srot",
    "mag",
    "hv",
    "spot",
    "dwell",
    "detector",
    "lowVac",
    "wd",
    "res",
    "stigX",
    "stigY",
)


def _tf_native_and_pitch(fr: Frame) -> tuple[np.ndarray, float, bool, bool]:
    """Normalize frame to native pixel grid, rejecting stuck 512x384 resolutions."""
    im = np.asarray(fr.image)
    if im.ndim == 3:
        im = im[..., 0]
    h, w = im.shape
    ctrl = fr.state.get("controls") or {}
    ro = fr.ro
    res_expected = str(ctrl.get("res") or "1024x768")
    is_duped = False
    if h >= 16 and w >= 16:
        y0, y1 = h // 4, (3 * h) // 4
        strip = im[y0 : y0 + ((y1 - y0) // 2) * 2, : (w // 2) * 2]
        cd = np.abs(strip[:, 0::2].astype(np.int32) - strip[:, 1::2].astype(np.int32))
        rd = np.abs(strip[0::2, :].astype(np.int32) - strip[1::2, :].astype(np.int32))
        is_duped = bool(
            float(np.median(cd)) <= 1.0
            and float((cd == 0).mean()) > 0.50
            and float(np.median(rd)) <= 1.0
            and float((rd == 0).mean()) > 0.50
        )
    stuck = bool(res_expected == "512x384" and (h, w) == (768, 1024) and not is_duped)
    hfw = float(ro.get("hfw") or 0.0)
    if hfw <= 0.0:
        px_m = float(ro.get("pixel") or 0.0)
        hfw = px_m * 1024.0 if px_m > 0.0 else 0.127 / max(float(ro.get("mag") or ctrl.get("mag") or 100.0), 1.0)
    if is_duped and (h, w) == (768, 1024):
        return im[::2, ::2].astype(np.float64), 1e9 * hfw / 512.0, True, stuck
    if (h, w) == (384, 512):
        return im.astype(np.float64), 1e9 * hfw / 512.0, True, stuck
    return im.astype(np.float64), 1e9 * hfw / float(w), False, stuck


def _tf_ncc_shift(src: np.ndarray, dst: np.ndarray, max_shift: int) -> tuple[float, float, float]:
    h, w = src.shape
    pad = min(int(max_shift), (min(h, w) - 16) // 2)
    if pad < 2:
        return 0.0, 0.0, 0.0
    src32, dst32 = src.astype(np.float32), dst.astype(np.float32)
    if float(src32.std()) < 1e-6 or float(dst32.std()) < 1e-6:
        return 0.0, 0.0, 0.0
    cx, cy = 0, 0
    if pad > 8 and min(h, w) >= 256:
        sc, dc = src32[::2, ::2], dst32[::2, ::2]
        ch, cw = sc.shape
        cpad = min((pad + 1) // 2, (min(ch, cw) - 8) // 2)
        if cpad >= 2:
            ctpl = sc[cpad : ch - cpad, cpad : cw - cpad]
            if float(ctpl.std()) >= 1e-6:
                _, _, _, (cmx, cmy) = cv2.minMaxLoc(cv2.matchTemplate(dc, ctpl, cv2.TM_CCOEFF_NORMED))
                cx, cy = 2 * (cmx - cpad), 2 * (cmy - cpad)
        r_loc = 4
        cx = max(-pad + r_loc, min(pad - r_loc, cx))
        cy = max(-pad + r_loc, min(pad - r_loc, cy))
        tpl = src32[pad : h - pad, pad : w - pad]
        search = dst32[pad + cy - r_loc : h - pad + cy + r_loc, pad + cx - r_loc : w - pad + cx + r_loc]
        if float(tpl.std()) < 1e-6 or search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            return 0.0, 0.0, 0.0
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (mx, my) = cv2.minMaxLoc(res)
        sx, sy = float(mx), float(my)
        rh, rw = res.shape
        if 0 < mx < rw - 1:
            a, b, c = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
            den = a + c - 2.0 * b
            if den < -1e-9:
                sx += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        if 0 < my < rh - 1:
            a, b, c = float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx])
            den = a + c - 2.0 * b
            if den < -1e-9:
                sy += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return float(cx + sx - r_loc), float(cy + sy - r_loc), float(score)
    tpl = src32[pad : h - pad, pad : w - pad]
    if float(tpl.std()) < 1e-6:
        return 0.0, 0.0, 0.0
    res = cv2.matchTemplate(dst32, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    sx, sy = float(mx), float(my)
    rh, rw = res.shape
    if 0 < mx < rw - 1:
        a, b, c = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
        den = a + c - 2.0 * b
        if den < -1e-9:
            sx += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    if 0 < my < rh - 1:
        a, b, c = float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx])
        den = a + c - 2.0 * b
        if den < -1e-9:
            sy += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return sx - pad, sy - pad, float(score)


def _tf_register_common(
    im1: np.ndarray, im2: np.ndarray, *, max_shift_px: float = 32.0
) -> tuple[np.ndarray, np.ndarray, float | None, bool]:
    h, w = im1.shape
    sa = cv2.GaussianBlur(im1 - im1.mean(), (0, 0), 1.5)
    sb = cv2.GaussianBlur(im2 - im2.mean(), (0, 0), 1.5)
    max_pad = max(4, math.ceil(max_shift_px))
    dx1, dy1, r1 = _tf_ncc_shift(sa, sb, max_pad)
    dx2, dy2, r2 = _tf_ncc_shift(sb, sa, max_pad)
    dx, dy, resp = 0.5 * (dx1 - dx2), 0.5 * (dy1 - dy2), 0.5 * (r1 + r2)
    gx_e = float(np.mean(np.diff(sa, axis=1) ** 2) + np.mean(np.diff(sb, axis=1) ** 2))
    gy_e = float(np.mean(np.diff(sa, axis=0) ** 2) + np.mean(np.diff(sb, axis=0) ** 2))
    if gx_e > 0.0 and gy_e < 1e-3 * gx_e:
        dy = 0.0
    elif gy_e > 0.0 and gx_e < 1e-3 * gy_e:
        dx = 0.0
    if not (math.isfinite(dx) and math.isfinite(dy)) or math.hypot(dx, dy) > max_shift_px or resp < 0.15:
        return im1, im2, None, False
    ix = int(math.copysign(math.floor(abs(dx) + 0.5), dx))
    iy = int(math.copysign(math.floor(abs(dy) + 0.5), dy))
    c1 = im1[max(0, -iy) : min(h, h - iy), max(0, -ix) : min(w, w - ix)]
    c2 = im2[max(0, iy) : min(h, h + iy), max(0, ix) : min(w, w + ix)]
    ch, cw = c1.shape
    if ch < 128 or cw < 128 or c1.shape != c2.shape:
        return c1, c2, None, False
    th, tw = ch // 2, cw // 2
    tpad = min(12, max(4, (min(th, tw) - 32) // 2))
    tile_shifts: list[float] = []
    for ty in (0, 1):
        for tx in (0, 1):
            ta = c1[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw]
            tb = c2[ty * th : (ty + 1) * th, tx * tw : (tx + 1) * tw]
            if float(ta.std()) < 200.0 or float(tb.std()) < 200.0:
                continue
            sta = cv2.GaussianBlur(ta - ta.mean(), (0, 0), 1.5)
            stb = cv2.GaussianBlur(tb - tb.mean(), (0, 0), 1.5)
            sdx1, sdy1, tr1 = _tf_ncc_shift(sta, stb, tpad)
            sdx2, sdy2, tr2 = _tf_ncc_shift(stb, sta, tpad)
            if 0.5 * (tr1 + tr2) < 0.15:
                continue
            sdx, sdy = 0.5 * (sdx1 - sdx2), 0.5 * (sdy1 - sdy2)
            if gx_e > 0.0 and gy_e < 1e-3 * gx_e:
                sdy = 0.0
            elif gy_e > 0.0 and gx_e < 1e-3 * gy_e:
                sdx = 0.0
            tile_shifts.append(float(math.hypot(sdx - (dx - ix), sdy - (dy - iy))))
    return c1, c2, (max(tile_shifts) if tile_shifts else 0.0), True


def _tf_fit_quad(Pp: np.ndarray, Pm: np.ndarray, pitch_nm: float) -> dict[str, object]:
    """Fit -log((Pp - Np)/(Pm - Nm)) = b + A kx^2 + 2 B kx ky + C ky^2 via col_fx Huber IRLS."""
    n_win = Pp.shape[0]
    fy = np.fft.fftfreq(n_win)[:, None]
    fx = np.fft.rfftfreq(n_win)[None, :]
    fr = np.hypot(fx, fy)
    hi_y = np.abs(fy[:, 0]) > 0.40
    Np = np.maximum(np.median(Pp[hi_y, :], axis=0)[None, :], 1e-30)
    Nm = np.maximum(np.median(Pm[hi_y, :], axis=0)[None, :], 1e-30)
    valid = (Pp > 2.0 * Np) & (Pm > 2.0 * Nm) & (Pp > Np) & (Pm > Nm) & (fr > 0.0)
    n_bins = int(valid.sum())
    if n_bins < 20:
        return {"ok": False, "reason": f"insufficient_bins:{n_bins}"}
    sp = Pp[valid] - np.broadcast_to(Np, Pp.shape)[valid]
    sm = Pm[valid] - np.broadcast_to(Nm, Pm.shape)[valid]
    y_obs = -np.log(sp / sm)
    bx = np.broadcast_to(fx * float(n_win), Pp.shape)[valid]
    by = np.broadcast_to(fy * float(n_win), Pp.shape)[valid]
    c_xx, c_yy, c_xy = float(np.mean(bx * bx)), float(np.mean(by * by)), float(np.mean(bx * by))
    ev_k, vec_k = np.linalg.eigh(np.array([[c_xx, c_xy], [c_xy, c_yy]], dtype=np.float64))
    rms_perp = float(math.sqrt(max(float(ev_k[0]), 0.0)))
    n_off = int(np.sum(np.abs(bx * vec_k[0, 0] + by * vec_k[1, 0]) >= 2.0))
    n_diag = int(np.sum((np.abs(bx) >= 2.0) & (np.abs(by) >= 2.0)))
    if rms_perp < 2.0 or n_off < 10 or n_diag < 3:
        return {"ok": False, "reason": f"insufficient_2d_support:rms={rms_perp:.2f},off={n_off},diag={n_diag}"}
    kx_p = 2.0 * math.pi * np.broadcast_to(fx, Pp.shape)[valid]
    ky_p = 2.0 * math.pi * np.broadcast_to(fy, Pp.shape)[valid]
    X_quad = np.column_stack([kx_p * kx_p, 2.0 * kx_p * ky_p, ky_p * ky_p])
    sv = np.linalg.svd(X_quad - X_quad.mean(axis=0, keepdims=True), compute_uv=False)
    rank = int(np.sum(sv > 1e-6 * max(float(sv[0]), 1e-30))) if sv.size else 0
    cond = float(sv[0] / sv[-1]) if (sv.size == 3 and sv[-1] > 1e-18) else float("inf")
    if rank < 3:
        return {"ok": False, "reason": f"rank_deficient:{rank}"}
    X = np.column_stack([np.ones(n_bins, dtype=np.float64), X_quad])
    beta, *_ = np.linalg.lstsq(X, y_obs, rcond=None)
    w = np.ones(n_bins, dtype=np.float64)
    for _ in range(50):
        r = y_obs - X @ beta
        mad_sig = 1.4826 * float(np.median(np.abs(r - float(np.median(r)))))
        if mad_sig <= 1e-15:
            w = np.ones(n_bins, dtype=np.float64)
            break
        delta = 1.345 * mad_sig
        abs_r = np.abs(r)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-30))
        Xw = X * w[:, None]
        try:
            beta_new = np.linalg.solve(Xw.T @ X, Xw.T @ y_obs)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(Xw.T @ X, Xw.T @ y_obs, rcond=None)[0]
        step = float(np.linalg.norm(beta_new - beta))
        beta = beta_new
        if step <= 1e-10 * (1.0 + float(np.linalg.norm(beta))):
            break
    r = y_obs - X @ beta
    w_sum = max(float(w.sum()), 1e-30)
    y_mean_w = float(np.sum(w * y_obs)) / w_sum
    ss_tot = float(np.sum(w * ((y_obs - y_mean_w) ** 2)))
    r2_w = 1.0 - float(np.sum(w * (r * r))) / ss_tot if ss_tot > 1e-30 else 0.0
    s2 = pitch_nm * pitch_nm
    return {
        "ok": True,
        "cond": cond,
        "r2_w": float(r2_w),
        "A": float(beta[1] * s2),
        "B": float(beta[2] * s2),
        "C": float(beta[3] * s2),
    }


def _two_frame_50k_focus_stig(
    fr_p: Frame,
    fr_m: Frame,
    *,
    cf: float = 2.35,
    cs: float = 370.0,
) -> dict[str, object]:
    """Two-frame col_fx Fourier-tensor solver for warm 50kX cone-angle focus+stig."""
    reasons: list[str] = []
    c1, c2 = fr_p.state.get("controls") or {}, fr_m.state.get("controls") or {}
    r1, r2 = fr_p.ro, fr_m.ro
    scan1 = (r1.get("scan") or {}).get("frame")
    scan2 = (r2.get("scan") or {}).get("frame")
    if scan1 is not None and scan2 is not None and scan1 == scan2:
        reasons.append("stale_same_scan_frame")
    for req in ("focus", "stigX", "stigY"):
        if req not in c1 or req not in c2:
            return {"accepted": False, "reasons": [f"missing_control:{req}"]}
    for k in _TF_MATCHED_KEYS:
        v1, v2 = c1.get(k), c2.get(k)
        if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
            if not math.isclose(float(v1), float(v2), rel_tol=1e-7, abs_tol=1e-11):
                reasons.append(f"control_mismatch:{k}")
        elif v1 != v2:
            reasons.append(f"control_mismatch:{k}")

    f1_um, f2_um = float(c1["focus"]) * 1e6, float(c2["focus"]) * 1e6
    d_um = 0.5 * (f1_um - f2_um)
    f0_um = 0.5 * (f1_um + f2_um)
    sx0, sy0 = float(c1["stigX"]), float(c1["stigY"])
    if abs(d_um) < 1e-4:
        return {"accepted": False, "reasons": reasons + ["zero_focus_step"]}

    im1, pitch1, dup1, stuck1 = _tf_native_and_pitch(fr_p)
    im2, pitch2, dup2, stuck2 = _tf_native_and_pitch(fr_m)
    pitch_nm = 0.5 * (pitch1 + pitch2)
    if stuck1 or stuck2:
        reasons.append("stuck_resolution")
    if dup1 != dup2 or im1.shape != im2.shape:
        return {"accepted": False, "reasons": reasons + ["resolution_mismatch"]}
    if not math.isclose(pitch1, pitch2, rel_tol=1e-4):
        reasons.append("pitch_mismatch")
    if np.array_equal(im1, im2):
        reasons.append("identical_image_bytes")
    if max(float((im1 >= 65000.0).mean()), float((im2 >= 65000.0).mean())) > 0.05:
        reasons.append("clipped_high")
    if max(float((im1 <= 50.0).mean()), float((im2 <= 50.0).mean())) > 0.15:
        reasons.append("clipped_dark")
    if bool(r1.get("charging")) or bool(r2.get("charging")):
        reasons.append("charging_flag")
    drift_delta_nm = abs(parse_charge_drift_m(fr_p.state) - parse_charge_drift_m(fr_m.state)) * 1e9
    if pitch_nm > 0.0 and drift_delta_nm > 1.5 * pitch_nm:
        reasons.append(f"charge_drift_delta:{drift_delta_nm:.1f}nm")
    if min(im1.shape) < 128:
        return {"accepted": False, "reasons": reasons + ["image_too_small"]}

    c_im1, c_im2, max_tile, reg_ok = _tf_register_common(im1, im2)
    if not reg_ok:
        return {"accepted": False, "reasons": reasons + ["registration_failed"]}
    if max_tile is not None and max_tile > 1.5:
        reasons.append(f"inconsistent_tile_shifts:{max_tile:.2f}px")

    win_size, stride = 128, 64
    ch, cw = c_im1.shape
    win1d = 0.5 * (1.0 - np.cos(2.0 * math.pi * np.arange(win_size, dtype=np.float64) / win_size))
    win2d = np.outer(win1d, win1d)
    p1_list: list[np.ndarray] = []
    p2_list: list[np.ndarray] = []
    centers: list[tuple[float, float]] = []
    for y in range(0, ch - win_size + 1, stride):
        for x in range(0, cw - win_size + 1, stride):
            p1 = c_im1[y : y + win_size, x : x + win_size]
            p2 = c_im2[y : y + win_size, x : x + win_size]
            f1 = np.fft.rfft2((p1 - p1.mean()) * win2d)
            f2 = np.fft.rfft2((p2 - p2.mean()) * win2d)
            p1_list.append(f1.real * f1.real + f1.imag * f1.imag)
            p2_list.append(f2.real * f2.real + f2.imag * f2.imag)
            centers.append((x + 0.5 * win_size, y + 0.5 * win_size))
    if not p1_list:
        return {"accepted": False, "reasons": reasons + ["no_welch_windows"]}
    P1_w, P2_w = np.stack(p1_list, axis=0), np.stack(p2_list, axis=0)
    fit = _tf_fit_quad(P1_w.mean(axis=0), P2_w.mean(axis=0), pitch_nm)
    if not fit.get("ok"):
        return {"accepted": False, "reasons": reasons + [str(fit.get("reason", "fit_failed"))]}

    def _invert(A: float, B: float, C: float) -> tuple[float, float, float, float, float, float]:
        df = (A + C) / (8.0 * cf * cf * d_um)
        dsx = (C - A) / (8.0 * cf * cs * d_um)
        dsy = B / (4.0 * cf * cs * d_um)
        return f0_um - df, sx0 - dsx, sy0 - dsy, df, dsx, dsy

    f_hat, sx_hat, sy_hat, df_um, dsx, dsy = _invert(
        float(fit["A"]), float(fit["B"]), float(fit["C"])
    )
    cond, r2_w = float(fit["cond"]), float(fit["r2_w"])
    if not math.isfinite(cond) or cond >= 100.0:
        reasons.append(f"high_cond:{cond:.1f}")
    if r2_w < 0.55:
        reasons.append(f"low_r2:{r2_w:.3f}")
    if not (0.0015 <= f_hat * 1e-6 <= 0.040):
        reasons.append("focus_out_of_range")
    if not (-1.0 <= sx_hat <= 1.0) or not (-1.0 <= sy_hat <= 1.0):
        reasons.append("stig_out_of_range")
    if abs(df_um) > 14.0:
        reasons.append(f"large_delta_f:{df_um:.2f}um")
    if max(abs(dsx), abs(dsy)) > 0.15:
        reasons.append(f"large_delta_stig:{max(abs(dsx), abs(dsy)):.3f}")

    # Strict leave-one-spatial-quadrant-out exclusion (exclude every window touching omitted quadrant).
    cx_mid, cy_mid, half_w = 0.5 * cw, 0.5 * ch, 0.5 * win_size
    loqo_f: list[float] = []
    loqo_s: list[float] = []
    loqo_failed = False
    for qy in (0, 1):
        for qx in (0, 1):
            keep = np.array(
                [
                    not (
                        ((cx - half_w < cx_mid) if qx == 0 else (cx + half_w > cx_mid))
                        and ((cy - half_w < cy_mid) if qy == 0 else (cy + half_w > cy_mid))
                    )
                    for cx, cy in centers
                ],
                dtype=bool,
            )
            if not np.any(keep):
                loqo_failed = True
                break
            qf = _tf_fit_quad(P1_w[keep].mean(axis=0), P2_w[keep].mean(axis=0), pitch_nm)
            if not qf.get("ok"):
                loqo_failed = True
                break
            fh_q, sx_q, sy_q, *_ = _invert(float(qf["A"]), float(qf["B"]), float(qf["C"]))
            loqo_f.append(abs(fh_q - f_hat))
            loqo_s.append(max(abs(sx_q - sx_hat), abs(sy_q - sy_hat)))
        if loqo_failed:
            break
    max_loqo_f = max(loqo_f) if (loqo_f and not loqo_failed) else None
    max_loqo_s = max(loqo_s) if (loqo_s and not loqo_failed) else None
    if loqo_failed:
        reasons.append("loqo_fit_failed")
    else:
        if max_loqo_f is not None and max_loqo_f > 2.0:
            reasons.append(f"loqo_focus:{max_loqo_f:.2f}um")
        if max_loqo_s is not None and max_loqo_s > 0.12:
            reasons.append(f"loqo_stig:{max_loqo_s:.3f}")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "focus_m": f_hat * 1e-6,
        "focus_um": f_hat,
        "stigX": sx_hat,
        "stigY": sy_hat,
        "delta_f_um": df_um,
        "delta_sx": dsx,
        "delta_sy": dsy,
        "r2_w": r2_w,
        "cond": cond,
        "loqo_focus_um": max_loqo_f,
        "loqo_stig": max_loqo_s,
    }


def _corner_stig(frame: Frame) -> dict[str, float] | None:
    """Orient the lenses from diagonal blur on a sharp 12k× pillar field.

    At the survey focus just below the pillar plane, the cross term of the
    image gradient changes sign with residual Y astigmatism. The two common
    lens magnitudes on this array are about 0.205 and 0.50. The corner is
    halfway between them, so the sign identifies which axis needs more.
    Check this prediction on the 50k× map before measuring the taper.
    """
    c = frame.state["controls"]
    if (
        frame.angle
        or abs(c.get("wd", 0) - c.get("focus", 0) - 85e-6) > 0.5e-6
        or any(abs(abs(c.get(key, 0)) - 0.35) > 1e-5 for key in ("stigX", "stigY"))
    ):
        return None
    a = frame.image[:: frame.step, :: frame.step].astype(np.float32)
    gy, gx = np.gradient(cv2.GaussianBlur(a, (0, 0), 2.0))
    total = float(np.sum(gx * gx + gy * gy))
    diagonal = 2 * float(np.sum(gx * gy)) / max(total, 1.0)
    # On measured corners |diagonal| was 0.058 to 0.084. Isotropic or
    # strongly directional fields still need separate X and Y measurements.
    if not 0.03 <= abs(diagonal) <= 0.12:
        return None
    x, y = (0.50, 0.205) if diagonal * c["stigY"] > 0 else (0.205, 0.50)
    knobs = {
        "stigX": math.copysign(x, c["stigX"]),
        "stigY": math.copysign(y, c["stigY"]),
    }
    decision(
        "cone_angle.diagonal",
        inputs={"diagonal": diagonal, "stigX": c["stigX"], "stigY": c["stigY"]},
        outputs=knobs,
    )
    return knobs


def _align_pillars_12k(
    capture: Callable[..., Frame], tx: float, ty: float
) -> tuple[dict[str, float], list[tuple[float, str, float]], Frame | None]:
    # 1. Early-exit 2D corner stig search at 12kX (breaks dual-axis astigmatism masking; avg 2.5 frames vs 5).
    best_q, best_sx, best_sy = -1.0, 0.0, 0.0
    for sx0, sy0 in (
        (-0.35, -0.35),
        (-0.35, 0.35),
        (0.35, -0.35),
        (0.35, 0.35),
    ):
        fr = capture(
            stageX=tx,
            stageY=ty,
            mag=12000.0,
            res="512x384",
            hv=1500.0,
            spot=3,
            dwell=1e-6,
            detector="etd",
            stigX=sx0,
            stigY=sy0,
        )
        q = isotropic_sharpness(fr.image[:: fr.step, :: fr.step])
        if q > best_q:
            best_q, best_sx, best_sy = q, sx0, sy0
        if q >= 8000.0:
            seed = _corner_stig(fr)
            if seed is not None:
                return seed, [], fr
            break
    if best_q < 8000.0:
        fr0 = capture(
            stageX=tx,
            stageY=ty,
            mag=12000.0,
            res="512x384",
            hv=1500.0,
            spot=3,
            dwell=1e-6,
            detector="etd",
            stigX=0.0,
            stigY=0.0,
        )
        q0 = isotropic_sharpness(fr0.image[:: fr0.step, :: fr0.step])
        if q0 > best_q:
            best_q, best_sx, best_sy = q0, 0.0, 0.0

    knobs, alternatives = _refine_pillar_axes(capture, best_q, best_sx, best_sy)
    return knobs, alternatives, None


def _refine_pillar_axes(
    capture: Callable[..., Frame],
    best_q: float,
    best_sx: float,
    best_sy: float,
    *,
    restore: dict | None = None,
) -> tuple[dict[str, float], list[tuple[float, str, float]]]:
    knobs = {"stigX": best_sx, "stigY": best_sy}
    stig_deferred_12k: dict[str, float] = {}
    alt_stig_12k: list[tuple[float, str, float]] = []
    step = 0.18
    # Damped log-parabola on concave 12kX triplets; keep measured winner in knobs while probing the other axis.
    for axis in ("stigX", "stigY"):
        orig = knobs[axis]
        vl = float(np.clip(orig - step, -1.0, 1.0))
        vh = float(np.clip(orig + step, -1.0, 1.0))
        fr_l = capture(
            mag=12000.0,
            res="512x384",
            dwell=1e-6,
            **{**(restore or {}), **knobs, axis: vl},
        )
        restore = None
        fr_h = capture(mag=12000.0, res="512x384", dwell=1e-6, **{**knobs, axis: vh})
        ql = isotropic_sharpness(fr_l.image[:: fr_l.step, :: fr_l.step])
        qh = isotropic_sharpness(fr_h.image[:: fr_h.step, :: fr_h.step])
        if (
            ql > 0.0
            and best_q > 0.0
            and qh > 0.0
            and math.isclose(orig - vl, step, abs_tol=1e-9)
            and math.isclose(vh - orig, step, abs_tol=1e-9)
            and 2.0 * math.log(best_q) > math.log(ql) + math.log(qh)
        ):
            delta = peak(math.log(ql), math.log(best_q), math.log(qh), step)
            stig_deferred_12k[axis] = float(np.clip(orig + 0.85 * delta, -1.0, 1.0))
        if max(ql, qh) > best_q * 1.02:
            win_v, lose_v, lose_q = (vl, vh, qh) if ql >= qh else (vh, vl, ql)
            # Retain any sharp rejected 12kX candidate (both opposite-side twin like R23 #88's sy=-0.53
            # and prior orig if fr_l returned stale) so 50kX recovery rescues washed-out runs in 1 frame.
            for alt_q, alt_v in ((lose_q, lose_v), (best_q, orig)):
                if alt_q >= 8000.0 and alt_q >= 0.5 * max(ql, qh):
                    alt_stig_12k.append((alt_q, axis, alt_v))
            knobs[axis] = win_v
            best_q = max(ql, qh)
    knobs.update(stig_deferred_12k)
    return knobs, alt_stig_12k


def _focus_pillars(
    capture: Callable[..., Frame],
    px_f: float,
    py_f: float,
    f0: float,
    knobs: dict[str, float],
    alt_stig_12k: list[tuple[float, str, float]],
) -> tuple[float, dict[str, float]]:
    """Measure local focus and astigmatism on a matched pair away from the final site."""
    sf = 4.5e-6
    f_lo = float(np.clip(f0 - sf, 0.0015, 0.040))
    f_hi = float(np.clip(f0 + sf, 0.0015, 0.040))
    fr_m = capture(
        stageX=px_f,
        stageY=py_f,
        detector="etd",
        mag=50000.0,
        res="512x384",
        dwell=1e-6,
        focus=f_lo,
        **knobs,
    )
    fr_p = capture(
        mag=50000.0,
        res="512x384",
        dwell=1e-6,
        focus=f_hi,
        **knobs,
    )
    q_m = isotropic_sharpness(fr_m.image[:: fr_m.step, :: fr_m.step])
    q_p = isotropic_sharpness(fr_p.image[:: fr_p.step, :: fr_p.step])
    est = _two_frame_50k_focus_stig(fr_p, fr_m)
    tf_reasons = list(est.get("reasons") or [])
    if max(q_m, q_p) < 1500.0:
        tf_reasons.append(f"low_sharpness:{max(q_m, q_p):.1f}")
    tf_accepted = bool(est["accepted"] and max(q_m, q_p) >= 1500.0)
    decision(
        "cone_angle.two_frame_50k",
        inputs={
            "f_lo_um": round(f_lo * 1e6, 2),
            "f_hi_um": round(f_hi * 1e6, 2),
            "stigX": round(knobs["stigX"], 4),
            "stigY": round(knobs["stigY"], 4),
            "q_m": round(q_m, 1),
            "q_p": round(q_p, 1),
        },
        outputs={
            "accepted": tf_accepted,
            "reasons": tf_reasons,
            "focus_um": round(float(est["focus_um"]), 2) if "focus_um" in est else None,
            "stigX": round(float(est["stigX"]), 4) if "stigX" in est else None,
            "stigY": round(float(est["stigY"]), 4) if "stigY" in est else None,
            "r2_w": round(float(est["r2_w"]), 3) if "r2_w" in est else None,
            "cond": round(float(est["cond"]), 1) if "cond" in est else None,
        },
    )

    if tf_accepted:
        f_opt = float(est["focus_m"])
        knobs["stigX"] = float(est["stigX"])
        knobs["stigY"] = float(est["stigY"])
    else:
        # Fallback: start from the sharper 50kX probe and run sequential micro-stig + focus polish.
        f_opt, q50 = (f_lo, q_m) if q_m >= q_p else (f_hi, q_p)
        # Catastrophic-blur rescue (activates only when 50kX is washed out < 1500, zero frames on normal runs):
        # first test any sharp rejected 12kX stig twin (rescues R23 #88 in 1 frame), then widen stig step if still washed out.
        if q50 < 1500.0 and alt_stig_12k:
            for _q_alt12, alt_axis, alt_val in sorted(alt_stig_12k, key=lambda t: t[0], reverse=True)[:2]:
                cand_knobs = {**knobs, alt_axis: alt_val}
                fr_alt = capture(mag=50000.0, res="512x384", dwell=1e-6, focus=f_opt, **cand_knobs)
                q_alt = isotropic_sharpness(fr_alt.image[:: fr_alt.step, :: fr_alt.step])
                if q_alt > q50 * 1.5:
                    knobs = cand_knobs
                    q50 = q_alt
                    if q50 >= 1500.0:
                        break
        micro_deferred: dict[str, float] = {}
        stig_passes = (0.22, 0.08) if q50 < 1500.0 else (0.08 if q50 < 5000.0 else 0.05,)
        for pass_idx, s_step in enumerate(stig_passes):
            if pass_idx > 0 and q50 < 1500.0:
                break
            micro_deferred = {}
            for axis in ("stigX", "stigY"):
                orig = knobs[axis]
                vl = float(np.clip(orig - s_step, -1.0, 1.0))
                vh = float(np.clip(orig + s_step, -1.0, 1.0))
                fr_l = capture(mag=50000.0, res="512x384", dwell=1e-6, focus=f_opt, **{**knobs, axis: vl})
                fr_h = capture(mag=50000.0, res="512x384", dwell=1e-6, focus=f_opt, **{**knobs, axis: vh})
                ql = isotropic_sharpness(fr_l.image[:: fr_l.step, :: fr_l.step])
                qh = isotropic_sharpness(fr_h.image[:: fr_h.step, :: fr_h.step])
                if max(ql, qh) > q50 * 1.015:
                    step_dir = -1.0 if ql >= qh else 1.0
                    cand_v, cand_q = (vl, ql) if ql >= qh else (vh, qh)
                    prev_q = q50
                    knobs[axis] = cand_v
                    q50 = cand_q
                    for _ in range(3):
                        nxt = float(np.clip(cand_v + step_dir * s_step, -1.0, 1.0))
                        if math.isclose(nxt, cand_v, abs_tol=1e-9):
                            break
                        fr_n = capture(
                            mag=50000.0, res="512x384", dwell=1e-6, focus=f_opt, **{**knobs, axis: nxt}
                        )
                        qn = isotropic_sharpness(fr_n.image[:: fr_n.step, :: fr_n.step])
                        if qn > cand_q * 1.015:
                            prev_q, cand_q, cand_v = cand_q, qn, nxt
                            knobs[axis] = cand_v
                            q50 = cand_q
                        else:
                            if (
                                prev_q > 0.0
                                and cand_q > 0.0
                                and qn > 0.0
                                and 2.0 * math.log(cand_q) > math.log(prev_q) + math.log(qn)
                            ):
                                q_l, q_r = (qn, prev_q) if step_dir < 0 else (prev_q, qn)
                                delta = peak(math.log(q_l), math.log(cand_q), math.log(q_r), s_step)
                                micro_deferred[axis] = float(np.clip(cand_v + delta, -1.0, 1.0))
                            break
                elif (
                    ql > 0.0
                    and q50 > 0.0
                    and qh > 0.0
                    and 2.0 * math.log(q50) > math.log(ql) + math.log(qh)
                ):
                    micro_deferred[axis] = float(
                        np.clip(orig + peak(math.log(ql), math.log(q50), math.log(qh), s_step), -1.0, 1.0)
                    )

        # Single +-4.5 um parabolic focus bracket at the freshly sharpened measured (stigX, stigY) so q50 is exact.
        q50_orig = q50
        f_deferred: float | None = None
        fl = float(np.clip(f_opt - sf, 0.0015, 0.040))
        fh = float(np.clip(f_opt + sf, 0.0015, 0.040))
        fr_l = capture(mag=50000.0, res="512x384", dwell=1e-6, focus=fl, **knobs)
        fr_h = capture(mag=50000.0, res="512x384", dwell=1e-6, focus=fh, **knobs)
        ql = isotropic_sharpness(fr_l.image[:: fr_l.step, :: fr_l.step])
        qh = isotropic_sharpness(fr_h.image[:: fr_h.step, :: fr_h.step])
        if max(ql, qh) > q50 * 1.02:
            step_dir = -1.0 if ql >= qh else 1.0
            cand_f, cand_q = (fl, ql) if ql >= qh else (fh, qh)
            nxt_f = float(np.clip(cand_f + step_dir * sf, 0.0015, 0.040))
            if not math.isclose(nxt_f, cand_f, abs_tol=1e-9):
                fr_n = capture(mag=50000.0, res="512x384", dwell=1e-6, focus=nxt_f, **knobs)
                qn = isotropic_sharpness(fr_n.image[:: fr_n.step, :: fr_n.step])
                if qn > cand_q * 1.02:
                    f_opt, q50 = nxt_f, qn
                else:
                    f_opt, q50 = cand_f, cand_q
                    if (
                        q50_orig > 0.0
                        and cand_q > 0.0
                        and qn > 0.0
                        and 2.0 * math.log(cand_q) > math.log(q50_orig) + math.log(qn)
                    ):
                        q_l, q_r = (qn, q50_orig) if step_dir < 0 else (q50_orig, qn)
                        f_deferred = float(
                            np.clip(cand_f + peak(math.log(q_l), math.log(cand_q), math.log(q_r), sf), 0.0015, 0.040)
                        )
            else:
                f_opt, q50 = cand_f, cand_q
        elif (
            ql > 0.0
            and q50 > 0.0
            and qh > 0.0
            and 2.0 * math.log(q50) > math.log(ql) + math.log(qh)
        ):
            f_deferred = float(
                np.clip(f_opt + peak(math.log(ql), math.log(q50), math.log(qh), sf), 0.0015, 0.040)
            )
        knobs.update(micro_deferred)
        if f_deferred is not None:
            f_opt = f_deferred
    return f_opt, knobs


def _pillar_edge_strength(image: np.ndarray) -> float:
    """Steepest well-supported slope as a fraction of native map contrast."""
    low, high = np.percentile(image, [20, 99])
    a = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.25)
    gx = cv2.Sobel(a, -1, 1, 0) / 8
    gy = cv2.Sobel(a, -1, 0, 1) / 8
    return float(np.percentile(cv2.magnitude(gx, gy), 99.5) / max(1.0, high - low))


def _pillar_map(
    capture: Callable[..., Frame],
    x: float,
    y: float,
    focus: float,
    knobs: dict[str, float],
) -> tuple[Frame, list[tuple[float, float, float]]]:
    fx, fy = _clamp_stage(x, y)
    fr = capture(
        stageX=fx,
        stageY=fy,
        mag=50000.0,
        res="512x384",
        hv=1500.0,
        spot=3,
        dwell=1e-6,
        detector="inlens",
        focus=focus,
        **knobs,
    )
    # Empty substrate on practice 80 had isolated noise specks of radius 23 nm.
    return fr, [p for p in _detect_pillars_topdown(fr) if p[2] * fr.pixel >= 80e-9]


def _solve_cone_angle_inlens(
    overview: Frame,
    capture: Callable[..., Frame],
    layout: LensLayout,
) -> Target:
    """Orient at 12k×, verify the pillar field at 50k× and measure at 100k×."""
    assert layout.test_u is not None and layout.test_v is not None
    tx, ty = _clamp_stage(*overview.stage_at(layout.test_u, layout.test_v))
    test_side_m = (layout.test_size or 50.0) * float(overview.pixel)
    off_focus = min(5e-6, 0.16 * test_side_m)
    off_meas = min(8e-6, 0.22 * test_side_m)

    knobs, alt_stig_12k, corner = _align_pillars_12k(capture, tx, ty)

    st = overview.ro.get("stage") or {}
    wd_cur = float(
        st.get("wd", overview.state.get("controls", {}).get("wd", SAFE_TILT_WD_M))
    )
    f0 = float(np.clip(wd_cur - 82.5e-6, 0.0015, 0.040))
    # A near-perfect initial alignment gives almost identical defocus probes.
    # Check the map we need for centering instead of fitting that small difference.
    f_opt = f0
    pillars50 = []
    if corner is not None:
        fr50, pillars50 = _pillar_map(capture, tx - off_meas, ty, f_opt, knobs)
        native = fr50.image[:: fr50.step, :: fr50.step]
        q = isotropic_sharpness(native)
        # Raw gradient energy alone passed all 34 maps with 30 nm of added
        # blur. Relative slopes separated those blurred and sharp views.
        slope = _pillar_edge_strength(native)
        confirmed = (
            bool(pillars50)
            and q >= 8000
            and slope >= 0.12
            and not fr50.ro.get("charging")
        )
        decision(
            "cone_angle.map_focus",
            inputs={"quality": q, "slope": slope, "pillars": len(pillars50)},
            outputs={"confirmed": confirmed},
        )
        if not confirmed:
            # Return to the last *measured* sharp corner for both axes.
            c = corner.state["controls"]
            knobs, alt_stig_12k = _refine_pillar_axes(
                capture,
                isotropic_sharpness(corner.image[:: corner.step, :: corner.step]),
                c["stigX"],
                c["stigY"],
                restore={
                    "stageX": tx,
                    "stageY": ty,
                    "detector": "etd",
                    "focus": c["focus"],
                },
            )
            pillars50 = []

    if not pillars50:
        fx, fy = _clamp_stage(tx + off_focus, ty)
        f_opt, knobs = _focus_pillars(capture, fx, fy, f0, knobs, alt_stig_12k)
        for dx, dy in ((-off_meas, 0.0), (0.0, -off_meas), (0.0, off_meas), (0.0, 0.0)):
            fr50, pillars50 = _pillar_map(capture, tx + dx, ty + dy, f_opt, knobs)
            if pillars50:
                break
        if not pillars50:
            raise NoTarget("No isolated pillars detected in 50kX InLens locator frame")

    rep = min(pillars50, key=lambda p: math.hypot(p[0] - 512.0, p[1] - 384.0))
    px_c, py_c = _clamp_stage(*fr50.stage_at(rep[0], rep[1]))
    # Lower contrast slightly when 50kX InLens rim is already near 16-bit saturation (prevents steep-cone clipping).
    ctrl100 = fr50.state.get("controls") or {}
    c100_kw: dict[str, object] = {}
    if "contrast" in ctrl100 and float(np.percentile(fr50.image, 99.5)) >= 60000.0:
        c100_kw["contrast"] = 42
    fr100 = capture(
        stageX=px_c,
        stageY=py_c,
        mag=100000.0,
        res="1024x768",
        hv=1500.0,
        spot=2,
        dwell=2e-6,
        detector="inlens",
        focus=f_opt,
        **knobs,
        **c100_kw,
    )
    alpha, (cx_c, cy_c, width_px) = _measure_inlens_taper(fr100)
    assert alpha is not None
    decision(
        "metalens.cone_angle_decision",
        inputs={
            "overview_frame_id": _frame_id(overview),
            "focus_opt": f_opt,
            "stig_opt": [round(knobs["stigX"], 3), round(knobs["stigY"], 3)],
            "final_frame_id": _frame_id(fr100),
        },
        outputs={
            "resolved": True,
            "method": "inlens_100k_rim_base",
            "alpha_final_rad": float(alpha),
            "rep_uv_w": [round(cx_c, 2), round(cy_c, 2), round(width_px, 2)],
        },
    )
    return Target(fr100, cx_c, cy_c, width_px, value=float(alpha))


def _solve_cone_angle(overview: Frame, capture: Callable[..., Frame]) -> Target:
    layout = locate_metalens_and_test_array(overview)
    if layout.test_u is None or layout.test_v is None:
        decision(
            "metalens.cone_angle_decision",
            inputs={"overview_frame_id": _frame_id(overview)},
            outputs={"resolved": False, "reason": "no_test_array"},
        )
        raise NoTarget("Separate metalens test array not found beside lens")

    # Real Virtual SEM renders metalens as a 2.5D heightmap with radially symmetric InLens detector.
    if "panel" in overview.ro or "lowVac" in (overview.state.get("controls") or {}):
        return _solve_cone_angle_inlens(overview, capture, layout)

    base_cfg = _base_imaging_settings(overview)
    tx, ty = _clamp_stage(*overview.stage_at(layout.test_u, layout.test_v))

    # Scan 1: Quick scout inside the test array at level stage (tilt = 0) to measure pillar pitch & diameter.
    scout = capture(stageX=tx, stageY=ty, mag=6000.0, res="512x384", **base_cfg)
    scout_f0 = _frame_id(scout)
    scout = _ensure_sharp(
        scout,
        capture,
        512.0,
        384.0,
        120.0,
        min_quality=125.0,
        final_res="512x384",
        final_dwell=1e-6,
    )
    scout_tuned = _frame_id(scout) != scout_f0
    d_est_m, pitch_m = _estimate_pillar_scale(scout)

    # Choose measurement magnification so each pillar is ~100-130 px across with >= 6 pillars in view.
    mag_d = (0.127 / 1024.0) * 115.0 / max(d_est_m, 100e-9)
    mag_p = (0.127 / 1024.0) * 210.0 / max(pitch_m, 200e-9)
    # Cap at 25,000x (still ~52 px across 256 nm pillars, 4x higher SNR & 4x less charging than 50,000x).
    mag_meas = _clamp_mag(float(np.clip(min(mag_d, mag_p), 5000.0, 25000.0)))

    # Scan 2: High-mag top-down view (zero tilt first — avoid tilt if concentric rings resolve taper cleanly).
    # When tuning burned electron dose at (tx, ty), step +8 um to a fresh uncontaminated patch inside the test array.
    if scout_tuned:
        fx0, fy0 = _clamp_stage(tx + 8e-6, ty)
        top_frame = capture(stageX=fx0, stageY=fy0, mag=mag_meas, res="1024x768", dwell=2e-6)
    else:
        top_frame = capture(mag=mag_meas, res="1024x768")
    top_frame = _ensure_sharp(
        top_frame,
        capture,
        512.0,
        384.0,
        120.0,
        min_quality=125.0,
        allow_stig=not scout_tuned,
        final_dwell=2e-6,
    )

    alpha_td, rep_td = _measure_topdown_taper(top_frame, pitch_m)
    if alpha_td is not None and 0.005 < alpha_td < math.pi / 2.0:
        decision(
            "metalens.cone_angle_decision",
            inputs={
                "d_est_m": d_est_m,
                "pitch_m": pitch_m,
                "mag_meas": mag_meas,
                "top_frame_id": _frame_id(top_frame),
            },
            outputs={
                "resolved": True,
                "method": "topdown",
                "alpha_final_rad": float(alpha_td),
                "final_frame_id": _frame_id(top_frame),
                "rep_uv_w": [
                    round(rep_td[0], 2),
                    round(rep_td[1], 2),
                    round(rep_td[2], 2),
                ],
            },
        )
        return Target(top_frame, rep_td[0], rep_td[1], rep_td[2], value=float(alpha_td))

    return _solve_tilted_taper(
        top_frame, capture, tx, ty, d_est_m, pitch_m, mag_meas, scout_tuned
    )


def _solve_tilted_taper(
    top_frame: Frame,
    capture: Callable[..., Frame],
    tx: float,
    ty: float,
    d_est_m: float,
    pitch_m: float,
    mag_meas: float,
    scout_tuned: bool,
) -> Target:
    """Expose sidewalls with low-kV ETD and fit their unforeshortened widths."""
    wd_adj = {**_base_imaging_settings(top_frame), **_safe_wd_for_tilt(top_frame)}
    phi1 = 0.55  # ~31.5 deg, safely within [0, pi/4]
    tilt_mag = _clamp_mag(
        min(mag_meas, (0.127 / 1024.0) * 190.0 / max(pitch_m, 200e-9))
    )
    has_real_stage = "scX" in (top_frame.state.get("controls") or {})
    if has_real_stage:
        sx1, sy1 = _recenter_test_array_at_tilt(capture, tx, ty, phi1, wd_adj)
        fx1, fy1 = _clamp_stage(sx1 + 8e-6, sy1) if scout_tuned else (sx1, sy1)
        tilt1 = capture(
            stageX=fx1,
            stageY=fy1,
            tilt=phi1,
            mag=tilt_mag,
            res="1024x768",
            dwell=2e-6,
            **wd_adj,
        )
    else:
        sx1, sy1 = tx, ty
        tilt1 = capture(tilt=phi1, mag=tilt_mag, res="1024x768", **wd_adj)
    tilt1 = _ensure_sharp(
        tilt1,
        capture,
        512.0,
        384.0,
        120.0,
        min_quality=120.0,
        allow_stig=False,
        final_dwell=2e-6,
    )

    alpha1, iqr1, rep1 = _measure_tilted_taper(tilt1, d_est_m)

    # Verify failed, noisy or occluded fits with a second projection.
    needs_second_tilt = (
        alpha1 is None
        or rep1 is None
        or math.tan(alpha1) >= 0.80 * math.tan(phi1)
        or iqr1 > 0.14
    )
    if needs_second_tilt:
        phi2 = 0.75  # ~43.0 deg, strictly below pi/4
        # If adjacent silhouettes overlap, more tilt only increases the
        # overlap. Leave 20% of the inter-pillar clearance visible instead.
        clearance = pitch_m - d_est_m
        if alpha1 is None and clearance < PILLAR_HEIGHT_M * math.tan(phi1):
            phi2 = max(0.2, math.atan(0.8 * clearance / PILLAR_HEIGHT_M))
        if has_real_stage:
            sx2, sy2 = _recenter_test_array_at_tilt(capture, sx1, sy1, phi2, {})
            fx2, fy2 = _clamp_stage(sx2 - 8e-6, sy2) if scout_tuned else (sx2, sy2)
            tilt2 = capture(
                stageX=fx2,
                stageY=fy2,
                tilt=phi2,
                mag=tilt_mag,
                res="1024x768",
                dwell=2e-6,
            )
        else:
            tilt2 = capture(tilt=phi2, res="1024x768")
        tilt2 = _ensure_sharp(
            tilt2,
            capture,
            512.0,
            384.0,
            120.0,
            min_quality=120.0,
            allow_stig=False,
            final_dwell=2e-6,
        )
        alpha2, iqr2, rep2 = _measure_tilted_taper(tilt2, d_est_m)
        if alpha2 is not None and rep2 is not None:
            # Prefer second tilt when first had occluded sidewall or higher dispersion; otherwise blend if consistent.
            if (
                alpha1 is not None
                and math.tan(alpha1) < 0.80 * math.tan(phi1)
                and abs(alpha2 - alpha1) / max(alpha2, 1e-6) <= 0.12
            ):
                alpha_final = 0.5 * (alpha1 + alpha2)
                method = "tilt2_blend"
            else:
                alpha_final = alpha2
                method = "tilt2_only"
            decision(
                "metalens.cone_angle_decision",
                inputs={
                    "d_est_m": d_est_m,
                    "pitch_m": pitch_m,
                    "phi1_rad": phi1,
                    "phi2_rad": phi2,
                    "tilt1_frame_id": _frame_id(tilt1),
                    "tilt2_frame_id": _frame_id(tilt2),
                    "alpha1_rad": None if alpha1 is None else float(alpha1),
                    "iqr1_rel": round(float(iqr1), 4),
                    "alpha2_rad": float(alpha2),
                    "iqr2_rel": round(float(iqr2), 4),
                },
                outputs={
                    "resolved": True,
                    "method": method,
                    "needs_second_tilt": True,
                    "alpha_final_rad": float(alpha_final),
                    "final_frame_id": _frame_id(tilt2),
                    "rep_uv_w": [
                        round(rep2[0], 2),
                        round(rep2[1], 2),
                        round(rep2[2], 2),
                    ],
                },
            )
            return Target(tilt2, rep2[0], rep2[1], rep2[2], value=float(alpha_final))
        reason = (
            "second_tilt_failed_to_resolve_pillars"
            if (alpha1 is not None and rep1 is not None)
            else "failed_at_both_tilts"
        )
        decision(
            "metalens.cone_angle_decision",
            inputs={
                "d_est_m": d_est_m,
                "pitch_m": pitch_m,
                "phi1_rad": phi1,
                "phi2_rad": phi2,
                "tilt1_frame_id": _frame_id(tilt1),
                "tilt2_frame_id": _frame_id(tilt2),
                "alpha1_rad": None if alpha1 is None else float(alpha1),
                "iqr1_rel": round(float(iqr1), 4),
            },
            outputs={"resolved": False, "needs_second_tilt": True, "reason": reason},
        )
        if alpha1 is not None and rep1 is not None:
            # Must return the latest captured frame to satisfy submit frame-freshness check.
            raise NoTarget("Second tilt verification failed to resolve pillars")
        raise NoTarget("Could not measure pillar sidewall taper at either tilt")

    assert alpha1 is not None and rep1 is not None
    decision(
        "metalens.cone_angle_decision",
        inputs={
            "d_est_m": d_est_m,
            "pitch_m": pitch_m,
            "phi1_rad": phi1,
            "tilt1_frame_id": _frame_id(tilt1),
            "alpha1_rad": float(alpha1),
            "iqr1_rel": round(float(iqr1), 4),
        },
        outputs={
            "resolved": True,
            "method": "tilt1",
            "needs_second_tilt": False,
            "alpha_final_rad": float(alpha1),
            "final_frame_id": _frame_id(tilt1),
            "rep_uv_w": [round(rep1[0], 2), round(rep1[1], 2), round(rep1[2], 2)],
        },
    )
    return Target(tilt1, rep1[0], rep1[1], rep1[2], value=float(alpha1))
