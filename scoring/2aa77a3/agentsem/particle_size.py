"""Diameter measurement for a centred particle via vectorized subpixel rim deconvolution."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .model import Target


def _huber_circle(
    xs: np.ndarray, ys: np.ndarray, cx0: float, cy0: float, r0: float
) -> tuple[float, float, float] | None:
    if len(xs) < 12:
        return None
    w = np.ones(len(xs), dtype=np.float64)
    cx, cy, r = cx0, cy0, r0
    A = np.column_stack([2.0 * xs, 2.0 * ys, np.ones(len(xs))])
    b = xs * xs + ys * ys
    for _ in range(4):
        sol, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
        d = np.hypot(xs - cx, ys - cy)
        r = float(np.average(d, weights=w))
        res = np.abs(d - r)
        scale = max(1.4826 * float(np.median(res)), 0.25)
        w = 1.0 / np.maximum(1.0, res / (1.5 * scale))
    return cx, cy, r


def _fit_particle_rim(
    target: Target,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit a 144-ray subpixel outer-gradient Huber circle to a full-res particle frame."""
    f = target.frame
    r_est = float(target.width) / 2.0
    if r_est < 10.0 or f.step != 1:
        return None

    img = f.image.astype(np.float64)
    img = img - np.median(img, axis=1, keepdims=True)
    h, w = img.shape
    u0, v0 = float(target.u), float(target.v)

    dr = 0.25
    r_lo = max(4.0, 0.45 * r_est)
    r_hi = min(min(u0, w - 2.0 - u0, v0, h - 2.0 - v0) - 2.0, 1.45 * r_est)
    if r_hi <= r_lo + 4.0:
        return None
    rs = np.arange(r_lo, r_hi, dr)
    thetas = np.linspace(0.0, 2.0 * math.pi, 144, endpoint=False)
    ct = np.cos(thetas)[:, None]
    st = np.sin(thetas)[:, None]
    r_idx = np.arange(len(rs))[None, :]

    cx, cy = u0, v0
    xs = np.empty(0, dtype=np.float64)
    ys = np.empty(0, dtype=np.float64)
    r_fit = r_est
    valid = np.zeros(len(thetas), dtype=bool)
    pk_v = np.zeros(len(thetas), dtype=np.float64)
    i_core = np.zeros(len(thetas), dtype=np.float64)
    i_bg = np.zeros(len(thetas), dtype=np.float64)
    sig_est = np.zeros(len(thetas), dtype=np.float64)

    for _ in range(3):
        rays = map_coordinates(
            img, [cy + rs[None, :] * st, cx + rs[None, :] * ct], order=1, mode="nearest"
        )
        rays_s = gaussian_filter1d(rays, sigma=0.75 / dr, axis=1, mode="nearest")
        bg_m = rs >= 1.25 * r_est
        i_bg = np.median(rays_s[:, bg_m], axis=1) if bg_m.any() else np.percentile(rays_s, 10, axis=1)
        core_m = rs <= 0.65 * r_est
        i_core = np.median(rays_s[:, core_m], axis=1) if core_m.any() else np.median(rays_s, axis=1)
        k_pk = np.argmax(rays_s, axis=1)
        pk_v = rays_s[np.arange(len(thetas)), k_pk]
        grad = np.gradient(rays_s, dr, axis=1)
        grad_out = np.where(r_idx >= k_pk[:, None], grad, 0.0)
        k_dr = np.argmin(grad_out, axis=1)

        r_drop = np.empty(len(thetas), dtype=np.float64)
        sig_est = np.empty(len(thetas), dtype=np.float64)
        valid = np.zeros(len(thetas), dtype=bool)
        for i in range(len(thetas)):
            kd = int(k_dr[i])
            if 1 <= kd < len(rs) - 1 and pk_v[i] > i_bg[i] + 150.0 and -grad_out[i, kd] > 10.0:
                gl, gm, gr = grad_out[i, kd - 1], grad_out[i, kd], grad_out[i, kd + 1]
                den = gl + gr - 2.0 * gm
                off = float(np.clip(0.5 * (gl - gr) / den, -0.5, 0.5)) if den > 1e-9 else 0.0
                r_drop[i] = rs[kd] + off * dr
                sig_est[i] = (pk_v[i] - i_bg[i]) / (math.sqrt(2.0 * math.pi) * max(-gm, 1.0))
                valid[i] = True
        if int(valid.sum()) < 24:
            return None
        xs = cx + r_drop[valid] * np.cos(thetas[valid])
        ys = cy + r_drop[valid] * np.sin(thetas[valid])
        fc = _huber_circle(xs, ys, cx, cy, r_fit)
        if fc is None:
            return None
        cx, cy, r_fit = fc
        if math.hypot(cx - u0, cy - v0) > 0.35 * r_est:
            return None
    return cx, cy, r_fit, xs, ys, valid, pk_v, i_core, i_bg, sig_est


def refine_center(target: Target) -> Target:
    """Subpixel Huber circle center refinement removing binary minEnclosingCircle bias."""
    fit = _fit_particle_rim(target)
    if fit is None:
        return target
    cx, cy, _r_fit, *_ = fit
    if math.hypot(cx - float(target.u), cy - float(target.v)) > 0.20 * float(target.width):
        return target
    return Target(
        target.frame,
        float(cx),
        float(cy),
        float(target.width),
        target.value,
        target.pre_tuned,
    )


def measure(target: Target) -> float:
    """Measure physical particle diameter [m], removing outer ETD edge-bloom bias."""
    f = target.frame
    fit = _fit_particle_rim(target)
    if fit is None:
        return float(target.width * f.pixel)
    cx, cy, r_fit, xs, ys, valid, pk_v, i_core, i_bg, sig_est = fit

    # Use ellipse mean diameter on trimmed inliers so mild astigmatism stays unbiased.
    d_c = np.hypot(xs - cx, ys - cy)
    mad_d = max(1.4826 * float(np.median(np.abs(d_c - r_fit))), 0.4)
    in_m = np.abs(d_c - r_fit) <= 2.5 * mad_d
    pts_in = np.column_stack([xs[in_m], ys[in_m]])
    if len(pts_in) >= 12:
        (_, _), (ma, MA), _ = cv2.fitEllipse(pts_in.astype(np.float32))
        d_drop_px = 0.5 * (float(ma) + float(MA))
    else:
        d_drop_px = 2.0 * r_fit

    rim_prom = float(
        np.median((pk_v[valid] - i_core[valid]) / np.maximum(pk_v[valid] - i_bg[valid], 1.0))
    )
    sig_med = float(np.median(sig_est[valid][in_m])) if in_m.any() else float(np.median(sig_est[valid]))
    det = str((f.state.get("controls") or {}).get("detector") or f.ro.get("detector") or "etd").lower()
    # On ETD grazing-limb spheres (rim_prom > 0.18), deconvolve outer escape-bloom shift proportional to
    # local Gaussian edge sigma (calibrated on live ETD brackets; overhead LVD/InLens have near-zero shift).
    if det == "etd" and rim_prom > 0.18:
        d_phys_px = d_drop_px - 1.40 * sig_med
    else:
        d_phys_px = d_drop_px
    if not (0.5 * target.width <= d_phys_px <= 1.25 * target.width):
        return float(target.width * f.pixel)
    return float(d_phys_px * f.pixel)
