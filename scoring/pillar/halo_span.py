"""P45. Fit the inner halo onset against the outer recovery of a bright 100k InLens wall."""

import math

import cv2
import numpy as np
from agentsem import cone_angle
from agentsem.model import NoTarget
from scipy.optimize import least_squares


def angle(span_nm):
    dr_nm = 1.22857 * span_nm - 99.541
    if not math.isfinite(dr_nm) or dr_nm <= 0:
        raise NoTarget("Invalid halo width")
    return math.atan(dr_nm / 600.0)


def onset(r, p, px, top_radius, moat_radius):
    # Estimate the wall height, then discard the wall itself. Fit a flat
    # baseline and a ramp only to the area immediately inside it.
    flat = p[(r >= 8.0) & (r <= min(45.0, top_radius - 25.0))]
    wall = (r >= max(0.0, top_radius - 15)) & (r <= moat_radius)
    if not flat.size or not wall.any():
        raise NoTarget("No separate top and wall")
    base = float(np.median(flat))
    s = cv2.GaussianBlur(p.reshape(-1, 1), (1, 5), 0.9).ravel()
    peak = r[wall][np.argmax(s[wall])]
    height = float(np.max(s[wall])) - base
    hit = np.flatnonzero((r >= 15) & (r <= peak) & (s >= base + 0.5 * height))
    if not hit.size or height <= 0:
        raise NoTarget("No wall rise")
    cut = int(hit[0])
    slope = np.gradient(s, r)
    m = (r >= max(10.0, r[cut] - 20)) & (r <= r[cut] + 5)
    limit = 0.16 * np.max(slope[m])
    while cut > 5 and (s[cut] > base + 0.13 * height or slope[cut] > limit):
        cut -= 1
    end = r[cut]
    start = max(8.0, end - 24.0 * px)
    keep = (r >= start) & (r <= end)
    rr, yy = r[keep], p[keep]
    if rr.size < 8:
        raise NoTarget("Too little inner halo")
    amp = max(500.0, float(np.median(yy[-4:])) - base)
    mid = np.flatnonzero(yy >= base + 0.5 * amp)
    r0 = float(rr[mid[0]]) if mid.size else (rr[0] + rr[-1]) / 2
    fit = least_squares(
        lambda q: q[0] + q[1] * np.maximum(0.0, rr - q[2]) - yy,
        x0=[base, amp / max(end - r0, 4.0), max(start + 2.0, r0 - 5.0)],
        bounds=([base - 1000, 10, start + 1], [base + 1000, 2000, end - 2]),
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise NoTarget("No halo onset")
    return float(fit.x[2])


def measure(f, info):
    c = f.state["controls"]
    if c["mag"] != 100000 or c["contrast"] != 42 or c["detector"] != "inlens":
        raise NoTarget("Halo calibration is only for 100k InLens contrast 42")
    if any(info.get(key) is None for key in ("r_rec_nm", "r_rec_erf_nm", "w_moat_nm")):
        raise NoTarget("Missing outer recovery")
    px = f.pixel * 1e9
    cx, cy = info["cx"], info["cy"]
    im = f.image.astype(np.float32)
    h, w = im.shape
    rp = np.arange(0.0, min(cx, w - 1 - cx, cy, h - 1 - cy), 0.5)
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    polar = cv2.remap(
        im,
        (cx + np.outer(rp, np.cos(theta))).astype(np.float32),
        (cy + np.outer(rp, np.sin(theta))).astype(np.float32),
        cv2.INTER_LINEAR,
    )
    # The research fit uses the center and reference radii as logged to 0.01 px
    # and 0.01 nm, but keeps the final recovery crossing at full precision.
    top, moat = info["r_top_nm"], info["r_moat_nm"]
    start = onset(rp * px, np.median(polar.astype(np.float64), axis=1), px, top, moat)
    _, _, end, _, _ = cone_angle._fit_moat_erf_and_moment(
        im,
        cx,
        cy,
        px,
        top,
        info["r_foot_nm"],
        moat,
        info["r_rec_nm"],
        info["w_moat_nm"],
    )
    span = float(end - start)
    return {
        "start_nm": start,
        "end_nm": float(end),
        "span_nm": span,
        "halo_angle": angle(span),
    }
