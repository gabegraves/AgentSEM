"""Task-specific SEM analysis for particle-find."""

import cv2
import numpy as np

from .model import Target


def _filled_core(frame, u, v, r):
    """Hollow contacts can form stronger contours than a 3-pixel particle."""
    raw = frame.image[:: frame.step, :: frame.step]
    pad = max(7, round(2.3 * r))
    x0, y0 = max(0, round(u) - pad), max(0, round(v) - pad)
    patch = raw[y0 : round(v) + pad + 1, x0 : round(u) + pad + 1].astype(np.float32)
    y, x = np.ogrid[: patch.shape[0], : patch.shape[1]]
    dist2 = (x + x0 - u) ** 2 + (y + y0 - v) ** 2
    core = patch[dist2 <= max(1.05, 0.38 * r) ** 2]
    surround = patch[dist2 >= max(3.0, 1.4 * r) ** 2]
    if not surround.size or not core.size:
        return False
    level = np.median(surround)
    noise = max(1000.0, 1.4826 * np.median(abs(surround - level)))
    return np.median(core) - level > 3.0 * noise


def _vertical_median(a):
    """Median of three rows without a three-frame temporary."""
    top, mid, bot = a[:-2], a[1:-1], a[2:]
    out = a.copy()
    out[1:-1] = cv2.max(cv2.min(top, mid), cv2.min(cv2.max(top, mid), bot))
    return out


def candidates(frame, close=False):
    a = frame.image[:: frame.step, :: frame.step].astype(np.float32)
    # Charging shifts the entire row pedestal and streaks can join a rim (both wide and close).
    a -= np.median(a, axis=1, keepdims=True)
    if close:
        a = cv2.medianBlur(a, 3)
    elif a.shape[0] >= 3:
        # 3x1 vertical median kills 1-row EMI streaks without shrinking 3-px wide spheres.
        a = _vertical_median(a)
    a = cv2.GaussianBlur(a, (0, 0), 1.0)
    med = float(np.median(a))
    mad = max(float(np.median(np.abs(a - med))), 1.0)
    hi = float(np.percentile(a, 99.96))
    if close:
        levels = [
            med + max(5.0 * mad, 0.15 * (hi - med)),
            med + max(4.0 * mad, 0.35 * (hi - med)),
            med + 0.70 * (hi - med),
        ]
    else:
        levels = [
            med + max(4.0 * mad, 0.35 * (hi - med)),
            med + 0.70 * (hi - med),
        ]
    k_cl = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (9, 9) if frame.step == 1 else (5, 5)
    )
    h_im, w_im = a.shape
    for level in levels:
        mask = (a > level).astype("uint8")
        if close:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_cl)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if min(w, h) < (40 if close else 3) or max(w, h) > w_im * 0.6:
                continue
            if (
                min(w, h) / max(w, h) < 0.53
                or min(x, y, w_im - x - w, h_im - y - h) <= 0
            ):
                continue
            area = cv2.contourArea(c)
            if (
                min(w, h) >= 10
                and len(cv2.approxPolyDP(c, 0.035 * cv2.arcLength(c, True), True)) <= 4
            ):
                continue
            if area / (w * h) < 0.38:
                continue
            (u, v), r = cv2.minEnclosingCircle(c)
            cfill = area / (np.pi * r * r) if r >= 1 else 0.0
            if r < 1 or cfill < 0.42:
                continue
            dist = np.hypot(u - w_im / 2, v - h_im / 2)
            if close and dist > max(3 * r, 65):
                continue
            diameter = 2 * r * frame.step
            if not close and diameter * frame.pixel > 75e-6:
                continue
            if close:
                score = area / r * (0.5 + cfill) / (1 + dist / 30)
            else:
                # Rank by local peak contrast against annular surround so bright spheres beat dim wires.
                pad = max(6, round(r * 2.0))
                x0, x1 = max(0, x - pad), min(w_im, x + w + pad)
                y0, y1 = max(0, y - pad), min(h_im, y + h + pad)
                patch = a[y0:y1, x0:x1]
                cm = np.zeros_like(patch, dtype=np.uint8)
                cv2.drawContours(cm, [c - np.array([x0, y0])], -1, 1, cv2.FILLED)
                peak_val = (
                    float(patch[cm > 0].max()) if np.any(cm > 0) else float(level)
                )
                bg_vals = patch[cm == 0]
                bg_loc = float(np.median(bg_vals)) if bg_vals.size else med
                contrast_z = max(0.0, (peak_val - bg_loc) / mad)
                score = contrast_z * cfill * min(1.8, (area / r) / 4.0)
                if not _filled_core(frame, u, v, r):
                    score *= 0.1
            yield (
                float(score),
                Target(
                    frame, float(u * frame.step), float(v * frame.step), float(diameter)
                ),
            )
