"""Propose a high-resolution check from the chip layout or a wide wire image."""

import math

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d


def bright_spot(image, box):
    """Remove row-wise wire contrast without discarding a one-pixel bridge."""
    h, w = image.shape
    r0, r1, c0, c1 = box
    ri0, ri1 = max(0, r0 - 1), min(h, r1 + 1)
    ci0, ci1 = max(0, c0 + 3), min(w, c1 - 3)
    if ri1 - ri0 < 16 or ci1 - ci0 < 8:
        return None
    roi = image[ri0:ri1, ci0:ci1].astype(np.float32)
    row_med = np.median(roi, axis=1, keepdims=True)
    res = roi - row_med
    mad = max(float(np.median(np.abs(res - np.median(res)))) * 1.4826, 1.0)
    i_metal = float(np.percentile(row_med, 85))

    W = res.shape[1]
    up = np.pad(res[:-1], ((1, 0), (0, 0)))
    dn = np.pad(res[1:], ((0, 1), (0, 0)), mode="constant")
    vert_max = np.maximum(up, dn)

    hi = res > (2.5 * mad)
    emi_mask = np.zeros_like(res, dtype=bool)
    row_counts = hi.sum(axis=1)
    for r in np.flatnonzero(row_counts >= 3):
        row_hi = hi[r]
        padded = np.concatenate(([False], row_hi, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            run_len = int(e - s)
            # A compact sphere may have a faint third pixel. A burst
            # can fill all three or run off either side of the field.
            segment = res[r, s:e]
            broad = run_len == 3 and (
                s == 0 or e == W or segment.min() >= 0.35 * segment.max()
            )
            if run_len >= 4 or broad:
                run_mean = float(segment.mean())
                v_mean = float(vert_max[r, s:e].mean())
                if v_mean < 0.40 * run_mean:
                    es, ee = int(s), int(e)
                    while (
                        es > 0
                        and res[r, es - 1] > 1.5 * mad
                        and vert_max[r, es - 1] < 0.45 * res[r, es - 1]
                    ):
                        es -= 1
                    while (
                        ee < W
                        and res[r, ee] > 1.5 * mad
                        and vert_max[r, ee] < 0.45 * res[r, ee]
                    ):
                        ee += 1
                    emi_mask[r, es:ee] = True

    # Right-border EMI continuation check into adjacent columns outside ci1
    for r in np.flatnonzero(hi[:, -2:].any(axis=1)):
        fr_r = ri0 + int(r)
        if 1 <= fr_r < h - 1:
            c_ext0 = ci1 - 2
            c_ext1 = min(w, ci1 + 6)
            cur_ext = image[fr_r, c_ext0:c_ext1].astype(np.float32)
            up_ext = image[fr_r - 1, c_ext0:c_ext1].astype(np.float32)
            dn_ext = image[fr_r + 1, c_ext0:c_ext1].astype(np.float32)
            mid_ext = 0.5 * (up_ext + dn_ext)
            if int(np.sum((cur_ext - mid_ext) > 3.0 * mad)) >= 4:
                emi_mask[r, max(0, W - 3) : W] = True

    clean_res = np.where(emi_mask, 0.0, res)
    z = clean_res / mad

    pos_z = np.maximum(0.0, z - 2.0)
    v_nb = np.pad(pos_z[:-1], ((1, 0), (0, 0))) + np.pad(pos_z[1:], ((0, 1), (0, 0)))
    h_nb = np.pad(pos_z[:, :-1], ((0, 0), (1, 0))) + np.pad(
        pos_z[:, 1:], ((0, 0), (0, 1))
    )
    metal_ex = np.where(emi_mask, 0.0, np.maximum(0.0, (roi - i_metal) / mad))

    score_map = np.where(
        (~emi_mask) & (roi > 0.85 * i_metal),
        z + 0.35 * v_nb + 0.15 * h_nb + 0.50 * metal_ex,
        0.0,
    )

    r, c = np.unravel_index(score_map.argmax(), score_map.shape)
    score = float(score_map[r, c])
    if score < 9.0:
        return None
    score_map[max(0, r - 4) : r + 5, max(0, c - 4) : c + 5] = 0.0
    if score - float(score_map.max()) < 2.0:
        return None
    sy, sx = max(0, r - 1), max(0, c - 1)
    weight = pos_z[sy : r + 2, sx : c + 2]
    if weight.sum() <= 0:
        return None
    rr, cc = np.ogrid[sy : sy + weight.shape[0], sx : sx + weight.shape[1]]
    u = ci0 + float((cc * weight).sum() / weight.sum())
    v = ri0 + float((rr * weight).sum() / weight.sum())
    return u, v, score


def crack(roi, nat_px):
    """Look for a gap spanning one vertical wire, discounting row interference."""
    H, W = roi.shape
    if H < 20 or W < 12:
        return None
    arr = roi.astype(np.float32)

    # At equal metal and dielectric duty a row median can jump from
    # one material to the other. Use intact metal as the reference.
    col_med = np.median(arr, axis=0)
    lo, hi = np.percentile(col_med, [15, 85])
    metal = col_med > lo + 0.65 * (hi - lo)
    dielectric = col_med < lo + 0.35 * (hi - lo)
    if metal.sum() < 6 or dielectric.sum() < 6:
        return None
    arr -= np.median(arr[:, metal] - col_med[metal], axis=1, keepdims=True)

    col_med = np.median(arr, axis=0)
    i_diel = float(np.percentile(col_med, 15))
    i_metal = float(np.percentile(col_med, 85))
    span = i_metal - i_diel
    if span < 2500.0:
        return None
    mid = i_diel + 0.5 * span
    is_metal = col_med > mid
    padded = np.concatenate(([False], is_metal, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    tracks = [(int(a), int(b)) for a, b in zip(starts, ends) if a >= 1 and b <= W - 1]
    if len(tracks) < 3:
        return None

    # A break exposes dielectric. A horizontal electronic impulse can
    # suppress even the dielectric itself, sometimes across just one wire.
    # Mask those runs when scoring, keeping the original image untouched.
    sig_m = _scan_noise(arr[:, metal])
    sig_d = min(_scan_noise(arr[:, dielectric]), 0.95 * sig_m)
    below = (arr < i_diel - 2.3 * sig_d).astype(np.uint8)
    count = cv2.boxFilter(below, cv2.CV_16U, (5, 1), normalize=False)
    # A single much darker glitch beside an apparent break is enough
    # to pollute a two-row average, even when the second line is intact.
    impulse = (count >= 2) | (arr < i_diel - 3.5 * sig_d)
    bad = cv2.dilate(impulse.astype(np.uint8), np.ones((1, 9), np.uint8)) != 0
    missing = col_med - arr
    missing[bad] = 0

    # Measure missing metal against the actual column profile. Include the
    # two shoulders instead of discarding 40% of a five-pixel track.
    drops = []
    for a, b in tracks:
        strip = slice(a - 1, b + 1)
        weight = np.maximum(0, col_med[strip] - i_diel)
        drops.append((missing[:, strip] @ weight) / (weight @ weight))
    d = np.stack(drops, axis=1)
    d -= np.median(d, axis=1, keepdims=True)
    np.clip(d, -1.2, 1.2, out=d)

    # For gaps spanning at least two rows keep a nearby
    # supporting pair even when a wider window peaks one row to the side.
    pair = np.minimum(d[:-1], d[1:])
    support = maximum_filter1d(np.pad(pair, ((0, 1), (0, 0))), 4, axis=0)
    score = np.zeros_like(d)
    for width in (0.38e-6, 0.55e-6, 1.10e-6):
        sample = uniform_filter1d(d, max(2, round(width / nat_px)), axis=0)
        mad = 1.4826 * np.median(np.abs(sample - np.median(sample)))
        z = sample / max(float(mad), 1e-4)
        relative = z * (0.4 + 0.6 * np.clip(sample / 0.85, 0.0, 1.0))
        np.maximum(score, relative, out=score)

    score[support < 0.30] = 0
    margin = max(3, round(2.5e-6 / nat_px))
    score[:margin] = score[-margin:] = 0
    row, track = np.unravel_index(score.argmax(), score.shape)
    strength = float(score[row, track])
    if strength < 5.2:
        return _single_row_gap(
            arr, tracks, col_med, i_diel, span, sig_m, sig_d, bad, margin, nat_px
        )
    left, right = tracks[track]
    return 0.5 * (left + right - 1), float(row), strength


def _scan_noise(samples):
    # The 75th percentile of |a-b| is 1.15035 sqrt(2) sigma for
    # independent Gaussian errors. This also works with 8-bit samples.
    changes = np.abs(np.diff(samples, axis=0))
    return max(float(np.percentile(changes, 75)) / (1.15035 * math.sqrt(2)), 100.0)


def _single_row_gap(
    arr, tracks, col_med, i_diel, span, sig_m, sig_d, bad, margin, nat_px
):
    """Check if a complete wire changed from metal to dielectric for one line."""
    if span < 3.0 * sig_m:
        return None
    # Count evidence across the stripe using the measured noise on
    # each material. Very dark glitches cannot make up for intact metal.
    excess = np.maximum(arr, i_diel) - col_med
    ratio = math.log(sig_m / sig_d) + 0.5 * (
        (excess / sig_m) ** 2 - ((arr - i_diel) / sig_d) ** 2
    )
    low = i_diel - 2.6 * sig_d
    ratio[arr < low] = np.minimum(ratio[arr < low], -1.0)
    ratio[bad] = -8.0
    evidence = np.stack([ratio[:, a:b].sum(axis=1) for a, b in tracks], axis=1)
    # Electronic bursts can extend into another track or the adjacent
    # dielectric, whereas the break must be confined to a single wire.
    possible = evidence > 0.0
    evidence[:, :-1][possible[:, 1:]] = -np.inf
    evidence[:, 1:][possible[:, :-1]] = -np.inf
    for i, (a, b) in enumerate(tracks):
        flank = np.column_stack((arr[:, max(0, a - 2) : a], arr[:, b : b + 2]))
        spill = (flank.min(axis=1) < low) | (flank.mean(axis=1) < i_diel - 1.8 * sig_d)
        evidence[spill, i] = -np.inf
    evidence[:margin] = evidence[-margin:] = -np.inf
    r, i = np.unravel_index(evidence.argmax(), evidence.shape)
    strength = float(evidence[r, i])
    # Each field contains roughly 15,000 possible single-line breaks.
    # Keep a high evidence threshold and a clear lead over the runner-up.
    if strength < 15.0:
        return None
    radius = max(4, round(4e-6 / nat_px))
    evidence[max(0, r - radius) : r + radius + 1, i] = -np.inf
    if strength - float(evidence.max()) < 5.0:
        return None
    a, b = tracks[i]
    for strip in (arr[max(0, r - 10) : r - 2, a:b], arr[r + 3 : r + 11, a:b]):
        if len(strip) < 3 or np.median(strip) < i_diel + 0.55 * span:
            return None
    return 0.5 * (a + b - 1), float(r), strength
