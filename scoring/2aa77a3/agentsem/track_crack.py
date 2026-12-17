"""Task-specific SEM analysis for track-crack."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import label, uniform_filter1d

from .asic import (
    Candidate,
    Terrace,
    _canon_to_frame,
    _connected_left_to_right,
    _extract_tracks,
    _native,
    _noise_sigma,
    _remove_slow_col_drift,
    _stage_to_native,
)
from .model import Frame, NoTarget

_MIN_GAP_M = 0.12e-6


def _minimax_crack_drop(track_norm: np.ndarray, steps: int = 7) -> float:
    """Largest full-width drop (1 - level) that still disconnects left and right wire ends."""
    # Find the lowest threshold t where metal (> t) is disconnected left-to-right; drop = 1 - t.
    if _connected_left_to_right(track_norm > 0.70):
        return 0.0
    lo, hi = 0.0, 0.70
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if not _connected_left_to_right(track_norm > mid):
            hi = mid
        else:
            lo = mid
    return max(0.0, 1.0 - hi)


def _crosses_tracks(bands, index, row, col, pitch_px, min_gap_px):
    """Follow an oblique scratch through the break and at least two other tracks."""
    width = max(2, round(0.5 * min_gap_px))
    # Sample at most half a filter width apart, even two wires away.
    slopes = np.linspace(-1.5, 1.5, 1 + math.ceil(12 * pitch_px / width))
    votes = np.zeros(len(slopes), dtype=int)
    for j in range(max(0, index - 2), min(len(bands), index + 3)):
        if j == index:
            continue
        begin, band, level = bands[j]
        rows = np.arange(band.shape[0])
        x = np.rint(col + slopes[:, None] * (begin + rows - row)).astype(int)
        smooth = uniform_filter1d(band, width, axis=1)
        valid = (x.min(axis=1) >= 0) & (x.max(axis=1) < band.shape[1])
        votes[valid] += smooth[rows, x[valid]].mean(axis=1) < 0.60 * level
        if votes.max() >= 2:
            return True
    return False


def detect_cracks_in_roi(
    frame: Frame,
    terrace: Terrace,
    nat: np.ndarray,
    nat_px: float,
    sl: tuple[int, int, int, int],
    strict: bool = False,
) -> list[Candidate]:
    """Detect complete wire breaks on a single terrace ROI in a BSE frame."""
    r0, r1, c0, c1 = sl
    roi = nat[r0:r1, c0:c1]
    ori = terrace.orientation
    canon = roi if ori == "H" else roi.T

    row_med, i_diel, i_metal, tracks, _ = _extract_tracks(canon)
    span = i_metal - i_diel
    if not tracks or span < 3500.0:
        return []

    canon = _remove_slow_col_drift(canon, tracks, nat_px)
    row_med = np.median(canon, axis=1).astype(np.float32)
    h, w = canon.shape
    pitch_m = terrace.pitch_m or (
        float(np.median(np.diff([0.5 * (a + b) for a, b in tracks]))) * nat_px
        if len(tracks) >= 2
        else 1.5e-6
    )
    sigma = _noise_sigma(canon)
    flank_px = max(3, round(min(2.0e-6, max(0.8e-6, pitch_m * 0.75)) / nat_px))
    edge_pad = max(3, flank_px)

    # Precompute track profiles for neighbor scratch comparison
    track_fracs: list[np.ndarray] = []
    bands = []
    for a, b in tracks:
        th = b - a
        m = max(1, round(0.15 * th)) if th >= 5 else 0
        band = canon[a + m : b - m, :]
        profile = (np.median(band, axis=0) - i_diel) / span
        track_fracs.append(profile)
        level = max(float(np.percentile(profile, 75)), 0.45)
        bands.append((a + m, (band - i_diel) / span, level))

    residual = canon - row_med[:, None]
    min_drop = 0.65 if strict else 0.58
    min_sever = 0.52 if strict else 0.46

    candidates: list[Candidate] = []
    for idx, (a, b) in enumerate(tracks):
        th = b - a
        if th * nat_px < 0.18 * pitch_m:
            continue
        _, band_norm, local_hi = bands[idx]
        f_med = track_fracs[idx]
        # Normalize each track against its own intact metal level so local shading/blur
        # does not reject a real wire break whose intact flanks sit at 0.52-0.68 of global i_metal.
        band_local = band_norm / local_hi
        f_local = f_med / local_hi

        # Detect any dark connected component spanning top-to-bottom of this wire (handles slanted breaks)
        dark_lbl, _ = label(band_local < 0.55, structure=np.ones((3, 3), dtype=int))
        # Only components touching both edges can sever the track.
        for d_id in np.intersect1d(dark_lbl[0], dark_lbl[-1]):
            if not d_id:
                continue
            comp = dark_lbl == d_id
            ys, xs = np.where(comp)
            s_i, e_i = int(xs.min()), int(xs.max()) + 1
            if s_i < edge_pad or e_i > w - edge_pad:
                continue
            gap_px = e_i - s_i
            gap_m = gap_px * nat_px
            if gap_px < 2 or not (_MIN_GAP_M <= gap_m <= 16.0e-6):
                continue

            l_sl = slice(max(0, s_i - flank_px), max(1, s_i - 1))
            r_sl = slice(min(w - 1, e_i + 1), min(w, e_i + flank_px + 1))
            left_end = float(np.median(f_local[l_sl]))
            right_end = float(np.median(f_local[r_sl]))
            raw_left = float(np.median(f_med[l_sl]))
            raw_right = float(np.median(f_med[r_sl]))
            if left_end < 0.70 or right_end < 0.70 or min(raw_left, raw_right) < 0.42:
                continue

            # Exact 2D topological severance across the track (invariant to slant angle)
            win0 = max(0, s_i - flank_px)
            win1 = min(w, e_i + flank_px)
            patch_norm = band_local[:, win0:win1]
            sever_drop = _minimax_crack_drop(patch_norm)
            drop_frac = 1.0 - float(np.percentile(band_local[comp], 20))
            disconnected = not _connected_left_to_right(patch_norm > 0.50)
            if drop_frac < min_drop or sever_drop < min_sever:
                continue
            if strict and not disconnected:
                continue

            # Check adjacent dielectric gaps for multi-track scratch or dust overhang
            gap_h = max(2, round(0.45 * pitch_m / nat_px))
            g_above = residual[max(0, a - gap_h) : a, s_i:e_i]
            g_below = residual[b : min(h, b + gap_h), s_i:e_i]
            gap_anom = max(
                float(np.abs(np.mean(g_above))) / span if g_above.size else 0.0,
                float(np.abs(np.mean(g_below))) / span if g_below.size else 0.0,
            )
            if gap_anom > 0.35:
                continue

            # Check whether adjacent tracks show a matching cut (multi-track scratch)
            nbr_pad = max(2, round(1.5 * pitch_m / nat_px))
            ns0, ne0 = max(0, s_i - nbr_pad), min(w, e_i + nbr_pad)
            nbr_drops = []
            for n_idx in (idx - 1, idx + 1):
                if 0 <= n_idx < len(tracks):
                    nbr_drops.append(1.0 - float(np.min(track_fracs[n_idx][ns0:ne0])))
            multi_cut = sum(d > 0.40 for d in nbr_drops)
            snr = (sever_drop * span) / max(sigma, 100.0)
            if strict and multi_cut == 2 and snr >= 3.0:
                # A dark sample on each shaded neighbor need not be a scratch.
                # Test the minimum gap length against each wire's own metal.
                length = max(2, round(_MIN_GAP_M / nat_px))
                kernel = np.full(length, 1.0 / length)
                multi_cut = 0
                for n_idx in (idx - 1, idx + 1):
                    metal = bands[n_idx][2]
                    levels = np.convolve(
                        track_fracs[n_idx][ns0:ne0], kernel, mode="valid"
                    )
                    if levels.min() < 0.60 * metal:
                        multi_cut += 1
            if multi_cut >= 2:
                continue
            single_bonus = 1.0 if multi_cut == 0 else 0.55

            # Weight center by darkness inside the break component
            weights = np.maximum(0.0, 0.75 - band_norm[ys, xs])
            w_sum = float(weights.sum())
            if w_sum > 0.0:
                c_mid = float((xs * weights).sum() / w_sum)
            else:
                c_mid = 0.5 * (s_i + e_i - 1)
            r_mid = 0.5 * (a + b - 1)
            if strict and _crosses_tracks(
                bands, idx, r_mid, c_mid, pitch_m / nat_px, _MIN_GAP_M / nat_px
            ):
                continue
            width_m = max(gap_m, th * nat_px)
            score = (
                drop_frac
                * sever_drop
                * (1.6 if disconnected else 0.35)
                * single_bonus
                * min(snr / 6.0, 2.5)
            )

            try:
                u, v, x, y = _canon_to_frame(frame, r0, c0, ori, r_mid, c_mid)
            except NoTarget:
                continue
            candidates.append(
                Candidate(
                    x=x,
                    y=y,
                    width_m=width_m,
                    score=float(score),
                    kind="crack",
                    terrace_index=terrace.index,
                    track_pitch_m=pitch_m,
                    u=u,
                    v=v,
                    metrics={
                        "drop_frac": round(drop_frac, 4),
                        "sever_drop": round(sever_drop, 4),
                        "disconnected": disconnected,
                        "gap_anom": round(gap_anom, 4),
                        "multi_cut": float(multi_cut),
                        "gap_m": gap_m,
                        "line_m": th * nat_px,
                    },
                )
            )
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def _etd_check_crack(etd_frame: Frame, cand: Candidate, ori: str) -> tuple[bool, float]:
    """Confirm M4 break in surface-sensitive ETD by rejecting continuous multi-track scratches."""
    nat, nat_px = _native(etd_frame, despike=True)
    h, w = nat.shape
    c_f, r_f = _stage_to_native(etd_frame, cand.x, cand.y)
    half_px = max(12, round(max(cand.track_pitch_m * 2.6, 3.0e-6) / nat_px))
    r0, r1 = max(0, round(r_f) - half_px), min(h, round(r_f) + half_px)
    c0, c1 = max(0, round(c_f) - half_px), min(w, round(c_f) + half_px)
    if r1 - r0 < 12 or c1 - c0 < 12:
        return True, 0.0

    roi = nat[r0:r1, c0:c1]
    canon = roi if ori == "H" else roi.T
    ch, cw = canon.shape
    row_med = np.median(canon, axis=1)
    res = np.abs(canon - row_med[:, None])
    sigma = max(_noise_sigma(canon), 100.0)

    # Compare ETD anomaly inside the single wire band vs far outside it across neighboring tracks
    wire_half = max(2, round(0.35 * cand.track_pitch_m / nat_px))
    mid_r = ch // 2
    mid_c = cw // 2
    band_half = max(3, round(max(cand.width_m, 0.6e-6) / nat_px))
    ca, cb = max(0, mid_c - band_half), min(cw, mid_c + band_half)

    outer_above = [
        r
        for r in range(ch)
        if (mid_r - r) > max(wire_half + 1, round(0.45 * cand.track_pitch_m / nat_px))
    ]
    outer_below = [
        r
        for r in range(ch)
        if (r - mid_r) > max(wire_half + 1, round(0.45 * cand.track_pitch_m / nat_px))
    ]
    if not outer_above and not outer_below:
        return True, 0.0

    # Check straight AND oblique half-rays through (mid_r, mid_c) to catch both middle and tips of a scratch
    thr = max(4.5 * sigma, 2500.0)
    max_half_frac = 0.0
    for angle_deg in range(-75, 76, 10):
        slope = math.tan(math.radians(angle_deg))
        for side_rows in (outer_above, outer_below):
            hits = 0
            total = 0
            for r in side_rows:
                c_est = round(mid_c + slope * (r - mid_r))
                if 1 <= c_est < cw - 1:
                    total += 1
                    if (
                        float(res[r, max(0, c_est - 2) : min(cw, c_est + 3)].max())
                        > thr
                    ):
                        hits += 1
            if total >= 6:
                max_half_frac = max(max_half_frac, hits / total)

    inner_rows = slice(max(0, mid_r - wire_half), min(ch, mid_r + wire_half + 1))
    inner_snr = (
        float(np.percentile(res[inner_rows, ca:cb], 90)) / sigma if cb > ca else 0.0
    )

    # Reject on strong affirmative evidence of a surface scratch extending beyond the single wire
    if max_half_frac > 0.60:
        return False, inner_snr
    return True, inner_snr
