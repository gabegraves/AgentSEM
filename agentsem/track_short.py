"""Task-specific SEM analysis for track-short."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import (
    label,
)

from .asic import (
    Candidate,
    Terrace,
    _canon_to_frame,
    _connected_top_to_bottom,
    _extract_tracks,
    _native,
    _noise_sigma,
    _remove_slow_col_drift,
    _stage_to_native,
)
from .model import Frame, NoTarget


def _minimax_bridge_frac(patch_norm: np.ndarray, steps: int = 7) -> float:
    """Highest normalized metal level at which top and bottom rows remain 8-connected."""
    lo, hi = 0.0, float(min(1.5, patch_norm.max()))
    if hi <= 0.0 or not _connected_top_to_bottom(patch_norm > 0.25):
        return 0.0
    lo = 0.25
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if _connected_top_to_bottom(patch_norm > mid):
            lo = mid
        else:
            hi = mid
    return lo


def detect_shorts_in_roi(
    frame: Frame,
    terrace: Terrace,
    nat: np.ndarray,
    nat_px: float,
    sl: tuple[int, int, int, int],
    strict: bool = False,
) -> list[Candidate]:
    """Detect conductive bridges joining two adjacent tracks on a single terrace ROI in BSE."""
    r0, r1, c0, c1 = sl
    roi = nat[r0:r1, c0:c1]
    ori = terrace.orientation
    canon = roi if ori == "H" else roi.T

    _, i_diel, i_metal, tracks, gaps = _extract_tracks(canon)
    span = i_metal - i_diel
    if len(tracks) < 2 or not gaps or span < 3500.0:
        return []

    canon = _remove_slow_col_drift(canon, tracks, nat_px)
    # Gentle anisotropic smoothing along tracks cuts shot-noise bridges without blurring fine gaps.
    canon_sm = cv2.GaussianBlur(canon, (0, 0), sigmaX=1.2, sigmaY=0.55)
    h, w = canon.shape
    pitch_m = terrace.pitch_m or (
        float(np.median(np.diff([0.5 * (a + b) for a, b in tracks]))) * nat_px
    )
    sigma = _noise_sigma(canon)
    flank_px = max(3, round(min(2.0e-6, max(0.8e-6, pitch_m * 0.75)) / nat_px))
    edge_pad = max(3, flank_px)

    # Precompute gap profiles for projected-crossing (multi-gap line) rejection
    gap_meds: list[np.ndarray] = []
    for g0, g1 in gaps:
        band = canon_sm[g0:g1, :]
        gap_meds.append((np.median(band, axis=0) - i_diel) / span)

    min_bridge = 0.55 if strict else 0.45
    min_peak = 0.65 if strict else 0.55

    candidates: list[Candidate] = []
    for idx, (g0, g1) in enumerate(gaps):
        gh = g1 - g0
        b_med = gap_meds[idx]
        gap_norm = (canon_sm[g0:g1, :] - i_diel) / span

        # 2D connected bright regions inside the gap touching BOTH adjacent tracks (handles slanted bridges)
        br_lbl, n_br = label(gap_norm > 0.42, structure=np.ones((3, 3), dtype=int))

        for b_id in range(1, n_br + 1):
            comp = br_lbl == b_id
            if not (comp[0].any() and comp[gh - 1].any()):
                continue
            ys, xs = np.where(comp)
            s_i, e_i = int(xs.min()), int(xs.max()) + 1
            if s_i < edge_pad or e_i > w - edge_pad:
                continue
            bw_px = e_i - s_i
            bw_m = bw_px * nat_px
            if bw_px < 2 or not (0.12e-6 <= bw_m <= 16.0e-6):
                continue

            # Clean dielectric flanking both sides of the bridge
            left_gap = float(np.median(b_med[max(0, s_i - flank_px) : max(1, s_i - 1)]))
            right_gap = float(
                np.median(b_med[min(w - 1, e_i + 1) : min(w, e_i + flank_px + 1)])
            )
            if left_gap > 0.25 or right_gap > 0.25:
                continue

            # Exact 2D topological minimax bridge intensity from track above (g0-1) to track below (g1)
            pa = max(0, g0 - 1)
            pb = min(h, g1 + 1)
            win0 = max(0, s_i - 2)
            win1 = min(w, e_i + 2)
            patch_norm = (canon_sm[pa:pb, win0:win1] - i_diel) / span

            bridge_min = _minimax_bridge_frac(patch_norm)
            bridge_peak = float(np.percentile(gap_norm[comp], 85))
            if bridge_min < min_bridge or bridge_peak < min_peak:
                continue

            connected = _connected_top_to_bottom(patch_norm > 0.46)
            strict_connected = _connected_top_to_bottom(patch_norm > 0.56)
            if not connected or (strict and not strict_connected):
                continue

            # Reject buried projected orthogonal crossings spanning multiple consecutive gaps
            col_pad = max(2, bw_px // 2)
            cs0, cs1 = max(0, s_i - col_pad), min(w, e_i + col_pad)
            adj_hits = 0
            adj_max = 0.0
            for n_idx in (idx - 2, idx - 1, idx + 1, idx + 2):
                if 0 <= n_idx < len(gaps):
                    val = float(np.max(gap_meds[n_idx][cs0:cs1]))
                    adj_max = max(adj_max, val)
                    if val > 0.28:
                        adj_hits += 1
            # Include the ends of a long crossing: looking only two gaps in
            # each direction makes its two endpoints look isolated.
            mid = (s_i + e_i) // 2
            core = slice(mid - bw_px // 4, mid + bw_px // 4 + 1)
            aligned = sum(
                np.median(profile[core]) > min_bridge
                for profile in gap_meds[max(0, idx - 5) : idx + 6]
            )
            if aligned >= 6:
                continue
            iso_bonus = 1.0 if adj_hits == 0 else 0.50

            # Intensity-weighted centroid inside the bridge component
            weights = np.maximum(0.0, gap_norm[ys, xs] - 0.35)
            w_sum = float(weights.sum())
            if w_sum > 0.0:
                r_mid = g0 + float((ys * weights).sum() / w_sum)
                c_mid = float((xs * weights).sum() / w_sum)
            else:
                r_mid = 0.5 * (g0 + g1 - 1)
                c_mid = 0.5 * (s_i + e_i - 1)

            width_m = max(bw_m, gh * nat_px)
            if adj_hits >= 3:
                # A sphere can span several fine gaps. Isolate the part
                # brighter than metal and require a bounded, filled disk.
                # Use its centroid, not one of the off-center gap chords.
                r, c = round(r_mid), round(c_mid)
                y0, x0 = max(0, r - bw_px), max(0, c - bw_px)
                local = canon_sm[y0 : r + bw_px + 1, x0 : c + bw_px + 1]
                bright = (local > i_metal + 0.25 * span).astype(np.uint8)
                _, ids, stats, centers = cv2.connectedComponentsWithStats(bright)
                k = ids[r - y0, c - x0]
                if not k:
                    continue
                x, y, dx, dy, area = stats[k]
                if (
                    min(x, y) == 0
                    or x + dx >= local.shape[1]
                    or y + dy >= local.shape[0]
                    or min(dx, dy) < max(gh, 0.65 * max(dx, dy))
                    or area < 0.55 * dx * dy
                ):
                    continue
                c_mid, r_mid = centers[k] + (x0, y0)
                width_m = 0.5 * (dx + dy) * nat_px
            snr = (bridge_min * span) / max(sigma, 100.0)
            score = (
                bridge_min
                * bridge_peak
                * (1.6 if strict_connected else 0.85)
                * iso_bonus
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
                    kind="short",
                    terrace_index=terrace.index,
                    track_pitch_m=pitch_m,
                    u=u,
                    v=v,
                    metrics={
                        "bridge_min": round(bridge_min, 4),
                        "bridge_peak": round(bridge_peak, 4),
                        "connected": connected,
                        "strict_connected": strict_connected,
                        "adj_hits": float(adj_hits),
                        "adj_max": round(adj_max, 4),
                        "bridge_w_m": bw_m,
                        "gap_h_m": gh * nat_px,
                    },
                )
            )
    # A clipped disk cannot establish connectivity. Keep it only as a
    # request for an uncropped observation, never as a verified bridge.
    if not strict and ori == "H":
        depth = min(h, max(24, round(3e-6 / nat_px)))
        for top in (True, False):
            offset = 0 if top else h - depth
            strip = canon_sm[offset : offset + depth]
            mask = (strip > i_metal + 0.30 * span).astype(np.uint8)
            _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
            for i, (x, y, dx, dy, area) in enumerate(stats[1:], 1):
                if (
                    (y != 0 if top else y + dy != depth)
                    or x < edge_pad
                    or x + dx > w - edge_pad
                ):
                    continue
                if not 0.5e-6 <= dx * nat_px <= 6e-6 or dy < max(
                    5, round(0.45e-6 / nat_px)
                ):
                    continue
                if dx > 3 * dy or dy > 2.5 * dx or area < 0.55 * dx * dy:
                    continue
                disk = (strip[labels == i] - i_diel) / span
                peak = float(np.percentile(disk, 85))
                sides = strip[y : y + dy]
                bg = max(
                    np.median(sides[:, x - flank_px : x - 1]),
                    np.median(sides[:, x + dx + 1 : x + dx + flank_px + 1]),
                )
                excess = float(np.median(disk) - (bg - i_diel) / span)
                snr = excess * span / max(sigma, 100.0)
                if peak < 1.5 or excess < 0.45 or snr < 2.5:
                    continue
                cx, cy = centers[i]
                try:
                    u, v, sx, sy = _canon_to_frame(frame, r0, c0, ori, offset + cy, cx)
                except NoTarget:
                    continue
                candidates.append(
                    Candidate(
                        sx,
                        sy,
                        max(dx, dy) * nat_px,
                        excess * peak * 0.85 * min(snr / 6.0, 2.5),
                        "short",
                        terrace.index,
                        pitch_m,
                        u,
                        v,
                        {
                            "border_clipped": True,
                            "bridge_peak": peak,
                            "excess": excess,
                            "strict_connected": False,
                        },
                    )
                )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates


def _etd_check_short(etd_frame: Frame, cand: Candidate, ori: str) -> tuple[bool, float]:
    """Confirm exposed surface M3 bridge in low-kV ETD (rejects buried projected crossings)."""
    nat, nat_px = _native(etd_frame, despike=True)
    h, w = nat.shape
    c_f, r_f = _stage_to_native(etd_frame, cand.x, cand.y)
    half_px = max(
        14, round(max(cand.track_pitch_m * 2.4, cand.width_m * 1.6, 3.0e-6) / nat_px)
    )
    r0, r1 = max(0, round(r_f) - half_px), min(h, round(r_f) + half_px)
    c0, c1 = max(0, round(c_f) - half_px), min(w, round(c_f) + half_px)
    if r1 - r0 < 12 or c1 - c0 < 12:
        return False, 0.0

    roi = nat[r0:r1, c0:c1]
    canon = roi if ori == "H" else roi.T
    ch, cw = canon.shape
    row_med = np.median(canon, axis=1)
    signed_res = canon - row_med[:, None]
    grad = (
        cv2.magnitude(
            cv2.Sobel(canon, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(canon, cv2.CV_32F, 0, 1, ksize=3),
        )
        / 8.0
    )

    mid_r, mid_c = round(r_f) - r0, round(c_f) - c0
    if ori == "V":
        mid_r, mid_c = mid_c, mid_r
    gap_half = max(2, round(0.28 * cand.track_pitch_m / nat_px))
    br_half = max(2, round(0.65 * max(cand.width_m, 0.3e-6) / nat_px))
    ra, rb = max(0, mid_r - gap_half), min(ch, mid_r + gap_half + 1)
    ca, cb = max(0, mid_c - br_half), min(cw, mid_c + br_half + 1)
    if rb <= ra or cb <= ca:
        return False, 0.0

    # Compare bridge region inside the gap against flanking clean dielectric along the same gap rows
    flank_cols = np.ones(cw, dtype=bool)
    flank_cols[max(0, mid_c - br_half * 2) : min(cw, mid_c + br_half * 2 + 1)] = False
    if flank_cols.sum() < 6:
        return False, 0.0

    bg_i = signed_res[ra:rb, flank_cols]
    bg_g = grad[ra:rb, flank_cols]
    sigma_i = max(
        float(np.median(np.abs(bg_i - float(np.median(bg_i))))) * 1.4826,
        _noise_sigma(canon),
        100.0,
    )
    bg_g_med = float(np.median(bg_g))
    sigma_g = max(float(np.median(np.abs(bg_g - bg_g_med))) * 1.4826, 100.0)

    i_shift_z = (
        abs(float(np.median(signed_res[ra:rb, ca:cb])) - float(np.median(bg_i)))
        / sigma_i
    )
    g_shift_z = (
        float(np.percentile(grad[ra:rb, ca:cb], 90)) - float(np.percentile(bg_g, 90))
    ) / sigma_g
    # A raised particle can be dark in the central gap yet have a bright
    # circular rim well outside it. Subtract each track's own baseline, then
    # require a rise around most of the circumference, not just a line edge.
    yy, xx = np.ogrid[:ch, :cw]
    radius = np.hypot(yy - mid_r, xx - mid_c)
    expected = 0.5 * cand.width_m / nat_px
    rim_z = 0.0
    if expected >= 4 and 1.2 * expected <= min(
        mid_r, mid_c, ch - mid_r - 1, cw - mid_c - 1
    ):
        for r in np.arange(0.7 * expected, 1.2 * expected, 1.0):
            ring = signed_res[np.abs(radius - r) <= 1.0]
            rim_z = max(
                rim_z, (float(np.median(ring)) - float(np.median(bg_i))) / sigma_i
            )
    etd_snr = max(i_shift_z, g_shift_z, rim_z)

    # Buried projected crossing has flat dielectric surface in low-kV ETD (etd_snr ~ 0.0-0.8)
    return etd_snr >= 2.0, etd_snr
