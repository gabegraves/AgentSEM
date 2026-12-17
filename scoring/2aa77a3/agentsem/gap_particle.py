"""Task-specific SEM analysis for gap-particle."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage
from scipy.fft import rfft2
from scipy.optimize import least_squares
from scipy.signal.windows import tukey
from scipy.special import j1

from .decisions import decision, stage
from .mems import (
    _clamp_stage,
    _find_comb_banks,
    _frame_id,
    _native,
    _ParticleCand,
    _safe_stage_at,
    _to_expanded,
)
from .model import Frame, NoTarget, Target, parse_charge_drift_m
from .optics import peak, quality
from .particle_focus import gap_correction


def _despike_rows(img: np.ndarray) -> np.ndarray:
    """Suppress 1-row horizontal EMI impulse spikes while preserving compact particles."""
    out = img.astype(np.float32, copy=True)
    if out.shape[0] < 3 or out.shape[1] < 3:
        return out
    r_sub = out[::8, :] if out.shape[0] >= 128 else out
    c_sub = out[:, ::8] if out.shape[1] >= 128 else out
    dx = float(np.median(np.abs(np.diff(r_sub, axis=1)))) * 1.4826 / math.sqrt(2.0)
    dy = float(np.median(np.abs(np.diff(c_sub, axis=0)))) * 1.4826 / math.sqrt(2.0)
    thr = max(2.6 * max(min(dx, dy), 1.0), 2200.0)
    up = out[:-2]
    cur = out[1:-1]
    dn = out[2:]
    d_up = cur - up
    d_dn = cur - dn
    bad = ((d_up > thr) & (d_dn > thr)) | ((d_up < -thr) & (d_dn < -thr))
    if np.any(bad):
        cur[bad] = 0.5 * (up[bad] + dn[bad])
    return out


def _fast_isotropic_sharpness(image: np.ndarray) -> float:
    """Fast 4-axis min sharpness matching optics.isotropic_sharpness via O(N) np.partition."""
    a = image if image.dtype == np.float32 else image.astype(np.float32)
    if min(a.shape) < 10:
        return 0.0
    b1 = cv2.GaussianBlur(a, (0, 0), 1.4)
    gx = cv2.Sobel(b1, cv2.CV_32F, 1, 0) * 0.125
    gy = cv2.Sobel(b1, cv2.CV_32F, 0, 1) * 0.125
    # Prime stride 3 avoids aliasing periodic horizontal comb fingers while sampling adjacent diffs.
    r_sub = a[::3, :] if a.shape[0] >= 64 else a
    c_sub = a[:, ::3] if a.shape[1] >= 64 else a
    dx = float(np.median(np.abs(np.diff(r_sub, axis=1)))) * 1.4826 / math.sqrt(2.0)
    dy = float(np.median(np.abs(np.diff(c_sub, axis=0)))) * 1.4826 / math.sqrt(2.0)
    noise = min(dx, dy)
    g45 = (gx + gy) * 0.70710678
    g135 = (gx - gy) * 0.70710678
    vals: list[float] = []
    for g in (gx, gy, g45, g135):
        flat = np.abs(g).ravel()
        k = int(0.90 * (flat.size - 1))
        p90 = float(np.partition(flat, k)[k])
        vals.append(max(0.0, p90 - 0.14 * noise))
    return float(min(vals) ** 2 / 100.0)


def _fast_rolling_row_median(patch: np.ndarray, win_u: int) -> np.ndarray:
    """Fast 1D horizontal rolling median (exact partition for <=17 px; strided+linear for wide windows)."""
    h, w = patch.shape
    win_u = max(3, int(win_u) | 1)
    if w <= 4:
        return np.broadcast_to(
            np.median(patch, axis=1, keepdims=True), (h, w)
        ).astype(np.float32)
    if win_u <= 17:
        pad = win_u // 2
        padded = np.pad(patch, ((0, 0), (pad, pad)), mode="reflect")
        win = sliding_window_view(padded, win_u, axis=1)
        mid = win_u // 2
        return np.partition(win, mid, axis=2)[:, :, mid].astype(np.float32, copy=False)
    ds = max(2, win_u // 13)
    w_s = max(5, (w + ds - 1) // ds)
    sub = cv2.resize(
        patch.astype(np.float32, copy=False), (w_s, h), interpolation=cv2.INTER_AREA
    )
    ws_win = max(
        5, min(w_s if (w_s % 2 == 1) else max(5, w_s - 1), round(win_u / ds) | 1)
    )
    pad = ws_win // 2
    padded = np.pad(sub, ((0, 0), (pad, pad)), mode="reflect")
    win = sliding_window_view(padded, ws_win, axis=1)
    mid = ws_win // 2
    med_s = np.partition(win, mid, axis=2)[:, :, mid].astype(np.float32, copy=False)
    return cv2.resize(med_s, (w, h), interpolation=cv2.INTER_LINEAR)


def _fast_robust_stats(arr: np.ndarray) -> tuple[float, float]:
    """Bounded-sample median and MAD sigma estimate (<=8000 samples)."""
    flat = arr.ravel()
    if flat.size == 0:
        return 0.0, 1.0
    if flat.size > 8000:
        flat = flat[:: max(1, flat.size // 8000)]
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med))) * 1.4826
    return med, max(mad, 1e-3)


def _plan_gap_survey_tiles(
    banks: list[tuple[float, float, float, float]],
    *,
    min_mag: float = 750.0,
    max_mag: float = 950.0,
    margin_m: float = 6e-6,
    overlap: float = 0.14,
) -> tuple[float, list[tuple[float, float]]]:
    """Pick the highest mag in [min_mag, max_mag] that fits every bank in <=2 tiles (<=4 total typical)."""
    m_req = max_mag
    for x0, y0, x1, y1 in banks:
        span_x = (x1 - x0) + 2.0 * margin_m
        span_y = (y1 - y0) + 2.0 * margin_m
        m_1x2 = min(
            0.127 / max(span_x, 1e-9),
            0.127 * 0.75 * (2.0 - overlap) / max(span_y, 1e-9),
        )
        m_2x1 = min(
            0.127 * (2.0 - overlap) / max(span_x, 1e-9),
            0.127 * 0.75 / max(span_y, 1e-9),
        )
        m_req = min(m_req, max(m_1x2, m_2x1))
    survey_mag = float(np.clip(math.floor(m_req / 10.0) * 10.0, min_mag, max_mag))

    fw = 0.127 / survey_mag
    fh = 0.127 * 0.75 / survey_mag
    step_x = fw * (1.0 - overlap)
    step_y = fh * (1.0 - overlap)
    tile_centers: list[tuple[float, float]] = []
    for x0, y0, x1, y1 in banks:
        cx0, cy0 = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        span_x = (x1 - x0) + 2.0 * margin_m
        span_y = (y1 - y0) + 2.0 * margin_m
        nx = 1 if span_x <= fw else max(2, math.ceil((span_x - fw) / step_x) + 1)
        ny = 1 if span_y <= fh else max(2, math.ceil((span_y - fh) / step_y) + 1)
        xs = (
            [cx0]
            if nx == 1
            else list(np.linspace(cx0 - 0.5 * (span_x - fw), cx0 + 0.5 * (span_x - fw), nx))
        )
        ys = (
            [cy0]
            if ny == 1
            else list(np.linspace(cy0 - 0.5 * (span_y - fh), cy0 + 0.5 * (span_y - fh), ny))
        )
        for sx in xs:
            for sy in ys:
                tile_centers.append(_clamp_stage(float(sx), float(sy)))
    return survey_mag, tile_centers


def _gap_dark_threshold(img: np.ndarray) -> tuple[float, float, float]:
    """Return (dark_threshold, gap_floor_level, silicon_level) for a comb-bank ETD frame."""
    sample = img[::2, ::2] if min(img.shape) >= 64 else img
    p05, p25, p75, p95 = (float(v) for v in np.percentile(sample, (5, 25, 75, 95)))
    # Bimodal Otsu on [p05, p95] clipped image
    span = max(p95 - p05, 1.0)
    scaled = np.clip((sample - p05) * (255.0 / span), 0, 255).astype(np.uint8)
    otsu_u8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = p05 + float(otsu_u8) * span / 255.0
    # Clamp threshold cleanly between dark trench floor and silicon plateau
    floor_est = p05
    hi_est = max(p75, p25 + 0.3 * span)
    thr = min(
        max(otsu, floor_est + 0.18 * (hi_est - floor_est)),
        floor_est + 0.55 * (hi_est - floor_est),
    )
    return float(thr), floor_est, hi_est


def _extract_horizontal_gaps(
    img: np.ndarray,
    px_um: float,
    *,
    dark_thr: float | None = None,
) -> tuple[int, int, list[tuple[int, int]], np.ndarray]:
    """Find inter-finger horizontal span [u0, u1] and gap row bands [(v0, v1), ...].

    Geometrically excludes discrete shuttle release holes (short dark runs) and
    solid vertical anchor/shuttle bars.
    """
    h, _w = img.shape
    if dark_thr is None:
        dark_thr, _, _ = _gap_dark_threshold(img)
    is_dark = (img < dark_thr).astype(np.uint8)

    # Keep only continuous horizontal dark runs >= 22 um (excludes ~10 um square release holes!)
    min_run_px = max(12, round(22.0 / px_um))
    horiz_open = cv2.morphologyEx(
        is_dark, cv2.MORPH_OPEN, np.ones((1, min_run_px), dtype=np.uint8)
    )
    if not np.any(horiz_open):
        return 0, 0, [], is_dark

    col_frac = horiz_open.mean(axis=0)
    active_cols = np.where(col_frac >= max(0.06, 0.30 * float(col_frac.max())))[0]
    if active_cols.size < min_run_px:
        return 0, 0, [], is_dark
    u0, u1 = int(active_cols[0]), int(active_cols[-1]) + 1

    # Row-wise dark fraction inside the finger-overlap columns
    row_dark = is_dark[:, u0:u1].mean(axis=1)
    is_gap_row = row_dark >= 0.62
    is_finger_row = row_dark <= 0.38

    # Extract contiguous gap row bands
    padded = np.concatenate(([False], is_gap_row, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0]
    raw_bands = list(zip(starts.tolist(), ends.tolist()))

    # Keep only gap bands bounded on at least one side (preferring both) by real silicon fingers,
    # and with sensible inter-electrode gap height (0.4 um .. 40 um).
    min_gap_h = max(3, round(0.4 / px_um))
    max_gap_h = round(40.0 / px_um)
    check_pad = max(4, round(6.0 / px_um))
    bands: list[tuple[int, int]] = []
    for v0, v1 in raw_bands:
        gh = v1 - v0
        if not (min_gap_h <= gh <= max_gap_h):
            continue
        has_top_finger = v0 > 0 and bool(
            np.any(is_finger_row[max(0, v0 - check_pad) : v0])
        )
        has_bot_finger = v1 < h and bool(
            np.any(is_finger_row[v1 : min(h, v1 + check_pad)])
        )
        if has_top_finger and has_bot_finger:
            bands.append((v0, v1))
        elif (
            (has_top_finger or has_bot_finger)
            and gh <= round(28.0 / px_um)
            and (v0 <= 2 or v1 >= h - 2)
        ):
            # Allow a gap clipped at top/bottom frame edge
            bands.append((v0, v1))

    return u0, u1, bands, is_dark


def _compute_gap_residual_map(
    img: np.ndarray,
    u0: int,
    u1: int,
    bands: list[tuple[int, int]],
    px_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute combined along-gap & corresponding-gap positive residual map and valid mask."""
    h, w = img.shape
    resid_map = np.zeros((h, w), dtype=np.float32)
    valid_mask = np.zeros((h, w), dtype=bool)
    if not bands or u1 <= u0 + 8:
        return resid_map, valid_mask

    wall_pad = max(1, round(0.08 / px_um))
    win_u = max(15, round(5.0 / px_um) | 1)
    edge_trim = max(2, round(2.5 / px_um))

    # Group bands by similar height (handles narrow sensing gaps & wide spacing gaps separately)
    heights = [v1 - v0 for v0, v1 in bands]
    patches: list[tuple[int, int, np.ndarray]] = []
    patch_meds: list[float] = []
    for v0, v1 in bands:
        ev0 = max(0, v0 - wall_pad)
        ev1 = min(h, v1 + wall_pad)
        sub_p = img[ev0:ev1, u0:u1]
        patches.append((ev0, ev1, sub_p))
        patch_meds.append(
            float(np.median(sub_p[:, ::8] if sub_p.shape[1] >= 128 else sub_p))
        )

    # 1) Along-gap 1D horizontal rolling median cancels gap floor & straight finger walls.
    along_list = [
        patch - _fast_rolling_row_median(patch, win_u) for _, _, patch in patches
    ]

    # 2) Cluster bands by similar height once so cross-gap references run in O(B) instead of O(B^2).
    n_b = len(bands)
    assigned = [False] * n_b
    groups: list[list[int]] = []
    for i in range(n_b):
        if assigned[i]:
            continue
        h0 = heights[i]
        grp = [
            j
            for j in range(n_b)
            if not assigned[j] and 0.68 * h0 <= heights[j] <= 1.45 * h0
        ]
        for j in grp:
            assigned[j] = True
        groups.append(grp)

    for grp in groups:
        if len(grp) < 3:
            for idx in grp:
                ev0, ev1, patch = patches[idx]
                comb = along_list[idx]
                c0 = min(patch.shape[1], edge_trim)
                c1 = max(c0, patch.shape[1] - edge_trim)
                if c1 > c0:
                    resid_map[ev0:ev1, u0 + c0 : u0 + c1] = np.maximum(
                        resid_map[ev0:ev1, u0 + c0 : u0 + c1],
                        np.maximum(0.0, comb[:, c0:c1]),
                    )
                    valid_mask[ev0:ev1, u0 + c0 : u0 + c1] = True
            continue

        h_ref = round(float(np.median([patches[j][2].shape[0] for j in grp])))
        pw = patches[grp[0]][2].shape[1]
        stack = np.empty((len(grp), h_ref, pw), dtype=np.float32)
        for gi, j in enumerate(grp):
            pj = patches[j][2]
            if pj.shape[0] != h_ref:
                pj = cv2.resize(pj, (pw, h_ref), interpolation=cv2.INTER_LINEAR)
            stack[gi] = pj - patch_meds[j]

        m_g = len(grp)
        trim = max(1, round(0.8 / px_um))
        if m_g >= 6:
            # Global + alternating-parity medians cancel repeating finger tips & stator/rotor parity.
            # Requires >= 6 bands so both even and odd subgroups have >= 3 bands (preventing a
            # 2-band subgroup upper median from taking max() and erasing a real particle).
            ref_all = np.partition(stack, m_g // 2, axis=0)[m_g // 2]
            even_s = stack[0::2]
            odd_s = stack[1::2]
            ref_even = np.partition(even_s, len(even_s) // 2, axis=0)[len(even_s) // 2]
            ref_odd = np.partition(odd_s, len(odd_s) // 2, axis=0)[len(odd_s) // 2]
            cs = 8 if pw >= 128 else 1
            re_sub = ref_even[:, ::cs]
            ro_sub = ref_odd[:, ::cs]
            for gi, idx in enumerate(grp):
                ev0, ev1, patch = patches[idx]
                s_sub = stack[gi, :, ::cs]
                de = float(np.mean(np.abs(s_sub - re_sub)))
                do = float(np.mean(np.abs(s_sub - ro_sub)))
                ref_g = np.maximum(ref_even if de <= do else ref_odd, ref_all)
                if patch.shape[0] != h_ref:
                    ref_g = cv2.resize(
                        ref_g, (pw, patch.shape[0]), interpolation=cv2.INTER_LINEAR
                    )
                cross_res = patch - (ref_g + patch_meds[idx])
                comb = np.minimum(along_list[idx], cross_res)
                c0 = min(pw, trim)
                c1 = max(c0, pw - trim)
                if c1 > c0:
                    resid_map[ev0:ev1, u0 + c0 : u0 + c1] = np.maximum(
                        resid_map[ev0:ev1, u0 + c0 : u0 + c1],
                        np.maximum(0.0, comb[:, c0:c1]),
                    )
                    valid_mask[ev0:ev1, u0 + c0 : u0 + c1] = True
        else:
            # Small group (3-5 bands): exact leave-one-out median so a bright particle stays excluded.
            for gi, idx in enumerate(grp):
                ev0, ev1, patch = patches[idx]
                others = np.delete(stack, gi, axis=0)
                ref_g = np.median(others, axis=0).astype(np.float32)
                if patch.shape[0] != h_ref:
                    ref_g = cv2.resize(
                        ref_g, (pw, patch.shape[0]), interpolation=cv2.INTER_LINEAR
                    )
                cross_res = patch - (ref_g + patch_meds[idx])
                comb = np.minimum(along_list[idx], cross_res)
                c0 = min(pw, trim)
                c1 = max(c0, pw - trim)
                if c1 > c0:
                    resid_map[ev0:ev1, u0 + c0 : u0 + c1] = np.maximum(
                        resid_map[ev0:ev1, u0 + c0 : u0 + c1],
                        np.maximum(0.0, comb[:, c0:c1]),
                    )
                    valid_mask[ev0:ev1, u0 + c0 : u0 + c1] = True

    return resid_map, valid_mask


def _detect_gap_particles_in_tile(
    frame: Frame, orientation: str, *, inset_rows: int = 2
) -> list[_ParticleCand]:
    """Detect submicron (< 1 um) particle candidates between electrode fingers in a survey tile."""
    img, step, px_um = _native(frame)
    img = _despike_rows(img)
    transposed = orientation == "vertical"
    work = img.T if transposed else img
    h_w = work.shape[0]

    dark_thr, gap_floor, si_level = _gap_dark_threshold(work)
    u0, u1, bands, is_dark = _extract_horizontal_gaps(work, px_um, dark_thr=dark_thr)
    if not bands:
        return []
    resid_map, valid_mask = _compute_gap_residual_map(work, u0, u1, bands, px_um)
    if not np.any(valid_mask):
        return []
    if inset_rows > 0:
        cand_mask = np.zeros_like(valid_mask, dtype=bool)
        for v0, v1 in bands:
            iv0, iv1 = v0 + inset_rows, v1 - inset_rows
            if iv1 > iv0:
                cand_mask[iv0:iv1, :] = valid_mask[iv0:iv1, :]
        if not np.any(cand_mask):
            return []
    else:
        cand_mask = valid_mask

    # Restrict multi-scale Gaussian blur and noise stats strictly to the active bank ROI.
    v_min = max(0, bands[0][0] - 8)
    v_max = min(h_w, bands[-1][1] + 8)
    r_roi = resid_map[v_min:v_max, u0:u1]
    vm_roi = valid_mask[v_min:v_max, u0:u1]
    cm_roi = cand_mask[v_min:v_max, u0:u1]
    id_roi = is_dark[v_min:v_max, u0:u1]
    w_roi = work[v_min:v_max, u0:u1]

    # Estimate raw noise sigma from horizontal first differences on dark gap floor
    dark_valid = vm_roi & (id_roi > 0)
    if int(dark_valid.sum()) >= 50:
        sub_w = w_roi[::2, :] if w_roi.shape[0] >= 128 else w_roi
        sub_dv = dark_valid[::2, :] if w_roi.shape[0] >= 128 else dark_valid
        diffs = np.abs(np.diff(sub_w, axis=1))
        d_mask = sub_dv[:, :-1] & sub_dv[:, 1:]
        if np.any(d_mask):
            dm_vals = diffs[d_mask]
            if dm_vals.size > 16000:
                dm_vals = dm_vals[:: max(1, dm_vals.size // 16000)]
            raw_sig = 1.4826 * float(np.median(dm_vals)) / math.sqrt(2.0)
        else:
            raw_sig = 1.0
    else:
        raw_sig = 1.0

    # Multi-scale matched Gaussian blob response for 0.15..0.95 um particles
    sigmas_px = tuple(max(0.7, s_um / px_um) for s_um in (0.14, 0.24, 0.38))
    best_z = np.zeros_like(r_roi, dtype=np.float32)
    for sp in sigmas_px:
        k = max(3, math.ceil(3.0 * sp) * 2 + 1)
        sm = cv2.GaussianBlur(r_roi, (k, k), sp)
        med_s, sig_s = _fast_robust_stats(sm[vm_roi])
        floor_sig = max(sig_s, raw_sig / max(1.5, 2.0 * sp))
        inv_f = 1.0 / max(floor_sig, 1e-3)
        z = np.where(cm_roi, (sm - med_s) * inv_f, 0.0)
        np.maximum(best_z, z, out=best_z)

    # Extract compact bright blobs
    seed_thr = 6.0
    grow_thr = 3.5
    blob_mask = ((best_z >= grow_thr) & cm_roi).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(blob_mask)
    si_span = max(si_level - gap_floor, raw_sig * 4.0, 1.0)

    cands: list[_ParticleCand] = []
    for i in range(1, n):
        x, y, bw, bh, _area = stats[i]
        sub_m = lab[y : y + bh, x : x + bw] == i
        sub_z = best_z[y : y + bh, x : x + bw]
        sub_r = r_roi[y : y + bh, x : x + bw]
        z_peak = float(sub_z[sub_m].max())
        if z_peak < seed_thr:
            continue

        # Reject single-pixel hot/shot-noise spikes
        vals_r = sub_r[sub_m]
        if vals_r.size < 2:
            continue
        second = float(np.partition(vals_r, -2)[-2])
        if second < 2.8 * max(raw_sig, 1e-3):
            continue

        # Measure size, aspect, and centroid on the unblurred core (>= 35% peak residual)
        # so high-SNR particles are not rejected by wide Gaussian-blurred z-halos.
        r_peak = float(vals_r.max())
        core_m = sub_m & (sub_r >= 0.35 * r_peak)
        ys, xs = np.where(core_m)
        if ys.size < 2:
            continue

        cw_px = float(xs.max() - xs.min() + 1)
        ch_px = float(ys.max() - ys.min() + 1)
        w_um, h_um = cw_px * px_um, ch_px * px_um
        # Reject long horizontal scan streaks or huge > 1.7 um structures
        if max(w_um, h_um) > 1.75:
            continue
        aspect = max(cw_px, ch_px) / max(1.0, min(cw_px, ch_px))
        if aspect > 3.2 and max(w_um, h_um) > 0.8:
            continue

        # Intensity-weighted centroid on core
        wt = np.maximum(sub_r[ys, xs], 1e-6)
        u_w = float(u0 + x + (xs * wt).sum() / wt.sum())
        v_w = float(v_min + y + (ys * wt).sum() / wt.sum())

        diam_px = max(1.5, 2.0 * math.sqrt(float(ys.size) / math.pi))
        diam_um = diam_px * px_um
        if diam_um > 1.45:
            continue

        # A weak wall ripple can have a high local z score. Require two
        # samples as bright as the silicon contrast to get the full weight.
        contrast_norm = 2.0 * min(1.0, second / si_span)
        compactness = 1.0 / (1.0 + 0.25 * max(0.0, aspect - 1.5))
        score = z_peak * (0.5 + contrast_norm) * compactness

        if transposed:
            u_nat, v_nat = v_w, u_w
        else:
            u_nat, v_nat = u_w, v_w
        u_exp, v_exp = _to_expanded(u_nat, v_nat, step)

        cands.append(
            _ParticleCand(
                frame=frame,
                u=u_exp,
                v=v_exp,
                width_px=diam_px * step,
                diam_um=diam_um,
                score=score,
                z_peak=z_peak,
            )
        )

    cands.sort(key=lambda c: c.score, reverse=True)
    return cands


def _refine_gap_silhouette_center(
    resid: np.ndarray,
    u_init: float,
    v_init: float,
    r_est: float,
    margin: int,
) -> tuple[float, float] | None:
    """Refine submicron particle center via 72-ray outer-silhouette Huber circle fit.

    Walking inward from outside the particle to the outermost 25%-peak crossing on a lightly
    smoothed (sigma=1.5 px) local crop of the unblurred residual anchors on the geometric outer
    boundary instead of interior shading/creases (fixes ~21 nm crease bias on P14 #50).
    """
    h, w = resid.shape
    if r_est < 6.0:
        return None
    pad = math.ceil(2.3 * r_est) + 10
    cy0, cy1 = max(0, int(v_init) - pad), min(h, int(v_init) + pad + 1)
    cx0, cx1 = max(0, int(u_init) - pad), min(w, int(u_init) + pad + 1)
    if cy1 <= cy0 + 8 or cx1 <= cx0 + 8:
        return None
    patch = cv2.GaussianBlur(resid[cy0:cy1, cx0:cx1], (0, 0), 1.5)
    ph, pw = patch.shape
    pu, pv = u_init - cx0, v_init - cy0
    y0, y1 = max(0, int(pv - 1.2 * r_est)), min(ph, int(pv + 1.2 * r_est) + 1)
    x0, x1 = max(0, int(pu - 1.2 * r_est)), min(pw, int(pu + 1.2 * r_est) + 1)
    if y1 <= y0 or x1 <= x0:
        return None
    r_peak = float(patch[y0:y1, x0:x1].max())
    if r_peak <= 0.0:
        return None

    r_out = min(2.1 * r_est, r_est + max(14.0, 0.9 * r_est))
    r_in = max(2.0, 0.25 * r_est)
    if r_out <= r_in + 2.0:
        return None
    rs = np.arange(r_out, r_in - 1e-6, -0.5, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    ys_g = pv + sin_t[:, None] * rs[None, :]
    xs_g = pu + cos_t[:, None] * rs[None, :]
    in_b = (
        (ys_g.min(axis=1) >= 1.0)
        & (ys_g.max(axis=1) < ph - 2.0)
        & (xs_g.min(axis=1) >= 1.0)
        & (xs_g.max(axis=1) < pw - 2.0)
    )
    if int(in_b.sum()) < 48:
        return None
    vals_all = ndimage.map_coordinates(patch, [ys_g, xs_g], order=1, mode="nearest")
    thr = 0.25 * r_peak
    n_outer = max(3, int(0.35 * r_est / 0.5))
    pts: list[tuple[float, float]] = []
    for ti in np.where(in_b)[0]:
        vals = vals_all[ti]
        # Require dark gap floor outside the particle along this ray (skips comb-wall touches).
        if float(vals[:n_outer].min()) >= thr:
            continue
        dark_idx = np.where(vals < thr)[0]
        if dark_idx.size == 0:
            continue
        i0 = int(dark_idx[0])
        hit = np.where(vals[i0:] >= thr)[0]
        if hit.size == 0:
            continue
        j = i0 + int(hit[0])
        if j == 0:
            continue
        v_out, v_in = float(vals[j - 1]), float(vals[j])
        if v_in > v_out:
            frac = (thr - v_out) / (v_in - v_out)
            r_hit = float(rs[j - 1] + frac * (rs[j] - rs[j - 1]))
        else:
            r_hit = float(rs[j])
        pts.append((pu + r_hit * float(cos_t[ti]), pv + r_hit * float(sin_t[ti])))

    if len(pts) < 48:
        return None
    pts_a = np.asarray(pts, dtype=np.float64)
    a_mat = np.column_stack([2.0 * pts_a[:, 0], 2.0 * pts_a[:, 1], np.ones(len(pts_a))])
    b_vec = pts_a[:, 0] ** 2 + pts_a[:, 1] ** 2
    wt = np.ones(len(pts_a), dtype=np.float64)
    cx_p, cy_p, rad_f = pu, pv, r_est
    for _ in range(5):
        sol, *_ = np.linalg.lstsq(a_mat * wt[:, None], b_vec * wt, rcond=None)
        cx_p, cy_p = float(sol[0]), float(sol[1])
        r2 = float(sol[2] + cx_p * cx_p + cy_p * cy_p)
        if r2 <= 4.0:
            return None
        rad_f = math.sqrt(r2)
        res = np.hypot(pts_a[:, 0] - cx_p, pts_a[:, 1] - cy_p) - rad_f
        mad = max(0.5, 1.4826 * float(np.median(np.abs(res))))
        c_h = 1.5 * mad
        wt = np.where(np.abs(res) <= c_h, 1.0, c_h / np.maximum(np.abs(res), 1e-6))

    res_abs = np.abs(np.hypot(pts_a[:, 0] - cx_p, pts_a[:, 1] - cy_p) - rad_f)
    inliers = int((res_abs <= max(1.5, 0.12 * rad_f)).sum())
    med_res = float(np.median(res_abs))
    cx_f, cy_f = cx0 + cx_p, cy0 + cy_p
    shift = math.hypot(cx_f - u_init, cy_f - v_init)
    if (
        inliers < max(42, int(0.75 * len(pts_a)))
        or med_res > max(1.5, 0.08 * rad_f)
        or not (0.75 * r_est <= rad_f <= 1.35 * r_est)
        or shift > 0.45 * r_est
        or not (margin <= cx_f <= w - margin and margin <= cy_f <= h - margin)
    ):
        return None
    return cx_f, cy_f


def _localize_gap_particle_closeup(
    closeup: Frame, orientation: str
) -> _ParticleCand | None:
    """Verify and sub-pixel localize a submicron particle on a high-mag close-up frame."""
    img, step, px_um = _native(closeup)
    img = _despike_rows(img)
    transposed = orientation == "vertical"
    work = img.T if transposed else img
    h, w = work.shape

    dark_thr, gap_floor, si_level = _gap_dark_threshold(work)
    is_dark = (work < dark_thr).astype(np.uint8)

    # Identify gap rows & allow a small wall-touch margin (0.35 um) so wall-stuck particles survive
    row_dark = is_dark.mean(axis=1)
    gap_rows = row_dark >= 0.30
    if not np.any(gap_rows):
        return None
    wall_pad = max(2, round(0.10 / px_um))
    allowed_rows = ndimage.binary_dilation(gap_rows, iterations=wall_pad)

    # 1D horizontal rolling median (3.5 um window >> 1 um particle) on allowed_rows only
    win_u = max(21, round(3.5 / px_um) | 1)
    resid = np.zeros((h, w), dtype=np.float32)
    ar_idx = np.where(allowed_rows)[0]
    if ar_idx.size > 0:
        bg_ar = _fast_rolling_row_median(work[ar_idx], win_u)
        resid[ar_idx] = np.maximum(0.0, work[ar_idx] - bg_ar)

    # Restrict to allowed rows and away from outer 4% border
    mb = max(4, round(0.04 * min(h, w)))
    valid = np.zeros((h, w), dtype=bool)
    valid[allowed_rows, :] = True
    valid[:mb, :] = False
    valid[h - mb :, :] = False
    valid[:, :mb] = False
    valid[:, w - mb :] = False

    # Estimate raw noise on dark gap floor
    dark_valid = valid & (is_dark > 0)
    if int(dark_valid.sum()) >= 100:
        w_rs = work[::2, :] if h >= 128 else work
        dv_rs = dark_valid[::2, :] if h >= 128 else dark_valid
        diffs = np.abs(np.diff(w_rs, axis=1))
        d_mask = dv_rs[:, :-1] & dv_rs[:, 1:]
        if np.any(d_mask):
            dm_vals = diffs[d_mask]
            if dm_vals.size > 16000:
                dm_vals = dm_vals[:: max(1, dm_vals.size // 16000)]
            raw_sig = 1.4826 * float(np.median(dm_vals)) / math.sqrt(2.0)
        else:
            raw_sig = 1.0
    else:
        _, raw_sig = _fast_robust_stats(work[valid])

    # Smooth gently on active row band only to suppress shot noise while preserving submicron edges
    sp = max(1.0, 0.05 / px_um)
    k = max(3, math.ceil(3.0 * sp) * 2 + 1)
    pad_v = k // 2 + 1
    v_lo = max(0, int(ar_idx[0]) - pad_v) if ar_idx.size > 0 else 0
    v_hi = min(h, int(ar_idx[-1]) + pad_v + 1) if ar_idx.size > 0 else h
    sm = np.zeros((h, w), dtype=np.float32)
    sm[v_lo:v_hi] = cv2.GaussianBlur(resid[v_lo:v_hi], (k, k), sp)
    med_s, sig_s = _fast_robust_stats(sm[valid])
    noise_sig = max(sig_s, raw_sig / max(1.5, 1.8 * sp))
    z_map = np.where(valid, (sm - med_s) / max(noise_sig, 1e-3), 0.0).astype(np.float32)

    # Match the measured site. A nearby electrode wall can mimic a
    # particle in a different part of the close-up. 0.9 µm allows over
    # five survey pixels of error even at the widest 750× view.
    search_rad_px = min(0.45 * min(h, w), 0.9 / px_um)
    blob_mask = (z_map >= 4.0).astype(np.uint8)
    blob_mask[~valid] = 0
    # Close tiny internal dimples in particle shading
    k_cl = max(3, round(0.06 / px_um) | 1)
    blob_mask = cv2.morphologyEx(
        blob_mask, cv2.MORPH_CLOSE, np.ones((k_cl, k_cl), np.uint8)
    )

    n, lab, stats, _ = cv2.connectedComponentsWithStats(blob_mask)
    cy, cx = 0.5 * h, 0.5 * w
    si_span = max(si_level - gap_floor, raw_sig * 4.0, 1.0)

    best: _ParticleCand | None = None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 9:
            continue
        sub_m = lab[y : y + bh, x : x + bw] == i
        sub_z = z_map[y : y + bh, x : x + bw]
        sub_r = sm[y : y + bh, x : x + bw]
        z_peak = float(sub_z[sub_m].max())
        if z_peak < 9.5:
            continue

        # Segment particle body at 35% of peak residual above background
        r_peak = float(sub_r[sub_m].max())
        if r_peak < 0.12 * si_span and z_peak < 9.0:
            continue
        core = sub_m & (sub_r >= 0.35 * r_peak)
        ys, xs = np.where(core)
        if ys.size < 6:
            continue

        wt = np.maximum(sub_r[ys, xs], 1e-6)
        u_w = float(x + (xs * wt).sum() / wt.sum())
        v_w = float(y + (ys * wt).sum() / wt.sum())
        dist_px = math.hypot(u_w - cx, v_w - cy)
        if dist_px > search_rad_px:
            continue

        cw_px = float(xs.max() - xs.min() + 1)
        ch_px = float(ys.max() - ys.min() + 1)
        aspect = max(cw_px, ch_px) / max(1.0, min(cw_px, ch_px))
        if aspect > 3.0:
            continue

        equiv_px = 2.0 * math.sqrt(float(ys.size) / math.pi)
        diam_um = equiv_px * px_um
        if not (0.08 <= diam_um <= 1.35):
            continue

        # Verify dark gap pixels actually surround or border the particle
        p0 = max(0, int(v_w - 1.2 * equiv_px))
        p1 = min(h, int(v_w + 1.2 * equiv_px) + 1)
        q0 = max(0, int(u_w - 1.2 * equiv_px))
        q1 = min(w, int(u_w + 1.2 * equiv_px) + 1)
        if float(is_dark[p0:p1, q0:q1].mean()) < 0.15:
            continue

        # Reject comb finger tips: a real gap particle has dark trench floor on BOTH left & right flanks.
        r_lo = max(0, int(v_w - 0.55 * equiv_px))
        r_hi = min(h, int(v_w + 0.55 * equiv_px) + 1)
        fl_lo = max(0, int(u_w - 3.2 * equiv_px))
        fl_hi = max(fl_lo + 1, int(u_w - 1.15 * equiv_px))
        fr_lo = min(w - 1, int(u_w + 1.15 * equiv_px))
        fr_hi = min(w, int(u_w + 3.2 * equiv_px))
        if (
            r_hi > r_lo
            and fl_hi - fl_lo >= 4
            and fr_hi - fr_lo >= 4
            and (
                float(is_dark[r_lo:r_hi, fl_lo:fl_hi].mean()) < 0.25
                or float(is_dark[r_lo:r_hi, fr_lo:fr_hi].mean()) < 0.25
            )
        ):
            continue

        center_weight = math.exp(-1.5 * (dist_px / max(search_rad_px, 1.0)) ** 2)
        score = z_peak * center_weight / (1.0 + 0.25 * max(0.0, aspect - 1.4))

        # Refine particle center with 72-ray outer-silhouette Huber circle fit (removes interior crease bias).
        u_ref, v_ref = u_w, v_w
        sil = _refine_gap_silhouette_center(resid, u_w, v_w, 0.5 * equiv_px, mb)
        if sil is not None:
            u_ref, v_ref = sil

        if transposed:
            u_nat, v_nat = v_ref, u_ref
        else:
            u_nat, v_nat = u_ref, v_ref
        u_exp, v_exp = _to_expanded(u_nat, v_nat, step)
        cand = _ParticleCand(
            frame=closeup,
            u=u_exp,
            v=v_exp,
            width_px=equiv_px * step,
            diam_um=diam_um,
            score=score,
            z_peak=z_peak,
        )
        if best is None or cand.score > best.score:
            best = cand

    return best


def _comb_response(frames: list[Frame]) -> tuple[dict[str, float], dict]:
    """Measure astigmatism from three views at the same focus.

    Each spatial frequency has one unknown specimen amplitude. Project
    the complex measurements onto the signed response of a disc beam.
    Estimate the bank defocus separately from both astigmatism controls.
    """
    if len(frames) != 3:
        raise NoTarget("Three comb exposures required")
    c = frames[0].state["controls"]
    z = []
    knobs = []
    window = np.outer(tukey(384, 0.17), tukey(512, 0.17)).astype(np.float32)
    for f in frames:
        p = f.state["controls"]
        if (
            f.step != 2
            or p != {**c, "stigX": p["stigX"], "stigY": p["stigY"]}
            or f.ro.get("charging")
            or parse_charge_drift_m(f.state) > 30e-9
            or p["detector"] != "etd"
            or p["hv"] != 5000
            or p["spot"] != 3
            or p["mag"] != 2500
            or p["dwell"] != 1.0e-6
        ):
            raise NoTarget("Unmatched bank exposures")
        knobs.append([p["stigX"], p["stigY"]])
        m = _despike_rows(f.image[::2, ::2])
        mean = m.mean()
        if mean <= 0:
            raise NoTarget("Blank electrode image")
        z.append(rfft2((m / mean - 1) * window))
    knobs = np.array(knobs)
    pitch = frames[0].pixel * 2.0e9
    k = 2 * np.pi / pitch
    x, y = np.meshgrid(k * np.fft.rfftfreq(512), k * np.fft.fftfreq(384))
    radial = np.hypot(x, y)
    spectrum = np.stack(z)
    power = np.mean(abs(spectrum) ** 2, axis=0)
    level = np.median(power[radial > 0.345 * k])
    keep = (radial >= 0.0015) & (radial <= 0.008) & (power > 10 * level)
    if keep.sum() < 80:
        raise NoTarget("Insufficient comb signal")
    x, y = x[keep], y[keep]
    data = spectrum[:, keep].astype(complex)
    weight = power[keep].astype(float) ** (-0.25)
    weight /= np.linalg.norm(data * weight)

    def residual(lens):
        # The wall height changes the apparent X astigmatism. Fit this
        # defocus in the same radius units, but only apply the stigmators.
        df = 642.22 * lens[2]
        sx, sy = (642.22 * (knobs - lens[:2])).T
        a = (df - sx)[:, None] * x + sy[:, None] * y
        b = (df + sx)[:, None] * y + sy[:, None] * x
        radius = np.maximum(1.0e-8, np.hypot(a, b))
        m = 2 * j1(radius) / radius * np.exp(-0.5 * (0.2041 * radius) ** 2)
        spec = (data * m).sum(axis=0) / np.maximum(np.sum(m * m, axis=0), 1.0e-10)
        return ((data - m * spec) * weight).ravel().view(float)

    fit = least_squares(
        residual,
        np.r_[knobs.mean(axis=0), 0.0],
        bounds=(-0.95, 0.95),
        ftol=1.0e-7,
        xtol=1.0e-5,
        max_nfev=25,
    )
    cond = float(np.linalg.cond(fit.jac))
    loss = float(2 * fit.cost)
    good = fit.success and cond < 8 and loss < 0.09 and max(abs(fit.x)) < 0.85
    return {"stigX": float(fit.x[0]), "stigY": float(fit.x[1])}, {
        "n": int(keep.sum()),
        "loss": loss,
        "condition": cond,
        "wall_defocus_um": float(fit.x[2] * 642.22 / 3.9634),
        "usable": bool(good),
    }


def _pre_tune_comb(
    banks: list[tuple[float, float, float, float]],
    overview: Frame,
    capture: Callable[..., Frame],
    *,
    triangle: bool = False,
) -> tuple[bool, dict[str, object]]:
    """Align on the electrode bank before surveying its gaps."""
    controls = overview.state.get("controls") or {}
    if "focus" not in controls or "stigX" not in controls or "stigY" not in controls:
        return False, {}
    x0, y0, x1, y1 = banks[0]
    # Aim near the finger-tip edge (both horizontal finger walls AND vertical tips/anchor edges in view).
    sx, sy = _clamp_stage(x0 + 0.12 * (x1 - x0), 0.5 * (y0 + y1))
    extra: dict[str, object] = {}

    def score_frame(fr: Frame) -> float:
        if fr.ro.get("charging") and "lowVac" in (fr.state.get("controls") or {}):
            extra["lowVac"] = True
            extra["pres"] = 45
            extra["detector"] = "lvd"
        img, _, _ = _native(fr)
        return _fast_isotropic_sharpness(_despike_rows(img))

    def grab(**kw: object) -> Frame:
        det = extra.get("detector", "etd")
        cfg = {k: v for k, v in extra.items() if k != "detector"}
        return capture(
            stageX=sx,
            stageY=sy,
            mag=2500.0,
            detector=det,
            hv=5000,
            spot=3,
            res="512x384",
            **cfg,
            **kw,
        )

    focus = float(controls["focus"])
    knobs = {"stigX": float(controls["stigX"]), "stigY": float(controls["stigY"])}
    if triangle:
        # Sample the same field at three stigmator settings 120° apart.
        # The standard survey resets both controls to zero.
        h = 0.18 * math.sqrt(3)
        frames = []
        for x, y in ((-0.36, 0.0), (0.18, h), (0.18, -h)):
            fr = grab(focus=focus, stigX=x, stigY=y, dwell=1e-6)
            if fr.ro.get("charging"):
                score_frame(fr)
                break
            frames.append(fr)
        try:
            fitted, info = _comb_response(frames)
        except NoTarget as err:
            decision(
                "mems.comb_response",
                inputs={"bank": list(banks[0])},
                outputs={"usable": False, "reason": str(err)},
            )
        else:
            decision(
                "mems.comb_response",
                inputs={"bank": list(banks[0])},
                outputs={**fitted, **info},
            )
            if info["usable"]:
                return True, {"focus": focus, **fitted}

    q0 = score_frame(grab(focus=focus, **knobs))
    best_q = q0
    deferred: dict[str, float] = {}
    probed_stigs: list[tuple[float, float]] = [(knobs["stigX"], knobs["stigY"])]

    # Fast 5-frame stigmation (+-0.50 step; extends to +-0.85 only if still below sharp threshold 1200).
    # Focus is intentionally left at the nominal 9915 um plane here: across 17/17 real MEMS runs true
    # focus sits within +-12 um, where 2500x DoF is 4x too shallow and previously overshot focus on #48/#49
    # while downstream practice.py fine_only=True already polishes focus +-12..24 um crisply at 12000x.
    # Interpolate only when the measured peak is bracketed. A nearly flat
    # shoulder can otherwise undo a sharp setting measured on the other axis.
    for axis in ("stigX", "stigY"):
        step = 0.50
        origin = knobs[axis]
        vl = float(np.clip(origin - step, -1.0, 1.0))
        vh = float(np.clip(origin + step, -1.0, 1.0))
        ql = score_frame(grab(focus=focus, **{**knobs, axis: vl}))
        probed_stigs.append(
            (
                vl if axis == "stigX" else knobs["stigX"],
                vl if axis == "stigY" else knobs["stigY"],
            )
        )
        # When -0.50 already lands straight inside a sharp basin (>=1200 and +18% over origin),
        # skip probing the downhill +0.50 opposite side (saves 1 frame on ~50% of runs like P14 #50).
        if ql >= max(1.18 * best_q, 1200.0):
            knobs[axis] = vl
            best_q = ql
            continue
        qh = score_frame(grab(focus=focus, **{**knobs, axis: vh}))
        probed_stigs.append(
            (
                vh if axis == "stigX" else knobs["stigX"],
                vh if axis == "stigY" else knobs["stigY"],
            )
        )
        if max(ql, qh) > best_q * 1.05:
            direction = -1.0 if ql >= qh else 1.0
            cur_v = vl if direction < 0 else vh
            cur_q = max(ql, qh)
            prev_q = best_q
            knobs[axis] = cur_v
            best_q = cur_q
            # Extend once to +-0.85 only when +-0.50 has not yet reached a sharp basin (catches |stig| > 0.65).
            if cur_q < 1200.0:
                ext_step = 0.35
                ext = float(np.clip(cur_v + direction * ext_step, -1.0, 1.0))
                if not math.isclose(ext, cur_v, abs_tol=1e-9):
                    eq = score_frame(grab(focus=focus, **{**knobs, axis: ext}))
                    probed_stigs.append(
                        (
                            ext if axis == "stigX" else knobs["stigX"],
                            ext if axis == "stigY" else knobs["stigY"],
                        )
                    )
                    if eq > best_q * 1.03:
                        knobs[axis] = ext
                        best_q = eq
                    elif prev_q > 0.0 and cur_q >= eq > 0.0:
                        # Non-uniform quadratic vertex through (origin, cur_v, ext); a_q < 0 ensures concavity.
                        x0_q, x1_q, x2_q = origin, cur_v, ext
                        y0_q, y1_q, y2_q = math.log(prev_q), math.log(cur_q), math.log(eq)
                        denom = (x0_q - x1_q) * (x0_q - x2_q) * (x1_q - x2_q)
                        if abs(denom) > 1e-12:
                            a_q = (
                                x2_q * (y1_q - y0_q)
                                + x1_q * (y0_q - y2_q)
                                + x0_q * (y2_q - y1_q)
                            ) / denom
                            if a_q < -1e-6:
                                b_q = (
                                    x2_q * x2_q * (y0_q - y1_q)
                                    + x1_q * x1_q * (y2_q - y0_q)
                                    + x0_q * x0_q * (y1_q - y2_q)
                                ) / denom
                                v_star = float(
                                    np.clip(
                                        -b_q / (2.0 * a_q),
                                        min(origin, ext),
                                        max(origin, ext),
                                    )
                                )
                                deferred[axis] = float(np.clip(v_star, -1.0, 1.0))
        elif (
            ql > 0.0
            and best_q > 0.0
            and qh > 0.0
            and math.isclose(origin - vl, step, abs_tol=1e-9)
            and math.isclose(vh - origin, step, abs_tol=1e-9)
            and best_q >= max(ql, qh)
            and best_q > min(ql, qh)
        ):
            delta = peak(
                math.log(ql),
                math.log(best_q),
                math.log(qh),
                step,
            )
            if abs(delta) > 0.025:
                deferred[axis] = float(np.clip(origin + delta, -1.0, 1.0))

    # Rescue 2D stigmation when 1D axes stayed trapped in a blurred basin (e.g. diagonal hidden stig).
    rescued = False
    if best_q < 1100.0 and (q0 <= 0.0 or best_q < 1.22 * q0):
        target_q = max(1150.0, 1.30 * q0)
        for rx, ry in (
            (0.0, 0.50),
            (0.0, -0.50),
            (0.50, 0.0),
            (-0.50, 0.0),
            (0.35, 0.35),
            (0.35, -0.35),
            (-0.35, 0.35),
            (-0.35, -0.35),
        ):
            if any(math.hypot(rx - px, ry - py) < 0.12 for px, py in probed_stigs):
                continue
            qr = score_frame(grab(focus=focus, stigX=rx, stigY=ry))
            probed_stigs.append((rx, ry))
            if qr > best_q * 1.05:
                knobs["stigX"], knobs["stigY"] = rx, ry
                best_q = qr
                deferred.clear()
                rescued = True
            if best_q >= target_q:
                break
        if rescued and (
            best_q >= 1100.0 or (best_q >= 900.0 and q0 > 0.0 and best_q >= 1.22 * q0)
        ):
            # One compact +-0.18 log-parabola polish around the rescued 2D stigmation peak.
            r_step = 0.18
            for axis in ("stigX", "stigY"):
                origin = knobs[axis]
                vl = float(np.clip(origin - r_step, -1.0, 1.0))
                vh = float(np.clip(origin + r_step, -1.0, 1.0))
                ql = score_frame(grab(focus=focus, **{**knobs, axis: vl}))
                qh = score_frame(grab(focus=focus, **{**knobs, axis: vh}))
                if max(ql, qh) > best_q * 1.03:
                    knobs[axis] = vl if ql >= qh else vh
                    best_q = max(ql, qh)
                elif (
                    ql > 0.0
                    and best_q > 0.0
                    and qh > 0.0
                    and math.isclose(origin - vl, r_step, abs_tol=1e-9)
                    and math.isclose(vh - origin, r_step, abs_tol=1e-9)
                    and best_q >= max(ql, qh)
                    and best_q > min(ql, qh)
                ):
                    delta = peak(math.log(ql), math.log(best_q), math.log(qh), r_step)
                    deferred[axis] = float(np.clip(origin + 0.85 * delta, -1.0, 1.0))

    knobs.update(deferred)
    # Only unlock fine_only=True in practice.py when pre-tuning actually reached a sharp basin
    # (require an absolute sharpness floor >= 900 so shot-noise ratios on blurred frames never pass).
    sharpened = bool(
        best_q >= 1150.0 or (best_q >= 900.0 and q0 > 0.0 and best_q >= 1.28 * q0)
    )
    # Pass tuned column state directly into the first survey tile capture (saves 1 wasted frame!).
    apply_kw: dict[str, object] = {"focus": focus, **knobs}
    if extra.get("lowVac"):
        apply_kw["lowVac"] = False
    decision(
        "mems.gap_pre_tune",
        inputs={"bank0": list(banks[0]), "q0": round(q0, 2)},
        outputs={
            "focus": focus,
            "stigX": round(knobs["stigX"], 3),
            "stigY": round(knobs["stigY"], 3),
            "best_q": round(best_q, 2),
            "rescued": rescued,
            "pre_tuned": sharpened,
        },
    )
    return sharpened, apply_kw


def _verify_gap_candidate(
    cand: _ParticleCand,
    orientation: str,
    capture: Callable[..., Frame],
    v_idx: int,
    *,
    total_to_verify: int = 1,
    is_early: bool = False,
) -> tuple[_ParticleCand | None, bool]:
    """Capture an adaptive-magnification close-up and localize a gap particle candidate."""
    sx, sy = _clamp_stage(*cand.frame.stage_at(cand.u, cand.v))
    px65_um = 0.127e6 / (1024.0 * 6500.0)
    est_w65 = max(cand.diam_um / px65_um, 20.0)
    # Target ~58 px (capped at 14500x) so 0.38-0.44 um particles (like R16 #51 at 0.4239 um) land
    # >=45 px on verify and skip practice.py's redundant Centering frame (41 px -> 13167x).
    verify_mag = float(max(7500, min(14500, round(6500.0 * 58.0 / est_w65))))
    closeup = capture(
        stageX=sx,
        stageY=sy,
        mag=verify_mag,
        detector="etd",
        hv=3000,
        spot=3,
        res="1024x768",
        dwell=1.5e-6,
    )
    used_low_vac = False
    if closeup.ro.get("charging") and "lowVac" in (closeup.state.get("controls") or {}):
        used_low_vac = True
        closeup = capture(
            stageX=sx,
            stageY=sy,
            mag=verify_mag,
            lowVac=True,
            pres=45,
            detector="lvd",
            hv=3000,
            spot=3,
            res="1024x768",
            dwell=1.5e-6,
        )
    hit = _localize_gap_particle_closeup(closeup, orientation)
    verify_inputs = {
        "cand_index": v_idx,
        "is_early": is_early,
        "stage_xy": [sx, sy],
        "mag": verify_mag,
        "survey_score": round(cand.score, 3),
        "survey_diam_um": round(cand.diam_um, 4),
        "closeup_frame_id": _frame_id(closeup),
    }
    if hit is not None:
        early_stop = (hit.z_peak >= 18.0) if is_early else (total_to_verify == 1 or hit.z_peak >= 18.0)
        decision(
            "mems.gap_particle_verify",
            inputs=verify_inputs,
            outputs={
                "verified": True,
                "early_stop": early_stop,
                "u": round(hit.u, 2),
                "v": round(hit.v, 2),
                "diam_um": round(hit.diam_um, 4),
                "width_px": round(hit.width_px, 2),
                "score": round(hit.score, 3),
                "z_peak": round(hit.z_peak, 3),
            },
        )
        return hit, used_low_vac
    decision(
        "mems.gap_particle_verify",
        inputs=verify_inputs,
        outputs={
            "verified": False,
            "reason": "no_particle_localized_in_closeup",
        },
    )
    return None, used_low_vac


def locate(
    overview: Frame, capture: Callable[..., Frame], *, triangle: bool = False
) -> tuple[Target, str]:
    banks, orientation = _find_comb_banks(overview)
    if not banks:
        raise NoTarget("Could not locate SOI MEMS electrode finger banks in overview")

    pre_tuned, pre_tune_kw = _pre_tune_comb(banks, overview, capture, triangle=triangle)

    # 1) Tile both electrode finger banks at adaptive 750-950x ETD (<=4 scans typical vs 6-12 fixed),
    # stopping early on a verified high-confidence interior hit (at most 1 early check).
    survey_mag, tile_centers = _plan_gap_survey_tiles(banks)
    decision(
        "mems.gap_survey_plan",
        inputs={
            "bank_count": len(banks),
            "orientation": orientation,
            "survey_mag": survey_mag,
        },
        outputs={
            "tile_count": len(tile_centers),
            "tile_centers": [list(c) for c in tile_centers],
        },
    )
    survey_tiles: list[Frame] = []
    survey_cands: list[_ParticleCand] = []
    survey_extra: dict[str, object] = {}
    verified: list[_ParticleCand] = []
    early_checked = False
    early_stopped = False
    early_tried_xy: list[tuple[float, float]] = []
    reset_low_vac = False

    last_captured: list[Frame | None] = [None]

    def tracked_capture(**kw: object) -> Frame:
        fr = capture(**kw)
        last_captured[0] = fr
        return fr

    for tile_i, (sx, sy) in enumerate(tile_centers):
        det = survey_extra.get("detector", "etd")
        cfg = {k: v for k, v in survey_extra.items() if k != "detector"}
        if tile_i == 0 and pre_tune_kw:
            cfg = {**pre_tune_kw, **cfg}
        if reset_low_vac and not survey_extra.get("lowVac"):
            cfg = {"lowVac": False, **cfg}
            reset_low_vac = False
        tile = tracked_capture(
            stageX=sx,
            stageY=sy,
            mag=survey_mag,
            detector=det,
            # Keep the 5 kV alignment beam. Twice the dwell on spot 3
            # gives ~41 electrons/pixel versus ~44 on spot 4 at 10 kV.
            hv=5000,
            spot=3,
            res="1024x768",
            dwell=2e-6,
            **cfg,
        )
        if tile.ro.get("charging") and "lowVac" in (tile.state.get("controls") or {}):
            survey_extra["lowVac"] = True
            survey_extra["pres"] = 45
            survey_extra["detector"] = "lvd"
        survey_tiles.append(tile)
        tile_cands = _detect_gap_particles_in_tile(tile, orientation, inset_rows=2)
        survey_cands.extend(tile_cands)

        if (
            not early_checked
            and tile_cands
            and tile_cands[0].score >= 38.0
            and tile_cands[0].z_peak >= 15.0
            and tile_cands[0].score >= 2.2 * tile_cands[0].z_peak
        ):
            top = tile_cands[0]
            early_checked = True
            early_tried_xy.append(top.frame.stage_at(top.u, top.v))
            hit, used_low_vac = _verify_gap_candidate(
                top, orientation, tracked_capture, v_idx=0, total_to_verify=1, is_early=True
            )
            if used_low_vac:
                reset_low_vac = True
            if hit is not None:
                verified.append(hit)
                if hit.z_peak >= 18.0:
                    early_stopped = True
                    decision(
                        "mems.gap_particle_candidates",
                        inputs={
                            "tile_count": tile_i + 1,
                            "orientation": orientation,
                            "raw_count": len(survey_cands),
                        },
                        outputs={
                            "dedup_count": 1,
                            "verify_count": 1,
                            "early_stop": True,
                            "top_candidates": [
                                {
                                    "frame_id": _frame_id(top.frame),
                                    "u": round(top.u, 2),
                                    "v": round(top.v, 2),
                                    "stage_xy": _safe_stage_at(top.frame, top.u, top.v),
                                    "diam_um": round(top.diam_um, 4),
                                    "score": round(top.score, 3),
                                    "z_peak": round(top.z_peak, 3),
                                }
                            ],
                        },
                    )
                    break

    checked_count = 1 if early_checked else 0
    if not early_stopped:
        # Fallback to full band (inset_rows=0) only when 0 interior candidates found across entire survey.
        if not survey_cands:
            for tile in survey_tiles:
                survey_cands.extend(
                    _detect_gap_particles_in_tile(tile, orientation, inset_rows=0)
                )

        survey_cands.sort(key=lambda c: c.score, reverse=True)
        if not survey_cands and not verified:
            decision(
                "mems.gap_particle_candidates",
                inputs={
                    "tile_count": len(tile_centers),
                    "orientation": orientation,
                    "raw_count": 0,
                },
                outputs={
                    "dedup_count": 0,
                    "verify_count": 0,
                    "top_candidates": [],
                    "reason": "no_gap_particle_candidates",
                },
            )
            raise NoTarget(
                "No submicron particle candidate found between electrode fingers"
            )

        # Deduplicate overlapping-tile detections of the same physical particle (within 2 um)
        dedup: list[_ParticleCand] = []
        for cand in survey_cands:
            cx, cy = cand.frame.stage_at(cand.u, cand.v)
            if any(math.hypot(cx - ox, cy - oy) <= 2e-6 for ox, oy in early_tried_xy):
                continue
            if all(
                math.hypot(cx - ox, cy - oy) > 2e-6
                for ox, oy in (d.frame.stage_at(d.u, d.v) for d in dedup)
            ):
                dedup.append(cand)

        # 2) Close-up verification (all 3 post-sweep slots preserved even if an early check missed)
        to_verify = dedup[:3]
        decision(
            "mems.gap_particle_candidates",
            inputs={
                "tile_count": len(tile_centers),
                "orientation": orientation,
                "raw_count": len(survey_cands),
            },
            outputs={
                "dedup_count": len(dedup),
                "verify_count": len(to_verify),
                "top_candidates": [
                    {
                        "frame_id": _frame_id(c.frame),
                        "u": round(c.u, 2),
                        "v": round(c.v, 2),
                        "stage_xy": _safe_stage_at(c.frame, c.u, c.v),
                        "diam_um": round(c.diam_um, 4),
                        "score": round(c.score, 3),
                        "z_peak": round(c.z_peak, 3),
                    }
                    for c in dedup[:6]
                ],
            },
        )

        for v_idx, cand in enumerate(to_verify):
            checked_count += 1
            hit, _ = _verify_gap_candidate(
                cand,
                orientation,
                tracked_capture,
                v_idx=v_idx,
                total_to_verify=len(to_verify),
                is_early=False,
            )
            if hit is not None:
                verified.append(hit)
                if len(to_verify) == 1 or hit.z_peak >= 18.0:
                    break

    if not verified:
        decision(
            "mems.gap_particle_select",
            inputs={"checked_count": checked_count, "verified_count": 0},
            outputs={"selected": False, "reason": "all_candidates_failed_closeup"},
        )
        raise NoTarget("Gap particle candidate failed close-up verification")

    verified.sort(key=lambda c: c.score, reverse=True)
    best = verified[0]
    initial_width_px = best.width_px
    initial_diam_um = best.diam_um
    zoom_12000x_triggered = best.width_px < 18.0
    used_12000x = False

    # 3) If particle is still tiny (< 18 px) and not already at 12000x, take one extra 12000x close-up
    if zoom_12000x_triggered and float(best.frame.ro.get("mag") or 0.0) < 11500.0:
        sx, sy = _clamp_stage(*best.frame.stage_at(best.u, best.v))
        hi = tracked_capture(
            stageX=sx,
            stageY=sy,
            mag=12000.0,
            detector="etd",
            res="1024x768",
            dwell=2e-6,
        )
        hit_hi = _localize_gap_particle_closeup(hi, orientation)
        if hit_hi is not None:
            best = hit_hi
            used_12000x = True

    # Ensure the live microscope is actually positioned on best.frame (e.g. if a weak early hit
    # won after subsequent survey/verify captures moved the stage/mag elsewhere).
    if best.frame is not last_captured[0]:
        sx, sy = _clamp_stage(*best.frame.stage_at(best.u, best.v))
        best_ctrl = best.frame.state.get("controls") or {}
        reacq_mag = float(best.frame.ro.get("mag") or best_ctrl.get("mag") or 9500.0)
        reacq_det = str(best.frame.ro.get("detector") or best_ctrl.get("detector") or "etd")
        reacq_kw: dict[str, object] = {
            "stageX": sx,
            "stageY": sy,
            "mag": reacq_mag,
            "detector": reacq_det,
            "hv": 3000,
            "spot": 3,
            "res": "1024x768",
            "dwell": 1.5e-6,
        }
        if "lowVac" in best_ctrl:
            lv = bool(best.frame.ro.get("lowVac", best_ctrl.get("lowVac", False)))
            reacq_kw["lowVac"] = lv
            if lv:
                reacq_kw["pres"] = 45
        reacq = tracked_capture(**reacq_kw)
        if reacq.ro.get("charging") and "lowVac" in (reacq.state.get("controls") or {}):
            reacq = tracked_capture(
                stageX=sx,
                stageY=sy,
                mag=reacq_mag,
                lowVac=True,
                pres=45,
                detector="lvd",
                hv=3000,
                spot=3,
                res="1024x768",
                dwell=1.5e-6,
            )
        hit_re = _localize_gap_particle_closeup(reacq, orientation)
        if hit_re is not None:
            best = hit_re
        else:
            best = _ParticleCand(
                frame=reacq,
                u=512.0,
                v=384.0,
                width_px=best.width_px,
                diam_um=best.diam_um,
                score=best.score,
                z_peak=best.z_peak,
            )

    final_width_px = float(max(1.0, best.width_px))
    decision(
        "mems.gap_particle_select",
        inputs={
            "verified_count": len(verified),
            "initial_width_px": round(initial_width_px, 2),
            "initial_diam_um": round(initial_diam_um, 4),
            "zoom_12000x_triggered": zoom_12000x_triggered,
        },
        outputs={
            "selected": True,
            "used_12000x": used_12000x,
            "frame_id": _frame_id(best.frame),
            "u": round(best.u, 2),
            "v": round(best.v, 2),
            "diam_um": round(best.diam_um, 4),
            "width_px": round(final_width_px, 2),
            "score": round(best.score, 3),
            "z_peak": round(best.z_peak, 3),
        },
    )
    return Target(
        frame=best.frame,
        u=best.u,
        v=best.v,
        width=final_width_px,
        value=None,
        pre_tuned=pre_tuned,
    ), orientation


def focus_gap(
    target: Target, orientation: str, capture: Callable[..., Frame]
) -> tuple[Target, bool]:
    """Resolve a local lens update, then measure the particle on the final image."""
    f = target.frame
    c = f.state["controls"]
    if (
        not target.pre_tuned
        or f.step != 1
        or c["detector"] != "etd"
        or c["hv"] != 3000
        or c["spot"] != 3
        or c["dwell"] != 1.5e-6
        or f.ro.get("charging")
        or parse_charge_drift_m(f.state) > 30e-9
        or target.width < 30
        or math.hypot(target.u - 512, target.v - 384) > 50
    ):
        return target, False

    stage("Gap focus")
    minus = capture(focus=c["focus"] - 12e-6)
    if minus.ro.get("charging") or parse_charge_drift_m(minus.state) > 30e-9:
        return target, False
    plus = capture(focus=c["focus"] + 12e-6)
    try:
        settings = gap_correction(minus, plus)
    except NoTarget as exc:
        reason = str(exc)
    else:
        # A large survey offset would otherwise cost a separate centering frame.
        if math.hypot(target.u - 512, target.v - 384) > max(10, target.width / 5):
            settings["stageX"], settings["stageY"] = _clamp_stage(*target.xy)
        view = capture(**settings)
        hit = _localize_gap_particle_closeup(view, orientation)
        expected = target.at(view)
        if (
            hit is not None
            and hit.width_px >= 15
            and math.hypot(hit.u - 512, hit.v - 384) <= max(12, hit.width_px / 4)
            and not view.ro.get("charging")
            and parse_charge_drift_m(view.state) <= 30e-9
            and math.hypot(hit.u - expected.u, hit.v - expected.v) <= target.width / 4
        ):
            refined = Target(view, hit.u, hit.v, hit.width_px, pre_tuned=True)
            if quality(refined) > max(100., 0.8 * quality(target)):
                return refined, True
        reason = "Could not confirm a sharp particle at the measured site"
    # Return the last verified target. The caller can discharge the field
    # before restoring it for conventional focusing.
    decision("gap.repeat", inputs={"reason": reason}, outputs={})
    return target, False
