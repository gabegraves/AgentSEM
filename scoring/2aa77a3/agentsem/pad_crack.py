"""Task-specific SEM analysis for pad-crack."""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np
from scipy import ndimage

from .decisions import decision
from .mems import (
    _HFW_AT_1X,
    _clamp_stage,
    _CrackCand,
    _find_mems_cavity,
    _frame_id,
    _nat_box_from_stage,
    _native,
    _pack_boxes_into_tiles,
    _robust_stats,
    _safe_stage_at,
    _segment_pads,
    _stage_box_from_nat,
    _to_expanded,
)
from .model import OBLIQUE, Frame, NoTarget, Target, parse_charge_drift_m, rotate


def _refine_pad_interior_mask(
    img: np.ndarray,
    pad_nat_box: tuple[float, float, float, float],
    px_um: float,
    erode_um: float = 6.5,
) -> np.ndarray:
    """Refine a pad's solid interior mask on a survey tile, eroding away edges/bevels."""
    h, w = img.shape
    margin = round(12.0 / px_um)
    x0 = max(0, math.floor(pad_nat_box[0]) - margin)
    y0 = max(0, math.floor(pad_nat_box[1]) - margin)
    x1 = min(w, math.ceil(pad_nat_box[2]) + margin)
    y1 = min(h, math.ceil(pad_nat_box[3]) + margin)
    mask = np.zeros((h, w), dtype=bool)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return mask

    # Fallback shrunk overview box
    erode_px = max(2, round(erode_um / px_um))
    fx0 = max(0, round(pad_nat_box[0]) + erode_px)
    fy0 = max(0, round(pad_nat_box[1]) + erode_px)
    fx1 = min(w, round(pad_nat_box[2]) - erode_px)
    fy1 = min(h, round(pad_nat_box[3]) - erode_px)

    # Estimate inside vs outside intensity in ROI
    roi = img[y0:y1, x0:x1]
    ix0 = max(0, round(pad_nat_box[0]) + erode_px - x0)
    iy0 = max(0, round(pad_nat_box[1]) + erode_px - y0)
    ix1 = min(roi.shape[1], round(pad_nat_box[2]) - erode_px - x0)
    iy1 = min(roi.shape[0], round(pad_nat_box[3]) - erode_px - y0)

    if ix1 > ix0 + 4 and iy1 > iy0 + 4:
        in_med = float(np.median(roi[iy0:iy1, ix0:ix1]))
        border = np.ones(roi.shape, dtype=bool)
        bx0 = max(0, round(pad_nat_box[0]) - 2 - x0)
        by0 = max(0, round(pad_nat_box[1]) - 2 - y0)
        bx1 = min(roi.shape[1], round(pad_nat_box[2]) + 2 - x0)
        by1 = min(roi.shape[0], round(pad_nat_box[3]) + 2 - y0)
        border[by0:by1, bx0:bx1] = False
        out_vals = roi[border]
        if out_vals.size >= 20:
            out_med, out_sig = _robust_stats(out_vals)
            if in_med - out_med > max(2.0 * out_sig, 1e-2):
                thr = 0.5 * (in_med + out_med)
                sm = cv2.GaussianBlur(roi, (5, 5), 1.2)
                raw = (sm > thr).astype(np.uint8)
                # Close & fill internal holes so a dark crack inside the pad stays inside!
                k_cl = max(3, round(5.0 / px_um) | 1)
                raw = cv2.morphologyEx(
                    raw, cv2.MORPH_CLOSE, np.ones((k_cl, k_cl), np.uint8)
                )
                raw = ndimage.binary_fill_holes(raw).astype(np.uint8)
                # Keep component covering pad center
                _n, lab, _stats, _ = cv2.connectedComponentsWithStats(raw)
                cy_r = round(0.5 * (iy0 + iy1))
                cx_r = round(0.5 * (ix0 + ix1))
                lbl = (
                    int(lab[cy_r, cx_r])
                    if 0 <= cy_r < raw.shape[0] and 0 <= cx_r < raw.shape[1]
                    else 0
                )
                if lbl > 0:
                    comp = (lab == lbl).astype(np.uint8)
                    # Open slightly to clip any entering gold trace
                    k_tr = max(3, round(24.0 / px_um) | 1)
                    comp = cv2.morphologyEx(
                        comp, cv2.MORPH_OPEN, np.ones((k_tr, k_tr), np.uint8)
                    )
                    if comp.sum() > 0:
                        k_er = 2 * erode_px + 1
                        eroded = cv2.erode(
                            comp,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)),
                        )
                        if eroded.sum() >= 100:
                            mask[y0:y1, x0:x1] = eroded > 0
                            return mask

    if fx1 > fx0 + 6 and fy1 > fy0 + 6:
        mask[fy0:fy1, fx0:fx1] = True
    return mask


def _oriented_dark_valley_kernel(
    sigma_p: float, sigma_l: float, theta: float
) -> np.ndarray:
    """Zero-mean oriented second-derivative Gaussian: positive on dark linear valleys."""
    rad = max(3, math.ceil(2.8 * sigma_l))
    ax = np.arange(-rad, rad + 1, dtype=np.float32)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    c, s = math.cos(theta), math.sin(theta)
    r = xx * c + yy * s  # perpendicular to crack
    t = -xx * s + yy * c  # parallel to crack
    sp2 = sigma_p * sigma_p
    sl2 = sigma_l * sigma_l
    g_p = np.exp(-0.5 * (r * r) / sp2)
    g_l = np.exp(-0.5 * (t * t) / sl2)
    # +G''(r) = ((r^2 / sp^2) - 1) * g_p: negative at r=0 (dark core), positive on flanks
    k = ((r * r) / sp2 - 1.0) * g_p * g_l
    k -= k.mean()
    norm = float(np.abs(k).sum())
    if norm > 0:
        k /= norm
    return k.astype(np.float32)


def _oriented_crack_response(
    img: np.ndarray,
    sigmas_px: tuple[float, ...],
    n_angles: int = 8,
) -> np.ndarray:
    """Multi-scale, multi-angle dark-valley response map."""
    best = np.zeros_like(img, dtype=np.float32)
    for sp in sigmas_px:
        sl = 3.2 * sp
        scale_best = np.full_like(img, -1e9, dtype=np.float32)
        for a in range(n_angles):
            theta = math.pi * a / n_angles
            kern = _oriented_dark_valley_kernel(sp, sl, theta)
            resp = cv2.filter2D(img, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT101)
            np.maximum(scale_best, resp, out=scale_best)
        np.maximum(best, scale_best, out=best)
    return np.maximum(0.0, best)


def _crack_midpoint_and_span(
    comp_mask: np.ndarray, resp: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (u_mid, v_mid, length_px, aspect) with midpoint lying on the crack core."""
    ys, xs = np.where(comp_mask)
    w = np.maximum(resp[ys, xs], 1e-6).astype(np.float64)
    w_sum = float(w.sum())
    mx = float((xs * w).sum() / w_sum)
    my = float((ys * w).sum() / w_sum)

    dx = xs.astype(np.float64) - mx
    dy = ys.astype(np.float64) - my
    cov_xx = float((w * dx * dx).sum() / w_sum)
    cov_xy = float((w * dx * dy).sum() / w_sum)
    cov_yy = float((w * dy * dy).sum() / w_sum)
    tr = cov_xx + cov_yy
    det = max(0.0, cov_xx * cov_yy - cov_xy * cov_xy)
    disc = math.sqrt(max(0.0, 0.25 * tr * tr - det))
    lam1 = max(1e-6, 0.5 * tr + disc)
    lam2 = max(1e-6, 0.5 * tr - disc)
    aspect = math.sqrt(lam1 / max(lam2, 0.25))

    # Major eigenvector
    if abs(cov_xy) > 1e-9:
        vx, vy = lam1 - cov_yy, cov_xy
    elif cov_xx >= cov_yy:
        vx, vy = 1.0, 0.0
    else:
        vx, vy = 0.0, 1.0
    vn = math.hypot(vx, vy)
    vx, vy = vx / vn, vy / vn

    proj = dx * vx + dy * vy
    length_px = float(proj.max() - proj.min()) + 1.0

    # Place midpoint directly ON the crack core at the median coordinate along the major axis
    p_mid = 0.5 * (float(proj.min()) + float(proj.max()))
    band = np.abs(proj - p_mid) <= max(2.0, 0.12 * length_px)
    if np.any(band):
        bw = w[band]
        u_mid = float((xs[band] * bw).sum() / bw.sum())
        v_mid = float((ys[band] * bw).sum() / bw.sum())
    else:
        idx = int(np.argmin(np.abs(proj - p_mid)))
        u_mid, v_mid = float(xs[idx]), float(ys[idx])
    return u_mid, v_mid, length_px, aspect


def _extract_crack_candidates(
    frame: Frame,
    img: np.ndarray,
    step: int,
    px_um: float,
    interior_mask: np.ndarray,
    resp: np.ndarray,
    resp_med: float,
    resp_sig: float,
    min_len_um: float,
    min_z: float,
    center_bias: bool = False,
) -> list[_CrackCand]:
    """Extract dark-cored elongated crack candidates inside `interior_mask`."""
    if not np.any(interior_mask):
        return []
    z_map = np.where(
        interior_mask, (resp - resp_med) / max(resp_sig, 1e-3), 0.0
    ).astype(np.float32)

    # Local pad background to confirm genuine dark core (rejects bright fibres/dust)
    k_bg = max(7, round(6.0 / px_um) | 1)
    local_bg = cv2.GaussianBlur(img, (k_bg, k_bg), k_bg / 4.0)
    pad_vals = img[interior_mask]
    _, pad_sig = _robust_stats(pad_vals)
    dark_depth = (local_bg - img) / max(pad_sig, 1e-3)

    seed_thr = max(min_z, 4.5)
    grow_thr = max(3.0, 0.58 * seed_thr)
    grow_mask = (z_map >= grow_thr).astype(np.uint8)
    # Bridge tiny 1-2 px gaps along jagged cracks
    grow_mask = cv2.morphologyEx(grow_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    grow_mask[~interior_mask] = 0

    n, lab, stats, _ = cv2.connectedComponentsWithStats(grow_mask)
    cands: list[_CrackCand] = []
    h, w = img.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 5:
            continue
        sub_mask = lab[y : y + bh, x : x + bw] == i
        sub_z = z_map[y : y + bh, x : x + bw]
        sub_dark = dark_depth[y : y + bh, x : x + bw]
        z_peak = float(sub_z[sub_mask].max())
        if z_peak < seed_thr:
            continue
        # Confirm dark trench core (not bright dust/fibre)
        core_mask = sub_mask & (sub_z >= 0.55 * z_peak)
        core_dark_p75 = float(np.percentile(sub_dark[core_mask], 75))
        if core_dark_p75 < 1.2:
            continue

        u_loc, v_loc, length_px, aspect = _crack_midpoint_and_span(sub_mask, sub_z)
        length_um = length_px * px_um
        if length_um < min_len_um or aspect < 2.1:
            continue
        # Reject diffuse blobs that fill their whole bounding box (grains/stains)
        density = float(area) / max(1.0, float(length_px * length_px))
        if density > 0.45 and aspect < 2.6:
            continue

        u_nat, v_nat = x + u_loc, y + v_loc
        u_exp, v_exp = _to_expanded(u_nat, v_nat, step)
        z_p90 = float(np.percentile(sub_z[sub_mask], 90))
        dark_factor = min(3.0, max(0.5, core_dark_p75 / 2.0))
        score = (
            z_p90
            * math.sqrt(min(length_um, 25.0))
            * (min(aspect, 8.0) ** 0.35)
            * dark_factor
        )
        if center_bias:
            dist_frac = math.hypot((u_nat - 0.5 * w) / w, (v_nat - 0.5 * h) / h)
            if dist_frac > 0.42:
                continue
            score *= math.exp(-2.5 * dist_frac * dist_frac)

        cands.append(
            _CrackCand(
                frame=frame,
                u=u_exp,
                v=v_exp,
                length_px=length_px * step,
                length_um=length_um,
                score=score,
                z_peak=z_peak,
                aspect=aspect,
            )
        )
    cands.sort(key=lambda c: c.score, reverse=True)
    return cands


def _closeup_pad_mask(img: np.ndarray, px_um: float) -> np.ndarray:
    """Exclude any visible outer pad edge / dark substrate near frame borders on a close-up."""
    h, w = img.shape
    border_px = max(6, round(1.0 / px_um))
    # Check if outer substrate (significantly darker than central gold plateau) appears in frame
    cy0, cy1 = h // 4, 3 * h // 4
    cx0, cx1 = w // 4, 3 * w // 4
    center_med, center_sig = _robust_stats(img[cy0:cy1, cx0:cx1])
    low_thr = center_med - max(4.0 * center_sig, 0.22 * max(center_med, 1.0))

    # Only mask large dark exterior regions touching the image border (not an interior crack!)
    sm = cv2.GaussianBlur(img, (9, 9), 2.5)
    dark_ext = (sm < low_thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark_ext)
    exterior = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h
        if touches_border and area > 0.04 * h * w:
            exterior[lab == i] = 1

    mask = np.ones((h, w), dtype=bool)
    if exterior.any():
        k_dil = max(7, round(5.0 / px_um) | 1)
        dil = cv2.dilate(exterior, np.ones((k_dil, k_dil), np.uint8))
        mask &= dil == 0
    mask[:border_px, :] = False
    mask[h - border_px :, :] = False
    mask[:, :border_px] = False
    mask[:, w - border_px :] = False
    return mask


def _solve_pad_crack(overview: Frame, capture: Callable[..., Frame]) -> Target:
    ov_img, ov_step, ov_px_um = _native(overview)
    cav_nat = _find_mems_cavity(ov_img, ov_px_um)
    cav_stage = (
        _stage_box_from_nat(overview, ov_step, *cav_nat)
        if cav_nat is not None
        else None
    )
    decision(
        "mems.cavity_landmark",
        inputs={
            "task": "try-hunt-pad-crack",
            "frame_id": _frame_id(overview),
            "px_um": round(ov_px_um, 4),
        },
        outputs={
            "found": cav_nat is not None,
            "nat_box": list(cav_nat) if cav_nat is not None else None,
            "stage_box": list(cav_stage) if cav_stage is not None else None,
        },
    )

    # 1) Segment gold pads using BSE overview (reuse overview directly if already BSE at >=10 kV)
    st = overview.ro["stage"]
    orig_hv = float(overview.ro.get("hv", 15000.0))
    if overview.ro.get("detector") == "bse" and orig_hv >= 10000.0:
        bse = overview
    else:
        bse_kwargs: dict[str, object] = {
            "stageX": float(st["x"]),
            "stageY": float(st["y"]),
            "mag": 100.0,
            "detector": "bse",
            "res": "512x384",
        }
        if orig_hv < 10000.0:
            bse_kwargs["hv"] = 15000.0
        bse = capture(**bse_kwargs)

    bse_pads = _segment_pads(bse, cavity_stage_box=cav_stage, prefer_bse=True)
    pads = bse_pads
    pad_source = "bse"
    if not pads:
        pads = _segment_pads(overview, cavity_stage_box=cav_stage, prefer_bse=False)
        pad_source = "etd_fallback" if pads else "none"
    decision(
        "mems.segment_pads",
        inputs={
            "bse_frame_id": _frame_id(bse),
            "overview_frame_id": _frame_id(overview),
            "has_cavity_excl": cav_stage is not None,
        },
        outputs={
            "source": pad_source,
            "bse_pad_count": len(bse_pads),
            "pad_count": len(pads),
            "pads_stage": [list(b) for b in pads],
        },
    )
    if not pads:
        raise NoTarget("No gold contact pads found in overview")

    # 2) Pack pads into minimal 400x ETD survey tiles (1024x768 -> 0.31 um/px)
    survey_mag = 400.0
    tile_plan = _pack_boxes_into_tiles(pads, mag=survey_mag, margin_frac=0.14)
    decision(
        "mems.pad_survey_plan",
        inputs={"pad_count": len(pads), "survey_mag": survey_mag},
        outputs={
            "tile_count": len(tile_plan),
            "tiles": [
                {"stage_xy": [sx, sy], "pad_count": len(group)}
                for sx, sy, group in tile_plan
            ],
        },
    )
    tile_records: list[
        tuple[Frame, np.ndarray, int, float, list[tuple[np.ndarray, np.ndarray]]]
    ] = []
    pooled_resp: list[np.ndarray] = []

    for idx, (sx, sy, group) in enumerate(tile_plan):
        cap_kwargs: dict[str, object] = {
            "stageX": sx,
            "stageY": sy,
            "mag": survey_mag,
            "detector": "etd",
            "res": "1024x768",
            "dwell": 1e-6,
        }
        if idx == 0 and orig_hv < 10000.0:
            cap_kwargs["hv"] = orig_hv
        tile = capture(**cap_kwargs)
        t_img, t_step, t_px_um = _native(tile)

        pad_entries: list[tuple[np.ndarray, np.ndarray]] = []
        for pbox in group:
            p_nat = _nat_box_from_stage(tile, t_step, pbox)
            imask = _refine_pad_interior_mask(t_img, p_nat, t_px_um, erode_um=6.5)
            if not np.any(imask):
                continue
            ys, xs = np.where(imask)
            pad_m = 18
            ry0, ry1 = (
                max(0, int(ys.min()) - pad_m),
                min(t_img.shape[0], int(ys.max()) + pad_m + 1),
            )
            rx0, rx1 = (
                max(0, int(xs.min()) - pad_m),
                min(t_img.shape[1], int(xs.max()) + pad_m + 1),
            )
            sub_resp = _oriented_crack_response(
                t_img[ry0:ry1, rx0:rx1], sigmas_px=(1.0, 2.0, 3.2)
            )
            full_resp = np.zeros_like(t_img, dtype=np.float32)
            full_resp[ry0:ry1, rx0:rx1] = sub_resp
            pad_entries.append((imask, full_resp))
            pooled_resp.append(full_resp[imask])

        tile_records.append((tile, t_img, t_step, t_px_um, pad_entries))

    if not pooled_resp:
        decision(
            "mems.pad_crack_candidates",
            inputs={"tile_count": len(tile_records)},
            outputs={
                "pad_interiors": 0,
                "candidate_count": 0,
                "reason": "no_inspectable_pad_interiors",
            },
        )
        raise NoTarget("No inspectable gold pad interiors found")

    # Cross-pad background normalization: suppresses grain and stress texture common to all pads
    all_resp = np.concatenate(pooled_resp)
    g_med, g_sig = _robust_stats(all_resp)

    survey_cands: list[_CrackCand] = []
    for tile, t_img, t_step, t_px_um, pad_entries in tile_records:
        for imask, resp in pad_entries:
            l_med, l_sig = _robust_stats(resp[imask])
            # Use the stricter of global and local background dispersion
            r_med = max(g_med, l_med)
            r_sig = max(g_sig, l_sig)
            survey_cands.extend(
                _extract_crack_candidates(
                    tile,
                    t_img,
                    t_step,
                    t_px_um,
                    imask,
                    resp,
                    resp_med=r_med,
                    resp_sig=r_sig,
                    min_len_um=2.0,
                    min_z=5.2,
                )
            )

    survey_cands.sort(key=lambda c: c.score * c.length_um, reverse=True)
    to_verify = [survey_cands[0]] if survey_cands else []
    if (
        len(survey_cands) > 1
        and survey_cands[1].score * survey_cands[1].length_um
        >= 0.65 * survey_cands[0].score * survey_cands[0].length_um
    ):
        to_verify.append(survey_cands[1])
    decision(
        "mems.pad_crack_candidates",
        inputs={
            "tile_count": len(tile_records),
            "pad_interiors": len(pooled_resp),
            "global_resp_med": round(g_med, 3),
            "global_resp_sig": round(g_sig, 3),
        },
        outputs={
            "candidate_count": len(survey_cands),
            "verify_count": len(to_verify),
            "top_candidates": [
                {
                    "frame_id": _frame_id(c.frame),
                    "u": round(c.u, 2),
                    "v": round(c.v, 2),
                    "stage_xy": _safe_stage_at(c.frame, c.u, c.v),
                    "length_um": round(c.length_um, 3),
                    "score": round(c.score, 3),
                    "z_peak": round(c.z_peak, 3),
                    "aspect": round(c.aspect, 3),
                }
                for c in survey_cands[:6]
            ],
        },
    )
    if not survey_cands:
        raise NoTarget("No crack candidate detected in any gold pad interior")

    # 3) Close-up verification on top candidate (and runner-up if close or if #1 fails)
    verified: list[_CrackCand] = []
    for v_idx, cand in enumerate(to_verify):
        sx, sy = _clamp_stage(*cand.frame.stage_at(cand.u, cand.v))
        target_hfw = max(28e-6, min(70e-6, 5.5 * cand.length_um * 1e-6))
        zoom_mag = round(min(4500.0, max(1800.0, _HFW_AT_1X / target_hfw)), 1)
        closeup = capture(
            stageX=sx,
            stageY=sy,
            mag=zoom_mag,
            detector="etd",
            res="1024x768",
            dwell=2e-6,
        )
        c_img, c_step, c_px_um = _native(closeup)
        cmask = _closeup_pad_mask(c_img, c_px_um)
        verify_inputs = {
            "cand_index": v_idx,
            "stage_xy": [sx, sy],
            "zoom_mag": zoom_mag,
            "survey_score": round(cand.score, 3),
            "survey_length_um": round(cand.length_um, 3),
            "closeup_frame_id": _frame_id(closeup),
        }
        if not np.any(cmask):
            decision(
                "mems.pad_crack_verify",
                inputs=verify_inputs,
                outputs={"verified": False, "reason": "empty_closeup_pad_mask"},
            )
            continue
        c_resp = _oriented_crack_response(c_img, sigmas_px=(1.5, 3.0, 5.5))
        c_med, c_sig = _robust_stats(c_resp[cmask])
        hits = _extract_crack_candidates(
            closeup,
            c_img,
            c_step,
            c_px_um,
            cmask,
            c_resp,
            resp_med=c_med,
            resp_sig=c_sig,
            min_len_um=1.2,
            min_z=5.5,
            center_bias=True,
        )
        # Enforce survey-to-closeup position and scale consistency so an unrelated pad border cannot hijack verification.
        max_shift_m = max(5.0e-6, 0.50 * cand.length_um * 1e-6)
        consistent_hits = []
        for h in hits:
            hx, hy = closeup.stage_at(h.u, h.v)
            if (
                math.hypot(hx - sx, hy - sy) <= max_shift_m
                and 0.40 * cand.length_um <= h.length_um <= 2.2 * cand.length_um
            ):
                consistent_hits.append(h)
        hits = consistent_hits
        if hits:
            early_stop = len(to_verify) == 1 or hits[0].z_peak >= 8.5
            decision(
                "mems.pad_crack_verify",
                inputs=verify_inputs,
                outputs={
                    "verified": True,
                    "hit_count": len(hits),
                    "early_stop": early_stop,
                    "best": {
                        "u": round(hits[0].u, 2),
                        "v": round(hits[0].v, 2),
                        "length_um": round(hits[0].length_um, 3),
                        "length_px": round(hits[0].length_px, 2),
                        "score": round(hits[0].score, 3),
                        "z_peak": round(hits[0].z_peak, 3),
                        "aspect": round(hits[0].aspect, 3),
                    },
                },
            )
            verified.append(hits[0])
            # Stop early if first candidate verified decisively and no close runner-up
            if early_stop:
                break
        else:
            decision(
                "mems.pad_crack_verify",
                inputs=verify_inputs,
                outputs={
                    "verified": False,
                    "reason": "no_crack_detected_in_closeup",
                    "resp_med": round(c_med, 3),
                    "resp_sig": round(c_sig, 3),
                },
            )

    if not verified:
        decision(
            "mems.pad_crack_select",
            inputs={"checked_count": len(to_verify), "verified_count": 0},
            outputs={"selected": False, "reason": "all_candidates_failed_closeup"},
        )
        raise NoTarget("Crack candidate failed close-up verification")

    verified.sort(key=lambda c: c.score, reverse=True)
    best = verified[0]
    width = float(best.length_px)
    decision(
        "mems.pad_crack_select",
        inputs={"checked_count": v_idx + 1, "verified_count": len(verified)},
        outputs={
            "selected": True,
            "frame_id": _frame_id(best.frame),
            "u": round(best.u, 2),
            "v": round(best.v, 2),
            "length_um": round(best.length_um, 3),
            "width_px": round(width, 2),
            "score": round(best.score, 3),
            "z_peak": round(best.z_peak, 3),
            "aspect": round(best.aspect, 3),
        },
    )
    return Target(frame=best.frame, u=best.u, v=best.v, width=width, value=None)


def find_trench(frame: Frame, pads: list) -> Target | None:
    """Look for a single extended BSE dip inside a measured metal pad."""
    img, step, px = _native(frame)
    best, score = None, 0.0
    border = max(2, round(6.5 / px))
    for pad in pads:
        x0, y0, x1, y1 = map(round, _nat_box_from_stage(frame, step, pad))
        x0, y0 = max(0, x0) + border, max(0, y0) + border
        x1, y1 = min(img.shape[1], x1) - border, min(img.shape[0], y1) - border
        if min(x1 - x0, y1 - y0) < 8:
            continue
        tile = img[y0:y1, x0:x1]
        level, noise = _robust_stats(tile)
        dark = tile < level - max(3 * noise, 0.15 * level)
        # An edge-on trench can occupy just one scan line. Bridge a single
        # weaker dip only between two dark samples on each side of it.
        bridge = np.zeros_like(dark)
        for line, out in ((dark, bridge), (dark.T, bridge.T)):
            out[:, 2:-2] |= line[:, :-4] & line[:, 1:-3] & line[:, 3:-1] & line[:, 4:]
        mask = dark | (bridge & (tile < level - max(2 * noise, 0.10 * level)))
        _, labels, stats, centers = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8)
        )
        for i, (_, _, w, h, area) in enumerate(stats[1:], 1):
            length = max(w, h)
            if length * px < 11 or min(w, h) > length * 0.35 or area < 5:
                continue
            rank = (
                length * (level - float(np.median(tile[labels == i]))) / max(50, level)
            )
            if rank > score:
                x, y = centers[i]
                u, v = _to_expanded(x0 + x, y0 + y, step)
                best, score = Target(frame, u, v, float(length * step)), rank
    return best


def _smooth_line(data, sigma):
    row = np.ascontiguousarray(data, dtype=np.float32).reshape(1, -1)
    return cv2.GaussianBlur(row, (0, 1), sigma).ravel()


def _crossings(signal, center, level):
    outside = np.flatnonzero(signal < level)
    if (
        not len(outside)
        or center <= outside[0]
        or center >= outside[-1]
        or signal[center] < level
    ):
        return None
    i, j = outside[outside < center][-1], outside[outside > center][0]
    return (
        i + (level - signal[i]) / (signal[i + 1] - signal[i]),
        j - (level - signal[j]) / (signal[j - 1] - signal[j]),
    )


def _match_tips(t: Target, horizontal: bool) -> Target:
    """Refine only the long axis by comparing the opposing trench ends."""
    f = t.frame
    c = f.state["controls"]
    if (
        abs(f.angle) < 0.1
        or c.get("detector") != "lvd"
        or c.get("mag") != 1450
        or f.ro.get("charging")
        or parse_charge_drift_m(f.state) > 0
    ):
        return t
    # Remap just the two end patches from the original raster. Ignore
    # interpolated border values when fitting the relative translation.
    step, blur = 0.5, 1.5
    ex, ey = round(1.45e-6 / f.pixel), round(1.65e-6 / f.pixel)
    x, y = np.meshgrid(np.arange(-ex, ex + 0.01, step), np.arange(-ey, ey + 0.01, step))
    mask = (abs(x) < ex - 2.5 * blur) & (abs(y) < ey - 2.5 * blur)
    off = np.zeros(2)

    def image(sign):
        a = sign * (x + t.width * 0.5) + off[0]
        b = sign * y + off[1]
        u, v = rotate(a, b, f.angle) if horizontal else rotate(b, a, f.angle)
        m = cv2.remap(
            f.image, (u + t.u).astype("f"), (v + t.v).astype("f"), cv2.INTER_CUBIC
        )
        return cv2.GaussianBlur(m.astype(float) / 1e3, (0, 0), blur / step)

    for _ in range(5):
        p, m = image(1), image(-1)
        gy, gx = np.gradient(0.5 * (p + m), step)
        # An offset moves the patches in opposite directions. A constant
        # absorbs a difference in brightness between the two ends.
        design = np.stack([2 * gx[mask], 2 * gy[mask], np.ones(mask.sum())], axis=1)
        d = np.linalg.lstsq(design, (m - p)[mask], rcond=None)[0][:2]
        off += np.clip(d, -1, 1)
        if np.linalg.norm(d) < 0.002:
            break
    p, m = image(1), image(-1)
    if not np.ptp(p[mask]) or not np.ptp(m[mask]):
        return t
    cc = float(np.corrcoef(p[mask], m[mask])[0, 1])
    along, across = map(float, off)
    if cc <= 0.60 or max(abs(along), abs(across)) >= 1.5:
        return t
    # The long straight lips give a better transverse estimate than the ends.
    du, dv = rotate(along, 0, f.angle) if horizontal else rotate(0, along, f.angle)
    decision(
        "pad.ends",
        inputs={"horizontal": horizontal},
        outputs={"correlation": cc, "shift_px": along},
    )
    return Target(f, t.u + du, t.v + dv, t.width)


def fit_trench(frame: Frame) -> Target | None:
    """Measure both bright lips and the ends of a straight dark pad trench."""
    px = frame.pixel * 1e6
    radius = round(6 / px)
    if frame.step != 1 or not 12 <= radius < 380:
        return None
    image = frame.aligned_image()
    core = image[384 - radius : 384 + radius, 512 - radius : 512 + radius]
    sigma = max(0.08 / px, 0.75)

    def profile(axis):
        z = _smooth_line(core.mean(axis=axis), sigma)
        return float(np.median(z) - z.min()), axis, z

    depth, horizontal, z = max(profile(0), profile(1))
    center = int(np.argmin(z))
    level = float(np.median(z))
    w = round(1.65 / px)
    # In low vacuum the trench floor may be only slightly below
    # the metal. Require contrast against both lips, not just the flat pad.
    if depth < max(800, 0.06 * level) or not w <= center < len(z) - w:
        return None
    lip = (
        min(z[center - w : center].max(), z[center + 1 : center + w + 1].max()) - level
    )
    if lip < 0.06 * level or depth + lip < max(3000, 0.24 * level):
        return None
    cut = 0.5 * depth - 0.25 * lip
    edges = _crossings(level - z, center, cut)
    if not edges or not 0.20 < (edges[1] - edges[0]) * px < 3:
        return None

    # Slide the measured cross section along the trench. The zero-mean
    # template cancels slow background variation on the metal surface.
    data = image if horizontal else image.T
    yc, xc = np.array(data.shape) // 2
    row = round(sum(edges) / 2) + yc - radius
    strip = data[row - w : row + w + 1].astype(np.float32)
    template = strip[:, xc - radius : xc + radius].mean(1)
    template -= template.mean()
    score = _smooth_line(template @ strip / max(1.0, template @ template), 0.23 / px)
    ends = _crossings(score, xc, 0.5 * np.median(score[xc - radius : xc + radius]))
    if not ends or not 10 <= (ends[1] - ends[0]) * px <= 47:
        return None
    # Re-estimate the transverse center on the full clean section.
    start, end = map(round, ends)
    section = data[yc - radius : yc + radius, start + 5 : end - 5].mean(1)
    edges = _crossings(level - _smooth_line(section, sigma), center, cut)
    if not edges:
        return None
    y = sum(edges) / 2 + yc - radius
    x = sum(ends) / 2
    u, v = (x, y) if horizontal else (y, x)
    u, v = frame.detector_point(u, v)
    t = Target(frame, float(u), float(v), float(ends[1] - ends[0]))
    return _match_tips(t, bool(horizontal))


def survey_trench(overview, capture):
    pads = _segment_pads(overview, prefer_bse=True)
    candidate = find_trench(overview, pads)
    if candidate is None and pads:
        # Some trenches are narrower than one survey pixel. Resample the
        # densest group of pads first, without assuming a specimen origin.
        tiles = _pack_boxes_into_tiles(pads, 150, margin_frac=0.06)
        x, y, group = max(tiles, key=lambda t: len(t[2]))
        field = capture(stageX=x, stageY=y, mag=150, dwell=2e-6)
        # The finer raster may reveal a pad missing at survey resolution.
        # Edges of a pad may be clipped in the new segmentation. Keep
        # the survey boxes too, looking at the same untouched pixels.
        boxes = _segment_pads(field, prefer_bse=True)
        candidate = find_trench(field, boxes + group)
    decision(
        "pad.survey",
        inputs={"pads": len(pads)},
        outputs={"found": candidate is not None},
    )
    if candidate is None:
        return None
    sx, sy = candidate.xy
    close = capture(
        stageX=sx,
        stageY=sy,
        mag=1450,
        detector="lvd",
        pres=45,
        dwell=3e-6,
        srot=OBLIQUE,
    )
    trench = fit_trench(close)
    if trench is None:
        return None
    separation = math.dist(trench.xy, candidate.xy)
    scale = trench.width * close.pixel / (candidate.width * candidate.frame.pixel)
    ok = separation <= 4.5e-6 and 0.55 <= scale <= 1.85
    decision(
        "pad.trench",
        inputs={"survey_xy": [sx, sy]},
        outputs={"distance_m": separation, "length_ratio": scale, "accepted": ok},
    )
    return trench if ok else None
