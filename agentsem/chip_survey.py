"""Propose a high-resolution check from the chip layout or a wide wire image."""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d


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
            touches_right = e == W
            if run_len >= 4 or (touches_right and run_len >= 3):
                run_mean = float(res[r, s:e].mean())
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

    row_med = np.median(arr, axis=1, keepdims=True)
    arr = arr - (row_med - float(np.median(row_med)))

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

    k_bg = max(9, round(12e-6 / nat_px) | 1)
    raw_drops = []
    for a, b in tracks:
        tw = b - a
        m = 1 if tw >= 5 else 0
        p1d = arr[:, a + m : b - m].mean(axis=1)
        bg = median_filter(p1d, size=k_bg)
        denom = np.maximum(bg - i_diel, 0.45 * span)
        raw_drops.append((bg - p1d) / denom)
    D = np.stack(raw_drops, axis=1)
    D = D - np.median(D, axis=1, keepdims=True)

    # Reject 1-row horizontal dark EMI bursts hitting >=2 adjacent vertical tracks on one scan line
    D_up = np.pad(D[:-1], ((1, 0), (0, 0)), mode="constant")
    D_dn = np.pad(D[1:], ((0, 1), (0, 0)), mode="constant")
    v_nb = np.maximum(D_up, D_dn)
    one_row_dark = (D > 0.35) & (v_nb < 0.40 * D)
    adj_dark = np.zeros_like(one_row_dark, dtype=np.int32)
    adj_dark[:, :-1] += one_row_dark[:, 1:]
    adj_dark[:, 1:] += one_row_dark[:, :-1]
    D_clean = np.where(one_row_dark & (adj_dark >= 1), 0.0, D)

    k1 = max(1, round(0.55e-6 / nat_px))
    k2 = max(1, round(1.10e-6 / nat_px))
    S1 = (
        uniform_filter1d(D_clean, size=k1, axis=0, mode="nearest")
        if k1 >= 2
        else D_clean
    )
    S2 = (
        uniform_filter1d(D_clean, size=k2, axis=0, mode="nearest")
        if k2 >= 2
        else D_clean
    )
    mad1 = max(float(np.median(np.abs(S1 - np.median(S1)))) * 1.4826, 1e-4)
    mad2 = max(float(np.median(np.abs(S2 - np.median(S2)))) * 1.4826, 1e-4)
    Z = np.maximum(S1 / mad1, S2 / mad2)
    drop_best = np.where(S1 / mad1 >= S2 / mad2, S1, S2)

    n_tr = len(tracks)
    margin_r = max(3, round(2.5e-6 / nat_px))
    best = None
    for ti in range(n_tr):
        col_c = 0.5 * (tracks[ti][0] + tracks[ti][1] - 1)
        col_z = Z[:, ti].copy()
        col_z[:margin_r] = -1e9
        col_z[H - margin_r :] = -1e9
        for _ in range(3):
            r_pk = int(np.argmax(col_z))
            z_val = float(col_z[r_pk])
            if z_val < 3.5:
                break
            d_val = float(drop_best[r_pk, ti])
            ra, rb = max(0, r_pk - 2), min(H, r_pk + 3)
            nbr_d = 0.0
            for nj in (ti - 1, ti + 1):
                if 0 <= nj < n_tr:
                    nbr_d = max(nbr_d, float(drop_best[ra:rb, nj].max()))
            if d_val < 0.30:
                sc = 0.0
            elif nbr_d > 0.55 * d_val and nbr_d > 0.35:
                sc = 0.45 * z_val
            else:
                sc = z_val * (0.4 + 0.6 * min(1.0, d_val / 0.85))
            if sc >= 5.0 and (best is None or sc > best[-1]):
                best = (float(col_c), float(r_pk), float(sc))
            sup = max(4, round(4.0e-6 / nat_px))
            col_z[max(0, r_pk - sup) : min(H, r_pk + sup + 1)] = -1e9

    return best
