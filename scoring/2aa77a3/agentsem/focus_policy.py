"""Compact pure-NumPy CPU-only focus early-stop and server-sharpness policy for AgentSEM.

Two distinct heads are modeled and serialized together:
1. ``server_sharp``: predicts whether a submitted 1024x768 frame passes the real
   SEM server's sharpness check (direct real server labels: ``correct`` vs
   ``target not sharp``).
2. ``bracket_stop``: predicts at an intermediate checkpoint inside ``optics.tune()``
   whether remaining focus/stigmator brackets can be skipped safely (trained on
   independently measured real subsequent bracket outcomes — explicitly a
   controller-outcome proxy, not a direct intermediate server sharpness verdict).

Runtime inference depends only on ``numpy`` and Python's standard library.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

IMAGE_FEATURE_NAMES: tuple[str, ...] = (
    "stuck_res",
    "sat_frac",
    "dark_frac",
    "log_span",
    "log_noise",
    "edge_ratio_99",
    "edge_ratio_90",
    "edge_ratio_dmin",
    "log_grad_snr_90",
    "log_grad_snr_99",
    "g1_xy_bal",
    "g1_iso_bal",
    "lap_to_grad",
    "log_fft_snr_mid",
    "log_fft_snr_hi",
    "fft_hi_mid",
    "fft_mid_low",
    "fft_aniso",
    "log_sharpness_proxy",
)

OPTICAL_FEATURE_NAMES: tuple[str, ...] = (
    "log10_mag",
    "log10_dof_um",
    "log10_pixel_nm",
    "log10_hv_kv",
    "spot",
    "low_vac",
    "charging",
    "log1p_drift_nm",
    "focus_minus_wd_dof",
    "abs_focus_minus_wd_dof",
    "stig_mag",
    "abs_stigX",
    "abs_stigY",
    "is_bse",
    "is_lvd",
    "is_inlens",
)

HISTORY_FEATURE_NAMES: tuple[str, ...] = (
    "fine_only",
    "brackets_done",
    "frames_used",
    "focus_brackets_done",
    "stig_brackets_done",
    "has_done_focus",
    "has_done_stigX",
    "has_done_stigY",
    "all_axes_checked",
    "consec_no_move",
    "total_moves",
    "move_rate",
    "last_moved",
    "last_rel_gain",
    "last_peak_margin",
    "min_peak_margin_seen",
    "all_axes_peaked",
    "cum_focus_shift_dof",
    "cum_stig_shift",
    "log_q_ratio_from_start",
    "next_is_focus",
    "next_step_norm",
)

SERVER_SHARP_FEATURES: tuple[str, ...] = IMAGE_FEATURE_NAMES + OPTICAL_FEATURE_NAMES
BRACKET_STOP_FEATURES: tuple[str, ...] = (
    IMAGE_FEATURE_NAMES + OPTICAL_FEATURE_NAMES + HISTORY_FEATURE_NAMES
)


@lru_cache(maxsize=4)
def _fft_masks(n: int = 128) -> dict[str, Any]:
    """Precompute 2D real-FFT window and radial/angular masks once per size."""
    win1d = np.hanning(n).astype(np.float32)
    win2d = np.outer(win1d, win1d)
    fy = np.fft.fftfreq(n)[:, None] * n
    fx = np.fft.rfftfreq(n)[None, :] * n
    rr = np.hypot(fy, fx)
    ang = np.arctan2(fy, fx) % math.pi
    ring = (rr >= 10.0) & (rr < 36.0)
    sectors = tuple(
        ring & (ang >= k * math.pi / 4.0) & (ang < (k + 1) * math.pi / 4.0)
        for k in range(4)
    )
    return {
        "win2d": win2d,
        "noise": (rr >= 48.0) & (rr <= 62.0),
        "low": (rr >= 3.0) & (rr < 10.0),
        "mid": (rr >= 10.0) & (rr < 24.0),
        "hi": (rr >= 24.0) & (rr < 44.0),
        "sectors": sectors,
    }


def _box3(x: np.ndarray) -> np.ndarray:
    """Fast 3x3 box filter in pure NumPy."""
    return (
        x[:-2, :-2]
        + x[:-2, 1:-1]
        + x[:-2, 2:]
        + x[1:-1, :-2]
        + x[1:-1, 1:-1]
        + x[1:-1, 2:]
        + x[2:, :-2]
        + x[2:, 1:-1]
        + x[2:, 2:]
    ) * (1.0 / 9.0)


def _fast_quantiles(arr: np.ndarray, qs: tuple[float, ...]) -> tuple[float, ...]:
    """Fast quantiles via linear-time np.partition on flattened 1D array."""
    flat = np.ravel(arr)
    n = flat.size
    if n == 0:
        return tuple(0.0 for _ in qs)
    idxs = [min(n - 1, max(0, round(q * (n - 1)))) for q in qs]
    part = np.partition(flat, idxs)
    return tuple(float(part[i]) for i in idxs)


def detect_stuck_resolution(image: np.ndarray, res_expected: str = "1024x768") -> tuple[bool, bool]:
    """Return ``(is_duped_512, stuck_res)`` from a central strip of the raster.

    True 512x384 frames stored as 768x1024 duplicate adjacent pixels in 2x2 blocks,
    so adjacent column differences are zero on most pixels. If ``res_expected == "512x384"``
    yet adjacent columns differ, the simulator returned a stale 1024x768 raster.
    """
    a = np.asarray(image)
    h, w = a.shape[:2]
    if h < 16 or w < 16:
        return False, False
    y0, y1 = h // 4, (3 * h) // 4
    strip = a[y0:y1:2, :]
    w_even = (w // 2) * 2
    diffs = np.abs(
        strip[:, 0:w_even:2].astype(np.int32) - strip[:, 1:w_even:2].astype(np.int32)
    )
    zero_frac = float((diffs == 0).mean())
    med_diff = _fast_quantiles(diffs, (0.5,))[0]
    is_duped = bool(med_diff <= 1.0 and zero_frac > 0.50)
    stuck_res = bool(res_expected == "512x384" and (h, w) == (768, 1024) and not is_duped)
    return is_duped, stuck_res


def extract_image_features(
    image: np.ndarray,
    *,
    res_expected: str = "1024x768",
    center: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Extract compact scale- and contrast-invariant sharpness & astigmatism features.

    Works on any 2D grayscale array (uint16/uint8/float) in pure NumPy (~2-4 ms/frame).
    """
    a = np.asarray(image)
    if a.ndim == 3:
        a = a[..., 0]
    h, w = a.shape
    is_duped, stuck_res = detect_stuck_resolution(a, res_expected=res_expected)

    if is_duped or (res_expected == "512x384" and (h, w) == (768, 1024)):
        if is_duped:
            work = a[::2, ::2].astype(np.float32)
        else:
            hh, ww = (h // 2) * 2, (w // 2) * 2
            work = (
                a[:hh, :ww]
                .reshape(hh // 2, 2, ww // 2, 2)
                .mean(axis=(1, 3))
                .astype(np.float32)
            )
        scale_div = 2.0
    else:
        work = a.astype(np.float32)
        scale_div = 1.0

    wh, ww = work.shape
    crop_half = min(64, wh // 2, ww // 2)
    if crop_half < 16:
        return {name: 0.0 for name in IMAGE_FEATURE_NAMES}

    if center is not None:
        cu = round(float(center[0]) / scale_div)
        cv = round(float(center[1]) / scale_div)
    else:
        cu, cv = ww // 2, wh // 2
    cu = max(crop_half, min(ww - crop_half, cu))
    cv = max(crop_half, min(wh - crop_half, cv))
    crop = work[cv - crop_half : cv + crop_half, cu - crop_half : cu + crop_half]

    p5, p50, p95 = _fast_quantiles(crop, (0.05, 0.50, 0.95))
    span = max(p95 - p5, 1.0)
    sat_frac = float((crop >= 65000.0).mean())
    dark_frac = float((crop <= 50.0).mean())
    cn = (crop - p50) / span

    # Shot-noise estimate from 2nd finite differences (robust to smooth ramps)
    d2x = cn[:, 2:] - 2.0 * cn[:, 1:-1] + cn[:, :-2]
    d2y = cn[2:, :] - 2.0 * cn[1:-1, :] + cn[:-2, :]
    nx = _fast_quantiles(np.abs(d2x), (0.5,))[0] * (1.4826 / math.sqrt(6.0))
    ny = _fast_quantiles(np.abs(d2y), (0.5,))[0] * (1.4826 / math.sqrt(6.0))
    noise = max(min(nx, ny), 1e-5)

    # Multi-scale box-blur gradients (fine=1, broad=3)
    b1 = _box3(cn)
    b2 = _box3(b1)
    b3 = _box3(b2)

    def _grad_metrics(m: np.ndarray) -> tuple[float, float, float, float, float]:
        gx = 0.5 * (m[1:-1, 2:] - m[1:-1, :-2])
        gy = 0.5 * (m[2:, 1:-1] - m[:-2, 1:-1])
        g45 = (gx + gy) * 0.70710678
        g135 = (gx - gy) * 0.70710678
        mag = np.hypot(gx, gy)
        p90g, p99g = _fast_quantiles(mag, (0.90, 0.99))
        d0 = _fast_quantiles(np.abs(gx), (0.90,))[0]
        d1 = _fast_quantiles(np.abs(gy), (0.90,))[0]
        d2 = _fast_quantiles(np.abs(g45), (0.90,))[0]
        d3 = _fast_quantiles(np.abs(g135), (0.90,))[0]
        d_min = min(d0, d1, d2, d3)
        d_max = max(d0, d1, d2, d3)
        xy_bal = min(d0, d1) / max(max(d0, d1), 1e-6)
        iso_bal = d_min / max(d_max, 1e-6)
        return p90g, p99g, d_min, xy_bal, iso_bal

    g1_90, g1_99, g1_dmin, g1_xy, g1_iso = _grad_metrics(b1)
    g3_90, g3_99, g3_dmin, _, _ = _grad_metrics(b3)

    edge_ratio_99 = g1_99 / max(g3_99, 1e-5)
    edge_ratio_90 = g1_90 / max(g3_90, 1e-5)
    edge_ratio_dmin = g1_dmin / max(g3_dmin, 1e-5)
    grad_snr_90 = max(0.0, g1_90 - 0.5 * noise) / noise
    grad_snr_99 = max(0.0, g1_99 - 1.5 * noise) / noise

    lap = (
        b1[:-2, 1:-1]
        + b1[2:, 1:-1]
        + b1[1:-1, :-2]
        + b1[1:-1, 2:]
        - 4.0 * b1[1:-1, 1:-1]
    )
    lap_p95 = _fast_quantiles(np.abs(lap), (0.95,))[0]
    lap_to_grad = lap_p95 / max(g1_90, 1e-5)

    # 2D real FFT radial & 4-sector angular power spectrum
    n_fft = crop.shape[0]
    if n_fft == 128 and crop.shape[1] == 128:
        masks = _fft_masks(128)
        sub = cn
    else:
        n_fft = min(crop.shape[0], crop.shape[1])
        masks = _fft_masks(n_fft)
        y0 = (crop.shape[0] - n_fft) // 2
        x0 = (crop.shape[1] - n_fft) // 2
        sub = cn[y0 : y0 + n_fft, x0 : x0 + n_fft]

    spec = np.fft.rfft2(sub * masks["win2d"])
    power = spec.real * spec.real + spec.imag * spec.imag
    p_noise = _fast_quantiles(power[masks["noise"]], (0.5,))[0]
    p_low = float(power[masks["low"]].mean())
    p_mid = float(power[masks["mid"]].mean())
    p_hi = float(power[masks["hi"]].mean())

    fft_snr_mid = max(0.0, p_mid - p_noise) / max(p_noise, 1e-9)
    fft_snr_hi = max(0.0, p_hi - p_noise) / max(p_noise, 1e-9)
    fft_hi_mid = max(0.0, p_hi - p_noise) / max(p_mid - p_noise, 1e-9)
    fft_mid_low = max(0.0, p_mid - p_noise) / max(p_low - p_noise, 1e-9)

    sec_vals = [max(0.0, float(power[m].mean()) - p_noise) for m in masks["sectors"]]
    fft_aniso = min(sec_vals) / max(max(sec_vals), 1e-9)

    # Contrast-scaled independent sharpness proxy (non-saturating, isotropic-weighted)
    sharp_proxy = (
        max(0.0, g1_90 * span) ** 2
        / (max(0.0, g3_90 * span) + 100.0)
        * (0.25 + 0.75 * g1_iso * g1_iso)
    )

    return {
        "stuck_res": 1.0 if stuck_res else 0.0,
        "sat_frac": sat_frac,
        "dark_frac": dark_frac,
        "log_span": math.log1p(span),
        "log_noise": math.log10(noise),
        "edge_ratio_99": edge_ratio_99,
        "edge_ratio_90": edge_ratio_90,
        "edge_ratio_dmin": edge_ratio_dmin,
        "log_grad_snr_90": math.log1p(grad_snr_90),
        "log_grad_snr_99": math.log1p(grad_snr_99),
        "g1_xy_bal": g1_xy,
        "g1_iso_bal": g1_iso,
        "lap_to_grad": lap_to_grad,
        "log_fft_snr_mid": math.log1p(fft_snr_mid),
        "log_fft_snr_hi": math.log1p(fft_snr_hi),
        "fft_hi_mid": fft_hi_mid,
        "fft_mid_low": fft_mid_low,
        "fft_aniso": fft_aniso,
        "log_sharpness_proxy": math.log1p(sharp_proxy),
    }


def parse_dof_m(readouts: dict[str, Any] | None) -> float:
    """Parse Depth of Field in meters from panel.lensMeta (fallback 10 um)."""
    panel = (readouts or {}).get("panel") or {}
    meta = str(panel.get("lensMeta") or "")
    m = re.search(r"DoF\s*[≈~]\s*([0-9.]+)\s*(nm|µm|um|mm)", meta)
    if not m:
        return 10e-6
    scale = {"nm": 1e-9, "µm": 1e-6, "um": 1e-6, "mm": 1e-3}[m.group(2)]
    return max(float(m.group(1)) * scale, 1e-9)


def parse_pixel_m(readouts: dict[str, Any] | None) -> float:
    """Parse pixel size in meters from readouts or panel.hfwMeta."""
    ro = readouts or {}
    if ro.get("pixel"):
        return max(float(ro["pixel"]), 1e-12)
    panel = ro.get("panel") or {}
    meta = str(panel.get("hfwMeta") or "")
    m = re.search(r"pixel\s*([0-9.]+)\s*(nm|µm|um|mm)", meta)
    if m:
        scale = {"nm": 1e-9, "µm": 1e-6, "um": 1e-6, "mm": 1e-3}[m.group(2)]
        return max(float(m.group(1)) * scale, 1e-12)
    hfw = float(ro.get("hfw") or 0.0)
    if hfw > 0.0:
        return hfw / 1024.0
    return 1e-7


def parse_charge_drift_nm(readouts: dict[str, Any] | None) -> float:
    """Parse charge drift magnitude in nm from panel.stageMeta."""
    panel = (readouts or {}).get("panel") or {}
    meta = str(panel.get("stageMeta") or "")
    m = re.search(r"charge drift\s*([0-9.]+)\s*(nm|µm|um|mm)", meta)
    if not m:
        return 0.0
    scale = {"nm": 1.0, "µm": 1e3, "um": 1e3, "mm": 1e6}[m.group(2)]
    return float(m.group(1)) * scale


def extract_optical_features(
    controls: dict[str, Any], readouts: dict[str, Any] | None
) -> dict[str, float]:
    """Extract microscope optical & column state features observable at runtime."""
    ctrl = controls or {}
    ro = readouts or {}
    mag = max(float(ro.get("mag") or ctrl.get("mag") or 100.0), 1.0)
    dof_m = parse_dof_m(ro)
    pixel_m = parse_pixel_m(ro)
    hv = max(float(ro.get("hv") or ctrl.get("hv") or 5000.0), 100.0)
    spot = float(ctrl.get("spot") or 5.0)
    low_vac = 1.0 if bool(ctrl.get("lowVac")) else 0.0
    charging = 1.0 if bool(ro.get("charging")) else 0.0
    drift_nm = parse_charge_drift_nm(ro)

    wd = float(ctrl.get("wd") or 0.010)
    focus = float(ctrl.get("focus") or wd)
    # Nominal focus at wd=10 mm is ~0.009915 m (-85 um offset from wd readout).
    focus_offset_dof = (focus - (wd - 85e-6)) / dof_m
    stig_x = float(ctrl.get("stigX") or 0.0)
    stig_y = float(ctrl.get("stigY") or 0.0)
    det = str(ctrl.get("detector") or ro.get("detector") or "etd").lower()

    return {
        "log10_mag": math.log10(mag),
        "log10_dof_um": math.log10(max(dof_m * 1e6, 1e-3)),
        "log10_pixel_nm": math.log10(max(pixel_m * 1e9, 1e-3)),
        "log10_hv_kv": math.log10(hv / 1000.0),
        "spot": spot,
        "low_vac": low_vac,
        "charging": charging,
        "log1p_drift_nm": math.log1p(max(drift_nm, 0.0)),
        "focus_minus_wd_dof": float(np.clip(focus_offset_dof, -20.0, 20.0)),
        "abs_focus_minus_wd_dof": float(min(abs(focus_offset_dof), 20.0)),
        "stig_mag": math.hypot(stig_x, stig_y),
        "abs_stigX": abs(stig_x),
        "abs_stigY": abs(stig_y),
        "is_bse": 1.0 if det == "bse" else 0.0,
        "is_lvd": 1.0 if det == "lvd" else 0.0,
        "is_inlens": 1.0 if det in ("inlens", "t1", "t2") else 0.0,
    }


def extract_bracket_history_features(
    history: list[dict[str, Any]],
    *,
    fine_only: bool,
    frames_used: int,
    q_start: float,
    q_current: float,
    cum_focus_shift_m: float,
    cum_stig_shift: float,
    dof_m: float,
    next_axis: str = "focus",
    next_step: float = 0.0,
) -> dict[str, float]:
    """Strictly causal features summarized from completed brackets ``0..k-1`` only.

    Each entry in ``history`` represents a completed ``focus.search`` bracket with:
    ``axis`` (``"focus"|"stigX"|"stigY"``), ``step`` (float), ``moved`` (bool),
    ``rel_gain`` (float, ``best/origin - 1``), and ``peak_margin`` (float,
    ``(origin - max(left, right)) / max(origin, 1e-6)``; positive means concave
    interior maximum at the origin).
    """
    n = len(history)
    focus_done = sum(1 for h in history if h["axis"] == "focus")
    stigx_done = sum(1 for h in history if h["axis"] == "stigX")
    stigy_done = sum(1 for h in history if h["axis"] == "stigY")
    stig_done = stigx_done + stigy_done

    consec_no_move = 0
    for h in reversed(history):
        if not h["moved"]:
            consec_no_move += 1
        else:
            break

    total_moves = sum(1 for h in history if h["moved"])
    move_rate = total_moves / n if n > 0 else 0.0
    last_moved = 1.0 if (n > 0 and history[-1]["moved"]) else 0.0
    last_rel_gain = float(np.clip(history[-1]["rel_gain"], -1.0, 5.0)) if n > 0 else 0.0
    last_peak_margin = float(np.clip(history[-1]["peak_margin"], -2.0, 1.0)) if n > 0 else 0.0

    # Latest peak margin observed per axis
    axis_peak: dict[str, float] = {}
    for h in history:
        axis_peak[h["axis"]] = float(np.clip(h["peak_margin"], -2.0, 1.0))
    min_peak_margin = min(axis_peak.values()) if axis_peak else -1.0
    all_checked = 1.0 if (focus_done > 0 and stigx_done > 0 and stigy_done > 0) else 0.0
    all_peaked = (
        1.0
        if (
            all_checked > 0.5
            and axis_peak.get("focus", -1.0) >= 0.0
            and axis_peak.get("stigX", -1.0) >= 0.0
            and axis_peak.get("stigY", -1.0) >= 0.0
        )
        else 0.0
    )

    q_ratio = max(q_current, 1e-6) / max(q_start, 1e-6)
    next_is_focus = 1.0 if next_axis == "focus" else 0.0
    next_step_norm = (
        (next_step / max(dof_m, 1e-9)) if next_axis == "focus" else float(next_step)
    )

    return {
        "fine_only": 1.0 if fine_only else 0.0,
        "brackets_done": float(n),
        "frames_used": float(frames_used),
        "focus_brackets_done": float(focus_done),
        "stig_brackets_done": float(stig_done),
        "has_done_focus": 1.0 if focus_done > 0 else 0.0,
        "has_done_stigX": 1.0 if stigx_done > 0 else 0.0,
        "has_done_stigY": 1.0 if stigy_done > 0 else 0.0,
        "all_axes_checked": all_checked,
        "consec_no_move": float(consec_no_move),
        "total_moves": float(total_moves),
        "move_rate": move_rate,
        "last_moved": last_moved,
        "last_rel_gain": last_rel_gain,
        "last_peak_margin": last_peak_margin,
        "min_peak_margin_seen": min_peak_margin,
        "all_axes_peaked": all_peaked,
        "cum_focus_shift_dof": float(min(cum_focus_shift_m / max(dof_m, 1e-9), 20.0)),
        "cum_stig_shift": float(min(cum_stig_shift, 4.0)),
        "log_q_ratio_from_start": float(np.clip(math.log(max(q_ratio, 1e-3)), -4.0, 4.0)),
        "next_is_focus": next_is_focus,
        "next_step_norm": float(min(next_step_norm, 20.0)),
    }


def features_to_vector(feat_dict: dict[str, float], feature_names: tuple[str, ...]) -> np.ndarray:
    """Pack named features into a finite float64 vector in deterministic order."""
    vec = np.array([float(feat_dict.get(k, 0.0)) for k in feature_names], dtype=np.float64)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class LogisticPolicyModel:
    """Pure-NumPy L2-regularized logistic regression fit via exact damped Newton."""

    model_type = "logistic"

    def __init__(
        self,
        feature_names: tuple[str, ...],
        mean: np.ndarray,
        scale: np.ndarray,
        weights: np.ndarray,
        bias: float,
        l2: float = 1.0,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.l2 = float(l2)

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: tuple[str, ...],
        *,
        l2: float = 1.0,
        balanced: bool = True,
        max_iter: int = 60,
        tol: float = 1e-9,
    ) -> LogisticPolicyModel:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        Xs = np.clip((X - mean) / scale, -8.0, 8.0)

        if balanced:
            pos = max(float((y == 1).sum()), 1.0)
            neg = max(float((y == 0).sum()), 1.0)
            sw = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
        else:
            sw = np.ones(n, dtype=np.float64)
        sw = sw / sw.mean()

        # Augment with bias column (unregularized)
        Xa = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
        theta = np.zeros(d + 1, dtype=np.float64)
        reg = np.full(d + 1, l2 / max(n, 1), dtype=np.float64)
        reg[-1] = 1e-8  # tiny numerical stabilizer on bias

        def _loss(th: np.ndarray) -> float:
            z = np.clip(Xa @ th, -40.0, 40.0)
            # log(1 + exp(z)) - y*z
            ll = np.logaddexp(0.0, z) - y * z
            return float(np.mean(sw * ll) + 0.5 * np.sum(reg * th * th))

        cur_loss = _loss(theta)
        for _ in range(max_iter):
            p = _sigmoid(Xa @ theta)
            err = sw * (p - y) / n
            grad = Xa.T @ err + reg * theta
            w_diag = sw * p * (1.0 - p) / n
            H = (Xa.T * w_diag) @ Xa + np.diag(reg)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H + 1e-6 * np.eye(d + 1), grad, rcond=None)[0]
            # Backtracking line search
            alpha = 1.0
            for _ls in range(15):
                cand = theta - alpha * step
                cand_loss = _loss(cand)
                if cand_loss <= cur_loss + 1e-12:
                    theta = cand
                    cur_loss = cand_loss
                    break
                alpha *= 0.5
            if float(np.linalg.norm(alpha * step)) < tol:
                break

        return cls(
            feature_names=feature_names,
            mean=mean,
            scale=scale,
            weights=theta[:-1],
            bias=float(theta[-1]),
            l2=l2,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X[None, :]
        Xs = np.clip((X - self.mean) / self.scale, -8.0, 8.0)
        probs = _sigmoid(Xs @ self.weights + self.bias)
        return float(probs[0]) if single else probs

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "l2": self.l2,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogisticPolicyModel:
        return cls(
            feature_names=tuple(data["feature_names"]),
            mean=np.array(data["mean"], dtype=np.float64),
            scale=np.array(data["scale"], dtype=np.float64),
            weights=np.array(data["weights"], dtype=np.float64),
            bias=float(data["bias"]),
            l2=float(data.get("l2", 1.0)),
        )


class MLPPolicyModel:
    """Compact 1-hidden-layer pure-NumPy tanh MLP trained with Adam + L2 decay."""

    model_type = "mlp"

    def __init__(
        self,
        feature_names: tuple[str, ...],
        mean: np.ndarray,
        scale: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: float,
        l2: float = 0.1,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.w1 = np.asarray(w1, dtype=np.float64)
        self.b1 = np.asarray(b1, dtype=np.float64)
        self.w2 = np.asarray(w2, dtype=np.float64)
        self.b2 = float(b2)
        self.l2 = float(l2)

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: tuple[str, ...],
        *,
        hidden: int = 8,
        l2: float = 0.05,
        lr: float = 0.03,
        steps: int = 400,
        balanced: bool = True,
        seed: int = 42,
    ) -> MLPPolicyModel:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        Xs = np.clip((X - mean) / scale, -8.0, 8.0)

        if balanced:
            pos = max(float((y == 1).sum()), 1.0)
            neg = max(float((y == 0).sum()), 1.0)
            sw = np.where(y == 1, n / (2.0 * pos), n / (2.0 * neg))
        else:
            sw = np.ones(n, dtype=np.float64)
        sw = sw / sw.mean()

        rng = np.random.default_rng(seed)
        w1 = rng.normal(0.0, 1.0 / math.sqrt(max(d, 1)), size=(d, hidden))
        b1 = np.zeros(hidden, dtype=np.float64)
        w2 = rng.normal(0.0, 1.0 / math.sqrt(max(hidden, 1)), size=(hidden,))
        b2 = 0.0

        params = [w1, b1, w2, np.array([b2], dtype=np.float64)]
        m_buf = [np.zeros_like(p) for p in params]
        v_buf = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        wd = l2 / max(n, 1)

        for t in range(1, steps + 1):
            W1, B1, W2, B2 = params
            h_pre = Xs @ W1 + B1
            h = np.tanh(h_pre)
            z = h @ W2 + B2[0]
            p = _sigmoid(z)

            dz = (sw * (p - y)) / n
            g_w2 = h.T @ dz + wd * W2
            g_b2 = np.array([float(dz.sum())], dtype=np.float64)
            dh = np.outer(dz, W2) * (1.0 - h * h)
            g_w1 = Xs.T @ dh + wd * W1
            g_b1 = dh.sum(axis=0)

            grads = [g_w1, g_b1, g_w2, g_b2]
            for i in range(len(params)):
                m_buf[i] = beta1 * m_buf[i] + (1.0 - beta1) * grads[i]
                v_buf[i] = beta2 * v_buf[i] + (1.0 - beta2) * (grads[i] * grads[i])
                m_hat = m_buf[i] / (1.0 - beta1**t)
                v_hat = v_buf[i] / (1.0 - beta2**t)
                params[i] = params[i] - lr * m_hat / (np.sqrt(v_hat) + eps)

        return cls(
            feature_names=feature_names,
            mean=mean,
            scale=scale,
            w1=params[0],
            b1=params[1],
            w2=params[2],
            b2=float(params[3][0]),
            l2=l2,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        single = X.ndim == 1
        if single:
            X = X[None, :]
        Xs = np.clip((X - self.mean) / self.scale, -8.0, 8.0)
        h = np.tanh(Xs @ self.w1 + self.b1)
        probs = _sigmoid(h @ self.w2 + self.b2)
        return float(probs[0]) if single else probs

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
            "w2": self.w2.tolist(),
            "b2": self.b2,
            "l2": self.l2,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MLPPolicyModel:
        return cls(
            feature_names=tuple(data["feature_names"]),
            mean=np.array(data["mean"], dtype=np.float64),
            scale=np.array(data["scale"], dtype=np.float64),
            w1=np.array(data["w1"], dtype=np.float64),
            b1=np.array(data["b1"], dtype=np.float64),
            w2=np.array(data["w2"], dtype=np.float64),
            b2=float(data["b2"]),
            l2=float(data.get("l2", 0.05)),
        )


def model_from_dict(data: dict[str, Any]) -> LogisticPolicyModel | MLPPolicyModel:
    kind = data.get("model_type")
    if kind == "logistic":
        return LogisticPolicyModel.from_dict(data)
    if kind == "mlp":
        return MLPPolicyModel.from_dict(data)
    raise ValueError(f"Unknown focus policy model_type: {kind!r}")


@dataclass(frozen=True)
class FocusDecision:
    """Output of a focus policy evaluation on one frame/checkpoint."""

    stop_early: bool
    prob_positive: float
    threshold: float
    reason: str
    stuck_res: bool


class FocusPolicyBundle:
    """Serializable bundle holding both server-sharpness and bracket-early-stop heads."""

    def __init__(
        self,
        *,
        server_sharp_model: LogisticPolicyModel | MLPPolicyModel,
        server_sharp_threshold: float,
        bracket_stop_model: LogisticPolicyModel | MLPPolicyModel,
        bracket_stop_threshold: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.server_sharp_model = server_sharp_model
        self.server_sharp_threshold = float(server_sharp_threshold)
        self.bracket_stop_model = bracket_stop_model
        self.bracket_stop_threshold = float(bracket_stop_threshold)
        self.metadata = dict(metadata or {})

    def predict_server_sharp(
        self,
        image: np.ndarray,
        controls: dict[str, Any],
        readouts: dict[str, Any] | None,
        *,
        center: tuple[float, float] | None = None,
        threshold: float | None = None,
    ) -> FocusDecision:
        """Predict whether a 1024x768 frame will pass the real server sharpness check."""
        res_expected = str((controls or {}).get("res") or "1024x768")
        img_f = extract_image_features(image, res_expected=res_expected, center=center)
        opt_f = extract_optical_features(controls, readouts)
        merged = {**img_f, **opt_f}
        vec = features_to_vector(merged, self.server_sharp_model.feature_names)
        thr = self.server_sharp_threshold if threshold is None else float(threshold)
        stuck = img_f["stuck_res"] > 0.5
        if stuck:
            return FocusDecision(
                stop_early=False,
                prob_positive=0.0,
                threshold=thr,
                reason="stuck_resolution_frame",
                stuck_res=True,
            )
        prob = float(self.server_sharp_model.predict_proba(vec))
        is_sharp = prob >= thr
        return FocusDecision(
            stop_early=is_sharp,
            prob_positive=prob,
            threshold=thr,
            reason="predicted_server_sharp" if is_sharp else "predicted_server_not_sharp",
            stuck_res=False,
        )

    def predict_stop_early(
        self,
        image: np.ndarray,
        controls: dict[str, Any],
        readouts: dict[str, Any] | None,
        history: list[dict[str, Any]],
        *,
        fine_only: bool,
        frames_used: int,
        q_start: float,
        q_current: float,
        cum_focus_shift_m: float,
        cum_stig_shift: float,
        next_axis: str = "focus",
        next_step: float = 0.0,
        center: tuple[float, float] | None = None,
        threshold: float | None = None,
    ) -> FocusDecision:
        """Predict whether remaining brackets in ``optics.tune()`` can be skipped."""
        res_expected = str((controls or {}).get("res") or "512x384")
        img_f = extract_image_features(image, res_expected=res_expected, center=center)
        opt_f = extract_optical_features(controls, readouts)
        dof_m = parse_dof_m(readouts)
        hist_f = extract_bracket_history_features(
            history,
            fine_only=fine_only,
            frames_used=frames_used,
            q_start=q_start,
            q_current=q_current,
            cum_focus_shift_m=cum_focus_shift_m,
            cum_stig_shift=cum_stig_shift,
            dof_m=dof_m,
            next_axis=next_axis,
            next_step=next_step,
        )
        merged = {**img_f, **opt_f, **hist_f}
        vec = features_to_vector(merged, self.bracket_stop_model.feature_names)
        thr = self.bracket_stop_threshold if threshold is None else float(threshold)
        stuck = img_f["stuck_res"] > 0.5
        if stuck:
            return FocusDecision(
                stop_early=False,
                prob_positive=0.0,
                threshold=thr,
                reason="stuck_resolution_frame",
                stuck_res=True,
            )
        prob = float(self.bracket_stop_model.predict_proba(vec))
        stop = prob >= thr
        return FocusDecision(
            stop_early=stop,
            prob_positive=prob,
            threshold=thr,
            reason="predicted_converged" if stop else "keep_tuning",
            stuck_res=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "server_sharp": {
                "model": self.server_sharp_model.to_dict(),
                "threshold": self.server_sharp_threshold,
            },
            "bracket_stop": {
                "model": self.bracket_stop_model.to_dict(),
                "threshold": self.bracket_stop_threshold,
            },
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return out

    @classmethod
    def load(cls, path: str | Path) -> FocusPolicyBundle:
        data = json.loads(Path(path).read_text())
        return cls(
            server_sharp_model=model_from_dict(data["server_sharp"]["model"]),
            server_sharp_threshold=float(data["server_sharp"]["threshold"]),
            bracket_stop_model=model_from_dict(data["bracket_stop"]["model"]),
            bracket_stop_threshold=float(data["bracket_stop"]["threshold"]),
            metadata=data.get("metadata") or {},
        )
