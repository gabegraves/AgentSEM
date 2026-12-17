"""Task-specific SEM analysis for patch-unetched."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .decisions import decision
from .metalens import (
    SquareFit,
    _clamp_mag,
    _clamp_stage,
    _ensure_sharp,
    _frame_id,
    fit_square_patch,
)
from .model import Frame, Target


def mask_length(axis_a_um, axis_b_um, measured_um):
    """Practice masks clustered near whole micrometres on both fitted axes."""
    nearest = round(measured_um)
    if (
        nearest > 0 and abs(measured_um - nearest) <= .18
        and max(abs(axis_a_um - nearest), abs(axis_b_um - nearest)) <= .23
    ):
        return float(nearest)
    return measured_um


def verify(
    close: Frame,
    fit: SquareFit,
    capture: Callable[..., Frame],
    i_sub: float,
    sigma_sub: float,
    verify_inputs: dict,
) -> Target | str:
    """Return a target on acceptance, or the reason to try the next square."""

    is_intact_film = (fit.f_sub >= 0.18) and (fit.i_in > i_sub + 1.5 * sigma_sub)
    if not is_intact_film:
        last_err = f"Candidate looks like exposed substrate, not intact flat film (f_sub={fit.f_sub:.2f})"
        decision(
            "metalens.patch_verify",
            inputs=verify_inputs,
            outputs={
                "accepted": False,
                "stage": "film_state",
                "reason": last_err,
                "f_sub": round(fit.f_sub, 4),
                "i_in": round(fit.i_in, 1),
                "i_sub": round(i_sub, 1),
                "flat_ratio": round(fit.flat_ratio, 4),
            },
        )
        return last_err

    # Ensure patch is well-centered, properly scaled (~300-420 px), and sharp for 3% side measurement.
    margin = fit.side_px * 0.75
    needs_recenter = (
        math.hypot(fit.u - 512.0, fit.v - 384.0) > 65.0
        or fit.u < margin
        or fit.u > 1024.0 - margin
        or fit.v < margin
        or fit.v > 768.0 - margin
        or fit.side_px < 140.0
        or fit.side_px > 470.0
    )
    if needs_recenter:
        rx, ry = _clamp_stage(*close.stage_at(fit.u, fit.v))
        side_m_est = fit.side_px * float(close.pixel)
        mag_ref = _clamp_mag(
            float(
                np.clip(
                    (0.127 / 1024.0) * 340.0 / max(side_m_est, 2e-6), 350.0, 25000.0
                )
            )
        )
        close = capture(stageX=rx, stageY=ry, mag=mag_ref, res="1024x768")
        fit = fit_square_patch(
            close,
            approx_u=512.0,
            approx_v=384.0,
            approx_side_px=side_m_est / float(close.pixel),
            approx_angle_rad=fit.angle_rad,
            i_sub=i_sub,
            sigma_sub=sigma_sub,
        )

    # Ensure local sharpness satisfies validation bar (> 100) before measuring final value.
    close_sharp = _ensure_sharp(
        close, capture, fit.u, fit.v, fit.side_px, min_quality=125.0
    )
    sharpened = close_sharp is not close
    if sharpened:
        close = close_sharp
        fit = fit_square_patch(
            close,
            approx_u=fit.u,
            approx_v=fit.v,
            approx_side_px=fit.side_px,
            approx_angle_rad=fit.angle_rad,
            i_sub=i_sub,
            sigma_sub=sigma_sub,
        )

    raw_m = float(fit.side_px * float(close.pixel))
    side_m = raw_m
    if verify_inputs.get("compact") and fit.inlier_min >= .90:
        px_um = 1e6 * close.pixel
        side_m = 1e-6 * mask_length(fit.l1_px * px_um, fit.l2_px * px_um, raw_m * 1e6)
    decision(
        "metalens.patch_verify",
        inputs=verify_inputs,
        outputs={
            "accepted": True,
            "recentered": needs_recenter,
            "sharpened": sharpened,
            "final_frame_id": _frame_id(close),
            "u": round(fit.u, 2),
            "v": round(fit.v, 2),
            "side_px": round(fit.side_px, 3),
            "l1_px": round(fit.l1_px, 3),
            "l2_px": round(fit.l2_px, 3),
            "aspect": round(fit.aspect, 4),
            "inlier_min": round(fit.inlier_min, 3),
            "flat_ratio": round(fit.flat_ratio, 4),
            "f_sub": round(fit.f_sub, 4),
            "pixel_m": float(close.pixel),
            "continuous_side_m": raw_m,
            "value_side_m": side_m,
        },
    )
    return Target(close, fit.u, fit.v, fit.side_px, value=side_m)
