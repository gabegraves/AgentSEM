"""Task-specific SEM analysis for patch-etched."""

from __future__ import annotations

from collections.abc import Callable

from .decisions import decision
from .metalens import SquareFit, _clamp_stage, _frame_id, fit_square_patch
from .model import Frame, Target


def verify(
    close: Frame,
    fit: SquareFit,
    capture: Callable[..., Frame],
    i_sub: float,
    sigma_sub: float,
    verify_inputs: dict,
) -> Target | str:
    """Return a target on acceptance, or the reason to try the next square."""
    is_exposed = (fit.f_sub <= 0.50) and (fit.i_in < fit.i_ring - 1.5 * sigma_sub)
    if not is_exposed:
        last_err = f"Candidate looks like intact film, not exposed substrate (f_sub={fit.f_sub:.2f})"
        decision(
            "metalens.patch_verify",
            inputs=verify_inputs,
            outputs={
                "accepted": False,
                "stage": "film_state",
                "reason": last_err,
                "f_sub": round(fit.f_sub, 4),
                "i_in": round(fit.i_in, 1),
                "i_ring": round(fit.i_ring, 1),
                "flat_ratio": round(fit.flat_ratio, 4),
            },
        )
        return last_err
    recentered = False
    if not (
        fit.side_px >= 15.0 * close.step
        and fit.side_px / 2.0 <= fit.u <= 1024.0 - fit.side_px / 2.0
        and fit.side_px / 2.0 <= fit.v <= 768.0 - fit.side_px / 2.0
    ):
        # Recenter once if cropped.
        recentered = True
        rx, ry = _clamp_stage(*close.stage_at(fit.u, fit.v, from_scan=True))
        close = capture(stageX=rx, stageY=ry, res="1024x768")
        fit = fit_square_patch(
            close,
            approx_u=512.0,
            approx_v=384.0,
            approx_side_px=fit.side_px,
            approx_angle_rad=fit.angle_rad,
            i_sub=i_sub,
            sigma_sub=sigma_sub,
        )
    decision(
        "metalens.patch_verify",
        inputs=verify_inputs,
        outputs={
            "accepted": True,
            "recentered": recentered,
            "sharpened": False,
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
            "value_side_m": None,
        },
    )
    return Target(close, fit.u, fit.v, fit.side_px, value=None)
