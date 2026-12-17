"""The detector may rectify the image, but validation must use the real exposure."""

import math

import cv2
import numpy as np
import pytest

from agentsem import pad_crack
from agentsem.fast_start import calibrated_position
from agentsem.model import Frame, NoTarget, Target
from agentsem.tasks import TASKS

ANGLE = math.atan((3.0 - math.sqrt(5.0)) / 2)


def frame(angle, image=None):
    controls = {"res": "1024x768", "srot": angle, "dwell": 3e-6}
    return Frame(
        image,
        {
            "controls": controls,
            "readouts": {
                "scan": {"frame": 1},
                "stage": {"x": 5e-5, "y": -1e-5},
                "pixel": 85.53e-9,
            },
        },
    )


@pytest.mark.parametrize("angle", [0.11, ANGLE, -ANGLE])
def test_rotated_projection_preserves_the_position(angle):
    f = frame(angle)
    p = frame(0.0)
    dx, dy = 36.2, -18.9
    x = 511.5 + math.cos(angle) * dx - math.sin(angle) * dy
    y = 383.5 + math.sin(angle) * dx + math.cos(angle) * dy
    t = calibrated_position(TASKS[2], Target(f, x, y, 60))
    assert t.xy == pytest.approx(p.stage_at(512 + dx, 384 + dy), abs=1.0e-14)
    assert t.at(p).at(f).xy == pytest.approx(t.xy, abs=1.0e-14)
    assert (t.u, t.v) == (x, y)
    f.ro["stage"]["tilt"] = 0.1
    with pytest.raises(NoTarget):
        _ = t.xy


@pytest.mark.parametrize("vertical", [False, True])
def test_tilted_trench_on_the_raw_camera_grid(vertical):
    row, col = np.ogrid[:768, :1024]
    x = col - 511.5
    y = row - 383.5
    cx, cy = 6.35, -10.42
    a = abs(math.cos(ANGLE) * x + math.sin(ANGLE) * y - cx)
    b = abs(-math.sin(ANGLE) * x + math.cos(ANGLE) * y - cy)
    if vertical:
        a, b = b, a
    im = np.full(a.shape, 18400.0, np.float32)
    im[(a < 117.4) & (b < 10.3)] = 29600.0
    im[(a < 117.4) & (b < 6.6)] = 5900.0
    im = cv2.GaussianBlur(im, (0, 0), 1.5)
    im += np.random.default_rng(40).normal(0, 1250, im.shape)
    f = frame(ANGLE, im.clip(0, 65535).astype(np.uint16))
    result = pad_crack.fit_trench(f)
    assert result and result.frame is f
    t = calibrated_position(TASKS[2], result)
    assert t.xy == pytest.approx(
        frame(0.0).stage_at(512 + cx, 384 + cy), abs=0.20 * f.pixel
    )
    assert t.width == pytest.approx(234.8, abs=1.0)


@pytest.mark.parametrize("kind", ["short", "crack"])
def test_surface_refinement_on_the_angled_detector(kind):
    from agentsem.asic import _symmetric_surface

    y, x = np.ogrid[:768, :1024]
    dx = x - 511.5
    dy = y - 383.5
    u, v = 1.42, -1.32
    ax = math.cos(ANGLE) * dx + math.sin(ANGLE) * dy - u
    ay = math.cos(ANGLE) * dy - math.sin(ANGLE) * dx - v
    if kind == "short":
        img = 17000 + 19000 * np.exp(-0.5 * ((np.hypot(ax, ay) - 19) / 2.0) ** 2)
    else:
        img = np.full(ax.shape, 10000.0)
        img[(np.abs(ax) <= 18.0) & (np.abs(ay) >= 12.0)] = 32000.0
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    img += np.random.default_rng(110).normal(0.0, 1500.0, img.shape)
    f = frame(ANGLE, img.clip(0, 65535).astype(np.uint16))
    t = Target(f, 512.0, 384.0, 40.0)
    h = _symmetric_surface(t, f.aligned_image())
    assert h.frame is f
    assert (h.u, h.v) == pytest.approx(f.detector_point(511.5 + u, 383.5 + v), abs=0.20)
    assert _symmetric_surface(t, np.zeros_like(f.image)) is t


def test_bse_projection_stays_calibrated_when_surface_has_no_contrast():
    from agentsem.asic import _surface_target, _symmetric_surface

    bse = Target(frame(0), 517.4, 377.2, 40.0)
    surface = frame(ANGLE, np.zeros((768, 1024), dtype=np.uint16))
    surface.ro["stage"]["x"] += 0.3e-6
    task = TASKS[4]
    projected = _surface_target(bse, surface)
    target = _symmetric_surface(projected, surface.image)
    assert calibrated_position(task, target).xy == pytest.approx(
        calibrated_position(task, bse).xy, abs=1.0e-14
    )


def test_pitch_scan_never_inherits_rejected_closeup_angle():
    from agentsem import asic

    calls = []

    def capture(**settings):
        calls.append(settings)
        return frame(
            settings.get("srot", ANGLE), np.zeros((768, 1024), dtype=np.uint16)
        )

    t = asic.Terrace(2, 0.0, 100.0, "V", 0.0, 25.0e-6, -22.0e-6, 2.0e-6, pitch_m=1.5e-6)
    # Even a geometrically covering chip image with oblique rows cannot
    # substitute for the horizontal/vertical pitch detector.
    previous = frame(ANGLE, np.zeros((768, 1024), dtype=np.uint16))
    previous.ro["pixel"] = 0.127 / (1550 * 1024.0)
    previous.ro["stage"].update(x=t.x_center, y=t.y_center)
    asic._sweep_terrace(t, TASKS[4], capture, [previous])
    assert calls and all(c.get("srot") == 0.0 for c in calls)
    calls.clear()
    asic._identify_layers([t, t, t], capture)
    assert len(calls) == 2 and all(c.get("srot") == 0.0 for c in calls)


@pytest.mark.parametrize("horizontal", [True, False])
@pytest.mark.parametrize("angle", [ANGLE, -ANGLE])
def test_pad_midpoint_follows_the_ends_but_preserves_the_transverse_fit(
    angle, horizontal
):
    from agentsem.model import rotate

    y, x = np.ogrid[:768, :1024]
    a, b = rotate(x - 511.5, y - 383.5, -angle)
    if not horizontal:
        a, b = b, a
    im = np.full(a.shape, 17100.0, np.float32)
    im[(abs(a) < 123) & (abs(b) < 9)] = 29400
    im[(abs(a) < 123) & (abs(b) < 6)] = 5200
    im = cv2.GaussianBlur(im, (0, 0), 1.5)
    im += np.random.default_rng(24).normal(0, 1350, im.shape)
    f = frame(angle, im.clip(0, 65535).astype(np.uint16))
    f.state["controls"].update(detector="lvd", mag=1450)
    dx, dy = (0.44, 0.12) if horizontal else (0.12, 0.44)
    t = Target(f, *f.detector_point(511.5 + dx, 383.5 + dy), 246)
    result = pad_crack._match_tips(t, horizontal)
    du, dv = rotate(result.u - t.u, result.v - t.v, -angle)
    length, across = (du, dv) if horizontal else (dv, du)
    assert length == pytest.approx(-0.44, abs=0.08)
    assert across == pytest.approx(0.0, abs=1e-10)
    assert result.width == t.width and result.frame is f
    f.ro["charging"] = True
    assert pad_crack._match_tips(t, horizontal) is t
    f.ro["charging"] = False
    f.ro["panel"] = {"stageMeta": "charge drift 12 nm"}
    assert pad_crack._match_tips(t, horizontal) is t
    f.ro["panel"] = {}
    for key, value in (("mag", 800), ("detector", "bse"), ("srot", 0.0)):
        controls = f.state["controls"]
        prev, controls[key] = controls[key], value
        assert pad_crack._match_tips(t, horizontal) is t
        controls[key] = prev
    f.image[:] = 20000
    assert pad_crack._match_tips(t, horizontal) is t
