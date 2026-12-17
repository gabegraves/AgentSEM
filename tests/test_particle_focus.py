"""Matched defocus at a measured particle. Synthetic ground truth only."""

import numpy as np
import pytest

from agentsem.model import Frame, NoTarget
from agentsem.particle_focus import correction


def pair(truth, f0=9915.0, df=42.0, pixel=32.0):
    rng = np.random.default_rng(6821)
    h, w = 768, 1024
    y, x = np.ogrid[:h, :w]
    r = np.hypot(x - 503.5, y - 399.6)
    clean = np.where(r < 114.0, 21800.0, 17200.0) + 15500.0 * np.exp(
        -0.5 * ((r - 110.0) / 4.0) ** 2
    )
    fourier = np.fft.rfft2(clean)
    kx, ky = np.meshgrid(
        np.fft.rfftfreq(w) * 2 * np.pi / pixel, np.fft.fftfreq(h) * 2 * np.pi / pixel
    )
    for direction in (-1, 1):
        f = f0 + direction * df
        # v^T Sigma v under deliberate astigmatism, including the signed cross term.
        q = (f - truth[0]) * 2.30
        dx, dy = -truth[1] * 355.0 * 1.36, -truth[2] * 355.0 * 1.36
        var = ((q - dx) * kx + dy * ky) ** 2 + (dy * kx + (q + dx) * ky) ** 2
        img = np.fft.irfft2(fourier * np.exp(-0.5 * var))
        img *= 1.0 + direction * 0.012
        img += rng.normal(0, 200, img.shape)
        if direction == 1:
            img = np.roll(img, (1, -1), axis=(0, 1))
        yield Frame(
            img.clip(0, 65535).astype("uint16"),
            {
                "controls": {
                    "stageX": 0.0,
                    "stageY": 0.0,
                    "res": "1024x768",
                    "dwell": 3e-6,
                    "hv": 15000,
                    "mag": 4000,
                    "spot": 3,
                    "detector": "lvd",
                    "lowVac": True,
                    "pres": 150,
                    "focus": f * 1e-6,
                    "stigX": 0.0,
                    "stigY": 0.0,
                },
                "readouts": {
                    "pixel": pixel * 1e-9,
                    "pressure": 150,
                    "scan": {"frame": 2 + direction},
                },
            },
        )


@pytest.mark.parametrize(
    "truth", [(9916.0, 0.34, -0.41), (9909.0, -0.5, 0.28), (9912.0, 0.05, 0.06)]
)
def test_contrast_shift_and_optical_signs(truth):
    a, b = pair(truth)
    q = correction(a, b)
    assert q["focus"] * 1e6 == pytest.approx(truth[0], abs=2.0)
    assert (q["stigX"], q["stigY"]) == pytest.approx(truth[1:], abs=0.025)
    assert correction(b, a) == pytest.approx(q, abs=1e-8)


@pytest.mark.parametrize("mismatch", ["stage", "pressure", "blank", "one_direction"])
def test_indeterminate_pair(mismatch):
    a, b = pair((9914.0, 0.1, 0.25))
    if mismatch == "stage":
        b.state["controls"]["stageY"] = 5e-6
    elif mismatch == "pressure":
        a.ro["pressure"] = 100.0
    elif mismatch == "blank":
        a.image.fill(17000)
        b.image.fill(17500)
    else:
        a.image[:] = a.image[390:391]
        b.image[:] = b.image[390:391]
    with pytest.raises(NoTarget):
        correction(a, b)


def test_stale_dark_frame_refreshes_once_and_never_supplies_a_fit():
    from agentsem.particle_focus import expose

    a, b = pair((9915.0, 0.3, 0.38))
    a.image[:200] = 0
    frames = [a, b]
    called = []

    def capture(**kw):
        called.append(kw)
        return frames.pop(0)

    assert expose(capture, focus=0.009957) is b
    assert called == [{"focus": 0.009957}] * 2
    frames.extend([a, a])
    with pytest.raises(NoTarget):
        expose(capture, focus=0.009957)
    assert not frames


def test_mismatched_noise_cannot_hide_behind_unbounded_gain():
    a, b = pair((9916.0, 0.1, -0.4))
    a.image[:] = (
        np.random.default_rng(322).normal(16500, 2500, a.image.shape).clip(0, 65535)
    )
    for left, right in ((a, b), (b, a)):
        with pytest.raises(NoTarget):
            correction(left, right)


def test_one_clipped_band_invalidates_a_mostly_good_frame():
    from agentsem.particle_focus import expose

    a, b = pair((9915.0, 0.1, -0.2))
    a.image[:96, ::16] = 0
    assert (a.image == 0).mean() < 0.01
    shots = [a, b]
    assert expose(lambda **kw: shots.pop(0), spot=3) is b
    a.ro["panel"] = {"stageMeta": "charge drift 195 nm"}
    a.image[:] = b.image
    shots = [a, a]
    with pytest.raises(NoTarget):
        expose(lambda **kw: shots.pop(0), spot=3)
