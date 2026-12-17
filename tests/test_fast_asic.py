"""Check integer and floating-point conditioning of a raw survey."""

import numpy as np
import pytest

from agentsem import asic


@pytest.mark.parametrize("shape", [(37, 43), (65, 64), (384, 512)])
def test_uint16_despiking_equivalence(shape):
    p = np.random.default_rng(53)
    a = p.integers(6000, 9000, shape, dtype=np.uint16)
    a[12, 2:20] = 65535
    a[9, :] = 0
    assert np.array_equal(asic.despike_rows(a), asic.despike_rows(a.astype(np.float32)))
    assert asic._adc_median(a) == np.median(a)
    assert asic._noise_sigma(a) == asic._noise_sigma(a.astype(np.float32))
    assert a[12, 2] == 65535


@pytest.mark.parametrize(
    "values", [[0, 65535], [0, 0, 1, 65535], [0, 0, 0, 65535], [1, 32767, 65535]]
)
def test_histogram_extremes(values):
    a = np.asarray([values], np.uint16)
    assert asic._adc_median(a) == np.median(a)


@pytest.mark.parametrize("edge", ["top", "bottom"])
def test_clipped_bright_cap_is_a_proposal_only(edge):
    from agentsem.model import Frame
    from agentsem.track_short import detect_shorts_in_roi

    r, c = np.mgrid[:180, :256]
    y = 0 if edge == "top" else 179
    profile = r % 10
    if edge == "bottom":
        profile = (179 - r) % 10
    a = np.where((profile >= 4) & (profile < 8), 32000, 12000).astype(np.float32)
    tr = asic.Terrace(2, 0, 256, "H", -40e-6, 0, -200e-6, 200e-6, pitch_m=850e-9)
    f = Frame(
        a.astype(np.uint16),
        {
            "controls": {"res": "1024x768"},
            "readouts": {"stage": {"x": 0, "y": 0}, "pixel": 85e-9},
        },
    )

    def detect(strict):
        return detect_shorts_in_roi(f, tr, a, f.pixel, (0, 180, 0, 256), strict)

    assert not detect(False)
    a[(r - y) ** 2 + (c - 110) ** 2 < 10**2] = 48000
    candidates = detect(False)
    assert len(candidates) == 1 and candidates[0].u == pytest.approx(110, abs=1)
    assert candidates[0].metrics["border_clipped"]
    assert not asic._request_early(candidates[0]) and not detect(True)
    a[:, 82:140] = 47000
    assert not detect(False)
