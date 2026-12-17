"""Overview proposals must survive both detector checks before the search can stop."""

import numpy as np
import pytest

from agentsem import asic, chip_survey
from agentsem.model import Frame, Target


def overview(spot=None, second=None):
    y, _x = np.ogrid[:768, :1024]
    a = (
        28500.0
        + 7200 * np.sin(y * 2.3)
        + np.random.default_rng(887).normal(0, 2200, (768, 1024))
    )
    a[227, 532:546] += 32000
    if spot:
        a[spot] = 63600
    if second:
        a[second] = 64500
    return Frame(
        a.clip(0, 65535).astype("uint16"),
        {
            "controls": {"res": "1024x768", "mag": 100, "detector": "bse"},
            "readouts": {
                "mag": 100,
                "scan": {"frame": 2},
                "pixel": 1.24e-6,
                "stage": {"x": 0.0, "y": 0.0},
            },
        },
    )


def test_stationary_particle_survives_horizontal_interference():
    box = (201, 522, 518, 555)
    assert chip_survey.bright_spot(overview().image, box) is None
    hit = chip_survey.bright_spot(overview((202, 540)).image, box)
    assert hit is not None
    u, v, score = hit
    assert (u, v) == pytest.approx((540, 202), abs=0.3) and score >= 9
    assert chip_survey.bright_spot(overview((202, 540), (202, 526)).image, box) is None


def test_track_gap_survives_bursts():
    _y, x = np.ogrid[:768, :206]
    metal = x % 10 < 5
    rng = np.random.default_rng(221)
    a = 17500.0 + metal * 18500.0 + rng.normal(0, 3700, (768, 206))
    a[204, 80:140] -= 20000
    assert chip_survey.crack(a, 0.19e-6) is None
    a[523:527, 120:125] -= 18000
    u, v, score = chip_survey.crack(a, 0.19e-6)
    assert (u, v) == pytest.approx((122, 524.5), abs=1.6)
    assert score >= 5


@pytest.mark.parametrize("confirmed", [True, False])
def test_short_never_submits_an_overview_without_verification(monkeypatch, confirmed):
    from agentsem import wire_focus

    frame = overview((202, 540))
    m3 = asic.Terrace(
        2,
        518,
        555,
        "H",
        -43 * frame.pixel,
        -6 * frame.pixel,
        -138 * frame.pixel,
        183 * frame.pixel,
    )
    m4 = asic.Terrace(
        3,
        555,
        595,
        "V",
        -83 * frame.pixel,
        -43 * frame.pixel,
        -138 * frame.pixel,
        183 * frame.pixel,
    )
    cfg = {"focus": 0.009909, "stigX": -0.28, "stigY": 0.26}
    monkeypatch.setattr(wire_focus, "measure", lambda *args: (cfg, 1.8e-6, 1.0e-6))
    steps = []
    result = Target(frame, 512.0, 384.0, 85.0)

    def capture(**kw):
        assert all(kw[k] == v for k, v in cfg.items())
        steps.append("image")
        return frame

    def verify(task, region, cand, grab, pre_tuned=False):
        assert pre_tuned and region.index == 2
        assert (cand.x, cand.y) == pytest.approx(frame.stage_at(540, 202), abs=1.0e-6)
        grab(detector="bse")
        grab(detector="lvd")
        return result if confirmed else None

    def sweep(*args, **kwargs):
        steps.append("survey")
        return []

    monkeypatch.setattr(asic, "_verify_candidate", verify)
    monkeypatch.setattr(asic, "_sweep_terrace", sweep)
    target = asic.wire_target(asic.TASKS[1], frame, [m3, m4], capture)
    assert (target is result) == confirmed
    assert steps == ["image", "image"] + ([] if confirmed else ["survey"])


@pytest.mark.parametrize("row,col", [(522, 535), (300, 551), (522, 551)])
def test_spot_near_last_roi_row_and_column(row, col):
    frame = overview()
    frame.image[row, col] = 65000
    hit = chip_survey.bright_spot(frame.image, (201, 522, 518, 555))
    assert hit and hit[:2] == pytest.approx((col, row), abs=0.4)
