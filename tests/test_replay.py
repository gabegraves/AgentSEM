import json

import cv2
import pytest

from agentsem.replay import DATA, NAMES, RecordedScope, check, replay


def test_recompute_every_answer():
    cv2.setNumThreads(1)
    records = json.loads((DATA / "answers.json").read_text())
    assert set(records) == set(NAMES)
    for name in NAMES:
        actual, scope = replay(name)
        check(actual, scope, records[name])
        if name == "track-crack":
            assert scope.decisions["asic.wires"]["usable"] is False
            assert scope.decisions["asic.pair"]["usable"] is True
            assert scope.decisions["asic.wires"]["snr_y"][:2] == pytest.approx(
                [15.5279, 617.0619], abs=0.01
            )
            assert scope.decisions["asic.pair"]["snr_y"] == pytest.approx(
                [2252.0526, 3224.4397], abs=0.01
            )
            assert scope.decisions["asic.wide_proposal"]["v"] == 267
            assert scope.decisions["asic.symmetry"]["score"] > 0.97
            with pytest.raises(ValueError, match="Replay mismatch"):
                check(dict(actual, x=0), scope, records[name])


def test_changed_setting_rejects_replay():
    scope = RecordedScope("track-crack")
    with pytest.raises(ValueError, match="controls differ"):
        scope.tick(0.5, mag=50000)
    with pytest.raises(ValueError, match="acquisition type"):
        scope.capture()


def test_flat_wire_images_do_not_produce_a_focus_fit():
    from agentsem.model import NoTarget
    from agentsem.wire_focus import estimate

    scope = RecordedScope("track-crack")
    while scope.frames < 1:
        if "image" in scope.rows[scope.index]:
            scope.capture()
        else:
            scope.tick(0.5)
    frames = [scope.capture() for _ in range(4)]
    _, signals = estimate(*frames)
    assert min(signals["snr_y"]) == pytest.approx(15.5279, abs=0.001)
    for frame in frames:
        frame.image.fill(round(frame.image.mean()))
    with pytest.raises(NoTarget, match="Unidentified wire harmonic"):
        estimate(*frames)
