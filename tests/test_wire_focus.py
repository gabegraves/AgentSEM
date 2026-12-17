import numpy as np
import pytest

from agentsem import wire_focus as wf
from agentsem.model import Frame, NoTarget


def probe(f, x, y, *, truth=(0.009891, -0.30, 0.28), blank=False):
    df = (f - truth[0]) * 1e6 * wf.CF
    da = (x - truth[1]) * wf.CS
    db = (y - truth[2]) * wf.CS
    v, u = np.mgrid[:384, :512]

    def signal(a, p, s):
        return (
            np.cos(2 * np.pi * a * 125 / p)
            * 7500
            * np.exp(-0.5 * (2 * np.pi / p) ** 2 * (s * s + db * db))
        )

    a = 30000 + np.where(u < 256, signal(v, 992, df + da), signal(u, 1800, df - da))
    if blank:
        a.fill(30000)
    return Frame(
        a.astype(np.uint16).repeat(2, 0).repeat(2, 1),
        {
            "controls": {"focus": f, "stigX": x, "stigY": y, "res": "512x384"},
            "readouts": {"pixel": 62.5e-9, "mag": 2000, "pressure": 80.0},
        },
    )


def test_recovery():
    fm, fp, ym, yp = (
        probe(0.009915 + df * 1e-6, 0, y)
        for df, y in ((-45, 0), (45, 0), (0, -0.24), (0, 0.24))
    )
    s, d = wf.estimate(fm, fp, ym, yp)
    assert wf.accepted(s, d)
    assert s["focus"] == pytest.approx(0.009891, abs=1.0e-6)
    assert s["stigX"] == pytest.approx(-0.30, abs=0.01)
    assert s["stigY"] == pytest.approx(0.28, abs=0.01)
    assert wf.estimate(fp, fm, yp, ym)[0] == pytest.approx(s)


def test_blank():
    with pytest.raises(NoTarget):
        wf.estimate(
            *(
                probe(0.009915 + df * 1e-6, 0, y, blank=True)
                for df, y in ((-45, 0), (45, 0), (0, -0.24), (0, 0.24))
            )
        )


def test_reject_wrong_site_and_low_signal():
    fm, fp, ym, yp = (
        probe(0.009915 + df * 1e-6, 0, y)
        for df, y in ((-45, 0), (45, 0), (0, -0.24), (0, 0.24))
    )
    cfg, d = wf.estimate(fm, fp, ym, yp)
    assert not wf.accepted(cfg, {**d, "snr_x": [1, 500, 500, 500]})
    yp.state["controls"]["stageY"] = 1e-5
    with pytest.raises(NoTarget, match="site"):
        wf.estimate(fm, fp, ym, yp)


@pytest.mark.parametrize("confirm", [False, True])
def test_early_validation_and_full_budget(monkeypatch, confirm):
    from agentsem import asic, track_short
    from agentsem.model import Target

    captures = []
    checks = []
    tr = asic.Terrace(2, 100, 200, "H", -40e-6, 0.0, -200e-6, 200e-6, pitch_m=1e-6)

    def capture(**kw):
        captures.append(kw)
        return probe(0.009915, 0, 0)

    def detect(frame, terrace, nat, nat_px, sl, strict):
        n = len(captures)
        return [
            asic.Candidate(
                -20e-6,
                n * 10e-6,
                1e-6,
                2.4,
                "short",
                2,
                1e-6,
                metrics={"strict_connected": True},
            )
        ]

    def verify(task, terrace, cand, capture, *, pre_tuned):
        checks.append(cand)
        if confirm:
            return Target(probe(0.009915, 0, 0), 512, 384, 45)

    monkeypatch.setattr(asic, "_verify_candidate", verify)
    monkeypatch.setattr(asic, "_roi_for_terrace", lambda *args: (0, 100, 0, 100))
    monkeypatch.setattr(track_short, "detect_shorts_in_roi", detect)
    res = asic._sweep_terrace(
        tr,
        asic.TASKS[1],
        capture,
        [],
        wire_focus={"focus": 0.009915, "stigX": 0.0, "stigY": 0.0},
    )
    assert len(checks) == 1
    if confirm:
        assert len(captures) == 1 and isinstance(res, Target)
    else:
        assert len(res) >= 4 and len(captures) == len(res) + 1
        assert all(c != checks[0] for c in res)
        assert all(x["dwell"] == 2.0e-6 and x["detector"] == "bse" for x in captures)


def test_find_boundary_from_measured_window():
    from agentsem import asic

    for shift in [-25, 75]:
        a = np.full((768, 1024), 14000, dtype=np.uint16)
        seam = 500 + shift
        a[200:520, seam - 38 : seam - 2] = 32000
        a[200:520, seam + 2 : seam + 38 : 3] = 39000
        frame = Frame(
            a,
            {
                "readouts": {"stage": {"x": 0, "y": 0}, "pixel": 1.24e-6},
                "controls": {"res": "1024x768"},
            },
        )
        h, v = asic.quick_pair(frame)
        assert (
            abs((h.u1 + v.u0) / 2 - seam) < 4
            and h.orientation == "H"
            and v.orientation == "V"
        )
        a.fill(20000)
        assert asic.quick_pair(frame) is None


def test_weak_rapid_fit_reuses_geometry(monkeypatch):
    from types import SimpleNamespace

    from agentsem import asic, fast_start, practice

    task = asic.TASKS[0]
    frame = object()
    pair = (object(), object())
    expected = object()
    scope = SimpleNamespace(capture=None)
    monkeypatch.setattr(asic, "quick_pair", lambda frame: pair)
    monkeypatch.setattr(asic, "wire_target", lambda *args: None)

    def search(t, zoom, layers, capture):
        assert t == task and zoom is frame and layers == list(pair)
        return expected

    monkeypatch.setattr(asic, "search_layers", search)
    monkeypatch.setattr(practice, "finish_target", lambda task, scope, target: target)
    assert fast_start.solve_wires(task, scope, frame) is expected


def test_weak_final_needs_fine_tuning():
    from types import SimpleNamespace

    from agentsem import asic, fast_start
    from agentsem.model import Target

    f = probe(0.009915, 0, 0, blank=True)
    f.state["run"] = {"time_used": 10, "actions_used": 15, "attempts_used": 0}
    f.state["controls"]["res"] = "1024x768"
    f.state["controls"].update({"wobble": False, "tvScan": False, "reduced": False})
    f.ro.update(
        {
            "beam": True,
            "scan": {"frame": 1, "frozen": False},
            "stage": {"x": 0.0, "y": 0.0},
            "touchAlarm": False,
        }
    )
    scope = SimpleNamespace(state=f.state, latest=f, alarms=0)
    for width in [5, 31]:
        assert not fast_start._ready(asic.TASKS[0], scope, Target(f, 512, 384, width))
    scope.alarms = 1
    with pytest.raises(NoTarget, match="unsafe"):
        fast_start._ready(asic.TASKS[0], scope, Target(f, 512, 384, 40))


def test_independent_stig_estimates_must_agree():
    cfg = {"focus": 0.00993281, "stigX": 0.6494, "stigY": 0.3391}
    # The two pitches in a blurred 5,300x crack close-up had strong signal
    # at first but their astigmatism estimates did not agree.
    d = {
        "snr_x": [675, 4029, 2362, 2880],
        "snr_y": [202, 2492, 474, 1655],
        "y_from_x": 0.2407,
        "y_from_y": 0.4374,
        "x_pitch_nm": 2015.4,
        "y_pitch_nm": 1098.4,
    }
    assert not wf.accepted(cfg, d)


@pytest.mark.parametrize("reject_y", [False, True])
def test_reuse_first_y_pair_only_after_independent_fine_wires(reject_y):
    from types import SimpleNamespace

    origin = 0.009915
    truth = (0.009913, -0.30, 0.43)
    shots = []

    def capture(**kw):
        f = probe(kw["focus"], kw["stigX"], kw["stigY"], truth=truth)
        # Fine-band probes disappear at the initial setting. Keep the
        # coarser direction, from which a new exposure can be chosen.
        if len(shots) < 4:
            f.image[:, :512] = 30000
        if len(shots) < 4 and reject_y:
            # A different period at the same site invalidates the shortcut.
            indices = (np.arange(256) * 0.94).astype(int)
            f.image[:, 512:] = f.image[:, 512 + 2 * indices].repeat(2, axis=1)
        shots.append(f)
        return f

    center = SimpleNamespace(x_center=0.0, y_center=0.0)
    initial = probe(origin, 0, 0)
    result = wf.measure(initial, center, center, capture)
    assert result is not None
    cfg, x, y = result
    assert len(shots) == (8 if reject_y else 6)
    assert np.array([cfg["focus"] * 1e6, cfg["stigX"], cfg["stigY"]]) == pytest.approx(
        (truth[0] * 1.0e6, *truth[1:]), abs=0.03
    )
    assert x / y == pytest.approx(1800 / 992, rel=0.015)


def test_rising_pressure_invalidates_y_response():
    frames = [
        probe(0.009915 + df * 1.0e-6, 0.0, dy)
        for df, dy in [(-45, 0), (45, 0), (0, -0.24), (0, 0.24)]
    ]
    frames[2].ro["pressure"] = 65.1
    frames[3].ro["pressure"] = 71.1
    pair = [probe(0.009915 + df * 1.0e-6, -0.3, 0.28) for df in (-45, 45)]
    with pytest.raises(NoTarget, match="pressure"):
        wf._recentered(frames, pair)
