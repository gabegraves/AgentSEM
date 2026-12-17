"""P46 measure_burst, with official session verification at each step."""
from agentsem import cone_angle as ca
from agentsem.decisions import stage
from agentsem.episode import _controls_match
from agentsem.model import NoTarget, Target, parse_charge_drift_m
from agentsem.server import TASKS
from checks import CONE, require

from pillar_burst import CAP, OPTICS, aggregate, grid, measure, pitch_nm


def measure_burst(scope, desc, original):
    require(scope.task == TASKS[8] and scope.official == desc["id"] == CONE,"Cone only")
    scope._verify_session(scope.session, scope.task)
    first = original.frame
    c = first.state["controls"]
    if not _controls_match(c, {**OPTICS, "dwell": 2e-6}) or first is not scope.latest:
        raise NoTarget("Unexpected first pillar")
    pitch, axes = pitch_nm(scope.coarse)
    ov = scope.overview
    layout = ca.locate_metalens_and_test_array(ov)
    if not layout.test_size or layout.test_u is None or layout.test_v is None:
        raise NoTarget("No measured array boundary")
    xy = ov.stage_at(layout.test_u, layout.test_v)
    center = (c["stageX"], c["stageY"])
    plan = grid(center, xy, layout.test_size * ov.pixel, pitch)
    stage("Fixed-contrast pillar series")
    initial = first.state["run"]["time_used"]
    scope.trace.log(
        "burst_plan",
        pitch_nm=pitch,
        axes_nm=axes,
        center=center,
        positions=plan,
        control_angle=original.value,
        counter=initial,
    )
    frames = []
    last_good = None
    f = first
    counter = initial
    for i, pos in enumerate([center, *plan]):
        if i:
            if counter - initial > CAP:
                break
            scope._verify_session(scope.session, scope.task)
            f = scope.capture(stageX=pos[0], stageY=pos[1], dwell=1e-6)
        expected = {
            **c,
            "dwell": 1e-6 if i else 2e-6,
            "stageX": pos[0],
            "stageY": pos[1],
        }
        if not _controls_match(f.state["controls"], expected):
            raise NoTarget("P46 changed controls")
        t = f.state["run"]["time_used"]
        if (
            t < counter
            or scope.alarms
            or scope.reordered
            or parse_charge_drift_m(f.state) > 15e-9
        ):
            raise NoTarget("P46 safety or clock stop")
        counter = t
        r = measure(f)
        if i == 0 and r.get("legacy") != original.value:
            raise NoTarget("P46 center mismatch")
        scope.trace.log("pillar_estimate", index=i, counter=t, extra=t - initial, **r)
        frames.append(r)
        if r["valid"]:
            last_good = Target(f, r["x"], r["y"], r["width"])
        if sum(z["charged"] for z in frames) >= 2:
            raise NoTarget("P46 repeated charge")
        if sum(not z["valid"] for z in frames) > 4:
            break
    combined = aggregate(frames)
    scope.trace.log(
        "burst_average", **combined, extra=counter - initial, count=len(frames)
    )
    last_good.value = combined["angle"]
    scope.completed_burst = last_good
    return last_good
