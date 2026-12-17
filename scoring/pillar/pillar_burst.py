"""P46. A bounded, fixed-contrast grid on an ordinary zero-point pillar array."""

import math
import re
from statistics import fmean, stdev

import halo_span
import numpy as np
from agentsem import cone_angle as ca
from agentsem.decisions import recording, stage
from agentsem.episode import _controls_match, budget, validate
from agentsem.model import NoTarget, Target, parse_charge_drift_m
from agentsem.paired import PairedInstrument
from agentsem.server import TASKS, contract, verify_session
from scipy.optimize import minimize_scalar

OFFSETS = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))
OPTICS = {
    "mag": 100000,
    "hv": 1500,
    "spot": 2,
    "contrast": 42,
    "res": "1024x768",
    "detector": "inlens",
    "tilt": 0.0,
    "rot": 0.0,
    "srot": 0.0,
}
CAP = 3.5


class BurstInstrument(PairedInstrument):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.coarse = []
        self.overview = None
        self.charged = 0
        self.completed_burst = None

    def _step(self, settings, seconds, *, ordered=False):
        out = super()._step(settings, seconds, ordered=ordered)
        if self.reordered:
            raise NoTarget("P46 control reordering")
        return out

    def observe(self, state):
        value = super().observe(state)
        if parse_charge_drift_m(value) > 15e-9:
            raise NoTarget("P46 drift above 15 nm")
        return value

    def capture(self, **cmd):
        self.completed_burst = None
        f = super().capture(**cmd)
        c = f.state["controls"]
        if c["mag"] == 100:
            self.overview = f
        if c["mag"] == 12000 and c["detector"] == "etd":
            self.coarse.append(f)
        if c["mag"] == 100000 and f.ro.get("charging"):
            self.charged += 1
            if self.charged >= 2:
                raise NoTarget("P46 second charged pillar")
        return f

    def _checked_answer(self, task, target):
        if target.frame is self.latest:
            return super()._checked_answer(task, target)
        # A scalar describes the array. Keep its last accepted observation
        # separate from a rejected terminal exposure and its current meter.
        if (
            task != TASKS[8]
            or task != self.task
            or self.completed_burst is not target
            or self.state is not self.latest.state
            or self.alarms
            or self.reordered
            or self.latest.ro.get("charging")
        ):
            raise NoTarget("P46 invalid series endpoint")
        verify_session(self.session, task)
        budget(self.state, submitting=True)
        answer = validate(task, target, target.frame.state, self.alarms)
        self.trace.log(
            "check",
            measurement_frame=target.frame.ro["scan"]["frame"],
            alarms=self.alarms,
            from_wait=True,
            **self.state,
        )
        return answer, self.state


def pitch_nm(frames):
    """Fit a common physical pitch independently along each of the two axes."""

    def strength(f):
        return ca.isotropic_sharpness(f.image[:: f.step, :: f.step])

    if not frames or max(map(strength, frames)) < 8000:
        raise NoTarget("No sharp 12k frame for the lattice")
    f = max(frames, key=strength)
    a = f.image[:: f.step, :: f.step].astype(float)
    estimates = []
    for axis in (0, 1):
        v = a.mean(axis=axis)
        v = (v - v.mean()) * np.hanning(v.size)
        phase = 2j * np.pi * np.arange(len(v)) * f.step * f.pixel * 1e9 / 0.998

        def loss(freq, phase=phase, v=v):
            return -abs(np.dot(v, np.exp(phase * freq)))

        grid = np.linspace(1 / 900, 1 / 530, 40)
        step = grid[1] - grid[0]
        best = grid[np.argmin([loss(t) for t in grid])]
        opt = minimize_scalar(
            loss,
            bounds=(best - step, best + step),
            method="bounded",
            options={"xatol": 1.0e-10},
        )
        estimates.append(float(1 / opt.x))
    if abs(estimates[0] - estimates[1]) > 5:
        raise NoTarget("P46 lattice axes disagree")
    return round(fmean(estimates) / 10) * 10, estimates


def grid(center, xy, side, pitch):
    """One pitch is in nm. Positions, field sizes and stage limits are in metres."""
    step = pitch * 1e-9
    dx = step * (3 if 2 * step < 1.27e-6 else 2)
    dy = 2 * step
    if dx < 1.27e-6 or dy < 0.9525e-6:
        raise NoTarget("P46 raster overlap")
    coords = [(center[0] + i * dx, center[1] + j * dy) for i, j in OFFSETS]
    for point in [center, *coords]:
        for pos, ref, edge in zip(point, xy, (0.635e-6, 0.47625e-6), strict=True):
            if abs(pos - ref) + edge + 10e-6 > side * 0.5 or abs(pos) > 0.0006:
                raise NoTarget("P46 site outside test array")
    return coords


class Estimate:
    def log(self, event, **data):
        if event == "decision" and data["name"] == "metalens.inlens_taper":
            self.signal = data["output"]


def measure(f):
    sig = Estimate()
    panel = f.ro.get("panel") or {}
    known = re.search(
        r"charge\s+drift\s+[0-9.]+\s*(nm|µm|um)",
        panel.get("stageMeta") or "",
        re.IGNORECASE,
    )
    drift = parse_charge_drift_m(f.state) * 1e9 if known else None
    charged = bool(f.ro.get("charging"))
    with recording(sig):
        try:
            angle, (x, y, w) = ca._measure_inlens_taper(f)
        except NoTarget as error:
            return {
                "valid": False,
                "reason": str(error),
                "angle": None,
                "drift_nm": drift,
                "charged": charged,
            }
    width = sig.signal["sig_rec_nm"]
    bad = []
    if not angle or not math.isfinite(angle):
        bad.append("no fit")
    if width is None or width > 7:
        bad.append("blur")
    if drift is not None and drift > 5:
        bad.append("drift")
    if charged:
        bad.append("charging")
    halo = {}
    if not bad:
        try:
            halo = halo_span.measure(f, sig.signal)
        except (NoTarget, ValueError) as exc:
            bad.append(str(exc))
    return {
        **halo,
        "angle": halo.get("halo_angle"),
        "legacy": angle,
        "x": x,
        "y": y,
        "width": w,
        "sigma_nm": width,
        "valid": not bad,
        "reason": ",".join(bad),
        "drift_nm": drift,
        "charged": charged,
    }


def aggregate(estimates):
    good = [r for r in estimates if r["valid"]]
    if len(good) < 5:
        raise NoTarget("P46 insufficient valid pillars")
    spans = sorted(r["span_nm"] for r in good)
    trimmed = fmean(spans[1:-1])
    halo = halo_span.angle(trimmed)
    ordinary = fmean(sorted(r["legacy"] for r in good)[1:-1])
    matched = [(r["angle"] + r["legacy"]) / 2 for r in good]
    cv = stdev(matched) / fmean(matched)
    return {
        "angle": (ordinary + halo) / 2,
        "ordinary": ordinary,
        "halo": halo,
        "trimmed_nm": trimmed,
        "valid": len(good),
        "raw_mean": fmean(matched),
        "se_fraction": cv / math.sqrt(len(good)),
        "se_nine": cv / 3,
    }


def measure_burst(scope, desc, original):
    if scope.task != TASKS[8]:
        raise ValueError("P46 zero-point cone only")
    contract(desc, scope.task)
    verify_session(scope.session, scope.task)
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
            verify_session(scope.session, scope.task)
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
