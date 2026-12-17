"""Estimate column settings from four shared perturbations at fixed geometry."""

import math

from .model import NoTarget
from .optics import align_column, reset, sc_swing, swing

SOURCE = ("gtX", "gtY", "gsX", "gsY")
STEP = 0.96


def lens_center(values, h=STEP):
    """Invert squared swing = kx (x-u)^2 + ky (y-v)^2 from ±h on each axis.

    Pair means are c + k_i h², differences give k_i u_i. The unknown
    c = kx u² + ky v² is the smaller root, since |(u,v)| must be < h.
    Require a sign change to reject ambiguous or non-physical readings.
    """
    if any(v is None or not math.isfinite(v) or v < 0 for v in values):
        raise NoTarget("Missing lens observations")
    xp, xm, yp, ym = (v * v for v in values)
    mx, my = (xp + xm) / 2, (yp + ym) / 2
    dx, dy = (xm - xp) / (4 * h), (ym - yp) / (4 * h)
    if min(mx, my) <= 0:
        raise NoTarget("No measurable lens curvature")

    def residual(c):
        return h * h * (dx * dx / (mx - c) + dy * dy / (my - c)) - c

    # The convex residual's minimum is where |(u(c),v(c))| = h.
    # A half-mean bracket only works for circular response contours.
    lo, hi = 0.0, min(mx, my)
    for _ in range(46):
        mid = (lo + hi) / 2
        if h * math.hypot(dx / (mx - mid), dy / (my - mid)) > 1:
            hi = mid
        else:
            lo = mid
    lo, hi = 0.0, lo
    if residual(hi) >= 0:
        raise NoTarget("Unresolved lens curvature")
    for _ in range(40):
        mid = (lo + hi) / 2
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    x, y = dx * h * h / (mx - hi), dy * h * h / (my - hi)
    if math.hypot(x, y) >= h:
        raise NoTarget("Lens outside measured region")
    return x, y


def probes():
    zero = dict.fromkeys((*SOURCE, "apX", "apY", "scX", "scY"), 0.0)
    for i, key in enumerate(SOURCE):
        axis = "X" if i < 2 else "Y"
        cfg = {**reset(), "mag": 2000, "res": "128x96"} if i == 0 else {}
        yield {
            **cfg,
            **zero,
            key: 0.12,
            "ap" + axis: STEP * (-1) ** i,
            "sc" + axis: STEP * (-1) ** i,
        }


def corrections(initial, observations):
    baseline = initial["readouts"]["gunTransmission"]
    if len(observations) != 4 or not 0 < baseline <= 1:
        raise NoTarget("No stable source reference")
    result = {}
    for i, (key, state) in enumerate(zip(SOURCE, observations, strict=True)):
        current = state["readouts"]["gunTransmission"]
        if not 0 < current <= 1:
            raise NoTarget("Unusable source current")
        coef = 0.06 if i < 2 else 0.10
        result[key] = (0.12**2 + coef * math.log(current / baseline)) / 0.24
        if not abs(result[key]) <= 1:
            raise NoTarget("Source correction out of range")
    for name, meter in (("ap", swing), ("sc", sc_swing)):
        x, y = lens_center([meter(s) for s in observations])
        result[name + "X"] = x
        result[name + "Y"] = y
    return result


def satisfactory(state):
    sc = sc_swing(state)
    return (
        state["readouts"]["gunTransmission"] >= 0.98
        and sc is not None
        and max(swing(state), sc) <= 0.7
    )


def align_five(tick, initial):
    """Check the result at the probe geometry before accepting the estimate."""
    if any(initial["controls"].get(k) != 0 for k in SOURCE):
        return align_column(tick)
    data = [tick(0.1, **settings) for settings in probes()]
    try:
        settings = corrections(initial, data)
    except NoTarget:
        return align_column(tick)
    final = tick(0.1, **settings)
    if satisfactory(final):
        return final
    return align_column(tick)


def _two_ranges(xp, yp, gain, h=STEP):
    """Recover the near intersection of ranges from (+h,0) and (0,+h)."""
    if any(v is None or not math.isfinite(v) or v < 0 for v in (xp, yp)):
        raise NoTarget("Missing crossover lens reading")
    a, b = (xp / gain) ** 2, (yp / gain) ** 2
    difference = (b - a) / (2 * h)
    squared = a + b - h**2 - difference**2
    if squared <= 0:
        raise NoTarget("Inconsistent lens readings")
    total = h - math.sqrt(squared)
    x, y = (total + difference) / 2, (total - difference) / 2
    if math.hypot(x, y) >= h / math.sqrt(2):
        raise NoTarget("Ambiguous lens center")
    return x, y


def _stale_field(s):
    ro = s["readouts"]
    width = ro.get("panel", {}).get("hfwMeta")
    m = ro.get("hfw") or ro.get("pixel", 0.0) * 1024
    return width and m and not width.startswith(f"HFW {m * 1e6:.1f} µm")


def crossover(tick, initial, *, prime_chip=False):
    """Use public source-tip displacement plus two source-shift current ratios.

    At the fixed probe geometry, four-point calibration on the four specimen
    families measured aperture and stigmator gains of 27.0 and 12.1 px/unit.
    The caller must disable crossover and verify the next panel reading.
    """
    # If the caller already read the initial transmission, use a small
    # perturbation against that baseline. Fresh allocations need no GET.
    c = initial["controls"] if initial else dict.fromkeys(SOURCE, 0.0)
    base = initial["readouts"]["gunTransmission"] if initial else None
    radii = []
    if base is not None and not 0 < base <= 1:
        raise NoTarget("Invalid source reference")
    answer = {"xover": False}
    measurements = []
    tip = None
    for i, axis in enumerate("XY"):
        key = "gs" + axis
        delta = 0.60 if base is None else (0.12 if c[key] <= 0 else -0.12)
        changes = (
            {**reset(), "mag": 2000, "res": "128x96", "xover": True} if not i else {}
        )
        changes.update({k: c[k] for k in SOURCE})
        changes[key] = c[key] + delta
        for lens in ("ap", "sc"):
            changes[lens + "X"] = STEP if i == 0 else 0.0
            changes[lens + "Y"] = STEP if i == 1 else 0.0
        # Start pumping on the second small raster. The 100× image
        # then needs just a normal scan, without streaming the pump-down.
        if i and prime_chip:
            changes.update(lowVac=True, pres=80, detector="bse")
        state = tick(5.0 if i and prime_chip else 0.5, **changes)
        # The numeric readout can update before the panel strings. On
        # crack 58 the first probe still displayed the 1060× field width.
        # Even a matching controls response can arrive before pressure
        # starts changing. Complete the existing transition on the small
        # raster so the first full image is not buried under old frames.
        late = i and prime_chip and (state["readouts"].get("pressure") or 0.0) < 65.0
        if (
            late
            or _stale_field(state)
            or (
                i
                and all(
                    read(state) == read(measurements[0]) for read in (swing, sc_swing)
                )
            )
        ):
            state = tick(5.0 if late else 0.5)
            if _stale_field(state):
                raise NoTarget("Stale lens panel")
        measurements.append(state)
        r = state["readouts"]
        reading = r.get("xover")
        if not reading or len(reading) != 2 or (tip and math.dist(tip, reading) > 1e-5):
            raise NoTarget("Unstable crossover")
        tip = reading
        t = r["gunTransmission"]
        if not 0 < t <= 1:
            raise NoTarget("Invalid transmission")
        if base is None:
            # Remove the observed tilt contribution to -log(transmission).
            # The remaining term is a squared distance from the shift probe.
            distance2 = -0.1 * (math.log(t) + math.hypot(*reading) ** 2 / 0.06)
            if not distance2 >= 0:
                raise NoTarget("Inconsistent source transmission")
            radii.append(math.sqrt(distance2))
        else:
            answer[key] = c[key] + (delta * delta + 0.1 * math.log(t / base)) / (
                2 * delta
            )
        answer["gt" + axis] = c["gt" + axis] - reading[i]
    if base is None:
        answer["gsX"], answer["gsY"] = _two_ranges(*radii, 1.0, h=delta)
    if any(not abs(answer[k]) <= 1 for k in SOURCE):
        raise NoTarget("Crossover correction outside travel")
    for lens, meter, gain in (("ap", swing, 27.0), ("sc", sc_swing, 12.1)):
        answer[lens + "X"], answer[lens + "Y"] = _two_ranges(
            *(meter(s) for s in measurements), gain
        )
    return answer
