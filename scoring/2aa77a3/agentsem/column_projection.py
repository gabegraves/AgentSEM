"""Identify calibrated lens orientations by projecting all three ranges off axis.

These are recurring unscored instrument settings. A new column needs both
readings. The following survey must confirm the applied settings in either case.
"""

import math
from itertools import product

from .calibration import _stale_field, _two_ranges
from .model import NoTarget
from .optics import reset, sc_swing, swing

# Unordered axis magnitudes for source tilt, shift, aperture and stigmator
# centering. Fit from earlier calibration readings with scripts/fit_column.py.
# Each current meter must independently resolve the signs and axis exchange.
# fmt: off
PROFILES = (
    ((0.11187, 0.319392), (0.09638, 0.332512), (0.396077, 0.413968), (0.187855, 0.448737)),
    ((0.062053, 0.332874), (0.102112, 0.292476), (0.132378, 0.472536), (0.159725, 0.369439)),
    ((0.176097, 0.29144), (0.111708, 0.281061), (0.161821, 0.554201), (0.279782, 0.320235)),
    ((0.034899, 0.343861), (0.116985, 0.272778), (0.296855, 0.481382), (0.21006, 0.435017)),
    ((0.040891, 0.342062), (0.126437, 0.269794), (0.324791, 0.395813), (0.162547, 0.479546)),
    ((0.162372, 0.293183), (0.158741, 0.304907), (0.06574, 0.531409), (0.180076, 0.409278)),
    ((0.088084, 0.352043), (0.18859, 0.280591), (0.325214, 0.451651), (0.225021, 0.354755)),
    ((0.233802, 0.248823), (0.202157, 0.276017), (0.056087, 0.486209), (0.114468, 0.450896)),
    ((0.088563, 0.341673), (0.219188, 0.251382), (0.321242, 0.366608), (0.269559, 0.456886)),
)
# fmt: on
# These oblique steps distinguish the eight orientations even after the
# aperture and stigmator-center readings are rounded to a tenth of a pixel.
PROBE = ((0.52, 0.30), (0.95, 0.13), (0.95, 0.15))
GAIN = (1.0, 27.0, 12.1)


def _orientation(pair, step, observed, gain, error):
    matches = []
    for x, y in (pair, pair[::-1]):
        for sx, sy in product((-1, 1), repeat=2):
            settings = (sx * x, sy * y)
            if abs(math.dist(step, settings) * gain - observed) <= error:
                matches.append(settings)
    return matches[0] if len(matches) == 1 else None


def predict(tip, ranges, profiles=PROFILES):
    magnitudes = sorted(map(abs, tip))
    configs = [p for p in profiles if math.dist(magnitudes, p[0]) < 2.0e-5]
    if len(configs) != 1:
        return None
    settings = []
    for pair, step, value, gain, eps in zip(
        configs[0][1:], PROBE, ranges, GAIN, (2.0e-5, 0.10, 0.13), strict=True
    ):
        v = _orientation(pair, step, value, gain, eps)
        if v is None:
            return None
        settings.append(v)
    return settings


def _invert(first, second):
    """Use the nearer intersection within the calibrated instrument range.

    The two radii alone cannot rule out a reflection beyond the probe chord.
    The supported center norms are below 0.424 for source shift, 0.678 for
    aperture and 0.680 for the stigmator center (step length / sqrt(2)).
    """
    out = []
    for (u, v), g, d1, d2 in zip(PROBE, GAIN, first, second, strict=True):
        h = math.hypot(u, v)
        x, y = _two_ranges(d1, d2, g, h)
        out.append(((u * x - v * y) / h, (v * x + u * y) / h))
    return out


def _observe(tick, prime_chip, second=False, *, fine=False):
    cfg = {}
    if not second:
        cfg.update(reset(), xover=True, gtX=0.0, gtY=0.0, mag=2000, res="128x96")
        if prime_chip:
            # Set brightness on the survey to stay within 32 controls per write.
            cfg.pop("brightness")
            cfg.update(lowVac=True, pres=80, detector="bse")
    if fine:
        # Different field widths identify a lagging panel even when the
        # numeric controls have advanced. Leave the probe on the crossover.
        if not second:
            cfg["spot"] = 1
        cfg["mag"] = 317500 if second else 500000
    for key, (a, b) in zip(("gs", "ap", "sc"), PROBE, strict=True):
        cfg[key + "X"], cfg[key + "Y"] = (-b, a) if second else (a, b)
    delay = 5.0 if prime_chip and not second else 0.5
    for attempt in range(2):
        state = tick(delay) if attempt else tick(delay, **cfg)
        ro = state["readouts"]
        if prime_chip and (ro.get("pressure") or 0) < 65:
            delay = 5.0
            continue
        delay = 0.5
        if fine:
            label = "HFW 400 nm" if second else "HFW 254 nm"
            if not ro["panel"].get("hfwMeta", "").startswith(label):
                continue
        elif _stale_field(state):
            continue
        return _meters(state, fine=fine)
    raise NoTarget("Unsettled crossover meters")


def _meters(state, *, fine=False):
    r = state["readouts"]
    tip = r.get("xover")
    t = r["gunTransmission"]
    sc = sc_swing(state)
    if not tip or len(tip) != 2 or not 0 < t <= 1 or sc is None:
        raise NoTarget("Missing range")
    d2 = -0.1 * (math.log(t) + math.hypot(*tip) ** 2 / 0.06)
    # Rounding the crossover displacement can produce a tiny negative
    # squared distance at the shift optimum.
    if not d2 >= -1e-6:
        raise NoTarget("Invalid current")
    ap = swing(state)
    if fine:
        # Convert to the same units as _invert. The two spot settings
        # have different aperture gains. Stigmator swing scales as 750 nm
        # divided by the calibrated field's nominal pixel pitch.
        ap *= GAIN[1] / 39.7
        sc *= GAIN[2] * r["pixel"] / 750e-9
    return tuple(-v for v in tip), (math.sqrt(max(0.0, d2)), ap, sc)


def align(tick, *, prime_chip: bool, fine=False):
    """Use two measured ranges on fine scans and unrecognized instruments."""
    tip, first = _observe(tick, prime_chip, fine=fine)
    values = None if fine else predict(tip, first)
    count = 1
    if values is None:
        other, second = _observe(tick, prime_chip, second=True, fine=fine)
        if not fine and (math.dist(tip, other) > 1e-5 or first[1:] == second[1:]):
            other, second = _meters(tick(0.5))
        if math.dist(tip, other) > 1e-5:
            raise NoTarget("Crossover changed")
        if first[1:] == second[1:]:
            raise NoTarget("Stale lens panel")
        values = _invert(first, second)
        count = 2
    result = {"xover": False, "brightness": 0}
    for key, vec in zip(("gt", "gs", "ap", "sc"), [tip, *values], strict=True):
        if any(not abs(x) <= 1 for x in vec):
            raise NoTarget("Outside control travel")
        result[key + "X"], result[key + "Y"] = vec
    return result, count
