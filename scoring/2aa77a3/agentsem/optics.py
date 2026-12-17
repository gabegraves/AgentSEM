"""Use measured source current and the panel's wobble meter before pixel metrics."""

import math
import re
from collections.abc import Callable
from typing import NamedTuple

import cv2
import numpy as np

from .decisions import decision, stage, target_data
from .model import NoTarget, parse_charge_drift_m


def reset():
    return {
        "stageX": 0.0,
        "stageY": 0.0,
        "rot": 0.0,
        "tilt": 0.0,
        "srot": 0.0,
        "bsX": 0.0,
        "bsY": 0.0,
        "wd": 0.010,
        "focus": 0.009915,
        "stigX": 0.0,
        "stigY": 0.0,
        "mag": 100,
        "hv": 5000,
        "spot": 5,
        "detector": "etd",
        "brightness": 0,
        "contrast": 50,
        "res": "512x384",
        "dwell": 1e-6,
        "tvScan": False,
        "reduced": False,
        "wobble": False,
    }


def peak(left, mid, right, h):
    """Fit a local quadratic at (-h,0,h), falling back to best sample."""
    curvature = left + right - 2 * mid
    if curvature >= 0:
        return h if right > left else -h
    return float(np.clip(0.5 * h * (left - right) / curvature, -h, h))


def align_gun(probe, state):
    """One common baseline, four probes, one combined correction."""
    fields = ("gtX", "gtY", "gsX", "gsY")
    initial = {k: state["controls"][k] for k in fields}
    base = state["readouts"]["gunTransmission"]
    if base >= 0.99:
        decision("gun.accept", inputs={"transmission": base}, outputs={"skip": True})
        return state
    answer = {}
    for k, x in initial.items():
        h = 0.12 if x <= 0 else -0.12
        right = probe(**{**initial, k: x + h})["readouts"]["gunTransmission"]
        d = 0.06 if k.startswith("gt") else 0.1
        if base > 0 and right > 0:
            delta = (h * h + d * math.log(right / base)) / (2 * h)
        else:
            delta = math.inf
        decision(
            "gun.correction",
            inputs={
                "axis": k,
                "origin": x,
                "step": h,
                "base": base,
                "probe": right,
                "scale": d,
            },
            outputs={"correction": delta, "value": x + delta},
        )
        if not math.isfinite(delta) or abs(x + delta) > 1:
            raise NoTarget("Unusable transmission reading")
        answer[k] = x + delta
    result = probe(**answer)
    if result["readouts"]["gunTransmission"] < 0.98:
        # For a changed model, fit one measured log-quadratic per axis.
        for k in fields:
            x = answer[k]
            h = min(0.1, 1 - abs(x))
            if h <= 0:
                continue
            a, b = [
                probe(**{**answer, k: x + dx})["readouts"]["gunTransmission"]
                for dx in (-h, h)
            ]
            mid = result["readouts"]["gunTransmission"]
            answer[k] += peak(*(math.log(max(v, 1e-12)) for v in (a, mid, b)), h)
            decision(
                "gun.refine",
                inputs={"axis": k, "left": a, "middle": mid, "right": b, "step": h},
                outputs={"settings": answer},
            )
            result = probe(**answer)
    if result["readouts"]["gunTransmission"] < 0.5:
        raise NoTarget("Gun transmission stayed below 50%")
    return result


def swing(state):
    msg = state["readouts"]["panel"]["apMeta"]
    match = re.search(r"([0-9.]+)\s*px", msg)
    if not match:
        raise NoTarget("No lens swing reading")
    return float(match[1])


def sc_swing(state):
    panel = (state.get("readouts") or {}).get("panel") or {}
    msg = str(panel.get("scMeta") or "")
    match = re.search(r"([0-9.]+)\s*px", msg)
    return float(match[1]) if match else None


class _Lens(NamedTuple):
    tag: str
    x: str
    y: str
    read: Callable[[dict], float | None]
    tolerance: float
    step: float


_APERTURE = _Lens("aperture", "apX", "apY", swing, 0.2, 0.24)
_STIG_CENTER = _Lens("stigmator_center", "scX", "scY", sc_swing, 0.5, 0.25)


def _fit_pair(lens, baseline, samples, origin):
    """Fit a separate curvature for each axis of the squared swing."""
    x, y = origin[lens.x], origin[lens.y]
    values = [lens.read(sample) for sample in samples]
    if None in values:
        return origin
    px, nx, py, ny = values
    h = lens.step
    scale_x = (px**2 + nx**2 - 2 * baseline**2) / (2 * h * h)
    scale_y = (py**2 + ny**2 - 2 * baseline**2) / (2 * h * h)
    restore = min(scale_x, scale_y) <= 0
    decision(
        f"{lens.tag}.fit",
        inputs={"origin": [x, y], "r": baseline, "step": h, "swing_px": values},
        outputs={"scale_x": scale_x, "scale_y": scale_y, "restore": restore},
    )
    if restore:
        return origin
    dx = (nx**2 - px**2) / (4 * h * scale_x)
    dy = (ny**2 - py**2) / (4 * h * scale_y)
    return {
        lens.x: float(np.clip(x + dx, -1, 1)),
        lens.y: float(np.clip(y + dy, -1, 1)),
    }


def _center_pairs(sample, state, lenses):
    """Each panel refresh reports both meters, so share the four perturbations."""
    controls = state["controls"]
    active = {}
    for lens in lenses:
        r = lens.read(state)
        if r is None or r <= lens.tolerance:
            decision(
                f"{lens.tag}.accept", inputs={"swing_px": r}, outputs={"skip": True}
            )
            continue
        active[lens] = (r, {key: float(controls[key]) for key in (lens.x, lens.y)})
    if not active:
        return state

    samples = []
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        changes = {}
        for lens, (_, origin) in active.items():
            changes.update(origin)
            key = (lens.x, lens.y)[axis]
            changes[key] = float(np.clip(origin[key] + sign * lens.step, -1, 1))
        samples.append(sample(**changes))

    correction = {}
    for lens, (r, origin) in active.items():
        correction.update(_fit_pair(lens, r, samples, origin))
    final = sample(**correction)
    restore = {}
    for lens, (r, origin) in active.items():
        after = lens.read(final)
        worse = after is None or after > r
        if worse:
            restore.update(origin)
        decision(
            f"{lens.tag}.compare",
            inputs={
                "baseline": r,
                "new": after,
                "dx": correction[lens.x] - origin[lens.x],
                "dy": correction[lens.y] - origin[lens.y],
            },
            outputs={"restore": worse},
        )
    return sample(**restore) if restore else final


def align_column(tick):
    """Measure the two lens responses alongside the four source probes."""
    axes = ("gtX", "gtY", "gsX", "gsY")
    lenses = (_APERTURE, _STIG_CENTER)
    zero = dict.fromkeys((*axes, "apX", "apY", "scX", "scY"), 0.0)
    ref = tick(0.1, **{**reset(), **zero, "mag": 2000, "res": "128x96"})
    baseline = ref["readouts"]["gunTransmission"]
    samples, correction = [], {}
    h = 0.12
    for i, key in enumerate(axes):
        changes = {**zero, key: h}
        for lens in lenses:
            changes[lens.x if i < 2 else lens.y] = lens.step * (-1) ** i
        sample = tick(0.1, **changes)
        samples.append(sample)
        current = sample["readouts"]["gunTransmission"]
        if min(current, baseline) <= 0:
            raise NoTarget("Unusable transmission reading")
        scale = 0.06 if i < 2 else 0.1
        correction[key] = (h * h + scale * math.log(current / baseline)) / (2 * h)
        if not abs(correction[key]) <= 1:
            raise NoTarget("Source correction out of range")
    for lens in lenses:
        value = lens.read(ref)
        if value is None:
            raise NoTarget("Missing lens reference")
        origin = {lens.x: 0.0, lens.y: 0.0}
        correction.update(_fit_pair(lens, value, samples, origin))
    final = tick(0.1, **correction)
    if final["readouts"]["gunTransmission"] < 0.98:
        final = align_gun(lambda **changes: tick(0.1, **changes), final)
    restore = {}
    for lens in lenses:
        residual = lens.read(final)
        if residual is None or residual > lens.read(ref):
            restore.update({lens.x: 0.0, lens.y: 0.0})
    return tick(0.1, **restore) if restore else final


def align_lenses(tick, mag):
    """Refresh after gun alignment. The next survey sets its own magnification."""

    def sample(**settings):
        return tick(0.1, **settings)

    state = sample(mag=2000) if mag < 1500 else sample()
    return _center_pairs(sample, state, (_APERTURE, _STIG_CENTER))


def align_aperture(probe, state, *, capture=None, tick=None):
    """Squared lateral swing is proportional to squared aperture displacement (anisotropic)."""
    if tick is not None:
        def sample(**settings):
            return tick(0.1, **settings)

        state = sample()
    elif capture is not None:
        # Backward-compatible path when only capture() is supplied.
        def sample(**settings):
            return capture(res="128x96", **settings).state

        state = sample()
    else:
        sample = probe
    return _center_pairs(sample, state, (_APERTURE,))


def align_stigmator_center(probe, state, *, tick=None):
    """Zero stigmator image-shift coupling (scX/scY) via panel.scMeta before tuning stigX/Y."""
    controls = state.get("controls") or {}
    if "scX" not in controls or "scY" not in controls or sc_swing(state) is None:
        return state
    orig_mag = controls.get("mag")
    bumped_mag = False
    if tick is not None:
        def sample(**settings):
            return tick(0.1, **settings)

        # scMeta scales linearly with mag (0.3 px at 100x == 19.5 px at 6500x).
        if orig_mag is not None and float(orig_mag) < 1500.0:
            state = sample(mag=2000.0)
            bumped_mag = True
        else:
            state = sample()
    else:
        sample = probe
    out = _center_pairs(sample, state, (_STIG_CENTER,))
    if bumped_mag and tick is not None:
        out = sample(mag=orig_mag)
    return out


def sharpness_stats(image):
    """High-contrast edge slope after suppression of shot noise, in ADC units."""
    a = image.astype(np.float32)
    if min(a.shape) < 10:
        return 0.0, 0.0

    def strength(sigma):
        b = cv2.GaussianBlur(a, (0, 0), sigma)
        grad = cv2.magnitude(cv2.Sobel(b, -1, 1, 0), cv2.Sobel(b, -1, 0, 1)) / 8
        q50, q99 = np.percentile(grad, (50, 99))
        return float(max(0.0, q99 - 2.8 * q50))

    fine = strength(1.4)
    broad = strength(3.5)
    return fine * fine / (broad + 100.0), fine / (broad + 0.001)


def periodic_sharpness(image):
    """Sharpness metric for dense 1D periodic arrays (ASIC tracks) where q50 gradient is signal."""
    a = image.astype(np.float32)
    if min(a.shape) < 10:
        return 0.0, 0.0
    b1 = cv2.GaussianBlur(a, (0, 0), 1.4)
    b2 = cv2.GaussianBlur(a, (0, 0), 3.2)
    g1 = cv2.magnitude(cv2.Sobel(b1, -1, 1, 0), cv2.Sobel(b1, -1, 0, 1)) / 8.0
    g2 = cv2.magnitude(cv2.Sobel(b2, -1, 1, 0), cv2.Sobel(b2, -1, 0, 1)) / 8.0
    dx = float(np.median(np.abs(np.diff(a, axis=1)))) * 1.4826 / np.sqrt(2.0)
    dy = float(np.median(np.abs(np.diff(a, axis=0)))) * 1.4826 / np.sqrt(2.0)
    noise = min(dx, dy)
    fine = max(0.0, float(np.percentile(g1, 90)) - 0.18 * noise)
    broad = float(np.percentile(g2, 90))
    return fine * fine / (broad + 100.0), fine / (broad + 0.001)


def isotropic_sharpness(image):
    """4-axis min sharpness for circular pillar arrays: rejects astigmatic line-focus stripes."""
    a = image.astype(np.float32)
    if min(a.shape) < 10:
        return 0.0
    b1 = cv2.GaussianBlur(a, (0, 0), 1.4)
    gx = cv2.Sobel(b1, -1, 1, 0) / 8.0
    gy = cv2.Sobel(b1, -1, 0, 1) / 8.0
    g45 = (gx + gy) * 0.70710678
    g135 = (gx - gy) * 0.70710678
    dx = float(np.median(np.abs(np.diff(a, axis=1)))) * 1.4826 / np.sqrt(2.0)
    dy = float(np.median(np.abs(np.diff(a, axis=0)))) * 1.4826 / np.sqrt(2.0)
    noise = min(dx, dy)
    vals = [
        max(0.0, float(np.percentile(np.abs(g), 90)) - 0.14 * noise)
        for g in (gx, gy, g45, g135)
    ]
    return float(min(vals) ** 2 / 100.0)


def _target_crop(target):
    f = target.frame
    r = max(14, int(target.width * 0.82))
    u, v = round(target.u), round(target.v)
    return f.image[
        max(0, v - r) : v + r + 1 : f.step, max(0, u - r) : u + r + 1 : f.step
    ]


def quality(target):
    return sharpness_stats(_target_crop(target))[0]


def _rim_sharpness(crop, diameter):
    """Edge slope per unit contrast near the target boundary, in inverse pixels."""
    h, w = crop.shape
    if diameter < 8 or min(h, w) < diameter:
        return 0.0
    b = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.0)
    span = float(np.ptp(np.percentile(b, (5, 95))))
    if span < 100.0:
        return 0.0
    grad = cv2.magnitude(cv2.Sobel(b, -1, 1, 0), cv2.Sobel(b, -1, 0, 1)) / 8
    yy, xx = np.ogrid[:h, :w]
    radius = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)
    rim = np.abs(radius - diameter / 2) <= 0.175 * diameter
    return float(np.percentile(grad[rim], 85)) / span


_KNOB_LIMITS = {
    "focus": (0.0015, 0.040),
    "stigX": (-1.0, 1.0),
    "stigY": (-1.0, 1.0),
}


def _clamp_knob(k, val):
    lo, hi = _KNOB_LIMITS[k]
    return float(np.clip(val, lo, hi))


def _resolution_stuck(image, step):
    if step < 2 or image.shape != (768, 1024):
        return False
    diffs = np.abs(image[:, 0::2].astype(np.int32) - image[:, 1::2].astype(np.int32))
    return float(np.median(diffs)) > 1.0 and float((diffs > 0).mean()) > 0.50


def tune(capture, target, *, final_dwell=None, fine_only=False):
    """Low-dose focus + stigmator search using non-saturating sharpness, then full-res confirm."""
    stage("Focus")
    ctrl = target.frame.state["controls"]
    ro = target.frame.ro
    knobs = {k: float(ctrl[k]) for k in ("focus", "stigX", "stigY")}
    # Prevent high-mag specimen charging during multi-frame focus/stig search.
    search_extra: dict[str, object] = {}
    final_extra: dict[str, object] = {}
    if "spot" in ctrl and int(ctrl["spot"]) > 3:
        search_extra["spot"] = 3
        final_extra["spot"] = int(ctrl["spot"])
    use_lowvac = (
        "lowVac" in ctrl
        and "pres" in ctrl
        and (
            bool(ro.get("charging"))
            or (float(ro.get("mag") or 0.0) >= 1000.0 and float(ro.get("hv") or 0.0) >= 4000.0)
        )
    )
    if use_lowvac:
        search_extra["lowVac"] = True
        search_extra["pres"] = 45
        final_extra["lowVac"] = True
        final_extra["pres"] = 45
        if "spot" in ctrl:
            final_extra["spot"] = min(5, max(4, int(ctrl["spot"])))

    samples = 0

    def score():
        nonlocal samples
        samples += 1
        f = capture(**knobs, res="512x384", **search_extra)
        if _resolution_stuck(f.image, f.step):
            # Re-fetch once if a non-Instrument capture returned a stale 1024x768 raster.
            f = capture(**knobs, res="512x384", **search_extra)
        t = target.at(f)
        # Never compare ::2 subsampled 1024x768 noise against genuine 512x384 frames.
        stuck = _resolution_stuck(f.image, f.step)
        r = max(14, int(t.width * 0.82))
        u, v = round(t.u), round(t.v)
        if stuck:
            raw_crop = f.image[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1].astype(np.float32)
            hh, ww = (raw_crop.shape[0] // 2) * 2, (raw_crop.shape[1] // 2) * 2
            crop = raw_crop[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2).mean(axis=(1, 3)) if min(hh, ww) >= 20 else raw_crop[::2, ::2]
        else:
            crop = _target_crop(t).astype(np.float32)
        q_raw = sharpness_stats(crop)[0]
        # For pre-tuned periodic/comb targets (fine_only=True), use non-saturating p90 periodic
        # sharpness on a generous local crop so saturated 65535 walls cannot pull focus off-peak.
        # For isolated sparse targets (fine_only=False), keep q_raw (q99) which stays monotonic
        # even when edges cover <10% of the crop.
        p_q = 0.0
        if fine_only:
            r_wide = max(48, int(t.width * 1.1))
            if stuck:
                rw_crop = f.image[
                    max(0, v - r_wide) : v + r_wide + 1,
                    max(0, u - r_wide) : u + r_wide + 1,
                ].astype(np.float32)
                hh, ww = (rw_crop.shape[0] // 2) * 2, (rw_crop.shape[1] // 2) * 2
                wide_crop = (
                    rw_crop[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2).mean(axis=(1, 3))
                    if min(hh, ww) >= 20
                    else rw_crop[::2, ::2]
                )
            else:
                wide_crop = f.image[
                    max(0, v - r_wide) : v + r_wide + 1 : f.step,
                    max(0, u - r_wide) : u + r_wide + 1 : f.step,
                ].astype(np.float32)
            p_q = periodic_sharpness(wide_crop)[0] if min(wide_crop.shape) >= 16 else 0.0
            use_periodic = p_q > 25.0
            base_q = p_q if use_periodic else q_raw
            bal_crop = wide_crop if use_periodic else crop
            pct = 90 if use_periodic else 95
        else:
            base_q = q_raw
            bal_crop = crop
            pct = 95
        # Weight by 2D X/Y gradient balance so tune() cannot collapse a 2D feature into a 1D line focus.
        weak_grad = 0.0
        if min(bal_crop.shape) >= 10:
            b = cv2.GaussianBlur(bal_crop, (0, 0), 1.4)
            gx = float(np.percentile(np.abs(cv2.Sobel(b, -1, 1, 0)) / 8.0, pct))
            gy = float(np.percentile(np.abs(cv2.Sobel(b, -1, 0, 1)) / 8.0, pct))
            bal = min(gx, gy) / max(gx, gy, 1.0)
            q = base_q * (0.15 + 0.85 * bal * bal)
        else:
            q = base_q
        # Measure p98 orthogonal edge strength on the local target crop so sparse wire breaks/shorts are captured.
        if min(crop.shape) >= 10:
            bc = cv2.GaussianBlur(crop, (0, 0), 1.4)
            cgx = float(np.percentile(np.abs(cv2.Sobel(bc, -1, 1, 0)) / 8.0, 98))
            cgy = float(np.percentile(np.abs(cv2.Sobel(bc, -1, 0, 1)) / 8.0, 98))
            weak_grad = min(cgx, cgy)
        crop_step = 2 if stuck else f.step
        rim = _rim_sharpness(crop, t.width / crop_step) if fine_only else 0.0
        decision(
            "focus.sample",
            inputs={"settings": knobs, "scan": f.ro["scan"]["frame"], "fine_only": fine_only},
            outputs={
                "quality": q,
                "quality_raw": q_raw,
                "periodic_q": p_q,
                "rim_slope": rim,
                "weak_grad": weak_grad,
            },
        )
        return q, math.sqrt(q * rim), base_q, samples, weak_grad

    init_focus = knobs["focus"]
    best_sample = score()
    peak_axes = set()
    deferred_peaks: dict[str, float] = {}
    if fine_only:
        # Tight 1-pass parabolic polish around pre_tune; cap focus excursion to +-24 um
        # and guard weaker orthogonal gradient against 1D periodic wire runaway (Crack/Short #41).
        schedule = (
            ("focus", 12e-6, 2),
            ("stigX", 0.10, 2),
            ("stigY", 0.10, 2),
        )
    else:
        # 2-pass parabolic schedule: wide bracket, then fine polish with deferred log-quadratic peak().
        schedule = (
            ("focus", 28e-6, 2),
            ("stigX", 0.32, 1),
            ("stigY", 0.32, 1),
            ("focus", 9e-6, 1),
            ("stigX", 0.10, 1),
            ("stigY", 0.10, 1),
            ("focus", 3e-6, 1),
        )
    for k, h, max_ext in schedule:
        if k == "focus" and h == 3e-6 and float(ro.get("mag") or 0.0) < 4000.0:
            continue
        is_final_pass = (
            fine_only
            or (k == "focus" and (h <= 3e-6 or (h <= 9e-6 and float(ro.get("mag") or 0.0) < 4000.0)))
            or (k != "focus" and h <= 0.10)
        )
        origin = knobs[k]
        choices = [(best_sample, origin)]
        for sign in (-1, 1):
            cand = _clamp_knob(k, origin + h * sign)
            if fine_only and k == "focus":
                cand = float(np.clip(cand, init_focus - 24e-6, init_focus + 24e-6))
            if math.isclose(cand, origin, abs_tol=1e-12):
                continue
            knobs[k] = cand
            choices.append((score(), cand))
        # On 1D-periodic fine_only targets (comb fingers, ASIC tracks), defocusing
        # smears the strong axis and raises X/Y balance `bal`, while circular rim
        # slope drifts on linear wire breaks. Use pure unpenalized base_q across
        # every sample of a fine_only focus bracket, but reject any focus move
        # that degrades the weaker orthogonal gradient by >2% (prevents Crack/Short #41 runaway).
        # On stale stigmation brackets (>6 samples apart), use balanced quality * rim.
        if fine_only and k == "focus":
            use_rim = False
            metric = 2
            ref_weak = best_sample[4]
            eligible = [
                item
                for item in choices
                if item[1] == origin or ref_weak <= 0.0 or item[0][4] >= ref_weak * 0.98
            ]
        else:
            use_rim = fine_only and all(s[1] > 0 for s, _ in choices)
            metric = 1 if use_rim else 0
            eligible = choices
        best_sample, knobs[k] = max(eligible, key=lambda item: item[0][metric])
        best = best_sample[metric]
        initial = [(s[metric], val) for s, val in choices]
        moved_grid = False
        reverted_small_gain = False
        if knobs[k] != origin and best > initial[0][0] * 1.05:
            moved_grid = True
            deferred_peaks.pop(k, None)
            # Extend only on a rising edge. Avoid fitting the jitter of a flat peak.
            direction = knobs[k] - origin
            prev_q = initial[0][0]
            for _ in range(max_ext):
                prior = knobs[k]
                nxt = _clamp_knob(k, prior + direction)
                if fine_only and k == "focus":
                    nxt = float(np.clip(nxt, init_focus - 24e-6, init_focus + 24e-6))
                if math.isclose(nxt, prior, abs_tol=1e-12):
                    break
                knobs[k] = nxt
                sample = score()
                weak_ok = (
                    not (fine_only and k == "focus")
                    or best_sample[4] <= 0.0
                    or sample[4] >= best_sample[4] * 0.98
                )
                if not weak_ok or sample[metric] <= best * 1.02:
                    knobs[k] = prior
                    # Defer final-pass log-quadratic peak so best_sample stays consistent for remaining axes.
                    if is_final_pass and weak_ok and prev_q < best and sample[metric] < best:
                        step_d = abs(direction)
                        q_l, q_r = (sample[metric], prev_q) if direction < 0 else (prev_q, sample[metric])
                        delta = peak(
                            math.log(max(q_l, 1e-9)),
                            math.log(max(best, 1e-9)),
                            math.log(max(q_r, 1e-9)),
                            step_d,
                        )
                        if abs(delta) > 0.08 * step_d:
                            v_interp = _clamp_knob(k, prior + delta)
                            if fine_only and k == "focus":
                                v_interp = float(np.clip(v_interp, init_focus - 24e-6, init_focus + 24e-6))
                            deferred_peaks[k] = v_interp
                    break
                prev_q = best
                best_sample, best = sample, sample[metric]
        elif fine_only and knobs[k] != origin and best <= initial[0][0] * (1.05 if k == "focus" and h >= 8e-6 else 1.03):
            # Stay at origin on grid for small gain (<3% stig, <5% focus), but still allow concave
            # log-quadratic vertex interpolation below so true peaks in (0.5h, 1.0h) aren't lost.
            best_sample, knobs[k] = choices[0]
            best = best_sample[metric]
            reverted_small_gain = True
        elif knobs[k] != origin:
            deferred_peaks.pop(k, None)
        if knobs[k] == origin and is_final_pass and len(initial) == 3 and len(eligible) == 3:
            # Final-pass concave bracket: defer log-quadratic vertex until final capture.
            # Never interpolate if either side was rejected by the weak_grad guard (len(eligible) < 3).
            (qm, vm), (q1, v1), (q2, v2) = initial[0], initial[1], initial[2]
            if v1 > v2:
                q1, v1, q2, v2 = q2, v2, q1, v1
            lq1, lqm, lq2 = math.log(max(q1, 1e-9)), math.log(max(qm, 1e-9)), math.log(max(q2, 1e-9))
            concave = (lq1 + lq2 - 2.0 * lqm) < -1e-6
            if (
                concave
                and ((q1 < qm and q2 < qm) or reverted_small_gain)
                and math.isclose(0.5 * (v1 + v2), vm, abs_tol=1e-9)
            ):
                half_span = 0.5 * (v2 - v1)
                delta = peak(lq1, lqm, lq2, half_span)
                if abs(delta) > 0.08 * half_span:
                    v_interp = _clamp_knob(k, vm + delta)
                    if fine_only and k == "focus":
                        v_interp = float(np.clip(v_interp, init_focus - 24e-6, init_focus + 24e-6))
                    deferred_peaks[k] = v_interp
        decision(
            "focus.search",
            inputs={"axis": k, "initial_quality_and_value": initial, "step": h, "use_rim": use_rim},
            outputs={"selected": knobs[k], "quality": best},
        )
        # A single sharp frame can still be badly defocused. Only omit the
        # final polish on broad features after three two-sided peak checks
        # at the same settings. A move invalidates all previous checks.
        if not fine_only and target.width >= 200 and 0 < ro.get("mag", 0) <= 2000:
            if moved_grid:
                peak_axes.clear()
            elif (
                h in (0.32, 0.10, 9e-6, 28e-6)
                and len(initial) == 3
                and best > 0
                and max(q for q, _ in initial[1:]) < 0.8 * best
            ):
                peak_axes.add(k)
            if len(peak_axes) == 3:
                decision("focus.peak", inputs={"settings": knobs}, outputs={"skip_polish": True})
                break
    knobs.update(deferred_peaks)
    if final_dwell is not None:
        final_extra["dwell"] = final_dwell
    return capture(**knobs, res="1024x768", **final_extra)


def reacquire(target, frame):
    """Register the actual target patch against the new raster after moving."""
    from .model import Target

    stage("Reacquisition")
    source = target.frame
    expected = target.at(frame)
    scale = source.pixel / frame.pixel
    r = min(180, max(14, round(target.width * 0.85)))
    u, v = round(target.u), round(target.v)
    r = min(r, min(u, v, 1023 - u, 767 - v))
    if r < 7 or scale * r > 310:
        raise NoTarget("Insufficient visual context to re-identify feature")
    template = source.image[v - r : v + r + 1, u - r : u + r + 1].astype(np.float32)
    radius = round(r * scale)
    patch = cv2.resize(template, (2 * radius + 1,) * 2)
    x, y = round(expected.u), round(expected.v)
    drift_delta_m = abs(
        parse_charge_drift_m(source.state) - parse_charge_drift_m(frame.state)
    )
    drift_pad = (
        min(240, math.ceil(drift_delta_m / frame.pixel) + 20)
        if drift_delta_m > 0.0 and frame.pixel > 0.0
        else 0
    )
    half = radius + max(40, min(130, radius), drift_pad)
    x0, y0 = max(x - half, 0), max(y - half, 0)
    area = frame.image[y0 : y + half + 1, x0 : x + half + 1].astype(np.float32)
    if patch.std() < 1 or min(area.shape) < len(patch):
        raise NoTarget("No feature template")
    a, b = (cv2.GaussianBlur(m, (0, 0), 1.2) for m in (area, patch))
    matches = cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(matches)
    sub_dx = float(dx)
    sub_dy = float(dy)
    mh, mw = matches.shape
    if 0 < dx < mw - 1:
        sub_dx += float(
            np.clip(
                peak(
                    float(matches[dy, dx - 1]),
                    float(matches[dy, dx]),
                    float(matches[dy, dx + 1]),
                    1.0,
                ),
                -0.5,
                0.5,
            )
        )
    if 0 < dy < mh - 1:
        sub_dy += float(
            np.clip(
                peak(
                    float(matches[dy - 1, dx]),
                    float(matches[dy, dx]),
                    float(matches[dy + 1, dx]),
                    1.0,
                ),
                -0.5,
                0.5,
            )
        )
    in_place = (
        source.ro.get("stage") == frame.ro.get("stage")
        and math.isclose(source.pixel, frame.pixel, rel_tol=1e-6)
    )
    threshold = 0.35 if in_place else 0.50
    decision(
        "registration.match",
        inputs={
            "source": target_data(target),
            "expected": target_data(expected),
            "threshold": threshold,
        },
        outputs={
            "match": score,
            "position_px": [x0 + sub_dx + radius, y0 + sub_dy + radius],
            "accepted": score >= threshold,
        },
    )
    if score < threshold:
        raise NoTarget("Feature did not match the final frame")
    return Target(
        frame,
        x0 + sub_dx + radius + (target.u - u) * scale,
        y0 + sub_dy + radius + (target.v - v) * scale,
        expected.width,
        pre_tuned=target.pre_tuned,
    )
