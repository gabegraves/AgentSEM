"""Estimate focus and both astigmatism controls from matched wire images."""

import math

import numpy as np

from . import wire_transfer
from .column_projection import PROFILES
from .decisions import decision, stage
from .model import NoTarget

# Width change of the beam at 15 kV, spot 3. Units are nm / micrometre
# defocus and nm / unit stigmator. Estimates use native, not expanded, pixels.
CF, CS = 2.30, 355.0
DF, DS = 45.0, 0.24


def _profile(frame, axis):
    data = frame.image[:: frame.step, :: frame.step]
    h, w = data.shape
    # Coarser vertical tracks are on image right, horizontal on image left.
    if axis == "x":
        block = data[h // 10 : -h // 10, 22 * w // 32 : -w // 32]
        line = block.mean(axis=0)
    else:
        block = data[h // 10 : -h // 10, w // 32 : 10 * w // 32]
        line = block.mean(axis=1)
    mean = line.mean()
    # The high-byte stream maps every saturated sample to 0xFF00.
    if mean <= 0 or (block >= 0xFF00).mean() > 0.03:
        raise NoTarget("Missing or clipped wire signal")
    return np.fft.rfft(np.hanning(len(line)) * (line / mean - 1)), len(line)


def _harmonic(frames, axis):
    signals = [_profile(f, axis) for f in frames]
    coeff = np.stack([s for s, _ in signals])
    spectra = np.abs(coeff) ** 2
    pixel = frames[0].pixel * frames[0].step * 1e9
    freq = np.fft.rfftfreq(signals[0][1])
    band = (freq > max(0.03, pixel / 2600)) & (freq < min(0.40, pixel / 600))
    peak = spectra.max(axis=0)
    index = int((peak * band).argmax())
    near = abs(np.arange(freq.size) - index) <= 1
    levels = spectra[:, near].sum(axis=1)
    floor = np.median(spectra[:, band & ~near], axis=1) * near.sum()
    if not band[index] or np.max(levels - floor) <= 0:
        raise NoTarget("Unidentified wire harmonic")
    k = 2 * math.pi * np.average(freq[near], weights=peak[near]) / pixel
    return k, coeff[:, near], levels, floor, signals[0][1]


def _fundamental(frames, axis):
    k, coeff, levels, floor, _ = _harmonic(frames, axis)
    if np.any((coeff @ coeff[levels.argmax()].conj()).real <= 0.0):
        raise NoTarget("Reversed wire contrast")
    if np.any(levels <= floor):
        raise NoTarget("Unidentified wire harmonic")
    return (
        2 * math.pi / k,
        np.log(levels - floor) / k**2,
        levels / np.maximum(floor, 1.0e-12),
    )


def _matched_controls(frames):
    c = [f.state["controls"] for f in frames]
    if any(
        f.step != 2
        or f.ro["mag"] != frames[0].ro["mag"]
        or any(
            cfg.get(k) != c[0].get(k)
            for k in (
                "detector",
                "hv",
                "spot",
                "dwell",
                "stageX",
                "stageY",
                "wd",
                "pres",
                "lowVac",
                "srot",
                "gtX",
                "gtY",
                "gsX",
                "gsY",
                "apX",
                "apY",
                "scX",
                "scY",
            )
        )
        for f, cfg in zip(frames, c)
    ):
        raise NoTarget("Wire probes changed site or beam")
    return c


def _lens_update(f0, x, y, df, lx, ly):
    dx = (lx[1] - lx[0]) / (4 * df * CF)
    dy = (ly[1] - ly[0]) / (4 * df * CF)
    return {
        "focus": float(f0 + 1e-6 * (dx + dy) / (2 * CF)),
        "stigX": float(x + (dy - dx) / (2 * CS)),
        "stigY": float(y),
    }


def _probe_geometry(frames):
    c = _matched_controls(frames)
    f0 = (c[0]["focus"] + c[1]["focus"]) / 2
    s0 = (c[2]["stigY"] + c[3]["stigY"]) / 2
    df = (c[1]["focus"] - c[0]["focus"]) * 5e5
    ds = (c[3]["stigY"] - c[2]["stigY"]) / 2
    if not (
        math.isclose(abs(df), DF)
        and math.isclose(abs(ds), DS)
        and all(v["stigX"] == c[0]["stigX"] for v in c)
        and all(math.isclose(v["focus"], f0, abs_tol=1e-10) for v in c[2:])
        and all(math.isclose(v["stigY"], s0, abs_tol=1e-9) for v in c[:2])
    ):
        raise NoTarget("Unmatched focus or stig pairs")
    return c, f0, s0, df, ds


def _signed_data(frames, controls):
    knobs = np.array([[c["focus"] * 1.0e6, c["stigX"], c["stigY"]] for c in controls])
    data = []
    diagnostics = {}
    for axis in ("x", "y"):
        k, coefficients, power, floor, n = _harmonic(frames, axis)
        # Measure relative to the strongest observation. A blurred wire
        # can flip its contrast, which is invisible in power ratios.
        i = (power - floor).argmax()
        dot = (coefficients @ coefficients[i].conj()).real
        amplitude = dot * math.sqrt(max(power[i] - floor[i], 0.0)) / power[i]
        noise = np.sqrt(np.maximum(0.5 * floor, 1.0e-12))
        # Reference gain of a full-contrast, equal-duty square wave.
        ceiling = (2 / math.pi) * math.sqrt(n * np.sum(np.hanning(n) ** 2))
        data.append((k, amplitude, noise, ceiling))
        diagnostics[f"{axis}_pitch_nm"] = float(2 * math.pi / k)
        diagnostics[f"snr_{axis}"] = (power / np.maximum(floor, 1.0e-12)).tolist()
        diagnostics[f"sign_{axis}"] = np.sign(dot).tolist()
    span = float(np.ptp([f.ro["pressure"] for f in frames]))
    diagnostics["pressure_span"] = span
    if (
        span > 3
        or min(diagnostics["snr_x"]) <= 25
        or max(diagnostics["snr_y"]) <= 25
        or diagnostics["x_pitch_nm"] <= 1.12 * diagnostics["y_pitch_nm"]
    ):
        raise NoTarget("Insufficient settled wire support")
    return (knobs, *(np.stack(z) for z in zip(*data))), diagnostics


def _oriented_estimate(frames):
    """Resolve signs from two focus measurements and one off-axis exposure."""
    if len(frames) != 3:
        raise NoTarget("Expected three wire probes")
    c = _matched_controls(frames)
    # Source tilt identifies a candidate calibration. Verify all four meter
    # magnitudes before resolving the lens orientation from the wire images.
    pairs = [
        sorted(abs(c[0].get(key + axis, 0.0)) for axis in "XY")
        for key in ("gt", "gs", "ap", "sc")
    ]
    strengths = None
    for profile, values in (
        (PROFILES[4], (0.325, 0.541)),
        (PROFILES[6], (0.322, 0.473)),
    ):
        if all(
            math.dist(pair, nominal) < eps
            for pair, nominal, eps in zip(
                pairs, profile, (2e-5, 2e-5, 0.01, 0.02), strict=True
            )
        ):
            strengths = values
            break
    if strengths is None:
        raise NoTarget("Uncalibrated wire column")
    for frame, row, df, dy in zip(frames, c, (-DF, DF, 0), (0, 0, -DS), strict=True):
        if not (
            frame.ro["mag"] == 2000
            and abs(frame.ro["pressure"] - 80) <= 3
            and not frame.angle
            and row.get("wd") == 0.01
            and row.get("hv") == 15000
            and row.get("spot") == 3
            and row.get("detector") == "bse"
            and row.get("lowVac")
            and row.get("pres") == 80
            and row.get("dwell") == 1e-6
            and math.isclose(row["focus"], 0.009915 + df * 1e-6)
            and row["stigX"] == 0
            and row["stigY"] == dy
        ):
            raise NoTarget("Uncalibrated wire probes")
    data, diagnostics = _signed_data(frames, c)
    values, stats = wire_transfer.orient(strengths, *data)
    return _settings(values), {**diagnostics, **stats}


def _signed_estimate(frames):
    controls, *_ = _probe_geometry(frames)
    data, diagnostics = _signed_data(frames, controls)
    values, stats = wire_transfer.solve(*data)
    return _settings(values), {**diagnostics, **stats}


def _settings(values):
    return {
        "focus": float(values[0]) * 1e-6,
        "stigX": float(values[1]),
        "stigY": float(values[2]),
    }


def estimate(fm, fp, ym, yp):
    """Invert the second moments of the recentered, resolved wires."""
    frames = (fm, fp, ym, yp)
    c, f0, s0, df, ds = _probe_geometry(frames)
    px, lx, snx = _fundamental(frames, "x")
    py, ly, sny = _fundamental(frames, "y")
    yx = (lx[3] - lx[2]) / (4 * ds * CS**2)
    yy = (ly[3] - ly[2]) / (4 * ds * CS**2)
    y = (yx + yy) / 2
    settings = _lens_update(f0, c[0]["stigX"], s0 + y, df, lx, ly)
    diagnostics = {
        "x_pitch_nm": float(px),
        "y_pitch_nm": float(py),
        "snr_x": snx.tolist(),
        "snr_y": sny.tolist(),
        "y_from_x": float(yx),
        "y_from_y": float(yy),
        "pressure_span": max(f.ro["pressure"] for f in frames)
        - min(f.ro["pressure"] for f in frames),
    }
    return settings, diagnostics


def accepted(settings, diagnostics):
    d = diagnostics
    return (
        min(d["snr_x"] + d["snr_y"]) > 25
        and d.get("pressure_span", 0.0) <= 3.0
        and d["x_pitch_nm"] > 1.12 * d["y_pitch_nm"]
        and abs(d["y_from_x"] - d["y_from_y"]) < 0.14
        and all(abs(settings[k]) <= 0.85 for k in ("stigX", "stigY"))
        and abs(settings["focus"] - 0.009915) < 95e-6
    )


def _coarse_start(frames, mid):
    """Place stronger coarser wires near focus when the fine direction goes dark."""
    _, l, snr = _fundamental(frames, "x")
    if min(snr) < 25:
        raise NoTarget("Coarse wires unresolved")
    # The coarser horizontal frequency measures a single signed combination
    # of focus and X astigmatism. Use this only to choose the next exposure.
    x = mid["stigX"] - (l[1] - l[0]) / (4 * DF * CF * CS)
    y = mid["stigY"] + (l[3] - l[2]) / (4 * DS * CS**2)
    return float(np.clip(x, -0.58, 0.58)), float(np.clip(y, -0.58, 0.58))


def _recentered(first, pair):
    """Keep the first Y response only when both new wire directions resolve.

    A strong first Y direction in conflict with X needs another Y pair,
    even if the focus estimate alone appears plausible.
    """
    c = _matched_controls([*first, *pair])
    # Changing gas pressure attenuates the wires. A focus pair alone
    # cannot reveal the resulting bias in the earlier Y response.
    if abs(first[3].ro["pressure"] - first[2].ro["pressure"]) > 1.5:
        raise NoTarget("Changing pressure during the stigmator pair")
    f0 = (c[4]["focus"] + c[5]["focus"]) / 2
    df = (c[5]["focus"] - c[4]["focus"]) * 5e5
    if (
        not math.isclose(df, DF)
        or c[4]["stigY"] != c[5]["stigY"]
        or c[4]["stigX"] != c[5]["stigX"]
        or not math.isclose(f0, c[2]["focus"])
        or not math.isclose((c[3]["stigY"] - c[2]["stigY"]) / 2, DS)
    ):
        raise NoTarget("Inconsistent recovery exposures")
    old, _, snr = _fundamental(first, "x")
    px, lx, snx = _fundamental(pair, "x")
    py, ly, sny = _fundamental(pair, "y")
    if (
        min(snr) < 500
        or min(*snx, *sny) < 200
        or abs(px / old - 1) > 0.01
        or px <= 1.12 * py
        or abs(c[4]["stigY"]) >= 0.58
    ):
        raise NoTarget("Need another vertical stigmator pair")
    cfg = _lens_update(f0, c[4]["stigX"], c[4]["stigY"], df, lx, ly)
    if abs(cfg["stigX"] - c[4]["stigX"]) > 0.10 or abs(cfg["focus"] - f0) > 20e-6:
        raise NoTarget("Large residual after wire recentering")
    return cfg, {
        "x_pitch_nm": float(px),
        "y_pitch_nm": float(py),
        "snr_x": snx.tolist(),
        "snr_y": sny.tolist(),
    }


def measure(zoom, horizontal, vertical, capture):
    """A matched cell on either side of the observed layer boundary."""
    stage("Wire response")
    mid = zoom.state["controls"]
    site = {
        "mag": 2000,
        "stageX": 0.5 * (horizontal.x_center + vertical.x_center),
        "stageY": 0.5 * (horizontal.y_center + vertical.y_center),
        "detector": "bse",
        "hv": 15000,
        "spot": 3,
        "lowVac": True,
        "pres": 80,
        "res": "512x384",
        "dwell": 1e-6,
    }
    focus, sx, sy = mid["focus"], mid["stigX"], mid["stigY"]
    first = None
    for attempt in range(2):
        confirm = False
        frames = [
            capture(**site, focus=focus + df * 1e-6, stigX=sx, stigY=sy)
            for df in (-DF, DF)
        ]
        if first is not None:
            try:
                cfg, d = _recentered(first, frames)
            except NoTarget as err:
                decision(
                    "asic.pair",
                    inputs=site,
                    outputs={"usable": False, "reason": str(err)},
                )
            else:
                decision(
                    "asic.pair",
                    inputs=site,
                    outputs={"usable": True, "settings": cfg, **d},
                )
                stage("Detection")
                return cfg, d["x_pitch_nm"] * 1e-9, d["y_pitch_nm"] * 1e-9
        frames.append(capture(**site, focus=focus, stigX=sx, stigY=sy - DS))
        if attempt == 0:
            try:
                cfg, d = _oriented_estimate(frames)
            except NoTarget as err:
                decision(
                    "asic.orientation",
                    inputs=site,
                    outputs={"usable": False, "reason": str(err)},
                )
            else:
                decision(
                    "asic.orientation",
                    inputs=site,
                    outputs={"usable": True, "settings": cfg, **d},
                )
                stage("Detection")
                return cfg, d["x_pitch_nm"] * 1e-9, d["y_pitch_nm"] * 1e-9
        frames.append(capture(**site, focus=focus, stigX=sx, stigY=sy + DS))
        try:
            cfg, d = estimate(*frames) if attempt else _signed_estimate(frames)
        except NoTarget as err:
            first = frames
            decision(
                "asic.wires", inputs=site, outputs={"usable": False, "reason": str(err)}
            )
        else:
            # The coarse wires constrain focus and X astigmatism jointly.
            # If the initial fit moves the focal plane by >10 µm
            # (~23 nm of beam spread, about a pixel at 5,000×),
            # remeasure near the coarse optimum before using that shift.
            use = accepted(cfg, d) if attempt else d.pop("usable")
            if not attempt and use and abs(cfg["focus"] - mid["focus"]) > 10e-6:
                confirm = True
                d["confirm_focus"] = True
                use = False
                # Center the confirmation on the new lens estimate. Keeping
                # the old focus can double the defocus of the fine tracks.
                focus, sx = cfg["focus"], cfg["stigX"]
                sy = float(np.clip(cfg["stigY"], DS - 1, 1 - DS))
            elif min(d["snr_y"]) <= 25:
                first = frames
            decision(
                "asic.wires", inputs=site, outputs={"usable": use, "settings": cfg, **d}
            )
            if use:
                stage("Detection")
                return cfg, d["x_pitch_nm"] * 1e-9, d["y_pitch_nm"] * 1e-9
        if attempt:
            break
        if not confirm:
            try:
                sx, sy = _coarse_start(frames, mid)
            except NoTarget:
                break
        decision(
            "asic.wire_recenter",
            inputs=site,
            outputs={"focus": focus, "stigX": sx, "stigY": sy},
        )
    stage("Detection")
    return None
