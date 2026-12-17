"""Estimate focus and both astigmatism controls from matched wire images."""

import math

import numpy as np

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
    if mean <= 0 or (block >= 65530).mean() > 0.03:
        raise NoTarget("Missing or clipped wire signal")
    return np.abs(np.fft.rfft(np.hanning(len(line)) * (line / mean - 1))) ** 2, len(
        line
    )


def _fundamental(frames, axis):
    signals = [_profile(f, axis) for f in frames]
    spectra = np.stack([s for s, _ in signals])
    pixel = frames[0].pixel * frames[0].step * 1e9
    freq = np.fft.rfftfreq(signals[0][1])
    band = (freq > max(0.03, pixel / 2600)) & (freq < min(0.40, pixel / 600))
    peak = spectra.max(axis=0)
    index = int((peak * band).argmax())
    near = abs(np.arange(freq.size) - index) <= 1
    levels = spectra[:, near].sum(axis=1)
    floor = np.median(spectra[:, band & ~near], axis=1) * near.sum()
    if not band[index] or min(levels) <= 0 or np.any(levels <= floor):
        raise NoTarget("Unidentified wire harmonic")
    k = 2 * math.pi * np.average(freq[near], weights=peak[near]) / pixel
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


def estimate(fm, fp, ym, yp):
    """Invert two orthogonal second moments. StigY affects both equally."""
    frames = (fm, fp, ym, yp)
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
    sx, sy = mid["stigX"], mid["stigY"]
    first = None
    for attempt in range(2):
        frames = [
            capture(**site, focus=mid["focus"] + df * 1e-6, stigX=sx, stigY=sy)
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
        frames.extend(
            capture(**site, focus=mid["focus"], stigX=sx, stigY=sy + dy)
            for dy in (-DS, DS)
        )
        try:
            cfg, d = estimate(*frames)
        except NoTarget as err:
            first = frames
            decision(
                "asic.wires", inputs=site, outputs={"usable": False, "reason": str(err)}
            )
        else:
            use = accepted(cfg, d)
            if min(d["snr_y"]) <= 25:
                first = frames
            decision(
                "asic.wires", inputs=site, outputs={"usable": use, "settings": cfg, **d}
            )
            if use:
                stage("Detection")
                return cfg, d["x_pitch_nm"] * 1e-9, d["y_pitch_nm"] * 1e-9
        if attempt:
            break
        try:
            sx, sy = _coarse_start(frames, mid)
        except NoTarget:
            break
        decision("asic.wire_recenter", inputs=site, outputs={"stigX": sx, "stigY": sy})
    stage("Detection")
    return None
