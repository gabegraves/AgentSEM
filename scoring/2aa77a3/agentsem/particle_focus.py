"""Infer a particle's focus and astigmatism from a registered defocus pair."""

import math

import numpy as np
from scipy.fft import rfft2
from scipy.optimize import minimize
from scipy.signal.windows import tukey

from .decisions import decision
from .model import Frame, NoTarget, parse_charge_drift_m


def _spectrum(f: Frame, side):
    h = side // 2
    z = f.image[384 - h : 384 + h, 512 - h : 512 + h].astype(np.float32)
    z = np.minimum(z, 64000.0)
    window = tukey(side, 0.25).astype(np.float32)
    return rfft2((z - np.median(z)) * window[None, :] * window[:, None]) / np.sum(
        window**2
    )


def _power_difference(plus, minus, delta, side, cutoff):
    """Remove the common unknown specimen instead of dividing noisy spectra.

    If the log amplitude ratio is a, then P = exp(a) M up to translation.
    Minimize |P - exp(a) M|² / (1 + exp(2a)) to treat both noisy measurements
    symmetrically. Fit gain and translation as nuisance parameters.
    """
    p, m = (_spectrum(f, side) for f in (plus, minus))
    pitch = plus.pixel * 1.0e9
    freq = np.fft.fftfreq(side)
    freq_x = np.fft.rfftfreq(side)
    rad = np.hypot(freq[:, None], freq_x)
    power = abs(p) ** 2 + abs(m) ** 2
    floor = np.median(power[rad > 0.37]) / 1.68
    scale = 2 * np.pi / pitch
    ok = (rad * scale > 0.00085) & (rad * scale < cutoff) & (power > 7 * floor)
    # Exclude the axes and the neighboring bins of the taper.
    ok &= (freq_x > 1.5 / side) & (abs(freq[:, None]) > 1.5 / side)
    rows, cols = np.nonzero(ok)
    if len(rows) < 30:
        raise NoTarget("Weak particle spectrum")
    x, y = freq_x[cols] * scale, freq[rows] * scale
    p, m = p[ok].astype(complex), m[ok].astype(complex)
    # A single line has no information about orthogonal blur. Require
    # independent information in all three quadratic directions.
    terms = np.column_stack([x * x + y * y, y * y - x * x, 2 * x * y])
    if np.linalg.cond(terms.T @ (terms * abs(p * m)[:, None])) > 100.0:
        raise NoTarget("Indeterminate particle spectrum")
    cf = 2.30  # nm of blur per micrometre of defocus
    cs = 355.0  # nm of blur per stigmator unit
    a_mat = terms * (2.0 * cf * delta * 100.0)
    k = np.column_stack([x, y]) * pitch
    normalizer = np.sum(abs(p) ** 2 + abs(m) ** 2)
    p2, m2 = abs(p) ** 2 / normalizer, abs(m) ** 2 / normalizer
    product = (p * np.conj(m)) / normalizer

    def objective(v):
        a = a_mat @ v[:3] + v[3]
        t = np.tanh(a)
        inv = 1.0 / np.cosh(np.clip(a, -100.0, 100.0))
        cross = product * np.exp(1j * (k @ v[4:]))
        err = 0.5 * ((1.0 - t) * p2 + (1.0 + t) * m2) - inv * cross.real
        da = 0.5 * inv**2 * (m2 - p2) + t * inv * cross.real
        db = inv * cross.imag
        return err.sum(), np.r_[da @ a_mat, da.sum(), db @ k]

    result = minimize(
        objective,
        np.zeros(6),
        method="BFGS",
        jac=True,
        options={"gtol": 1.0e-7, "maxiter": 50},
    )
    if not np.isfinite(result.x).all() or not result.fun < 0.065:
        raise NoTarget("Unresolved particle pair")
    # A blank image paired with a real one drives the fitted gain toward
    # zero or infinity, spuriously reducing the least-squares loss.
    if abs(result.x[3]) > math.log(1.4):
        raise NoTarget("Mismatched particle contrast")
    direction = result.x[:3] * np.array([100 / cf, 100 / cs, 100 / cs])
    return direction, float(result.fun), len(rows), math.exp(result.x[3])


def _gap_texture(frame):
    # A straight electrode edge alone leaks into diagonal frequencies
    # after tapering. Test the untapered field for a two-dimensional
    # feature, independent of horizontal or vertical electrode bands.
    z = frame.image[224:544, 352:672].astype(np.float32)
    coarse = z.reshape(40, 8, 40, 8).mean(axis=(1, 3))
    residual = coarse - coarse.mean(axis=1, keepdims=True)
    residual -= residual.mean(axis=0)
    noise_var = np.mean((z[:, 1::2] - z[:, ::2]) ** 2) / 2
    # Four times the noise SD after averaging 64 samples.
    return residual.var() > 16 * noise_var / 64


def gap_correction(minus: Frame, plus: Frame):
    """Focus a confirmed electrode particle without including distant fingers."""
    a, b = (f.state["controls"] for f in (minus, plus))
    delta = (b["focus"] - a["focus"]) * 5e5
    if (
        a != dict(b, focus=a["focus"])
        or not math.isclose(delta, 12.0)
        or a["detector"] != "etd"
        or a["hv"] != 3000
        or minus.step != 1
        or not math.isclose(plus.pixel, minus.pixel)
        or plus.ro["scan"]["frame"] == minus.ro["scan"]["frame"]
        or any(
            f.ro.get("charging") or parse_charge_drift_m(f.state) > 30e-9
            for f in (minus, plus)
        )
    ):
        raise NoTarget("Unmatched gap exposures")
    if not all(_gap_texture(f) for f in (minus, plus)):
        raise NoTarget("Only one-dimensional gap detail")
    motion, loss, n, gain = _power_difference(plus, minus, delta, 320, 0.031)
    origin = np.array([(a["focus"] + b["focus"]) * 5e5, a["stigX"], a["stigY"]])
    if (
        n < 60
        or loss >= 0.035
        or not 0.8 < gain < 1.25
        or abs(motion[0]) > 40
        or np.linalg.norm(motion[1:]) > 0.22
        or max(abs((origin + motion)[1:])) > 0.85
    ):
        raise NoTarget("Unresolved gap correction")
    # A second independent pair on the same particles supported a
    # partial step in all three directions at this voltage.
    focus, sx, sy = origin + 0.8 * motion
    settings = {"focus": float(focus) * 1e-6, "stigX": float(sx), "stigY": float(sy)}
    decision(
        "gap.pair",
        inputs={"step_um": delta},
        outputs={"loss": loss, "frequencies": n, "gain": gain, **settings},
    )
    return settings


def correction(minus: Frame, plus: Frame, *, fine=False):
    """Return a bounded lens update for two images of the same particle."""
    a, b = (f.state["controls"] for f in (minus, plus))
    if (
        a != dict(b, focus=a["focus"])
        or a.get("detector") != "lvd"
        or minus.step != 1
        or not math.isclose(plus.pixel, minus.pixel)
        or plus.ro["scan"]["frame"] == minus.ro["scan"]["frame"]
        or any(
            f.ro.get("charging") or abs(f.ro["pressure"] - 150) > 3
            for f in (minus, plus)
        )
    ):
        raise NoTarget("Unmatched particle exposures")
    delta = (b["focus"] - a["focus"]) * 5.0e5
    if not math.isclose(abs(delta), 12.0 if fine else 42.0):
        raise NoTarget("Unexpected particle defocus step")
    mid = (a["focus"] + b["focus"]) * 5.0e5
    side, cutoff = (704, 0.030) if fine else (512, 0.011)
    change, loss, n, _ = _power_difference(plus, minus, delta, side, cutoff)
    # The response in settled low vacuum overestimates both stigmator axes.
    change[1:] /= 1.36
    if fine:
        if abs(change[0]) > 45 or np.max(abs(change[1:])) > 0.24:
            raise NoTarget("Inconsistent particle correction")
    else:
        change[1:] *= min(1.0, 0.63 / max(np.linalg.norm(change[1:]), 1.0e-9))
        change[0] = np.clip(change[0], -8.0, 8.0)
    settings = {
        "focus": float(mid + change[0]) * 1e-6,
        "stigX": a["stigX"] + float(change[1]),
        "stigY": a["stigY"] + float(change[2]),
    }
    decision(
        "particle.pair",
        inputs={"fine": fine, "step_um": delta},
        outputs={"loss": loss, "frequencies": n, **settings},
    )
    return settings


def expose(capture, **settings):
    """A dark, clipped raster can persist after a long low-current wait."""
    frame = capture(**settings)

    def usable(f):
        # Look for a torn band even when the rest of the image is clean.
        clipped = (f.image[::3, ::4] <= 50).reshape(16, -1)
        return (
            not f.ro.get("charging")
            and parse_charge_drift_m(f.state) <= 180e-9
            and clipped.mean(axis=1).max() < 0.02
        )

    if not usable(frame):
        decision(
            "particle.refresh", inputs={"scan": frame.ro["scan"]["frame"]}, outputs={}
        )
        frame = capture(**settings)
        if not usable(frame):
            raise NoTarget("Unstable or clipped particle exposure")
    return frame


def focused_view(capture, site, origin, *, fine=False):
    step = 12e-6 if fine else 42e-6
    pair = []
    for sign in (-1, 1):
        cfg = {**site, **origin, "focus": origin["focus"] + sign * step}
        pair.append(expose(capture, **cfg))
    settings = correction(*pair, fine=fine)
    return expose(capture, **settings)
