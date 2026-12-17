"""Estimate a softened disc beam from the signed response of orthogonal wires."""

import numpy as np
from scipy.optimize import least_squares
from scipy.special import j0, j1

from .model import NoTarget

# Radius changes in nm per µm of defocus and per stigmator unit. Derived
# from 15 kV spot 3 sandbox measurements against independent lens settings.
_RADIUS = np.array([3.9634, 642.22, 642.22])
_SOFT = 0.2041  # Gaussian smoothing as a fraction of the disc radius
_SCATTER = 0.02562  # RMS residual, relative to the focused amplitude
_SIGN = np.array([[-1.0], [1.0]])


def _origins():
    axis = np.linspace(-0.7, 0.7, 7)
    grid = np.meshgrid(np.arange(-40, 41, 20), axis, axis)
    return np.stack(grid, axis=-1).reshape(-1, 3) * _RADIUS


def _disc(z):
    envelope = np.exp(-0.5 * (_SOFT * z) ** 2)
    return 2 * j1(z) / z, envelope


def _orientation_response(candidates, probes, k, amplitudes, noise, ceiling):
    """Estimate the two wire gains at each candidate lens configuration."""
    f, dx, dy = ((probes - candidates[:, None, :]) * _RADIUS).transpose(2, 0, 1)
    z = k[:, None] * np.hypot(f[:, None, :] + _SIGN * dx[:, None, :], dy[:, None, :])
    disc, envelope = _disc(np.maximum(z, 1e-6))
    transfer = disc * envelope
    scale = np.abs(amplitudes).max(axis=1, keepdims=True)
    gain = scale
    for _ in range(3):
        sigma = np.hypot(noise, _SCATTER * np.maximum(np.abs(gain), scale))
        weight = sigma**-2
        norm = np.sum(weight * transfer**2, axis=-1, keepdims=True)
        fit = np.sum(weight * transfer * amplitudes, axis=-1, keepdims=True)
        gain = np.clip(fit / norm.clip(1e-12), -ceiling[:, None], ceiling[:, None])
    return (amplitudes - gain * transfer) / sigma, sigma, gain


def orient(strengths, probes, k, amplitudes, noise, ceiling):
    """Resolve the eight signed orientations of a measured lens calibration.

    The focused gain varies with the wires and the detector. Estimate it
    separately for each axis and each hypothesis. Sign reversals of a
    blurred wire carry information even when the signal becomes weak.
    """
    x, y = strengths
    candidates = np.array(
        [
            [9915.0, sx * u, sy * v]
            for u, v in ((x, y), (y, x))
            for sx in (-1, 1)
            for sy in (-1, 1)
        ]
    )
    residual, sigma, gain = _orientation_response(
        candidates, probes, k, amplitudes, noise, ceiling
    )
    cost = np.sum(residual**2, axis=(1, 2))
    likelihood = cost + 2 * np.sum(np.log(sigma), axis=(1, 2))
    i, j = np.argsort(likelihood)[:2]
    margin = float(likelihood[j] - likelihood[i])
    relative = np.abs(gain[i, :, 0] / ceiling)
    reduced = float(cost[i] / 4)  # Six measurements and two fitted gains.
    if not (
        margin >= 20
        and reduced <= 1
        and relative.max() < 0.95
        and relative[1] > 0.5 * relative[0]
    ):
        raise NoTarget("Uncertain wire orientation")

    # A familiar tilt cannot by itself guarantee that the lenses have not
    # shifted. Ask for the fourth observation if a free fit near this mode
    # suggests a large correction in any of the three lens controls.
    def free_residual(x):
        return _orientation_response(x[None, :], probes, k, amplitudes, noise, ceiling)[
            0
        ].ravel()

    local = least_squares(
        free_residual, candidates[i], x_scale=[7.4, 0.08, 0.08], max_nfev=12
    )
    change = local.x - candidates[i]
    if not local.success or not np.all(np.abs(change) <= [10.0, 0.08, 0.08]):
        raise NoTarget("Wire response differs from calibration")
    return candidates[i], {
        "free_correction": change.tolist(),
        "margin": margin,
        "reduced_chi2": reduced,
        "gain_fraction": relative.tolist(),
    }


def solve(probes, k, amplitudes, noise, ceiling):
    """Fit defocus and astigmatism with an independent unknown gain per axis.

    Each start is a row. The final two dimensions of a predicted spectrum
    are the wire direction and the exposure. Distances are in nanometers.
    """
    origin = probes.mean(axis=0)
    focus, sx, sy = ((probes - origin) * _RADIUS).T
    k = k[:, None]
    ceiling = ceiling[:, None]

    def response(points, weight=1.0, *, derivatives=False):
        df, dx, dy = points.T[:, :, None, None]
        u = focus - df + _SIGN * (sx - dx)
        v = sy - dy
        z = np.maximum(k * np.hypot(u, v), 1e-6)
        disc, envelope = _disc(z)
        transfer = disc * envelope
        norm = np.sum((transfer * weight) ** 2, axis=-1, keepdims=True).clip(1e-12)
        gain = np.sum(transfer * amplitudes * weight**2, axis=-1, keepdims=True)
        gain = np.clip(gain / norm, -ceiling, ceiling)
        residual = (transfer * gain - amplitudes) * weight
        cost = np.sum(residual**2, axis=(1, 2))
        if not derivatives:
            return cost, gain, residual

        # d[2 J1(z)/z]/dz = 2 (J0(z) - 2 J1(z)/z) / z.
        # Differentiate the fitted gains too, except when at their limits.
        factor = (2 * (disc - j0(z)) / z**2 + _SOFT**2 * disc) * envelope * k**2
        dt = np.stack((factor * u, factor * u * _SIGN, factor * v), axis=-1)
        slope = (amplitudes - 2 * gain * transfer) * weight**2
        dg = np.sum(slope[..., None] * dt, axis=2, keepdims=True) / norm[..., None]
        dg *= (np.abs(gain) < ceiling)[..., None]
        jac = (dt * gain[..., None] + dg * transfer[..., None]) * weight[..., None]
        return residual.reshape(len(points), -1), jac.reshape(len(points), -1, 3)

    def weights(gain):
        scale = np.maximum(abs(gain), abs(amplitudes).max(axis=1, keepdims=True))
        return 1.0 / np.hypot(noise, _SCATTER * scale)

    # A sidelobe can match a single signed reading. Refine distinct
    # minima together so a second plausible solution can be detected.
    limits = np.array([95.0, 0.95, 0.95]) * _RADIUS
    center = np.array([0.0, *origin[1:]]) * _RADIUS
    grid = np.clip(_origins() + center, -limits, limits) - center
    _, gain, residual = response(grid)
    cost = np.sum((residual * weights(gain)) ** 2, axis=(1, 2))
    starts = []
    for i in np.argsort(cost):
        if all(np.linalg.norm(grid[i] - other) > 160 for other in starts):
            starts.append(grid[i])
        if len(starts) == 6:
            break
    points = np.stack(starts)
    weight = weights(0.0)
    for iteration in range(2):
        damping = np.full(len(points), 0.01)
        for _ in range(9):
            residual, jac = response(points, weight, derivatives=True)
            jt = jac.transpose(0, 2, 1)
            normal = jt @ jac
            diag = np.diagonal(normal, axis1=1, axis2=2)
            penalty = np.maximum(1e-10, diag * damping[:, None])
            step = np.linalg.solve(
                normal + np.eye(3) * penalty[:, None, :], jt @ residual[..., None]
            )[..., 0]
            trial = (
                np.clip(points - np.clip(step, -170.0, 170.0) + center, -limits, limits)
                - center
            )
            cost, _, _ = response(trial, weight)
            better = cost < np.sum(residual**2, axis=1)
            points[better] = trial[better]
            damping *= np.where(better, 0.25, 8.0)
        cost, gain, _ = response(points, weight)
        if not iteration:
            # Each minimum implies its own gain and hence noise variance.
            # Using one apparent winner to weight every other solution can
            # make an unresolved phase reversal look unambiguous.
            weight = weights(gain)

    likelihood = cost - 2 * np.sum(np.log(weight), axis=(1, 2))
    best = likelihood.argmin()
    # Eight signed responses minus three lens settings and two gains.
    reduced = cost[best] / 3.0
    _, jac = response(points[best : best + 1], weight[best], derivatives=True)
    try:
        cov = np.linalg.inv(jac[0].T @ jac[0]) * max(1.0, reduced)
    except np.linalg.LinAlgError as exc:
        raise NoTarget("Indeterminate wire response") from exc
    error = np.sqrt(np.diag(cov)) / _RADIUS
    delta = (points - points[best]) / _RADIUS
    other = (abs(delta[:, 0]) > 5) | (np.hypot(delta[:, 1], delta[:, 2]) > 0.08)
    ambiguous = bool(np.any(likelihood[other] - likelihood[best] < 9.0))
    result = origin + points[best] / _RADIUS
    # The two metal layers have comparable intrinsic contrast. A tiny
    # inferred fine-wire gain can be a weak sidelobe, not a sharp image.
    relative = np.abs(gain[best] / ceiling).ravel()
    reliable = (
        not ambiguous
        and reduced <= 4.0
        and np.all(error <= [7.4, 0.08, 0.08])
        and np.all(abs(result[1:]) <= 0.85)
        and np.all(relative < 0.95)
        and relative[1] > 0.5 * relative[0]
    )
    return result, {
        "usable": bool(reliable),
        "error": error.tolist(),
        "ambiguous": ambiguous,
        "reduced_chi2": float(reduced),
    }
