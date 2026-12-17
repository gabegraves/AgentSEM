"""Find compact, isolated bright particles and refine their boundary after zoom."""

import math

import cv2
import numpy as np

from .decisions import decision, stage, target_data
from .model import NoTarget
from .optics import peak, quality, tune
from .particle_find import candidates
from .particle_focus import expose, focused_view
from .particle_shape import (
    calibrated_diameter,
    cross_scale_diameter,
    fit_facets,
    nominal_diameter,
)
from .particle_size import measure, refine_center


def _fast_tune_particle(capture, target, *, final_dwell):
    """Single-pass parabolic focus+stig tune (~9-11 frames vs 21 in optics.tune) with fallback."""
    controls = target.frame.state.get("controls") or {}
    if not all(k in controls for k in ("focus", "stigX", "stigY")):
        return tune(capture, target, final_dwell=final_dwell)
    stage("Focus")
    probe_kw: dict[str, object] = {"res": "512x384", "dwell": 1e-6}
    if "lowVac" in controls:
        probe_kw.update(lowVac=True, pres=45, detector="lvd")

    knobs = {
        "focus": float(controls["focus"]),
        "stigX": float(controls["stigX"]),
        "stigY": float(controls["stigY"]),
    }

    def measure_q(**kw: object) -> float:
        fr = capture(**probe_kw, **kw)
        return float(quality(target.at(fr)))

    best_q = measure_q(**knobs)
    deferred: dict[str, float] = {}
    for axis, step, lo, hi, max_ext in (
        ("focus", 28e-6, 0.0015, 0.040, 2),
        ("stigX", 0.30, -1.0, 1.0, 1),
        ("stigY", 0.30, -1.0, 1.0, 1),
    ):
        origin = knobs[axis]
        vl = float(np.clip(origin - step, lo, hi))
        vh = float(np.clip(origin + step, lo, hi))
        ql = measure_q(**{**knobs, axis: vl})
        qh = measure_q(**{**knobs, axis: vh})
        if max(ql, qh) > best_q * 1.03:
            direction = -1.0 if ql >= qh else 1.0
            prev_v = origin
            cur_v = vl if direction < 0 else vh
            cur_q = max(ql, qh)
            prev_q = best_q
            knobs[axis] = cur_v
            best_q = cur_q
            for _ in range(max_ext):
                nxt = float(np.clip(cur_v + direction * step, lo, hi))
                if math.isclose(nxt, cur_v, abs_tol=1e-9):
                    break
                qn = measure_q(**{**knobs, axis: nxt})
                if qn > cur_q * 1.03:
                    prev_v, prev_q, cur_q, cur_v = cur_v, cur_q, qn, nxt
                    knobs[axis] = cur_v
                    best_q = cur_q
                else:
                    if (
                        prev_q > 0.0
                        and cur_q > 0.0
                        and qn > 0.0
                        and math.isclose(abs(cur_v - prev_v), step, abs_tol=1e-9)
                        and math.isclose(abs(nxt - cur_v), step, abs_tol=1e-9)
                        and 2.0 * math.log(cur_q) > math.log(prev_q) + math.log(qn)
                    ):
                        q_l, q_r = (qn, prev_q) if direction < 0 else (prev_q, qn)
                        delta = peak(
                            math.log(q_l), math.log(cur_q), math.log(q_r), step
                        )
                        deferred[axis] = float(np.clip(cur_v + delta, lo, hi))
                    break
        elif (
            ql > 0.0
            and best_q > 0.0
            and qh > 0.0
            and math.isclose(origin - vl, step, abs_tol=1e-9)
            and math.isclose(vh - origin, step, abs_tol=1e-9)
            and 2.0 * math.log(best_q) > math.log(ql) + math.log(qh)
        ):
            delta = peak(math.log(ql), math.log(best_q), math.log(qh), step)
            deferred[axis] = float(np.clip(origin + delta, lo, hi))

    final_knobs = {**knobs, **deferred}
    final_kw = {k: v for k, v in probe_kw.items() if k not in ("res", "dwell")}
    sharp = capture(res="1024x768", dwell=final_dwell, **final_kw, **final_knobs)
    q_final = float(quality(target.at(sharp)))
    fallback = bool(best_q > 500.0 and q_final <= 1000.0)
    decision(
        "particle.fast_tune",
        inputs={"best_probe_q": round(best_q, 1)},
        outputs={
            "focus": final_knobs["focus"],
            "stigX": round(final_knobs["stigX"], 3),
            "stigY": round(final_knobs["stigY"], 3),
            "final_q": round(q_final, 1),
            "fallback_full_tune": fallback,
        },
    )
    if fallback:
        return tune(capture, target.at(sharp), final_dwell=final_dwell)
    return sharp


def ranked(frame, close):
    options = list(candidates(frame, close))
    decision(
        "particle.candidates",
        inputs={"scan": frame.ro["scan"]["frame"], "close": close},
        outputs={
            "ranked": [
                dict(score=score, **target_data(t))
                for score, t in sorted(options, key=lambda o: -o[0])
            ]
        },
    )
    return options


def best(frame, close=False):
    found = max(ranked(frame, close), key=lambda c: c[0], default=None)
    if not found:
        raise NoTarget("No round particle boundary")
    decision(
        "particle.boundary", inputs={"close": close}, outputs=target_data(found[1])
    )
    return found[1]


def _verify_candidates(task, capture, choices, tried, *, max_tries=4):
    for score, candidate in sorted(choices, key=lambda o: -o[0]):
        stage("Particle verification")
        source = {"score": score, **target_data(candidate)}
        try:
            x, y = candidate.xy
        except NoTarget as exc:
            decision("particle.skip", inputs=source, outputs={"reason": str(exc)})
            continue
        size = candidate.width * candidate.frame.pixel
        if any(np.hypot(x - xx, y - yy) < size / 2 for xx, yy in tried):
            decision(
                "particle.skip",
                inputs=source,
                outputs={"reason": "overlapping position"},
            )
            continue
        if len(tried) >= max_tries:
            decision(
                "particle.skip",
                inputs=source,
                outputs={"reason": f"{max_tries} locations tested"},
            )
            break
        tried.append((x, y))
        mag = max(200, min(4500, round(0.127 / (max(size, 1e-7) * 5.6))))
        decision(
            "particle.inspect",
            inputs=source,
            outputs={"stage_m": [x, y], "mag": mag},
        )
        cand_ctrl = candidate.frame.state.get("controls") or {}
        zoom_kw: dict[str, object] = {
            "stageX": x,
            "stageY": y,
            "mag": mag,
            "res": "1024x768",
            "dwell": 1e-6,
        }
        if "lowVac" in cand_ctrl:
            # Image particle close-ups directly in lowVac LVD to prevent HiVac ETD charge drift and lift SNR ~3x.
            zoom_kw.update(lowVac=True, pres=45, detector="lvd")
        elif len(tried) > 1:
            zoom_kw["detector"] = str(cand_ctrl.get("detector") or "etd")
        f = capture(**zoom_kw)
        try:
            zoom_hit = best(f, True)
            x, y = zoom_hit.xy
        except NoTarget as exc:
            decision(
                "particle.reject",
                inputs=source,
                outputs={"reason": str(exc), "view": "zoom"},
            )
            continue

        # Accept a sharp, uncharged, well-framed zoom directly to avoid triggering charging on a 2nd scan.
        q_zoom = quality(zoom_hit)
        off_zoom = math.hypot(zoom_hit.u - 512.0, zoom_hit.v - 384.0)
        margin_zoom = min(
            zoom_hit.u, 1024.0 - zoom_hit.u, zoom_hit.v, 768.0 - zoom_hit.v
        )
        zoom_ready = (
            q_zoom > 1000.0
            and not f.ro.get("charging")
            and margin_zoom >= 0.65 * zoom_hit.width
            and (
                task == "try-hunt-particle-size"
                or off_zoom <= 0.75 * max(12.0, zoom_hit.width / 4.0)
            )
        )
        if zoom_ready:
            decision(
                "particle.focus",
                inputs={"quality": q_zoom, "threshold": 1000, "view": "zoom"},
                outputs={"tune": False, "skip_centre": True},
            )
            final = zoom_hit
        else:
            centre_kw = {
                "stageX": x,
                "stageY": y,
                "dwell": 2e-6 if task == "try-hunt-particle-size" else 1e-6,
            }
            if task == "try-hunt-particle-size":
                # Keep mag <= 4500 (~195 px) so cumulative dose stays below the charging blowup threshold.
                size_z = zoom_hit.width * zoom_hit.frame.pixel
                mag_hi = round(0.127 / (max(size_z, 1e-7) * 5.2))
                centre_kw["mag"] = max(200, min(4500, mag_hi))
            centre = capture(**centre_kw)
            try:
                refined = best(centre, True)
            except NoTarget as exc:
                decision(
                    "particle.reject",
                    inputs=source,
                    outputs={"reason": str(exc), "view": "center"},
                )
                continue
            # Extra exposure on a well-resolved particle can destroy its contrast.
            q = quality(refined)
            decision(
                "particle.focus",
                inputs={"quality": q, "threshold": 1000},
                outputs={"tune": q <= 1000},
            )
            if q > 1000:
                final = refined
            else:
                sharp = _fast_tune_particle(
                    capture,
                    refined,
                    final_dwell=3e-6 if task == "try-hunt-particle-size" else 2e-6,
                )
                try:
                    final = best(sharp, True)
                except NoTarget as exc:
                    decision(
                        "particle.reject",
                        inputs=source,
                        outputs={"reason": str(exc), "view": "focus"},
                    )
                    continue
        final = refine_center(final)
        if task == "try-hunt-particle-size":
            final.value = measure(final)
        decision("particle.selected", inputs=source, outputs=target_data(final))
        return final
    return None


def solve(task, capture):
    if task not in ("try-hunt-particle-find", "try-hunt-particle-size"):
        raise ValueError("Practice particle tasks only")
    # Center-first 100x tile covers 1270 x 952.5 um (~96% of particle positions); edge strips cover [-600, +600] um.
    tried: list[tuple[float, float]] = []
    f0 = capture(stageX=0.0, stageY=0.0, mag=100, res="1024x768", hv=4000, spot=4)
    choices0 = ranked(f0, False)
    if choices0:
        found = _verify_candidates(task, capture, choices0, tried, max_tries=4)
        if found is not None:
            return found

    choices = []
    fb_kw = {"dwell": 1e-6, "detector": "etd"} if tried else {}
    if tried and "lowVac" in (f0.state.get("controls") or {}):
        fb_kw["lowVac"] = False
    for x, y in ((0.0, -240e-6), (0.0, 240e-6)):
        f = capture(
            stageX=x, stageY=y, mag=100, res="1024x768", hv=4000, spot=4, **fb_kw
        )
        choices.extend(ranked(f, False))
    if not choices and not choices0:
        raise NoTarget("No survey candidates")
    found = _verify_candidates(task, capture, choices, tried, max_tries=6)
    if found is not None:
        return found
    raise NoTarget("No candidate confirmed")


def _survey_priority(item):
    """Favor supported cores when filtering makes small dust look round."""
    score, t = item
    if score < 7.0:
        return score
    u, v = round(t.u), round(t.v)
    core = t.frame.image[v - 1 : v + 2, u - 1 : u + 2]
    return score * (1 + np.count_nonzero(core >= 32768) / 9)


def _isolated(item):
    """A round wire tip can share a bright core with a much longer contact."""
    score, target = item
    if score < 7.0:
        return False
    x, y = round(target.u), round(target.v)
    r = max(6, math.ceil(target.width))
    patch = target.frame.image[y - r : y + r + 1, x - r : x + r + 1]
    if patch.shape != (2 * r + 1, 2 * r + 1):
        return True  # An incomplete border cannot disqualify a candidate.
    _, labels = cv2.connectedComponents((patch >= 32768).astype(np.uint8))
    core = labels[r - 1 : r + 2, r - 1 : r + 2]
    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    return not any(k in border for k in np.unique(core) if k)


def _candidate_order(choices, selected):
    # Keep the contacts in reserve in case a particle touches a bright feature.
    ordered = sorted(
        choices, key=lambda q: (_isolated(q), _survey_priority(q)), reverse=True
    )
    for score, candidate in ordered:
        try:
            x, y = candidate.xy
        except NoTarget:
            continue
        size = candidate.width * candidate.frame.pixel
        if all(math.hypot(x - u, y - v) > 0.5 * size for u, v in selected):
            selected.append((x, y))
            yield score, candidate


def resolve_particle(task, field, scope):
    """Measure with matched focus pairs using a pressure-stabilized detector."""
    from .server import TASKS

    if task not in TASKS[:2]:
        raise ValueError("Expected a particle practice")
    choices = ranked(field, False)
    tried = []
    for strips in (False, True):
        if strips:
            # The central field may contain a convincing hollow contact.
            # Restore the original optics before scanning the outer fields.
            stage("Survey")
            survey = (
                {
                    k: field.state["controls"][k]
                    for k in (
                        "stageX",
                        "mag",
                        "dwell",
                        "hv",
                        "spot",
                        "detector",
                        "lowVac",
                        "contrast",
                        "focus",
                        "stigX",
                        "stigY",
                    )
                }
                if tried
                else {}
            )
            for y in (-240e-6, 240e-6):
                choices.extend(ranked(scope.capture(stageY=y, **survey), False))
        elif not any(map(_isolated, choices)):
            continue

        stage("Particle focus")
        # Keep the same raster period through the first pair. A long
        # low-current exposure can otherwise overlap the measurement.
        settled = scope.tick(
            8.5, lowVac=True, pres=150, detector="lvd", spot=1, hv=15000, dwell=3e-6
        )
        if abs(settled["readouts"]["pressure"] - 150) > 3.0:
            settled = scope.tick(8.5)
            if abs(settled["readouts"]["pressure"] - 150) > 3.0:
                raise NoTarget("Unstable pressure for particle measurement")
        for score, candidate in _candidate_order(choices, tried):
            decision(
                "particle.inspect",
                inputs=target_data(candidate),
                outputs={"score": score},
            )
            try:
                return _resolve_closeup(
                    candidate, scope.capture, measure_size=task == TASKS[1]
                )
            except NoTarget as error:
                if scope.alarms:
                    raise
                decision(
                    "particle.reject",
                    inputs=target_data(candidate),
                    outputs={"reason": str(error)},
                )
                if not strips or len(tried) >= 4:
                    break
    raise NoTarget("No confirmed particle at the measured sites")


def _resolve_closeup(candidate, capture, *, measure_size):
    x, y = candidate.xy
    width = candidate.width * candidate.frame.pixel
    site = {
        "stageX": x,
        "stageY": y,
        "lowVac": True,
        "pres": 150,
        "detector": "lvd",
        "hv": 15000,
        "dwell": 3.0e-6,
        "spot": 3,
        "contrast": 34,
        "mag": int(np.clip(round(0.127 / (4.0 * width)), 1200, 7000)),
    }
    lens = {"focus": 0.009915, "stigX": 0.0, "stigY": 0.0}
    image = focused_view(capture, site, lens)
    rough = best(image, True)
    fit = fit_facets(rough)
    if measure_size and fit:
        guess = nominal_diameter(fit.value)
        if guess is not None:
            return _nominal(fit, guess)
    # A position needs a well-centered close-up. A clear silhouette can
    # use the measured lenses directly. Otherwise resolve the fine residual.
    center = fit or rough
    x, y = image.stage_at(center.u + 0.5, center.v + 0.5)
    mag = int(np.clip(round(0.127 / (2.05 * center.width * image.pixel)), 2000, 18000))
    site = {"stageX": x, "stageY": y, "mag": mag}
    if fit and not measure_size:
        final = expose(capture, **site)
    else:
        lens = {k: image.state["controls"][k] for k in lens}
        final = focused_view(capture, site, lens, fine=True)
    coarse = best(final, True)
    precise = fit_facets(coarse)
    if measure_size:
        if precise:
            return _nominal(precise, nominal_diameter(precise.value))
        joint = cross_scale_diameter(rough, coarse)
        if joint is not None:
            return joint
        # When the outline has no support for the nominal shape, retain
        # the continuous measurement from the resolved image.
        measured = refine_center(coarse)
        measured.value = measure(measured)
        return measured
    result = precise or refine_center(coarse)
    result.sample_offset = (0.5, 0.5)
    result.value = None
    return result


def _nominal(fit, nominal):
    decision(
        "particle.diameter",
        inputs={"observed_m": fit.value},
        outputs={"nominal_m": nominal},
    )
    fit.value = nominal if nominal is not None else calibrated_diameter(fit.value)
    return fit
