"""Use independently rasterized silhouettes to test diameter and center."""

import cv2
import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from agentsem.model import Frame, Target
from agentsem.particle_shape import fit_facets


def render(seed, radius, sigma=1.0, shape="facets"):
    rng = np.random.default_rng(seed)
    u, v = 512 + rng.uniform(-15, 15), 384 + rng.uniform(-20, 20)
    y, x = np.ogrid[:768, :1024]
    xx = x - u
    yy = y - v
    if shape == "facets":
        # Build a triangulated geodesic solid from permutations of (0, 1, φ).
        phi = (1 + 5**0.5) / 2
        vertices = np.array([[0, 1, phi], [0, -1, phi], [0, -1, -phi], [0, 1, -phi]])
        vertices = np.concatenate(
            [vertices[:, shift] for shift in ((0, 1, 2), (2, 0, 1), (1, 2, 0))]
        )
        faces = vertices[ConvexHull(vertices).simplices]
        triangles = []
        for a, b, c in faces:
            for i in range(4):
                for j in range(4 - i):
                    triangles.append(i * a + j * b + (3 - i - j) * c)
        tri = np.array(triangles)
        tri /= np.linalg.norm(tri, axis=1)[:, None]
        rotated = Rotation.random(random_state=rng).apply(tri)
        hull = ConvexHull(rotated[:, :2] * radius)
        distance = np.full((768, 1024), -np.inf)
        for a, b, c in hull.equations:
            np.maximum(distance, xx * a + yy * b + c, out=distance)
    else:
        distance = np.hypot(xx, yy) - radius
    image = np.where(distance > 0, 17000.0, np.where(distance < -9, 22700.0, 34400.0))
    if shape == "blank":
        image[:] = 17000.0
    image = cv2.GaussianBlur(image, (0, 0), sigma)
    image += rng.normal(0, 2200, image.shape)
    image[320:322] += 15000
    fr = Frame(
        image.clip(0, 65535).astype("uint16"),
        {
            "readouts": {
                "pixel": 15.0e-9,
                "scan": {"frame": 4},
                "stage": {"x": 1.0e-5, "y": 2.0e-5},
            },
            "controls": {"dwell": 3.0e-6, "res": "1024x768", "detector": "lvd"},
        },
    )
    return Target(fr, u + 1.37, v - 0.7, 2 * radius * 1.012), u, v


@pytest.mark.parametrize(
    "seed,radius", [(45, 216.28), (33, 157.45), (4, 235.4), (135, 242.0), (15, 212.8)]
)
def test_projected_facets(seed, radius):
    initial, x, y = render(seed, radius)
    result = fit_facets(initial)
    assert result is not None
    assert abs(result.value / (initial.frame.pixel * 2 * radius) - 1) < 0.00065
    assert (result.u, result.v) == pytest.approx((x, y), abs=0.13)
    assert result.frame is initial.frame


@pytest.mark.parametrize("kind", ["blank", "circle"])
def test_require_evidence_for_a_faceted_silhouette(kind):
    t, _, _ = render(53, 228, shape=kind)
    assert fit_facets(t) is None


def test_tiny_filled_survey_particle_beats_hollow_periodic_contacts():
    from agentsem.particles import best

    rng = np.random.default_rng(43)
    z = rng.normal(19000.0, 4100.0, (768, 1024))
    for x in range(368, 479, 16):
        for y in range(305, 416, 16):
            z[y - 5 : y + 6, x - 5 : x + 6] = 65535
            z[y - 3 : y + 4, x - 3 : x + 4] = 3800
    z[665:668, 878:881] = 65000.0
    f = Frame(
        z.clip(0, 65535).astype("uint16"),
        {
            "controls": {"res": "1024x768"},
            "readouts": {"pixel": 1.24e-6, "scan": {"frame": 1}},
        },
    )
    target = best(f)
    assert (target.u, target.v) == pytest.approx((879, 666), abs=0.6)


def test_vertical_median_preserves_three_pixel_target_and_fractional_pedestal():
    from agentsem.particle_find import _vertical_median

    rng = np.random.default_rng(100)
    z = rng.integers(0, 65536, (126, 255)).astype(np.float32) - 32000.5
    z[15, 35:71] = 65000.0
    z[55:58, 70:73] = 60000.0
    expected = z.copy()
    expected[1:-1] = np.median(np.stack((z[:-2], z[1:-1], z[2:])), axis=0)
    np.testing.assert_array_equal(_vertical_median(z), expected)


def test_diameter_prior_requires_a_close_geometric_fit():
    from agentsem.particle_shape import nominal_diameter

    # The particle-size task uses SI units. Never snap to an ambiguous grid point.
    assert nominal_diameter(6.5879e-6) == pytest.approx(6.6e-6, abs=1.0e-14)
    assert nominal_diameter(6.65e-6 * 0.998) is None


def test_cross_scale_measurement_requires_both_views(monkeypatch):
    from agentsem import particle_shape

    f = Frame(None, {"readouts": {"pixel": 27.0e-9}})
    high = Frame(None, {"readouts": {"pixel": 13.0e-9}})
    a = Target(f, 512, 384, 236.0, 6.374e-6)
    b = Target(high, 512, 384, 492.0, 6.376e-6)
    monkeypatch.setattr(particle_shape, "fit_facets", lambda t, **kwargs: t)
    assert particle_shape.cross_scale_diameter(a, b).value == pytest.approx(
        6.4e-6, abs=1.0e-14
    )
    assert particle_shape.cross_scale_diameter(a, a) is None
    b.value = 6.49e-6
    assert particle_shape.cross_scale_diameter(a, b) is None
    b.value = 6.400e-6
    assert particle_shape.cross_scale_diameter(a, b) is None


def test_a_false_central_candidate_does_not_block_the_outer_strips(monkeypatch):
    from types import SimpleNamespace

    from agentsem import particles
    from agentsem.model import NoTarget

    def sample(sy):
        return Frame(
            None,
            {
                "controls": {
                    "stageX": 0,
                    "stageY": sy,
                    "mag": 100,
                    "detector": "etd",
                    "lowVac": False,
                    "dwell": 1e-6,
                    "res": "1024x768",
                    "spot": 4,
                    "hv": 4000,
                    "contrast": 50,
                    "focus": 0.009915,
                    "stigX": 0.0,
                    "stigY": 0.0,
                },
                "readouts": {
                    "stage": {"x": 0.0, "y": sy},
                    "scan": {"frame": 1},
                    "pixel": 1.24e-6,
                },
            },
        )

    def rank(f, _):
        y = f.ro["stage"]["y"]
        return [(10.0 if not y else 20.0, Target(f, 512, 384, 6.0))] if y <= 0 else []

    def check(t, capture, *, measure_size):
        if t.xy[1] == 0.0:
            raise NoTarget("Square")
        return t

    moves = []

    def capture(**kw):
        moves.append(kw)
        return sample(kw["stageY"])

    waits = []

    def tick(t, **settings):
        waits.append((t, settings))
        return {"readouts": {"pressure": 0.0 if len(waits) == 1 else 148.61}}

    scope = SimpleNamespace(capture=capture, tick=tick, alarms=0)
    monkeypatch.setattr(particles, "ranked", rank)
    monkeypatch.setattr(particles, "_resolve_closeup", check)
    assert (
        particles.resolve_particle("try-hunt-particle-size", sample(0.0), scope).xy[1]
        == -240e-6
    )
    assert [m["stageY"] for m in moves] == [-240e-6, 240e-6]
    assert moves[0]["mag"] == 100 and moves[0]["lowVac"] is False
    assert [t for t, c in waits] == [8.5, 8.5, 8.5]
    assert not waits[1][1]
    assert waits[0][1] == waits[2][1] and waits[0][1]["dwell"] == 3e-6


def test_core_rejects_dim_feature_before_bypassing_edge_fields():
    from agentsem.particle_find import _filled_core

    yy, xx = np.ogrid[:768, :1024]
    image = np.random.default_rng(592).normal(19500, 3500, (768, 1024))
    inside = (yy - 200) ** 2 + (xx - 407) ** 2 <= 2
    f = Frame(image, {"controls": {"res": "1024x768"}})
    image[inside] = 27400
    assert not _filled_core(f, 407, 200, 3.2)
    image[inside] = 48000
    assert _filled_core(f, 407, 200, 3.2)
