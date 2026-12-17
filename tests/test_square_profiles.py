"""Check the optical crossing on mixed scanlines in a single batch."""

import numpy as np
import pytest

from agentsem import metalens


@pytest.mark.parametrize(
    "bright_inside, blur", [(True, 0.8), (True, 5.0), (False, 1.2)]
)
def test_first_edges_and_blur_in_one_clear_and_one_missed_profile(bright_inside, blur):
    grid = np.arange(-28, 28.1, 0.5)
    shifts = np.array([-4.33, 0.0, 1.65, 2.47])
    delta = grid[None, :] - shifts[:, None]
    z = 0.5 * (1 + np.tanh(delta / blur))
    inner, outer = (35000, 10000) if bright_inside else (10000, 35000)
    src = inner + (outer - inner) * z
    # A brighter secondary halo farther out must not move the first crossing.
    src[:, grid > 14] = 61000
    src = np.vstack([src, np.full_like(grid, inner)])
    loc = metalens._profile_edges(src, grid, inner, 500, outer, True)
    assert np.isnan(loc[-1])
    bias = 0.15 if bright_inside and blur < 2 else 0.0
    assert loc[:-1] == pytest.approx(shifts + bias, abs=0.05)


def test_texture_emergence_and_blank_rejection():
    grid = np.arange(-37.0, 37.5, 0.5)
    src = np.full((3, len(grid)), 12000.0)
    src[0, grid >= 4] += np.where(np.arange(sum(grid >= 4)) % 2, 2800, -2800)
    src[1, grid >= -6] += np.where(np.arange(sum(grid >= -6)) % 2, -2800, 2800)
    loc = metalens._profile_edges(src, grid, 12000, 100, 12000, False)
    assert loc[:2] == pytest.approx([3.575, -6.425])
    assert np.isnan(loc[2])
