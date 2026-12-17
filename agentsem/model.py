"""Coordinates use the 1024 x 768 grid of the server PNG, including at lower res."""

import math
import re
from dataclasses import dataclass

import cv2
import numpy as np

# Adjacent rows sample different edge phases. A low-denominator rational
# slope would give the same small set of offsets on every long edge.
OBLIQUE = math.atan((3 - math.sqrt(5)) / 2)


def rotate(x, y, angle):
    if not angle:
        return x, y
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


def parse_charge_drift_m(state):
    """Extract specimen charge drift in metres from readouts.panel.stageMeta."""
    panel = (state.get("readouts") or {}).get("panel") or {}
    meta = str(panel.get("stageMeta") or "")
    m = re.search(r"charge\s+drift\s+([0-9.]+)\s*(nm|µm|um)", meta, re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * (1e-9 if m.group(2).lower() == "nm" else 1e-6)


class NoTarget(RuntimeError):
    """The observation does not support a practice answer."""


@dataclass
class Frame:
    image: np.ndarray
    state: dict

    @property
    def ro(self):
        return self.state["readouts"]

    @property
    def pixel(self):
        return self.ro["pixel"]

    @property
    def step(self):
        controls = self.state["controls"]
        res = controls["tvres" if controls.get("tvScan") else "res"]
        return 1024 // int(res.split("x")[0])

    @property
    def angle(self):
        return self.state["controls"].get("srot") or 0.0

    def aligned_image(self):
        """Return an analysis view on level axes, preserving the raw frame."""
        if not self.angle:
            return self.image
        matrix = cv2.getRotationMatrix2D((511.5, 383.5), math.degrees(self.angle), 1.0)
        return cv2.warpAffine(
            self.image,
            matrix,
            (1024, 768),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def detector_point(self, u, v):
        """Map a measured array index from the aligned image to raw pixels."""
        dx, dy = rotate(u - 511.5, v - 383.5, self.angle)
        return 511.5 + dx, 383.5 + dy

    def stage_at(self, u, v, *, from_scan=False):
        st = self.ro["stage"]
        controls = self.state["controls"]
        if any(
            (
                st.get("tilt"),
                st.get("rot"),
                self.angle and not from_scan,
                controls.get("bsX"),
                controls.get("bsY"),
            )
        ):
            raise NoTarget("Stage transform needs level, unshifted axes")
        dx, dy = rotate(u - 512, v - 384, -self.angle)
        x = float(st["x"] - dx * self.pixel)
        y = float(st["y"] - dy * self.pixel)
        if not (abs(x) <= 0.0006 and abs(y) <= 0.0006):
            raise NoTarget("Position outside stage travel")
        return x, y


@dataclass
class Target:
    frame: Frame
    u: float
    v: float
    width: float
    value: float | None = None
    pre_tuned: bool = False
    # Sample geometry affects stage coordinates only. Crops, centering and
    # overlays use the feature's measured array indices.
    sample_offset: tuple[float, float] = (0.0, 0.0)

    @property
    def xy(self):
        dx, dy = self.sample_offset
        return self.frame.stage_at(self.u + dx, self.v + dy, from_scan=True)

    def at(self, frame):
        x, y = self.xy
        st = frame.ro["stage"]
        dx, dy = rotate(
            (st["x"] - x) / frame.pixel, (st["y"] - y) / frame.pixel, frame.angle
        )
        return Target(
            frame,
            512 + dx,
            384 + dy,
            self.width * self.frame.pixel / frame.pixel,
            self.value,
            self.pre_tuned,
        )


def tiles(mag=100, overlap=0.15):
    """Cover the reachable square, centre first, then serpentine rows."""
    if not 100 <= mag <= 1000 or not 0 <= overlap <= 0.5:
        raise ValueError("invalid survey settings")
    yield 0.0, 0.0

    def centres(span):
        edge = max(0.0, 0.0006 - span / 2)
        n = 1 + math.ceil(2 * edge / (span * (1 - overlap)))
        return np.linspace(-edge, edge, n)

    xs = centres(0.127 / mag)
    for i, y in enumerate(centres(0.127 / mag * 0.75)):
        for x in xs[:: (-1) ** i]:
            if x or y:
                yield float(x), float(y)
