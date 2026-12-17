"""Recreate contrast-matched images and nominal scale bars from the practice frames."""

from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

folder = Path(__file__).resolve().parent
frames = folder.parent / "practice" / "track-crack"


def panel(source, letter, microns, mag, height):
    frame = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    view = frame[384 - height // 2 : 384 + height // 2, 256:768].astype(float)
    image = Image.fromarray(
        np.clip((view - 3500) * 255 / 39500, 0, 255).astype("uint8")
    )
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("LiberationSans-Bold.ttf", 32)
    draw.text((16, 9), letter, font=font, fill=255, stroke_width=2, stroke_fill=0)
    # 127 mm reference field divided by magnification, sampled on 1024 columns.
    length = round(microns * mag * 1024 / 127000)
    y = height - 31
    draw.rectangle((8, y - 23, 44 + length + 79, y + 22), fill=0)
    draw.rectangle((20, y - 3, 19 + length, y + 3), fill=255)
    draw.text((32 + length, y - 2), f"{microns} µm", font=font, fill=255, anchor="lm")
    if height == 384:
        # The matched views and the final gap share one display window.
        if letter == "c":
            # Point just above the gap at the center of the 512 × 384 crop.
            for color, width in ((0, 10), (255, 5)):
                draw.line([(361, 74), (275, 171)], fill=color, width=width)
                draw.line([(276, 146), (275, 171), (300, 164)], fill=color, width=width)
            draw.text((360, 44), "Break", font=font, fill=255, stroke_width=2, stroke_fill=0)
        else:
            # Fine-wire ratios are the −45 µm readings printed by the wire replay.
            settings = next(row["controls"] for row in observations if row.get("image") == source.name)
            xy = ", ".join(f"{settings[k]:.3f}" if settings[k] else "0" for k in ("stigX", "stigY"))
            ratio = {"02.png": "15.53", "06.png": "2,252.05"}[source.name]
            draw.rectangle((62, 0, 511, 84), fill=0)
            draw.text((76, 3), f"Stigmator ({xy})", font=font, fill=255)
            draw.text((76, 42), f"Power / noise  {ratio}", font=font, fill=255)
    return image


def strip(name, panels):
    result = Image.new("L", (524 * len(panels) - 12, panels[0].height), 255)
    for i, image in enumerate(panels):
        result.paste(image, (524 * i, 0))
    result.save(folder / name)


observations = json.loads((frames / "observations.json").read_text())

strip(
    "wires.png",
    [
        panel(frames / "02.png", "a", 5, 2000, 384),
        panel(frames / "06.png", "b", 5, 2000, 384),
        panel(frames / "10.png", "c", 2, 6400, 384),
    ],
)
strip(
    "wire_check.png",
    [
        panel(frames / "10.png", "a", 2, 6400, 236),
        panel(folder.parent / "comparison/rejected.png", "b", 2, 5000, 236),
    ],
)
