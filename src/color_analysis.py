"""
Pixel-based color evidence for detected objects.

Classifies the pixels inside an object's bounding box into the same
11 color names used by the linguistic cues, and reports the share of
the object's pixels in each color. This replaces keyword matching on
Visual Genome region descriptions, which could pick up colors from
neighboring objects (e.g., a red pen lying on a white notebook).

Only the central part of the box is used, to reduce background pixels.
"""

import colorsys

import numpy as np
from PIL import Image


COLOR_NAMES = [
    "red", "orange", "yellow", "green", "blue", "purple",
    "pink", "brown", "black", "white", "gray"
]

# A color is reported as present when at least this share of the
# object's central pixels falls into it. Heuristic, not learned.
MIN_COLOR_SHARE = 0.15

# Fraction of the box (per side) kept around its center
CENTER_FRACTION = 0.6

# Pixels sampled per object
SAMPLE_PIXELS = 4096


def classify_pixel(r, g, b):
    """Maps one RGB pixel (0-255) to a color name."""
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    hue = h * 360

    # Achromatic colors first
    if v < 0.2:
        return "black"

    if s < 0.18:
        if v > 0.8:
            return "white"
        if v < 0.35:
            return "black"
        return "gray"

    # Brown: dark or desaturated orange/red
    if hue < 45 and (v < 0.6 or s < 0.45):
        return "brown"

    if hue < 15 or hue >= 345:
        return "red"
    if hue < 40:
        return "orange"
    if hue < 70:
        return "yellow"
    if hue < 165:
        return "green"
    if hue < 255:
        return "blue"
    if hue < 290:
        return "purple"
    return "pink"


def central_crop(image, box):
    """box: (x0, y0, x1, y1) in pixels."""
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    margin_x = width * (1 - CENTER_FRACTION) / 2
    margin_y = height * (1 - CENTER_FRACTION) / 2

    return image.crop((
        int(x0 + margin_x), int(y0 + margin_y),
        int(x1 - margin_x), int(y1 - margin_y)
    ))


def _sample(pixels):
    """Evenly subsamples an (N, 3) pixel array to about SAMPLE_PIXELS."""
    if len(pixels) > SAMPLE_PIXELS:
        step = len(pixels) / SAMPLE_PIXELS
        pixels = pixels[(np.arange(SAMPLE_PIXELS) * step).astype(int)]

    return pixels


def color_shares(image, box, mask=None):
    """
    Returns {color_name: share of pixels}, shares sum to 1.

    With a mask (boolean array, image-sized), only the object's own
    pixels are used. Without one, the central part of the box is used.
    """
    rgb = image.convert("RGB")

    if mask is not None and np.any(mask):
        pixels = np.asarray(rgb)[np.asarray(mask, dtype=bool)]
    else:
        crop = central_crop(rgb, box)

        if crop.width < 1 or crop.height < 1:
            return {}

        pixels = np.asarray(crop).reshape(-1, 3)

    pixels = _sample(pixels)

    if len(pixels) == 0:
        return {}

    counts = {name: 0 for name in COLOR_NAMES}

    for r, g, b in pixels:
        counts[classify_pixel(int(r), int(g), int(b))] += 1

    total = len(pixels)

    return {
        name: round(count / total, 4)
        for name, count in counts.items()
        if count > 0
    }


def dominant_colors(shares, min_share=MIN_COLOR_SHARE):
    """Color names whose share meets the threshold, largest first."""
    return [
        name for name, share in sorted(
            shares.items(), key=lambda item: item[1], reverse=True
        )
        if share >= min_share
    ]


if __name__ == "__main__":
    # Synthetic check: left half red, right half white
    image = Image.new("RGB", (200, 100), (255, 255, 255))
    image.paste((200, 30, 30), (0, 0, 100, 100))

    left = color_shares(image, (0, 0, 100, 100))
    whole = color_shares(image, (0, 0, 200, 100))

    print("left half:", left, dominant_colors(left))
    print("whole image:", whole, dominant_colors(whole))