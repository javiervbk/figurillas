"""Decoding of the photographs with their orientation normalized.

Image libraries interpret the rotation tag of a JPEG file in different ways: OpenCV applies
it, Pillow does not. Every photograph is therefore decoded once, here, and the same array is
given to the detector and to the cropping, so that both share the reference system. The tag
itself is wrong in most of the files of the collection that have one, and other files are
stored sideways without a tag; orientation.csv holds the turns that each of them still needs.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import ORIENTATION


@lru_cache(maxsize=1)
def manual_turns():
    """Quarter turns (counterclockwise) still needed after applying the rotation tag."""
    if not ORIENTATION.exists():
        return {}
    with open(ORIENTATION, newline="", encoding="utf-8") as f:
        return {r["photograph"]: int(r["quarter_turns"]) for r in csv.DictReader(f)}


def open_upright(path):
    """RGB image in its upright position, without metadata."""
    path = Path(path)
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    turns = manual_turns().get(path.name, 0) % 4
    if turns:
        image = image.rotate(90 * turns, expand=True)
    return Image.fromarray(np.asarray(image))
