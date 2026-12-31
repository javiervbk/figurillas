"""Module 2: figure-ground segmentation over a neutral gray background."""
from PIL import Image

from .config import GRAY, SEGMENTER


class Segmenter:
    """Any model of rembg. onnxruntime keeps memory between calls (about 45 MB per crop with
    U2-Netp), so long runs are split into short processes; see pipeline/2_extract.py."""

    def __init__(self, name=SEGMENTER):
        from rembg import new_session
        self.session = new_session(name)

    def matte(self, crop):
        """RGBA image whose alpha channel is the estimated foreground."""
        from rembg import remove
        return remove(crop, session=self.session)

    def __call__(self, crop):
        rgba = self.matte(crop)
        out = Image.new("RGB", rgba.size, GRAY)
        out.paste(rgba, mask=rgba.split()[-1])
        return out
