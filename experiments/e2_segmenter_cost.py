"""E2: size and mean latency per image of the segmenters on the desktop CPU
-> e2_segmenter_cost.csv

Each model runs through rembg on eight photographs drawn at random, after one warm-up run.
"""
import random
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from rembg import new_session, remove

from figurines.config import PHOTOGRAPHS, save

SEGMENTERS = {"BiRefNet": "birefnet-general", "U2-Net": "u2net", "IS-Net": "isnet-general-use",
              "BiRefNet-lite": "birefnet-general-lite", "U2-Netp": "u2netp"}
PHOTOGRAPHS_TIMED = 8


def main():
    photographs = [p for p in PHOTOGRAPHS.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    random.seed(42)
    random.shuffle(photographs)
    images, rows = [Image.open(p).convert("RGB") for p in photographs[:PHOTOGRAPHS_TIMED]], []
    for name, key in SEGMENTERS.items():
        start = time.perf_counter()
        session = new_session(key)
        load = time.perf_counter() - start
        remove(images[0], session=session, only_mask=True)
        start = time.perf_counter()
        for image in images:
            remove(image, session=session, only_mask=True)
        latency = 1000 * (time.perf_counter() - start) / len(images)
        size = (Path.home() / ".u2net" / f"{key}.onnx").stat().st_size / 1e6
        rows.append(dict(segmenter=name, rembg_id=key, size_mb=round(size, 1), load_s=round(load, 1), cpu_ms_per_image=round(latency, 1)))
    save(pd.DataFrame(rows), "e2_segmenter_cost.csv")


if __name__ == "__main__":
    main()
