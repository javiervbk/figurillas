"""E3: segments the 500 crops of the benchmark with the three segmenters, all on the native
crop and composited over the same gray -> work/benchmark/<segmenter>/<crop>{,_alpha}.png

Resumable. Each process segments at most --batch crops and is replaced by a new one, because
onnxruntime keeps memory between calls.
"""
import argparse
import subprocess
import sys

import pandas as pd
from PIL import Image

from figurines.config import BENCHMARK, GRAY, WORK
from figurines.segmentation import Segmenter

SEGMENTERS = {"u2netp": "u2netp", "isnet": "isnet-general-use", "birefnet": "birefnet-general"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=int, default=120)
    parser.add_argument("--child", choices=SEGMENTERS, help=argparse.SUPPRESS)
    a = parser.parse_args()
    if not a.child:
        for name in SEGMENTERS:
            while (code := subprocess.run([sys.executable, __file__, "--child", name, "--batch", str(a.batch)]).returncode) == 10:
                pass
            if code:
                sys.exit(code)
        return
    folder = WORK / "benchmark" / a.child
    folder.mkdir(parents=True, exist_ok=True)
    left = [c for c in pd.read_csv(BENCHMARK / "labels.csv").crop if not (folder / f"{c}.png").exists()]
    if not left:
        return
    segmenter = Segmenter(SEGMENTERS[a.child])
    for crop in left[:a.batch]:
        image = Image.open(BENCHMARK / "crops" / f"{crop}.jpg").convert("RGB")
        alpha = segmenter.matte(image).split()[-1]
        out = Image.new("RGB", image.size, GRAY)
        out.paste(image, mask=alpha)
        alpha.save(folder / f"{crop}_alpha.png")
        out.save(folder / f"{crop}.png")                                    # written last: marks the crop as done
    print(f"{a.child}: {max(len(left) - a.batch, 0)} crops left", flush=True)
    sys.exit(10 if len(left) > a.batch else 0)


if __name__ == "__main__":
    main()
