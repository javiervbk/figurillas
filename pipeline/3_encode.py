"""Module 3: global descriptors of the crops of one subset -> work/<subset>/descriptors.npy

    python pipeline/3_encode.py corpus
    python pipeline/3_encode.py query
"""
import sys

import numpy as np
import pandas as pd
from PIL import Image

from figurines.config import WORK
from figurines.encoder import Encoder

BATCH = 8


def main():
    folder = WORK / sys.argv[1]
    crops = pd.read_csv(folder / "boxes.csv").crop
    encoder, rows = Encoder(), []
    for start in range(0, len(crops), BATCH):
        rows.append(encoder.descriptors([Image.open(folder / "crops" / f"{c}.png") for c in crops[start:start + BATCH]]))
        if start // BATCH % 100 == 0:
            print(f"{start}/{len(crops)}", flush=True)
    np.save(folder / "descriptors.npy", np.vstack(rows))
    print(f"{folder / 'descriptors.npy'}: {len(crops)} descriptors")


if __name__ == "__main__":
    main()
