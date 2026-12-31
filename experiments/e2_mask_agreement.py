"""E2: agreement between the masks of the three segmenters on the 460 figurine crops
-> e2_mask_agreement.csv. Needs the output of e3_segment.py.

The alpha channel is binarized with a threshold of 128. Fig. 4 shows, among the crops whose shorter side is at
least 150 px, the two typical cases closest to the median of the mean IoU (from photographs
with a scale bar, checked by eye) and the three with the largest disagreement.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from PIL import Image

from figurines.config import BENCHMARK, WORK, save

SEGMENTERS, THRESHOLD = ("u2netp", "isnet", "birefnet"), 128


def main():
    labels, rows = pd.read_csv(BENCHMARK / "labels.csv"), []
    for crop in labels.crop[labels.category != "other"]:
        mask = {s: np.asarray(Image.open(WORK / "benchmark" / s / f"{crop}_alpha.png")) > THRESHOLD for s in SEGMENTERS}
        row = dict(crop=crop, shorter_side=min(mask["u2netp"].shape))
        for a, b in combinations(SEGMENTERS, 2):
            union = (mask[a] | mask[b]).sum()
            row[f"iou_{a}_{b}"] = round(float((mask[a] & mask[b]).sum() / union), 3) if union else 1.0
        rows.append(row | {f"fg_{s}": round(float(mask[s].mean()), 3) for s in SEGMENTERS})
    save(pd.DataFrame(rows), "e2_mask_agreement.csv")


if __name__ == "__main__":
    main()
