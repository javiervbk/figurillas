"""Fig. 4: the three segmenters on five crops of the benchmark -> work/figures/fig4_masks.pdf

    python figures/fig4_masks.py [--skip crop ...]

Among the crops whose shorter side is at least 150 px: the two whose mean IoU is the closest to
the median of the sample, from photographs with a scale bar, and the three with the largest
disagreement (smallest IoU of a pair of masks). The scale bar is checked by eye: --skip leaves
out the crops whose photograph has none. Needs the benchmark crops, the photographs and the
output of e3_segment.py and e2_mask_agreement.py.
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from figurines.config import BENCHMARK, MEASURED, PHOTOGRAPHS, WORK
from figurines.images import open_upright

SEGMENTERS, TITLES = ("u2netp", "isnet", "birefnet"), ("photograph", "crop", "U$^2$-Netp", "IS-Net", "BiRefNet")
WIDTH, LEFT, HEADER, CAPTION, GAP = 3.49, 0.13, 0.14, 0.105, 0.07


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip", nargs="*", default=[])
    skip = parser.parse_args().skip
    masks = pd.read_csv(MEASURED / "e2_mask_agreement.csv")
    pairs = masks[["iou_u2netp_isnet", "iou_u2netp_birefnet", "iou_isnet_birefnet"]]
    masks["iou"], masks["lowest"] = pairs.mean(axis=1), pairs.min(axis=1)
    large = masks[masks.shorter_side >= 150]
    typical = large[~large.crop.isin(skip)].assign(distance=(large.iou - masks.iou.median()).abs()).sort_values(["distance", "crop"]).head(2)
    rows = pd.concat([typical, large.sort_values("lowest", kind="stable").head(3)])
    labels = pd.read_csv(BENCHMARK / "labels.csv").set_index("crop")

    cell = (WIDTH - LEFT) / 5
    tall, height = cell * 1.02, HEADER + 5 * (cell * 1.02 + CAPTION) + GAP
    fig = plt.figure(figsize=(WIDTH, height), dpi=600)
    small = dict(fontsize=4.6, ha="center", va="top", color="#444444")
    for r, row in enumerate(rows.itertuples()):
        y, box = height - HEADER - (r + 1) * tall - r * CAPTION - (GAP if r >= 2 else 0), labels.loc[row.crop]
        images = [open_upright(PHOTOGRAPHS / box.photograph), Image.open(BENCHMARK / "crops" / f"{row.crop}.jpg")]
        images += [Image.open(WORK / "benchmark" / s / f"{row.crop}.png") for s in SEGMENTERS]
        for c, image in enumerate(images):
            ax, center = fig.add_axes([(LEFT + c * cell + 0.012) / WIDTH, y / height, (cell - 0.024) / WIDTH, tall / height]), (LEFT + (c + 0.5) * cell) / WIDTH
            ax.imshow(image.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_edgecolor("#999999")
            if c == 0:
                ax.add_patch(Rectangle((box.x1, box.y1), box.x2 - box.x1, box.y2 - box.y1, fill=False, ec="#1b7837", lw=0.9))
            if c == 1:
                fig.text(center, (y - 0.022) / height, f"IoU {row.iou:.2f}", **small)
            if c > 1:
                fig.text(center, (y - 0.022) / height, f"fg {getattr(row, f'fg_{SEGMENTERS[c - 2]}'):.2f}", **small)
            if r == 0:
                fig.text(center, 1 - 0.035 / height, TITLES[c], fontsize=5.6, ha="center", va="top")
    middle = lambda first, last, extra: 1 - (HEADER + (first + last) / 2 * (tall + CAPTION) + extra - 0.05) / height
    for first, last, extra, text, color in ((0, 2, 0, "typical agreement", "#1b7837"), (2, 5, GAP, "largest disagreement", "#b2182b")):
        fig.text(0.045 / WIDTH, middle(first, last, extra), text, rotation=90, fontsize=5.4, ha="center", va="center", color=color, fontweight="bold")
    line = 1 - (HEADER + 2 * (tall + CAPTION) + GAP * 0.35) / height
    fig.add_artist(plt.Line2D([0, 1], [line, line], color="#9a9a9a", lw=0.5, ls=(0, (3, 2))))
    (WORK / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(WORK / "figures/fig4_masks.pdf", bbox_inches="tight", pad_inches=0.01)
    print(rows[["crop", "iou", "lowest"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
