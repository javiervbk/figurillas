"""E3: counterpart of each benchmark crop among the crops of the index -> e3_labels.csv

The benchmark crops come from the detections of an earlier detector on the same photographs.
The counterpart is the crop of the index, of the same photograph, whose box has the largest
IoU with that of the benchmark crop; it is accepted if the IoU is at least 0.5. The boxes of
labels.csv must refer to the upright photograph, like those of the index.
"""
import pandas as pd

from figurines.config import BENCHMARK, WORK, save
from figurines.inventory import piece


def main():
    labels = pd.read_csv(BENCHMARK / "labels.csv")
    index = pd.concat([pd.read_csv(WORK / s / "boxes.csv").assign(subset=s) for s in ("corpus", "query")])
    pairs = labels.merge(index, on="photograph", how="left", suffixes=("", "_index"))
    w = pairs[["x2", "x2_index"]].min(axis=1) - pairs[["x1", "x1_index"]].max(axis=1)
    h = pairs[["y2", "y2_index"]].min(axis=1) - pairs[["y1", "y1_index"]].max(axis=1)
    shared = w.clip(lower=0) * h.clip(lower=0)
    area = lambda s: (pairs["x2" + s] - pairs["x1" + s]) * (pairs["y2" + s] - pairs["y1" + s])
    pairs["index_iou"] = (shared / (area("") + area("_index") - shared)).fillna(0).round(3)
    best = pairs.sort_values("index_iou", ascending=False, kind="stable").drop_duplicates("crop").set_index("crop").loc[labels.crop].reset_index()
    best["piece"] = best.crop.map(piece)
    save(best[["crop", "piece", "category", "index_iou"]], "e3_labels.csv")
    accepted = best[(best.index_iou >= 0.5) & (best.category != "other")]
    accepted[["crop", "piece", "photograph", "category", "subset", "crop_index", "x1_index", "y1_index", "x2_index", "y2_index"]].to_csv(
        WORK / "benchmark" / "counterparts.csv", index=False)
    print(f"{len(accepted)} of {(labels.category != 'other').sum()} figurines have a counterpart in the index")


if __name__ == "__main__":
    main()
