"""Queries the index with one photograph and explains the first result.

    python pipeline/query.py photograph.jpg --weights models/yolo26s__onnx_fp32_640.onnx [-k 10]

For each figurine detected, prints its k nearest corpus crops, and for the first of them the
number of mutual correspondences and the fraction f that fits a similarity transformation.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image

from figurines.config import WORK
from figurines.detection import Detector
from figurines.encoder import Encoder
from figurines.images import open_upright
from figurines.search import top_k
from figurines.segmentation import Segmenter
from figurines.spatial import fit_similarity, fraction, mutual_correspondences


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photograph")
    parser.add_argument("--weights", required=True)
    parser.add_argument("-k", type=int, default=10)
    a = parser.parse_args()
    corpus, descriptors = pd.read_csv(WORK / "corpus/boxes.csv"), np.load(WORK / "corpus/descriptors.npy")
    photograph, encoder = open_upright(a.photograph), Encoder()
    segmenter = Segmenter()
    for x1, y1, x2, y2, c in Detector(a.weights)(photograph):
        crop = segmenter(photograph.crop((x1, y1, x2, y2)))
        index, score = top_k(descriptors, encoder.descriptors([crop]), a.k)
        print(f"\nfigurine at ({x1}, {y1}, {x2}, {y2}), confidence {c:.2f}")
        for rank, (i, s) in enumerate(zip(index[0], score[0]), 1):
            print(f"  {rank:2d}  {corpus.crop[i]:28s} cosine {s:.3f}")
        first = Image.open(WORK / "corpus/crops" / f"{corpus.crop[index[0][0]]}.png")
        q, r = encoder.patches([crop, first])
        grid = int(round(len(q[0]) ** 0.5))
        inliers, n, _, scale, rotation = fit_similarity(*mutual_correspondences(q, r, grid), np.random.default_rng(42), grid)
        print(f"  first result: {n} mutual correspondences, f = {fraction(inliers, n):.2f}"
              + (f" (scale {scale:.2f}, rotation {rotation:+.0f} degrees)" if inliers else ""))


if __name__ == "__main__":
    main()
