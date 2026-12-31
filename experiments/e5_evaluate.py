"""E5: mutual correspondences and consistent correspondences of every pair
-> e5_reference_pairs.csv.gz, e5_neighbor_pairs.csv.gz

    python experiments/e5_evaluate.py reference
    python experiments/e5_evaluate.py neighbor

Resumable. RANSAC uses a generator seeded with the number of the pair, so that the result does
not depend on the order. A change of seed modifies the fraction of a pair slightly.
"""
import argparse
from collections import OrderedDict

import numpy as np
import pandas as pd
from PIL import Image

from figurines.config import WORK, save
from figurines.encoder import Encoder
from figurines.spatial import fit_similarity, mutual_correspondences, quantize

SEED, BATCH, IN_MEMORY = 20261230, 16, 300


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", choices=["reference", "neighbor"])
    kind = parser.parse_args().pairs
    pairs, part = pd.read_csv(WORK / f"e5/{kind}.csv"), WORK / f"e5/{kind}_evaluated.csv"
    done = len(pd.read_csv(part)) if part.exists() else 0
    encoder, memory = Encoder(), OrderedDict()

    def load(crops):
        missing = [c for c in dict.fromkeys(crops) if c not in memory]
        for i in range(0, len(missing), 8):
            images = [Image.open(WORK / "corpus/crops" / f"{c}.png") for c in missing[i:i + 8]]
            for c, (p, selected) in zip(missing[i:i + 8], encoder.patches(images)):
                memory[c] = (np.where(selected[:, None], quantize(p), 0), selected)
        for c in crops:
            memory.move_to_end(c)

    for start in range(done, len(pairs), BATCH):
        rows, batch = [], pairs.iloc[start:start + BATCH]
        load([*batch.crop_a, *batch.crop_b])
        for r in batch.itertuples():
            a, b = memory[r.crop_a], memory[r.crop_b]
            grid = int(round(len(a[0]) ** 0.5))
            inliers, mutual, *_ = fit_similarity(*mutual_correspondences(a, b, grid), np.random.default_rng([SEED, r.pair]), grid)
            rows.append((mutual, inliers))
        pd.DataFrame(rows, columns=["mutual", "inliers"]).to_csv(part, mode="a", header=not part.exists(), index=False)
        while len(memory) > IN_MEMORY:
            memory.popitem(last=False)
        if start // BATCH % 50 == 0:
            print(f"{start + len(batch)}/{len(pairs)}", flush=True)
    save(pd.concat([pairs.drop(columns="pair"), pd.read_csv(part)], axis=1), f"e5_{kind}_pairs.csv.gz")


if __name__ == "__main__":
    main()
