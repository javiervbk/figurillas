"""E5: draws the reference pairs and lists the neighbor pairs -> work/e5/{reference,neighbor}.csv

Reference pairs (10,000 per set), of corpus crops with different inventory numbers:
  random                   both crops are uniform
  similarity_conditioned   the second crop is uniform among those whose global cosine with the
                           first lies between 0.60 and 0.75
Within a set, no crop is the first one of two pairs. Neighbor pairs: each corpus crop with its
eight nearest neighbors of another inventory number whose global cosine is at least 0.70.

The column `pair` numbers the pairs and is the seed of their RANSAC in e5_evaluate.py.
"""
import numpy as np
import pandas as pd

from figurines.config import WORK
from figurines.inventory import piece

PAIRS, SEED, NEIGHBORS, MIN_COSINE, BAND = 10_000, 20261230, 8, 0.70, (0.60, 0.75)
FIRST_NUMBER = {"random": 0, "similarity_conditioned": 10_000_000, "neighbor": 20_000_000}


def main():
    crop = pd.read_csv(WORK / "corpus/boxes.csv").crop.values
    x = np.load(WORK / "corpus/descriptors.npy").astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    inventory, n, rng = pd.factorize(pd.Series(crop).map(piece))[0], len(crop), np.random.default_rng(SEED)
    (WORK / "e5").mkdir(parents=True, exist_ok=True)

    rows, target, order = {"random": [], "similarity_conditioned": []}, min(PAIRS, n // 2), rng.permutation(n)

    def add(name, a, b, cosine):
        rows[name].append((name, FIRST_NUMBER[name] + len(rows[name]), crop[a], crop[b], round(float(cosine[b]), 4)))

    for start in range(0, n, 1024):
        if min(map(len, rows.values())) >= target:
            break
        for a, cosine in zip(order[start:start + 1024], x[order[start:start + 1024]] @ x.T):
            other = inventory != inventory[a]
            if len(rows["random"]) < target:
                b = int(rng.integers(n))
                while not other[b]:
                    b = int(rng.integers(n))
                add("random", a, b, cosine)
            band = np.flatnonzero((cosine >= BAND[0]) & (cosine <= BAND[1]) & other)
            if len(rows["similarity_conditioned"]) < target and len(band):
                add("similarity_conditioned", a, int(rng.choice(band)), cosine)
    pd.DataFrame(sum(rows.values(), []), columns=["set", "pair", "crop_a", "crop_b", "cosine"]).to_csv(WORK / "e5/reference.csv", index=False)

    pairs = {}
    for start in range(0, n, 2048):
        s = x[start:start + 2048] @ x.T
        for q, row in enumerate(s, start):
            row[inventory == inventory[q]] = -1
            for j in np.argpartition(-row, min(NEIGHBORS, n - 1))[:NEIGHBORS]:
                if row[j] >= MIN_COSINE:
                    pairs[(min(q, j), max(q, j))] = float(row[j])
    pd.DataFrame([(FIRST_NUMBER["neighbor"] + i, crop[a], crop[b], round(c, 4)) for i, ((a, b), c) in enumerate(sorted(pairs.items()))],
                 columns=["pair", "crop_a", "crop_b", "cosine"]).to_csv(WORK / "e5/neighbor.csv", index=False)
    print(f"{sum(map(len, rows.values()))} reference pairs, {len(pairs)} neighbor pairs")


if __name__ == "__main__":
    main()
