"""E3: descriptors and neighbor lists of the benchmark -> e3_neighbors.csv.gz,
e3_similarity_spread.csv. Needs the output of e3_segment.py and e3_counterparts.py.

Three sets: the 460 figurine crops with the four inputs, all 500 crops with the four inputs,
and the counterparts of the figurines in the index, unsegmented and with U2-Netp. In every
list, the crops with the inventory number of the query are excluded.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image

from figurines.config import BENCHMARK, PHOTOGRAPHS, WORK, save
from figurines.encoder import CHECKPOINTS, Encoder
from figurines.images import open_upright
from figurines.inventory import piece

INPUTS, NEIGHBORS, BATCH = ("unsegmented", "u2netp", "isnet", "birefnet"), 10, 8


def benchmark_image(crop, kind):
    return Image.open(BENCHMARK / "crops" / f"{crop}.jpg" if kind == "unsegmented" else WORK / "benchmark" / kind / f"{crop}.png")


def index_image(row, kind):
    if kind == "unsegmented":
        return open_upright(PHOTOGRAPHS / row.photograph).crop((row.x1_index, row.y1_index, row.x2_index, row.y2_index))
    return Image.open(WORK / row.subset / "crops" / f"{row.crop_index}.png")


@lru_cache(maxsize=1)
def load_encoder(name):
    return Encoder(name)


def encode(name, encoder, images):
    """Descriptors of a list of functions that return an image; kept in work/benchmark/embeddings/."""
    file = WORK / "benchmark" / "embeddings" / f"{name}_{encoder}.npy"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        batches = (images[i:i + BATCH] for i in range(0, len(images), BATCH))
        np.save(file, np.vstack([load_encoder(encoder).descriptors([image() for image in batch]) for batch in batches]))
    return np.load(file)


def neighbor_lists(x, crops, pieces, **columns):
    s = x @ x.T
    s[pieces[:, None] == pieces[None, :]] = -np.inf
    order = np.argsort(-s, axis=1)[:, :NEIGHBORS]
    return pd.DataFrame(crops[order], columns=[f"n{j}" for j in range(1, NEIGHBORS + 1)]).assign(query=crops, **columns)


def spread(x, category):
    """Cosines between two crops, and margin between same-category and different-category pairs
    relative to the standard deviation of all pairwise cosines."""
    pair = np.triu_indices(len(x), 1)
    cosine, same = (x @ x.T)[pair], (category[:, None] == category[None, :])[pair]
    return dict(mean_cosine=cosine.mean(), sd_cosine=cosine.std(), mean_same_category=cosine[same].mean(),
                mean_different_category=cosine[~same].mean(), standardized_margin=(cosine[same].mean() - cosine[~same].mean()) / cosine.std())


def main():
    labels = pd.read_csv(BENCHMARK / "labels.csv")
    index = pd.read_csv(WORK / "benchmark" / "counterparts.csv")
    crops, pieces, category = labels.crop.values, labels.crop.map(piece).values, labels.category.values
    figurine, lists, geometry = category != "other", [], []
    for name in CHECKPOINTS:
        for kind in INPUTS:
            x = encode(kind, name, [lambda c=c: benchmark_image(c, kind) for c in crops])
            lists.append(neighbor_lists(x[figurine], crops[figurine], pieces[figurine], set="figurines_460", encoder=name, input=kind))
            lists.append(neighbor_lists(x, crops, pieces, set="all_500", encoder=name, input=kind))
            geometry.append(dict(encoder=name, input=kind, **spread(x[figurine], category[figurine])))
        for kind in ("unsegmented", "u2netp"):
            x = encode(f"index_{kind}", name, [lambda r=r: index_image(r, kind) for r in index.itertuples()])
            lists.append(neighbor_lists(x, index.crop.values, index.piece.astype(str).values, set="index_433", encoder=name, input=kind))
        print(name, "done", flush=True)
    columns = ["set", "encoder", "input", "query"] + [f"n{j}" for j in range(1, NEIGHBORS + 1)]
    save(pd.concat(lists)[columns].sort_values(columns[:4]), "e3_neighbors.csv.gz")
    save(pd.DataFrame(geometry).round(4), "e3_similarity_spread.csv")


if __name__ == "__main__":
    main()
