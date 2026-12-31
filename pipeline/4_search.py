"""Modules 4 and 5: the 50 nearest corpus crops of every query -> work/neighbors.csv"""
import numpy as np
import pandas as pd

from figurines.config import DEPTH, WORK
from figurines.search import top_k


def main():
    corpus, query = (pd.read_csv(WORK / s / "boxes.csv") for s in ("corpus", "query"))
    k = min(DEPTH, len(corpus))
    index, score = top_k(np.load(WORK / "corpus/descriptors.npy"), np.load(WORK / "query/descriptors.npy"), k)
    table = pd.DataFrame(corpus.crop.values[index], columns=[f"n{j}" for j in range(1, k + 1)])
    table.insert(0, "query", query.crop)
    for j in range(k):
        table[f"s{j + 1}"] = score[:, j].round(4)
    table.to_csv(WORK / "neighbors.csv", index=False)
    print(f"{WORK / 'neighbors.csv'}: {len(table)} queries against {len(corpus)} corpus crops")


if __name__ == "__main__":
    main()
