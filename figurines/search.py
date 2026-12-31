"""Modules 4 and 5: exact inner-product index and top-k search."""
import numpy as np


def top_k(corpus, queries, k):
    """Indices and cosine similarities of the k nearest corpus descriptors of each query.

    Same result as faiss.IndexFlatIP on unit-norm vectors; computed with a matrix product to
    avoid loading faiss and torch, which bring different OpenMP runtimes, in one process."""
    corpus = corpus / (np.linalg.norm(corpus, axis=1, keepdims=True) + 1e-8)
    queries = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8)
    index, score = np.empty((len(queries), k), int), np.empty((len(queries), k), np.float32)
    for start in range(0, len(queries), 512):
        s = queries[start:start + 512] @ corpus.T
        part = np.argpartition(-s, k, axis=1)[:, :k] if k < s.shape[1] else np.tile(np.arange(s.shape[1]), (len(s), 1))
        value = np.take_along_axis(s, part, axis=1)
        order = np.argsort(-value, axis=1, kind="stable")
        index[start:start + len(s)] = np.take_along_axis(part, order, axis=1)
        score[start:start + len(s)] = np.take_along_axis(value, order, axis=1)
    return index, score
