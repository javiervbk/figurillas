"""Section V-E (E5): fraction of spatially consistent correspondences.

f = inliers / mutual correspondences, and f = 0 when there are fewer than 4 correspondences.
Percentiles of the two reference sets are given with a 95 % interval delimited by order
statistics (binomial distribution of the rank, no assumption on f); the interval of the share
of neighbor pairs above a percentile is the one obtained when the threshold moves between
those limits. The neighbor pairs need at least 30 mutual correspondences.
"""
import numpy as np
from scipy.stats import binom

from common import read, save_json

MIN_MUTUAL = 30


def percentile(values, q):
    """Sample percentile, its interval and the ranks of the two order statistics."""
    x, n = np.sort(values), len(values)
    low = max(int(binom.ppf(0.025, n, q)), 1)
    high = min(int(binom.ppf(0.975, n, q)) + 1, n)
    return float(np.quantile(x, q)), float(x[low - 1]), float(x[high - 1]), low, high


def fraction(pairs):
    return np.where(pairs.mutual < 4, 0.0, pairs.inliers / pairs.mutual.clip(lower=1))


def main():
    reference, neighbors = read("e5_reference_pairs.csv.gz"), read("e5_neighbor_pairs.csv.gz")
    reference["f"], neighbors["f"] = fraction(reference), fraction(neighbors)
    total, neighbors = len(neighbors), neighbors[neighbors.mutual >= MIN_MUTUAL]
    above = lambda t: 100 * float((neighbors.f > t).mean())
    out = dict(neighbor_pairs_found=total, neighbor_pairs=len(neighbors), median_f_neighbors=round(float(neighbors.f.median()), 3),
               neighbors_with_cosine_above_075_pct=round(100 * float((neighbors.cosine > 0.75).mean()), 1))
    for name, part in reference.groupby("set"):
        row = dict(pairs=len(part), median=round(float(part.f.median()), 3), fewer_than_4_correspondences=int((part.mutual < 4).sum()))
        for q in (0.95, 0.99):
            value, low, high, first, last = percentile(part.f.values, q)
            enough = part.f[part.mutual >= MIN_MUTUAL].values
            row[f"p{100 * q:.0f}"] = dict(value=round(value, 3), interval=[round(low, 3), round(high, 3)], order_statistics=[first, last],
                                          neighbors_above_pct=round(above(value), 1),
                                          neighbors_above_interval=[round(above(high), 1), round(above(low), 1)],
                                          without_pairs_below_4=round(float(np.quantile(part.f[part.mutual >= 4], q)), 3),
                                          with_at_least_30=round(float(np.quantile(enough, q)), 3))
        out[name] = row

    conditioned = reference[reference.set == "similarity_conditioned"]
    p95 = percentile(conditioned.f.values, 0.95)
    out["neighbors_by_cosine"] = []
    for a, b in zip((0.70, 0.75, 0.80, 0.85, 0.90), (0.75, 0.80, 0.85, 0.90, 1.01)):
        part = neighbors[(neighbors.cosine >= a) & (neighbors.cosine < b)]
        share = lambda t: round(100 * float((part.f > t).mean()), 1)
        out["neighbors_by_cosine"].append(dict(cosine=[a, min(b, 1.0)], pairs=len(part), median_f=round(float(part.f.median()), 3),
                                               above_p95_pct=share(p95[0]), above_p95_interval=[share(p95[2]), share(p95[1])]))

    # Why no p-value is attached to f: a binomial test with the pooled inlier rate of the
    # conditioned set, applied to that same set, rejects far more often than its nominal level.
    p0 = conditioned.inliers.sum() / conditioned.mutual.sum()
    p = np.where(conditioned.mutual > 0, binom.sf(conditioned.inliers - 1, conditioned.mutual.clip(lower=1), p0), 1.0)
    out["binomial_test_on_the_reference_set"] = dict(pooled_rate=round(float(p0), 4), below_005_pct=round(100 * float((p < 0.05).mean()), 1),
                                                     below_001_pct=round(100 * float((p < 0.01).mean()), 1))
    save_json(out, "section5e")
    for k, v in out.items():
        print(k, "->", v)


if __name__ == "__main__":
    main()
