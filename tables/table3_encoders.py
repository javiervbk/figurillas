"""Table III and the contrasts of Section V-C (E3), recomputed from the neighbor lists.

P@k is the mean over the queries of the fraction of the k nearest neighbors that share the
category of the query. Intervals: percentile bootstrap over inventory numbers, 10,000
repetitions. Contrasts: paired bootstrap over inventory numbers, B = 100,000 repetitions,
two-sided p = 2(b + 1)/(B + 1), where b counts the repetitions in the smaller tail, and Holm
adjustment within each family (encoder: DINOv2 against each alternative; segmentation: each
segmenter against the unsegmented crop).

Three sets of queries: the 460 figurine crops (Table III), the 500 crops with the 40
detections that are not figurines, and the 433 crops of the index that correspond to the
labeled figurines.
"""
import numpy as np
import pandas as pd

from common import ENCODERS, INPUTS, read, save_json, save_latex, save_table

KS = (1, 5, 10)
B_INTERVAL, B_CONTRAST, BLOCK, SEED = 10_000, 100_000, 5_000, 2026


def precision_per_query(lists, category):
    """{(encoder, input): {k: P@k of each query}}, with the queries in a fixed order."""
    out = {}
    for key, part in lists.groupby(["encoder", "input"]):
        part = part.sort_values("query")
        same = np.stack([part[f"n{j}"].map(category).values == part["query"].map(category).values
                         for j in range(1, 11)], axis=1)
        out[key] = {k: same[:, :k].mean(axis=1) for k in KS}
    return out


def interval(values, group, rng):
    """95 % percentile bootstrap interval of a mean, resampling groups."""
    total, count = np.bincount(group, values), np.bincount(group)
    draw = rng.integers(0, len(count), size=(B_INTERVAL, len(count)))
    return np.percentile(total[draw].sum(axis=1) / count[draw].sum(axis=1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def contrasts(precision, group, inputs):
    count = np.bincount(group).astype(np.float32)
    others = [e for e in ENCODERS if e != "dinov2_vitb14"]
    pairs = [("encoder", ("dinov2_vitb14", i), (e, i)) for i in inputs for e in others]
    pairs += [("segmentation", (e, i), (e, "unsegmented")) for e in ENCODERS for i in inputs if i != "unsegmented"]
    rows = []
    for k in (1, 10):
        difference = np.stack([np.bincount(group, precision[a][k] - precision[b][k]) for _, a, b in pairs], axis=1)
        rng = np.random.default_rng(SEED)
        below, above, draws = np.zeros(len(pairs)), np.zeros(len(pairs)), []
        for _ in range(B_CONTRAST // BLOCK):
            weights = rng.multinomial(len(count), np.full(len(count), 1 / len(count)), size=BLOCK).astype(np.float32)
            d = (weights @ difference.astype(np.float32)) / (weights @ count)[:, None]
            below += (d <= 1e-7).sum(axis=0)
            above += (d >= -1e-7).sum(axis=0)
            draws.append(d)
        low, high = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
        p = np.minimum(1, 2 * (np.minimum(below, above) + 1) / (B_CONTRAST + 1))
        for family in ("encoder", "segmentation"):
            index = [i for i, pair in enumerate(pairs) if pair[0] == family]
            for i, p_holm in zip(index, holm(p[index])):
                _, a, b = pairs[i]
                rows.append(dict(family=family, k=k, a="/".join(a), b="/".join(b),
                                 difference=precision[a][k].mean() - precision[b][k].mean(),
                                 low=low[i], high=high[i], p=p[i], p_holm=p_holm))
    return pd.DataFrame(rows)


def analyze(name, lists, labels, with_contrasts=True):
    category = labels.set_index("crop").category
    piece = labels.set_index("crop").piece
    queries = np.sort(lists["query"].unique())
    group = np.unique(piece[queries], return_inverse=True)[1]
    inputs = [i for i in INPUTS if i in set(lists.input)]
    precision = precision_per_query(lists, category)
    n = category[queries].value_counts()
    chance = float((n * (n - 1)).sum() / (len(queries) * (len(queries) - 1)))

    rng, rows = np.random.default_rng(SEED), []
    for encoder in ENCODERS:
        for i in inputs:
            low, high = interval(precision[encoder, i][1], group, rng)
            rows.append(dict(encoder=encoder, input=i, p1=precision[encoder, i][1].mean(), p1_low=low, p1_high=high,
                             p5=precision[encoder, i][5].mean(), p10=precision[encoder, i][10].mean()))
    table = pd.DataFrame(rows)
    save_table(table.round(4), f"e3_{name}_precision")
    print(f"\n== {name}: {len(queries)} queries, {group.max() + 1} inventory numbers, chance {chance:.3f}")
    print(table.round(3).to_string(index=False))
    if not with_contrasts:
        return table, precision, queries, category
    tests = contrasts(precision, group, inputs)
    save_table(tests.round(6), f"e3_{name}_contrasts")
    for (family, k), part in tests.groupby(["family", "k"]):
        hits = part[part.p_holm < 0.05]
        print(f"[{family}, P@{k}] differences {part.difference.min():+.3f} to {part.difference.max():+.3f}; "
              f"significant {len(hits)}/{len(part)}; adjusted p {part.p_holm.min():.2g} to {part.p_holm.max():.2g}"
              + (f"; largest significant adjusted p {hits.p_holm.max():.2g}, smallest significant difference "
                 f"{hits.difference.abs().min():.3f}" if len(hits) else ""))
    return table, precision, queries, category


def latex(table):
    rows = []
    for encoder, name in ENCODERS.items():
        part = table[table.encoder == encoder]
        best = part[["p1", "p5", "p10"]].max()
        for j, r in enumerate(part.itertuples()):
            bold = lambda c: (r"\textbf{%.3f}" if getattr(r, c) == best[c] else "%.3f") % getattr(r, c)
            rows.append(f"{name if j == 0 else ''} & {INPUTS[r.input]} & {bold('p1')} [{r.p1_low:.3f}, {r.p1_high:.3f}] "
                        f"& {bold('p5')} & {bold('p10')} " + r"\\")
        rows.append(r"\midrule")
    return rows[:-1]


def main():
    labels, lists = read("e3_labels.csv"), read("e3_neighbors.csv.gz")
    part = lambda s: lists[lists.set == s]
    table, precision, queries, category = analyze("figurines_460", part("figurines_460"), labels)
    save_latex(latex(table), "table3")
    print(f"resolution of the bootstrap: {2 / (B_CONTRAST + 1):.1e}, or {24 / (B_CONTRAST + 1):.1e} after the adjustment")

    # Precision by category for the configuration of the integrated system.
    p1 = pd.Series(precision["dinov2_vitb14", "u2netp"][1]).groupby(category[queries].values).agg(["size", "mean"])
    save_table(p1.round(4).reset_index(names="category"), "e3_by_category")
    print("\nDINOv2 with U2-Netp, P@1 by category\n", p1.round(3).to_string())
    first = part("figurines_460").query("encoder == 'dinov2_vitb14' and input == 'u2netp'")
    fragment = first[first["query"].map(category) == "anthropomorphic_fragment"].n1.map(category)
    share = float((fragment == "anthropomorphic_complete").mean())
    print(f"fragments whose first neighbor is a complete figurine: {100 * share:.1f} %")

    analyze("all_500", part("all_500"), labels, with_contrasts=False)
    analyze("index_433", part("index_433"), labels)
    figurines, other = labels[labels.category != "other"], labels[labels.category == "other"]
    matched = figurines[figurines.index_iou >= 0.5]
    summary = dict(figurines=len(figurines), with_counterpart=len(matched), median_iou=round(float(matched.index_iou.median()), 3),
                   other=len(other), other_with_counterpart=int((other.index_iou >= 0.5).sum()),
                   fragments_to_complete_pct=round(100 * share, 1))
    save_json(summary, "e3_summary")
    print(summary)


if __name__ == "__main__":
    main()
