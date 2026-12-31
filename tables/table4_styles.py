"""Table IV, the matrix of Fig. 5 and the figures of Section V-D (E4).

For each query of a style, its list of 50 neighbors is filtered (the crops of its own
inventory number and the crops without catalog record are removed) and the first 10 eligible
neighbors are kept. Chance is the prevalence of the style among the eligible corpus crops,
computed per query. Intervals: bootstrap over inventory numbers. p-values: permutation of the
style label among the inventory numbers with catalog record, preserving the size of the set.
"""
import numpy as np
import pandas as pd

from common import RESULTS, STYLES, read, save_json, save_latex, save_table

K, DEPTH, N_BOOT, N_PERM, SEED = 10, 50, 10_000, 10_000, 42
TRADITIONS = ["west_mexico", "gulf_coast", "maya", "central_highlands", "guerrero", "oaxaca"]
FIELDS = {"smiling_faces": ["name"], "remojadas": ["culture"]}          # the rest: culture or provenance

# ---------------------------------------------------------------- measurements as arrays
records, corpus, query = read("catalog_records.csv.gz"), read("corpus_crops.csv.gz"), read("query_crops.csv.gz")
lists = read("query_neighbors.csv.gz").set_index("query").loc[query.crop]
row_of = dict(zip(records.record, range(len(records))))                                     # record -> row; -1: none
style = records[[f"style_{s}" for s in STYLES]].values.astype(bool)
tradition = records[[f"tradition_{t}" for t in TRADITIONS]].values.astype(bool)
material = np.where(records.material.isna(), -1, pd.factorize(records.material)[0])
recorded = {f: records[f"{f}_recorded"].values.astype(bool) for f in ("name", "culture", "provenance")}

corpus_record = corpus.record.map(row_of).fillna(-1).astype(int).values
corpus_side = corpus[["width", "height"]].min(axis=1).values
query_record = query.record.map(row_of).fillna(-1).astype(int).values
query_side = query[["width", "height"]].min(axis=1).values
column = pd.Series(range(len(corpus)), index=corpus.crop)
neighbor = np.stack([column[lists[f"n{j}"]].values for j in range(1, DEPTH + 1)], axis=1)   # corpus row of each neighbor
neighbor_record, neighbor_side = corpus_record[neighbor], corpus_side[neighbor]
gallery = corpus_record[corpus_record >= 0]                                                 # record of each eligible crop
eligible = (neighbor_record >= 0) & (corpus.piece.values[neighbor] != query.piece.values[:, None])


def first(i, extra=None):
    """Positions of the first K eligible neighbors of query i that also satisfy `extra`."""
    return np.flatnonzero(eligible[i] if extra is None else eligible[i] & extra)[:K]


def cluster_bootstrap(values, cluster, rng):
    _, g = np.unique(cluster, return_inverse=True)
    total, count = np.bincount(g, values), np.bincount(g)
    draw = rng.integers(0, len(count), (N_BOOT, len(count)))
    return np.percentile(total[draw].sum(axis=1) / count[draw].sum(axis=1), [2.5, 97.5])


def main():
    rng = np.random.default_rng(SEED)
    labeled = np.unique(np.concatenate([gallery, query_record[query_record >= 0]]))
    position = np.full(len(records), -1)
    position[labeled] = np.arange(len(labeled))
    rows, queries, found = [], {}, {}
    for j, (key, name) in enumerate(STYLES.items()):
        q = np.flatnonzero((query_record >= 0) & style[query_record, j])
        lists_j = [neighbor_record[i][first(i)] for i in q]
        queries[key], found[key] = q, lists_j
        p1 = np.array([style[v[0], j] for v in lists_j], float)
        p10 = np.array([style[v, j].mean() for v in lists_j])
        own = np.array([(gallery == p).sum() for p in query_record[q]])
        chance = ((style[gallery, j].sum() - own) / (len(gallery) - own)).mean()

        # Same measurement keeping only the neighbors of the raw material of the query.
        p10_m, chance_m = [], []
        for i in q:
            m = material[query_record[i]]
            if m < 0:
                continue
            v = neighbor_record[i][first(i, material[neighbor_record[i]] == m)]
            pool = (material[gallery] == m) & (gallery != query_record[i])
            c = (pool & style[gallery, j]).sum() / max(pool.sum(), 1)
            if len(v) and c > 0:
                p10_m.append(style[v, j].mean())
                chance_m.append(c)

        # Permutation of the label among inventory numbers.
        index = np.full((len(q), K), len(labeled))
        for r, v in enumerate(lists_j):
            index[r, :len(v)] = position[v]
        valid, size = index < len(labeled), int(style[labeled, j].sum())
        null, mark = np.empty(N_PERM), np.zeros(len(labeled) + 1, bool)
        for t in range(N_PERM):
            chosen = rng.choice(len(labeled), size, replace=False)
            mark[chosen] = True
            null[t] = ((mark[index] & valid).sum(axis=1) / valid.sum(axis=1)).mean()
            mark[chosen] = False

        ci1, ci10 = cluster_bootstrap(p1, query_record[q], rng), cluster_bootstrap(p10, query_record[q], rng)
        rows.append(dict(style=name, n=len(q), n_inventory=len(set(query.piece.values[q])),
                         p1=p1.mean(), p1_low=ci1[0], p1_high=ci1[1], p10=p10.mean(), p10_low=ci10[0], p10_high=ci10[1],
                         chance=chance, lift=p10.mean() / chance, lift_low=ci10[0] / chance, lift_high=ci10[1] / chance,
                         p_permutation=((null >= p10.mean()).sum() + 1) / (N_PERM + 1),
                         n_material=len(p10_m), lift_same_material=np.mean(p10_m) / np.mean(chance_m)))
    table = pd.DataFrame(rows)
    save_table(table.round(6), "table4")
    three = lambda x: f"{x:.{max(2 - int(np.floor(np.log10(x))), 0)}f}"                     # three significant figures
    two = lambda x: f"{x:.0f}" if x >= 10 else f"{x:.1f}"
    save_latex([f"{r.style} & {r.n} & {r.n_inventory} & {r.p1:.3f} [{r.p1_low:.2f}, {r.p1_high:.2f}] & {r.p10:.3f} "
                f"[{r.p10_low:.3f}, {r.p10_high:.3f}] & {three(r.chance)} & ${two(r.lift)}\\times$ & "
                f"[{two(r.lift_low)}, {two(r.lift_high)}] & {r.n_material} & ${two(r.lift_same_material)}\\times$ \\\\"
                for r in table.itertuples()], "table4")
    print(table.round(4).to_string(index=False))

    # ------------------------------------------------------------ Fig. 5
    prevalence = style[gallery].mean(axis=0)
    lift = np.array([np.mean([style[v].mean(axis=0) for v in found[s]], axis=0) / prevalence for s in STYLES])
    pd.DataFrame(lift, index=STYLES.values(), columns=STYLES.values()).round(4).to_csv(RESULTS / "fig5_lift.csv")
    off = lift[~np.eye(len(STYLES), dtype=bool)]
    names = list(STYLES.values())
    out = dict(off_diagonal=dict(cells=len(off), at_or_below_chance=int((off <= 1).sum()), below_twice_chance=int((off < 2).sum()),
                                 median=round(float(np.median(off)), 2),
                                 above_twice=[[names[a], names[b], round(float(lift[a, b]), 1)]
                                              for a in range(9) for b in range(9) if a != b and lift[a, b] >= 2]))

    # ------------------------------------------------------------ all queries together
    hit = np.concatenate([[style[v, j].any() for v in found[s]] for j, s in enumerate(STYLES)])
    distinct = np.unique(np.concatenate(list(queries.values())))
    benchmark = set(read("e3_labels.csv").piece)
    teo = list(STYLES).index("teotihuacan")
    out["queries"] = dict(n=len(hit), inventory_numbers=len(set(query.piece.values[distinct])), with_hit=int(hit.sum()),
                          with_hit_pct=round(100 * hit.mean(), 1), without_hit=int((~hit).sum()),
                          teotihuacan_without_hit=int(sum(not style[v, teo].any() for v in found["teotihuacan"])),
                          with_fewer_than_10=int(sum(len(first(i)) < K for i in distinct)),
                          also_in_e3=len(set(query.piece.values[distinct]) & benchmark))

    # ------------------------------------------------------------ macro-traditions as second level of relevance
    share, out["traditions"] = tradition[gallery].mean(axis=0), {}
    for j, s in enumerate(STYLES):
        own = [tradition[query_record[i]] for i in queries[s]]
        broad = np.mean([(style[v, j] | (tradition[v] & t).any(axis=1)).mean() for v, t in zip(found[s], own)])
        reference = np.nanmean([share[t].max() if t.any() else np.nan for t in own])
        out["traditions"][STYLES[s]] = dict(p10_style=round(table.p10[j], 3), p10_tradition=round(float(broad), 3),
                                            lift_tradition=round(float(broad / reference), 1))

    # ------------------------------------------------------------ incomplete records
    failures = without_culture = 0
    change = {}
    for j, s in enumerate(STYLES):
        filled = np.any([recorded[f] for f in FIELDS.get(s, ["culture", "provenance"])], axis=0)
        kept = []
        for v in found[s]:
            same = style[v, j]
            failures += int((~same).sum())
            without_culture += int((~same & ~recorded["culture"][v]).sum())
            use = same | filled[v]
            kept += [same[use].mean()] if use.any() else []
        change[STYLES[s]] = [round(table.p10[j], 3), round(float(np.mean(kept)), 3)]
    out["incomplete_records"] = dict(failures_without_culture_pct=round(100 * without_culture / failures, 1), p10_without_empty_records=change)

    # ------------------------------------------------------------ small crops
    out["small_crops"] = []
    for limit in (32, 64):
        with_limit, same_queries = [], []
        for j, s in enumerate(STYLES):
            for i in queries[s]:
                v = neighbor_record[i][first(i, neighbor_side[i] >= limit)]
                if query_side[i] >= limit and len(v):
                    with_limit.append(style[v, j].mean())
                    same_queries.append(style[neighbor_record[i][first(i)], j].mean())
        out["small_crops"].append(dict(minimum_side_px=limit, corpus_crops_discarded=int((corpus_side < limit).sum()),
                                       queries=len(with_limit), mean_p10_without_limit=round(float(np.mean(same_queries)), 4),
                                       mean_p10=round(float(np.mean(with_limit)), 4)))
    side = np.concatenate([neighbor_side[i][first(i)] for i in distinct])
    detections = corpus.photo.map(corpus.photo.value_counts()).values
    out["small_crops_in_lists"] = dict(queries_below_32=int((query_side[distinct] < 32).sum()), neighbors=len(side),
                                       neighbors_below_32=int((side < 32).sum()), pct=round(100 * float((side < 32).mean()), 2),
                                       small_from_photographs_with_3_or_more_pct=round(100 * float((detections[corpus_side < 32] >= 3).mean()), 1))
    save_json(out, "section5d")
    for k, v in out.items():
        print(k, "->", v)


if __name__ == "__main__":
    main()
