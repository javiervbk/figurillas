"""Table I: counts of the extraction and indexing process."""
import pandas as pd

from common import read, save_latex, save_table


def main():
    photos, corpus, query = read("photographs.csv.gz"), read("corpus_crops.csv.gz"), read("query_crops.csv.gz")
    subset = {"corpus": corpus, "query": query}
    in_subset = {s: photos[photos.subset == s] for s in subset}

    rows = [
        ("Photographs", *(len(in_subset[s]) for s in subset)),
        ("Photographs with >=1 detection", *(int((in_subset[s].detections > 0).sum()) for s in subset)),
        ("Crops (detections)", *(len(c) for c in subset.values())),
        ("Inventory numbers", *(c.piece.nunique() for c in subset.values())),
        ("Crops with side <32 px", *(int((c[["width", "height"]].min(axis=1) < 32).sum()) for c in subset.values())),
        ("Crops with catalog record", *(int(c.record.notna().sum()) for c in subset.values())),
    ]
    table = pd.DataFrame(rows, columns=["row", "corpus", "query"])
    table["total"] = table.corpus + table["query"]
    shared = set(corpus.piece) & set(query.piece)
    table.loc[table.row == "Inventory numbers", "total"] = len(set(corpus.piece) | set(query.piece))

    # The detections per photograph must add up to the crops of the index.
    assert photos.detections.sum() == len(corpus) + len(query)
    save_table(table, "table1")
    save_latex([" & ".join([r.row] + [f"{v:,}".replace(",", "{,}") for v in (r.corpus, r.query, r.total)]) + r" \\"
                for r in table.itertuples()], "table1")
    print(table.to_string(index=False))
    print(f"inventory numbers in both subsets: {len(shared)}; photographs without detections: "
          f"{int((photos.detections == 0).sum())}")


if __name__ == "__main__":
    main()
