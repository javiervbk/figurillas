"""E4: links the index with the catalog and encodes the records -> photographs.csv.gz,
corpus_crops.csv.gz, query_crops.csv.gz, catalog_records.csv.gz, query_neighbors.csv.gz

The styles and the macro-traditions are defined in figurines/catalog.py.
"""
import pandas as pd

from figurines.catalog import codes, read_catalog
from figurines.config import WORK, save
from figurines.inventory import digits, piece, written_number


def main():
    catalog, crops = read_catalog(), {}
    for subset in ("corpus", "query"):
        boxes = pd.read_csv(WORK / subset / "boxes.csv")
        record = boxes.crop.map(written_number).map(digits)
        crops[subset] = pd.DataFrame(dict(crop=boxes.crop, photo=boxes.photograph, piece=boxes.crop.map(piece), record=record.where(record.isin(catalog.index)),
                                          width=boxes.x2 - boxes.x1, height=boxes.y2 - boxes.y1))
        save(crops[subset].sort_values("crop"), f"{subset}_crops.csv.gz")

    photographs = pd.DataFrame([(name, subset) for subset in ("corpus", "query")
                                for name in (WORK / f"split_{subset}.txt").read_text(encoding="utf-8").splitlines()], columns=["photo", "subset"])
    photographs["detections"] = photographs.photo.map(pd.concat(crops.values()).photo.value_counts()).fillna(0).astype(int)
    save(photographs.sort_values("photo"), "photographs.csv.gz")

    used = catalog.loc[sorted(set(pd.concat(crops.values()).record.dropna()))]
    save(codes(used).reset_index(), "catalog_records.csv.gz")
    save(pd.read_csv(WORK / "neighbors.csv").sort_values("query"), "query_neighbors.csv.gz")


if __name__ == "__main__":
    main()
