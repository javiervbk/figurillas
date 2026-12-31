# Measurements of the six experiments

These files are enough to recompute Tables I, III, IV and V, Figs. 5, 7 and 8, and the results
of Section V-E. They contain no images, inventory numbers or texts of the catalog.

**Identifiers are pseudonyms** assigned at random: `f` photograph, `c` corpus crop, `q` query
crop, `p` inventory number, `r` catalog record, `b` crop of the 500-crop benchmark, `m` raw
material. They are the same in all the files. The key is kept by the authors.

## Index (E4)

| File | Rows | Columns |
|---|---|---|
| `photographs.csv.gz` | 28,896 | `photo`; `subset` (`corpus` or `query`); `detections`, number of crops |
| `corpus_crops.csv.gz` | 29,607 | `crop`, `photo`, `piece` (inventory number), `record` (empty if the catalog has none), `width` and `height` in pixels |
| `query_crops.csv.gz` | 7,230 | the same |
| `query_neighbors.csv.gz` | 7,230 | `query`; `n1`–`n50`, its nearest corpus crops; `s1`–`s50`, their cosine similarity |
| `catalog_records.csv.gz` | 25,088 | `record`; `material`; `*_recorded`, 1 if the field is filled in; `style_*` and `tradition_*`, 1 if the record belongs to it |

`piece` identifies the object without leading zeros. One of them has two records in the
catalog, written with and without the zeros, so `piece` and `record` are separate columns.
The rules that assign styles and traditions are in
[`figurines/catalog.py`](../figurines/catalog.py). `query_neighbors.csv.gz` includes the crops
with the inventory number of the query; the evaluation removes them.

`catalog_records.csv.gz` has the records of the pieces of the index, as codes. A few values of
Section V-D need the text of the catalog, which is not distributed:

- the count of the styles over the whole catalog: 6,118 inventory numbers belong to some style and
  15 of them to more than one. In this file they are 5,074 and 12;
- the cultures recorded for the 32 pieces with a smile in their name;
- the shares of the labels of the field *Cultura* among the neighbors of Jaina and Colima (49.2 %,
  5.8×, 4.6× and 2.2×).

## Detectors and segmenters (E1 and E2)

| File | Content |
|---|---|
| `e1_test_accuracy.csv` | precision, recall and mAP on the 60 test photographs, by detector and input size |
| `e1_operating_point.csv` | per test photograph: annotated figurines, detections with confidence ≥ 0.5 and matches with IoU ≥ 0.5 |
| `e1_desktop_exports.csv` | size, mean latency per photograph on the desktop CPU and accuracy of each export |
| `e2_segmenter_cost.csv` | size, loading time and mean latency of the segmenters on the desktop CPU |
| `e2_mask_agreement.csv` | per figurine crop: shorter side, IoU between pairs of masks, fraction kept as foreground (`fg_*`) and whether it appears in Fig. 4 |

## Encoders (E3)

| File | Content |
|---|---|
| `e3_labels.csv` | the 500 crops: `piece`, `category`, and `index_iou`, the IoU with the best box of the index in the same photograph |
| `e3_neighbors.csv.gz` | the 10 nearest neighbors (`n1`–`n10`) of each query, by `encoder` and `input`, in three sets: `figurines_460` (Table III), `all_500` and `index_433` (the crops of the index with `index_iou` ≥ 0.5). Crops with the inventory number of the query are already excluded |
| `e3_similarity_spread.csv` | mean and standard deviation of the pairwise cosines, and margin between pairs of the same and of different category |

## Spatial consistency (E5)

| File | Content |
|---|---|
| `e5_reference_pairs.csv.gz` | 10,000 pairs per `set` (`random`, `similarity_conditioned`): `crop_a`, the crop drawn first; `crop_b`; `cosine`; `mutual`, number of mutual correspondences; and `inliers`, those consistent with the best similarity transformation. Ten conditioned pairs appear in both orders |
| `e5_neighbor_pairs.csv.gz` | the same for the pairs of corpus neighbors with cosine ≥ 0.70 |

The fraction *f* of Eq. (5) is `inliers / mutual`, or 0 when `mutual` is less than 4.

## Tablet (E6)

| File | Content |
|---|---|
| `e6_tablet_runs.csv` | per model and execution setting on the Galaxy Tab S9: median, quartiles and range of 50 timed runs, summary of the output, battery temperature and thermal status |
| `e6_desktop_reference.csv` | the same models on the desktop CPU with 1 and 4 threads |
| `e6_output_reference.csv` | summary of the output of each model on the desktop, to check that the tablet computes the same |
| `e6_encoder_latency.json` | encoding of one query and exhaustive search on the desktop (median and quartiles, ms) |
