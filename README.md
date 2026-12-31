# Visual similarity retrieval of Mesoamerican figurines

Code, exported models and measurements of the paper *Explainable Visual Similarity Retrieval of
Mesoamerican Archaeological Figurines Using Self-Supervised Vision Transformers*, submitted to
IEEE Latin America Transactions (ID 11264). The tag `latamt-11264-r2` is the version that the
second revision of the paper cites.

Given an inventory photograph, the pipeline detects each figurine, separates it from the
background, describes it with DINOv2, retrieves the most similar crops of the corpus and shows
which regions of the two pieces correspond.

The photographs and the catalog belong to the Instituto Nacional de Antropología e Historia
(INAH) and are not distributed. What can be reproduced depends on that:

- **without the photographs**, the tables and figures listed below and the values of Section V,
  except a few of Section V-D that need the text of the catalog
  ([`measurements/README.md`](measurements/README.md));
- **with the photographs**, the whole process, or the pipeline on another collection.

## Recompute the tables

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.3 pandas==2.3.3 scipy==1.17.1 matplotlib==3.10.8
python tables/run_all.py
```

It takes less than a minute, reads only [`measurements/`](measurements/README.md), writes to
`results/` and checks that the numbers are those of `expected/`, which are the ones printed in
the paper. Each script can also be run alone.

| In the paper | Script | Output in `results/` |
|---|---|---|
| Table I | `tables/table1_counts.py` | `table1.{csv,tex}` |
| Sections V-A and V-B | `tables/section5ab_extraction.py` | `section5ab.json` |
| Table III and Section V-C | `tables/table3_encoders.py` | `table3.tex`, `e3_*` |
| Table IV and Section V-D | `tables/table4_styles.py` | `table4.{csv,tex}`, `section5d.json` |
| Fig. 5 | `tables/fig5_confusion.py` | `fig5_styles.pdf` |
| Section V-E | `tables/section5e_spatial.py` | `section5e.json` |
| Table V and Section V-F | `tables/table5_on_device.py` | `table5.{csv,tex}`, `section5f.json` |
| Fig. 7 | `tables/fig7_viability.py` | `fig7_viability.pdf` |
| Fig. 8 | `tables/fig8_on_device.py` | `fig8_on_device.pdf` |

Table II and Fig. 1 describe the design and contain no measurements.

## Run the pipeline

```bash
pip install -r requirements.txt && pip install -e .
export FIGURINES_DATA=/path/to/data        # layout in data/README.md
gh release download latamt-11264-r2 --pattern '*.onnx' --dir models

python pipeline/1_split.py                 # 80/20 split by photograph
for s in corpus query; do
  python pipeline/2_extract.py $s --weights models/yolo26s__onnx_fp32_640.onnx
  python pipeline/3_encode.py $s
done
python pipeline/4_search.py                # 50 nearest corpus crops of each query
python pipeline/query.py photograph.jpg --weights models/yolo26s__onnx_fp32_640.onnx
```

The intermediate files go to `work/` (or `FIGURINES_WORK`). All the parameters are in
[`figurines/config.py`](figurines/config.py). The modules of Fig. 1 are in the package
`figurines`: `detection` (1), `segmentation` (2), `encoder` (3), `search` (4 and 5) and
`spatial` (6).

## Repeat the experiments

They need the private data folder. Each one writes to `work/measurements/` the files of
`measurements/` with the original identifiers; `FIGURINES_MEASUREMENTS=work/measurements`
makes the scripts of `tables/` read them.

| Experiment | Scripts, in order |
|---|---|
| E1 Detectors | `e1_train_detectors.py` (one run per detector), `e1_evaluate_detectors.py`, `e1_export_detectors.py` |
| E2 Segmenters | `e2_segmenter_cost.py`; `e2_mask_agreement.py` after `e3_segment.py` |
| E3 Encoders | `e3_segment.py`, `e3_counterparts.py`, `e3_encode.py` |
| E4 Styles | `e4_catalog_codes.py` |
| E5 Spatial consistency | `e5_pairs.py`, `e5_evaluate.py reference`, `e5_evaluate.py neighbor` |
| E6 Tablet | `e6_prepare_tablet.py`, `e6_android/run_on_tablet.sh`, `e6_encoder_latency.py` |

Figs. 2, 3, 4 and 6 show photographs and are drawn by `figures/`.

## Hardware and times

The desktop measurements were taken on an Apple M4 Pro with 24 GB (macOS, Python 3.13, library
versions in [`requirements.txt`](requirements.txt)) and the mobile ones on a Samsung Galaxy Tab S9
(Snapdragon 8 Gen 2). Detecting, segmenting and encoding the 23,116 photographs of the corpus
took 3 h 45 min, about 0.6 s per photograph; the 5,780 query photographs, with their search,
took 45 min.

## Where a repetition can differ

- **Orientation.** 361 photographs are stored sideways or with a wrong rotation tag. Their
  turns are listed in a file of the private folder ([`data/README.md`](data/README.md));
  without it, their crops change.
- **Compression.** The query descriptors were computed from crops stored as JPEG, and so were
  the patch descriptors of E5. These scripts keep the crops without loss. In a check with ten
  queries, the cosine between the two versions of the global descriptor was between 0.965 and
  0.995, so the last neighbors of a list can change places.
- **Detector export.** The index and Figs. 2 and 3 were computed with the PyTorch weights of
  YOLO26s, and the release has its ONNX exports. A box can differ by one pixel, which is enough
  for neighbors with nearly the same cosine to change places: in the photograph of Fig. 2, the
  third neighbor becomes the fourth.
- **RANSAC.** It draws samples at random. The published neighbor pairs keep the evaluation with
  which the index was first built, except those with a crop whose orientation was corrected,
  which were evaluated again; the reference pairs use the seeds of `e5_evaluate.py`.
- **Device.** The reference pairs were evaluated partly on the GPU and partly on the CPU. In 144
  pairs evaluated on both, *f* was the same in 133 and differed by at most 0.018 in the rest.
- **Latency** depends on the machine. INT8 exports could not be generated with these versions.

## License and citation

The code and the detectors are released under [AGPL-3.0](LICENSE), the license of the
Ultralytics library from which the detectors derive. U²-Netp, attached to the release without
changes, is distributed by its authors under Apache-2.0. If you use this material, please cite
the paper ([`CITATION.cff`](CITATION.cff)).
