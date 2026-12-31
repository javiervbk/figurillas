# Layout of the private data folder

The photographs and the catalog belong to the Instituto Nacional de Antropología e Historia
(INAH) and are not distributed. The scripts read them from the folder given by
`FIGURINES_DATA` (default: this one), with this layout:

```
photographs/       one file per photograph, named <inventory number>[ <suffix>].jpg
orientation.csv    photograph,quarter_turns
catalog.xlsx       header in the second row
annotations/       data.yaml and {train,val,test}/{images,labels}, in YOLO format
benchmark/         labels.csv and crops/<crop>.jpg
```

| Needed by | Files |
|---|---|
| `pipeline/` | `photographs/`, and `orientation.csv` if there is one |
| E1 | `annotations/` (415, 118 and 60 photographs), `photographs/` for the latency |
| E2, E3 | `benchmark/`, `photographs/` |
| E4 | `catalog.xlsx` |

To try the pipeline on another collection, `photographs/` is enough.

**`orientation.csv`** lists the photographs whose orientation cannot be trusted.
`quarter_turns` is the number of counterclockwise quarter turns that the photograph still
needs after its rotation tag is applied. In this collection it has 361 rows: 344 files with a
rotation tag, which is wrong in 284 of them, and 17 files stored sideways without a tag.

**`catalog.xlsx`** needs the columns `Numero_de_inventario`, `Nombre_o_tema`, `Cultura`,
`Procedencia` and `Materia_prima`. How the styles are read from them is in
[`figurines/catalog.py`](../figurines/catalog.py).

**`benchmark/labels.csv`** has the columns `crop`, `photograph`, `x1`, `y1`, `x2`, `y2` (box in
the upright photograph, in pixels) and `category`, one of `anthropomorphic_complete`,
`anthropomorphic_fragment`, `head_or_face`, `zoomorphic`, `vessel`, `indeterminate` or `other`
(detections that are not figurines).
