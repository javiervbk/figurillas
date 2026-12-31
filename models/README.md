# Exported models

The 13 models are attached to the release
[`latamt-11264-r2`](https://github.com/javiervbk/figurillas/releases/tag/latamt-11264-r2). To
download them into this folder and check them:

```bash
gh release download latamt-11264-r2 --repo javiervbk/figurillas --pattern '*.onnx' --dir models
cd models && shasum -a 256 -c SHA256SUMS
```

| Files | Model |
|---|---|
| `yolov8s__*`, `yolo11s__*`, `yolo26s__*` | figurine detectors trained with [`experiments/e1_train_detectors.py`](../experiments/e1_train_detectors.py) on 415 annotated photographs |
| `u2netp__onnx_fp32_320.onnx` | U²-Netp as distributed by [rembg](https://github.com/danielgatis/rembg), not modified |

The name gives the precision and the side of the square input in pixels. The index of the paper
was built with YOLO26s at 640 px. The detectors return boxes for one class, `Figurilla`; the
layout of the output is that of [Ultralytics](https://docs.ultralytics.com), whose `YOLO` class
loads these files directly.

The detectors only saw inventory photographs that contain figurines, so their response to other
images has not been measured.

The detectors derive from Ultralytics models and are released under AGPL-3.0. U²-Netp is
distributed by its authors under Apache-2.0.
