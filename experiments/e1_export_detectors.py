"""E1 and E6: exports the detectors to ONNX and NCNN and measures each file on the desktop CPU
-> work/exports/, e1_desktop_exports.csv

Latency: mean per photograph over 60 photographs drawn at random, batch 1, after 5 warm-up
photographs; it includes the preprocessing and the postprocessing of Ultralytics. Accuracy:
the test photographs, for the exports at 640 px. INT8 (TFLite) could not be generated with
these versions.
"""
import random
import shutil
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from figurines.config import ANNOTATIONS, DETECTORS, PHOTOGRAPHS, WORK, save, trained_weights

EXPORTS = {"onnx_fp32_320": dict(format="onnx", imgsz=320), "onnx_fp32_480": dict(format="onnx", imgsz=480),
           "onnx_fp32_640": dict(format="onnx", imgsz=640), "onnx_fp16_640": dict(format="onnx", imgsz=640, half=True),
           "ncnn_640": dict(format="ncnn", imgsz=640)}
FOLDER, PHOTOGRAPHS_TIMED, WARM_UP = WORK / "exports", 60, 5


def export(detector, name):
    suffix = "_ncnn_model" if name.startswith("ncnn") else ".onnx"          # Ultralytics recognizes the format by the name
    target = FOLDER / f"{detector}__{name}{suffix}"
    if not target.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        shutil.move(YOLO(str(trained_weights(detector))).export(device="cpu", verbose=False, **EXPORTS[name]), target)
    return target


def size_mb(path):
    files = [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else [path]
    return round(sum(p.stat().st_size for p in files) / 1e6, 2)


def main():
    photographs = [p for p in PHOTOGRAPHS.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    random.seed(42)
    random.shuffle(photographs)
    photographs, rows = photographs[:PHOTOGRAPHS_TIMED], []
    for detector in DETECTORS:
        for name in ("pytorch_640", *EXPORTS):
            path = trained_weights(detector) if name == "pytorch_640" else export(detector, name)
            model, side = YOLO(str(path), task="detect"), int(name.split("_")[-1])
            run = lambda p: model.predict(str(p), imgsz=side, device="cpu", batch=1, verbose=False)[0].speed
            for p in photographs[:WARM_UP]:
                run(p)
            speed = pd.DataFrame([run(p) for p in photographs]).mean()
            row = dict(model=detector, export=name, input_px=side, size_mb=None if name == "pytorch_640" else size_mb(Path(path)),
                       **{f"{k}_ms": round(speed[k], 2) for k in ("preprocess", "inference", "postprocess")}, total_ms=round(speed.sum(), 2))
            if side == 640:
                box = model.val(data=str(ANNOTATIONS / "data.yaml"), split="test", imgsz=side, batch=1, device="cpu", conf=0.001, iou=0.7,
                                plots=False, verbose=False, project=str(WORK.resolve() / "validation"), name=f"{detector}_{name}", exist_ok=True).box
                row |= dict(map50=round(box.map50, 4), map50_95=round(box.map, 4))
            rows.append(row)
    save(pd.DataFrame(rows), "e1_desktop_exports.csv")


if __name__ == "__main__":
    main()
