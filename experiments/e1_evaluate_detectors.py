"""E1: accuracy of the three detectors on the test photographs, and operating point of the
detector of the index -> e1_test_accuracy.csv, e1_operating_point.csv"""
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

from figurines.config import ANNOTATIONS, CONFIDENCE, DETECTOR_SIDE, DETECTORS, WORK, save, trained_weights

MIN_IOU = 0.5


def test_accuracy():
    rows = []
    for name in DETECTORS:
        for side in (320, 480, 640):
            box = YOLO(str(trained_weights(name))).val(
                data=str(ANNOTATIONS / "data.yaml"), split="test", imgsz=side, batch=8, device="cpu", conf=0.001, iou=0.7,
                plots=False, verbose=False, project=str(WORK.resolve() / "validation"), name=f"{name}_{side}", exist_ok=True).box
            rows.append(dict(model=name, input_px=side, precision=round(box.mp, 4), recall=round(box.mr, 4),
                             map50=round(box.map50, 4), map50_95=round(box.map, 4)))
    save(pd.DataFrame(rows), "e1_test_accuracy.csv")


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    shared = max(w, 0) * max(h, 0)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def operating_point(detector="yolo26s"):
    """Detections with confidence >= 0.5, assigned in order of confidence to the annotated box
    with the largest IoU, if it is at least 0.5 and has not been assigned."""
    model, rows = YOLO(str(trained_weights(detector))), []
    for path in sorted((ANNOTATIONS / "test/images").iterdir()):
        image = Image.open(path).convert("RGB")
        found = model.predict(np.asarray(image)[:, :, ::-1], conf=CONFIDENCE, imgsz=DETECTOR_SIDE, device="cpu", verbose=False)[0].boxes
        free = []
        for line in (ANNOTATIONS / "test/labels" / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines():
            x, y, w, h = map(float, line.split()[1:5])
            free.append(((x - w / 2) * image.width, (y - h / 2) * image.height, (x + w / 2) * image.width, (y + h / 2) * image.height))
        annotated, matches = len(free), 0
        for box in found.xyxy.cpu().numpy()[np.argsort(-found.conf.cpu().numpy(), kind="stable")]:
            best = max(free, key=lambda g: iou(g, box), default=None)
            if best is not None and iou(best, box) >= MIN_IOU:
                free.remove(best)
                matches += 1
        rows.append(dict(photograph=path.stem, annotated=annotated, detections=len(found), matches=matches))
    save(pd.DataFrame(rows), "e1_operating_point.csv")


if __name__ == "__main__":
    test_accuracy()
    operating_point()
