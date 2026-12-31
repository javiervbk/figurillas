"""E1: trains one of the three detectors, all with the same settings (Section IV-A).

    python experiments/e1_train_detectors.py yolov8s|yolo11s|yolo26s [--device cuda|mps|cpu]

The values are those of the default configuration of Ultralytics 8.4.16, written out so that
they do not change with the version. Weights: work/detectors/<name>/weights/best.pt
"""
import argparse

from ultralytics import YOLO

from figurines.config import ANNOTATIONS, DETECTORS, WORK
from figurines.device import best_device

SETTINGS = dict(
    epochs=100, imgsz=640, batch=8, patience=20, optimizer="auto", seed=0, deterministic=True,
    lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
    box=7.5, cls=0.5, dfl=1.5,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0, close_mosaic=10,
    erasing=0.4, auto_augment="randaugment",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("detector", choices=DETECTORS)
    parser.add_argument("--device", default=best_device())
    a = parser.parse_args()
    YOLO(f"{a.detector}.pt").train(data=str(ANNOTATIONS / "data.yaml"), project=str((WORK / "detectors").resolve()), name=a.detector,
                                   exist_ok=True, device=a.device, **SETTINGS)


if __name__ == "__main__":
    main()
