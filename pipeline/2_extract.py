"""Modules 1 and 2: detects, crops and segments the figurines of one subset.

    python pipeline/2_extract.py corpus --weights models/yolo26s__onnx_fp32_640.onnx
    python pipeline/2_extract.py query  --weights ...

Resumable. Each process handles at most --batch photographs and is replaced by a new one,
because onnxruntime keeps memory between calls. Output, in work/<subset>/: crops/<id>.png
(lossless, segmented over gray), boxes.csv and done.txt.
"""
import argparse
import csv
import subprocess
import sys

from figurines.config import PHOTOGRAPHS, WORK

FIELDS = ["crop", "photograph", "x1", "y1", "x2", "y2", "confidence"]


def process(subset, weights, limit):
    from figurines.detection import Detector
    from figurines.images import open_upright
    from figurines.segmentation import Segmenter

    out = WORK / subset
    (out / "crops").mkdir(parents=True, exist_ok=True)
    done_file, boxes_file = out / "done.txt", out / "boxes.csv"
    done = set(done_file.read_text(encoding="utf-8").splitlines()) if done_file.exists() else set()
    names = [n for n in (WORK / f"split_{subset}.txt").read_text(encoding="utf-8").splitlines() if n not in done]
    if not names:
        return False
    detector, segmenter = Detector(weights), Segmenter()
    new = not boxes_file.exists()
    with open(boxes_file, "a", newline="", encoding="utf-8") as boxes, open(done_file, "a", encoding="utf-8") as finished:
        writer = csv.writer(boxes)
        if new:
            writer.writerow(FIELDS)
        for name in names[:limit]:
            photograph = open_upright(PHOTOGRAPHS / name)
            for j, (x1, y1, x2, y2, c) in enumerate(detector(photograph)):
                crop = f"{(PHOTOGRAPHS / name).stem}_obj{j:02d}"
                segmenter(photograph.crop((x1, y1, x2, y2))).save(out / "crops" / f"{crop}.png")
                writer.writerow([crop, name, x1, y1, x2, y2, round(c, 4)])
            boxes.flush()
            finished.write(name + "\n")
            finished.flush()
    print(f"{subset}: {len(done) + min(limit, len(names))} photographs done, {max(len(names) - limit, 0)} left", flush=True)
    return len(names) > limit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subset", choices=["corpus", "query"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--batch", type=int, default=120)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.child:
        sys.exit(10 if process(a.subset, a.weights, a.batch) else 0)
    command = [sys.executable, __file__, a.subset, "--weights", a.weights, "--batch", str(a.batch), "--child"]
    while (code := subprocess.run(command).returncode) == 10:
        pass
    sys.exit(code)


if __name__ == "__main__":
    main()
