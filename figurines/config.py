"""Fixed parameters of the paper, and paths.

The photographs and the catalog belong to INAH and are not part of this repository. The
scripts that need them read the folder given by the environment variable FIGURINES_DATA
(default: data/) and write to the one given by FIGURINES_WORK (default: work/). The layout of
the data folder is described in data/README.md.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FIGURINES_DATA", ROOT / "data"))
WORK = Path(os.environ.get("FIGURINES_WORK", ROOT / "work"))
MODELS = Path(os.environ.get("FIGURINES_MODELS", ROOT / "models"))
MEASURED = WORK / "measurements"            # same files and columns as measurements/

PHOTOGRAPHS = DATA / "photographs"          # one file per photograph, named after the inventory number
ORIENTATION = DATA / "orientation.csv"      # photograph,quarter_turns still needed after the rotation tag
CATALOG = DATA / "catalog.xlsx"
ANNOTATIONS = DATA / "annotations"          # YOLO format: data.yaml and {train,val,test}/{images,labels}
BENCHMARK = DATA / "benchmark"              # E3: labels.csv and crops/<crop>.jpg

# Module 1, detection and cropping (Section III-B)
DETECTORS = ("yolov8s", "yolo11s", "yolo26s")
CONFIDENCE = 0.5
MARGIN = 0.08                               # added on each side, relative to the box
DETECTOR_SIDE = 640
# Module 2, segmentation
SEGMENTER = "u2netp"                        # name in rembg
GRAY = (128, 128, 128)
# Module 3, encoding
ENCODER = "vit_base_patch14_dinov2.lvd142m"
ENCODER_SIDE = 518                          # 37 x 37 patches of 14 px
# Modules 4 and 5, index and search
SPLIT_SEED, CORPUS_SHARE = 42, 0.8
DEPTH = 50                                  # neighbors kept for the evaluation; 10 for display
# Module 6, local explanation (Section III-D)
GRAY_TOLERANCE = 18                         # levels away from the gray, in at least one channel
FOREGROUND_SHARE = 0.30                     # of the pixels of a patch
MIN_SIMILARITY = 0.35                       # theta in Eq. (4)
MIN_CORRESPONDENCES = 4                     # below it, f = 0
RANSAC_SAMPLES = 1200
RESIDUAL = 0.035                            # epsilon, in normalized coordinates (about 1.3 patches)
SCALE_RANGE, MAX_ROTATION = (0.5, 2.0), 45.0


def trained_weights(detector):
    """Checkpoint written by experiments/e1_train_detectors.py."""
    return WORK / "detectors" / detector / "weights" / "best.pt"


def save(frame, name):
    MEASURED.mkdir(parents=True, exist_ok=True)
    frame.to_csv(MEASURED / name, index=False)
    print(f"{MEASURED / name}: {len(frame)} rows")
