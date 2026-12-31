"""Shared helpers: read the measurement files and write the results."""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = Path(os.environ.get("FIGURINES_MEASUREMENTS", ROOT / "measurements"))
RESULTS = Path(os.environ.get("FIGURINES_RESULTS", ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)

# Styles of Table IV, in the order of the table: column suffix -> name.
STYLES = {
    "smiling_faces": "Smiling faces", "remojadas": "Remojadas", "chupicuaro": "Chupícuaro",
    "colima": "Colima", "jaina": "Jaina", "teotihuacan": "Teotihuacan",
    "tlatilco": "Tlatilco", "xochitecatl": "Xochitécatl", "mezcala": "Mezcala",
}
ENCODERS = {"dinov2_vitb14": "DINOv2 ViT-B/14", "clip_vitl14": "CLIP ViT-L/14",
            "convnext_tiny": "ConvNeXt-T", "resnet50": "ResNet-50"}
INPUTS = {"unsegmented": "unsegm.", "u2netp": r"U\textsuperscript{2}-Netp",
          "isnet": "IS-Net", "birefnet": "BiRefNet"}


def read(name):
    """Reads one file of measurements/ as a DataFrame."""
    return pd.read_csv(MEASUREMENTS / name)


def save_table(frame, name):
    frame.to_csv(RESULTS / f"{name}.csv", index=False)


def save_json(values, name):
    (RESULTS / f"{name}.json").write_text(json.dumps(values, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def save_latex(rows, name):
    (RESULTS / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
