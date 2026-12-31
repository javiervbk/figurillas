"""Fig. 7: asset size against per-element latency, with the viability region of Eq. (8).

Filled circles are the medians measured on the tablet (CPU, four threads). Triangles are the
segmenters that do not fit on the device, projected from their desktop latency with the
measured device/desktop factor (median at four threads).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common import RESULTS, read

SIZE_MAX, TIME_MAX = 50.0, 1000.0
GREEN, PURPLE = "#1b7837", "#762a83"
LABELS = {"U2-Net": ("U$^2$-Net", (6, 0), "left", "center"), "IS-Net": ("IS-Net", (6, 0), "left", "center"),
          "BiRefNet-lite": ("BiRefNet-lite", (-6, 0), "right", "center"), "BiRefNet": ("BiRefNet", (0, -9), "center", "top")}


def main():
    runs = read("e6_tablet_runs.csv").query("setting == 'cpu_4h'").set_index("model")
    factor = json.loads((RESULTS / "section5f.json").read_text(encoding="utf-8"))["factor_4_threads"]["median"]
    cost = read("e2_segmenter_cost.csv").set_index("segmenter")
    at = lambda key: (runs.size_mb[key], runs.median_ms[key])
    small = [at(f"{m}__onnx_fp32_320") for m in ("yolo26s", "yolo11s", "yolov8s")]
    large = [at("yolo26s__onnx_fp32_640"), at("yolo26s__onnx_fp16_640")]

    fig = plt.figure(figsize=(3.49, 2.75), dpi=400)
    ax = fig.add_axes([0.155, 0.175, 0.825, 0.755])
    ax.add_patch(Rectangle((0.6, 12), SIZE_MAX - 0.6, TIME_MAX - 12, facecolor=GREEN, alpha=0.08, zorder=0))
    ax.axvline(SIZE_MAX, color="#555", ls="--", lw=0.8)
    ax.axhline(TIME_MAX, color="#555", ls="--", lw=0.8)
    ax.scatter(*zip(*small + large), s=26, color=GREEN, zorder=3, label="detection (measured)")
    x, y = at("u2netp__onnx_fp32_320")
    ax.scatter([x], [y], s=26, color=PURPLE, zorder=3, label="segmentation (measured)")
    ax.annotate("U$^2$-Netp", (x, y), textcoords="offset points", xytext=(6, 0), fontsize=5.2, color=PURPLE, va="center")
    for i, (key, (name, offset, ha, va)) in enumerate(LABELS.items()):
        x, y = cost.size_mb[key], cost.cpu_ms_per_image[key] * factor
        ax.scatter([x], [y], s=22, marker="^", facecolors="none", edgecolors=PURPLE, zorder=3,
                   label="segmentation (projected)" if i == 0 else None)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=offset, fontsize=5.2, color=PURPLE, ha=ha, va=va)
    for text, (tx, ty), ha, start, points in (
            ("detectors at 320 px\n(YOLO26s, YOLO11s, YOLOv8s)", (9, 24), "center", (14, 32), small),
            ("YOLO26s at 640 px\n(FP32 and FP16)", (12, 118), "right", (12.8, 128), large)):
        ax.text(tx, ty, text, fontsize=5.0, color=GREEN, ha=ha, va="center", linespacing=1.1)
        for p in points:
            ax.annotate("", xy=p, xytext=start, arrowprops=dict(arrowstyle="-", lw=0.4, color=GREEN, alpha=0.7, shrinkA=0, shrinkB=2.5))
    ax.text(0.75, 880, "viable region\n$\\leq$50 MB, $\\leq$1 s", fontsize=5.4, color=GREEN, va="top")
    ax.set(xscale="log", yscale="log", xlim=(0.6, 3000))
    ax.set_xlabel("asset size (MB)", fontsize=6.6, labelpad=1.5)
    ax.set_ylabel("on-device latency (ms/element)", fontsize=6.6, labelpad=2)
    ax.tick_params(labelsize=5.8, length=2, pad=1.5)
    ax.legend(fontsize=5.2, frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.2, labelspacing=0.25)
    ax.grid(True, which="both", ls=":", alpha=0.3, lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS / "fig7_viability.pdf")
    print("results/fig7_viability.pdf")


if __name__ == "__main__":
    main()
