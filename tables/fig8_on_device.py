"""Fig. 8: (a) latency against the number of threads; (b) measured device/desktop factor."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS

SHOWN = {"yolo26s__onnx_fp32_640": ("YOLO26s 640", "#2166ac"), "yolo26s__onnx_fp32_320": ("YOLO26s 320", "#1b7837"),
         "u2netp__onnx_fp32_320": ("U$^2$-Netp", "#d95f02")}
THREADS = [1, 2, 4, 8]


def main():
    table = pd.read_csv(RESULTS / "table5.csv").set_index("model")
    fig = plt.figure(figsize=(3.49, 2.35), dpi=400)
    left, right = fig.add_axes([0.135, 0.20, 0.36, 0.70]), fig.add_axes([0.635, 0.20, 0.345, 0.70])
    for key, (name, color) in SHOWN.items():
        y = table.loc[key, [f"cpu_{h}" for h in THREADS]].values.astype(float)
        left.plot(THREADS, y, marker="o", ms=2.6, lw=1.0, color=color, label=name)
        left.scatter(THREADS[int(y.argmin())], y.min(), s=30, facecolors="none", edgecolors=color, lw=0.9)
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set_xticks(THREADS, THREADS)
    left.set_xlabel("CPU threads", fontsize=6.2, labelpad=1.5)
    left.set_ylabel("latency (ms)", fontsize=6.2, labelpad=2)
    left.set_title("(a) thread scaling", fontsize=6.6, pad=2.5)
    left.legend(fontsize=4.9, frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.33), handlelength=1.1,
                borderaxespad=0.15, labelspacing=0.2)
    right.axhspan(3, 8, color="#1b7837", alpha=0.13, zorder=0)
    right.text(0.56, 3.25, "declared band $s\\in[3,8]$", fontsize=4.9, color="#1b7837", va="bottom")
    for x, column in ((1, "factor_1"), (2, "factor_4")):
        f = table[column].values
        right.scatter(x + np.random.default_rng(0).normal(0, 0.045, len(f)), f, s=7, color="#2166ac", alpha=0.75, zorder=3, linewidths=0)
        right.plot([x - 0.22, x + 0.22], [np.median(f)] * 2, color="#b2182b", lw=1.4, zorder=4)
        right.text(x, np.median(f) + 0.55, f"{np.median(f):.2f}", fontsize=5.2, color="#b2182b", ha="center", fontweight="bold")
    right.set_xlim(0.5, 2.5)
    right.set_xticks([1, 2], ["1 thread", "4 threads"], fontsize=5.4)
    right.set_ylabel("device/desktop factor", fontsize=6.2, labelpad=2)
    right.set_title("(b) factor validation", fontsize=6.6, pad=2.5)
    for ax in (left, right):
        ax.tick_params(labelsize=5.4, length=2, pad=1.2)
        ax.grid(True, which="both", ls=":", alpha=0.3, lw=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS / "fig8_on_device.pdf", bbox_inches="tight", pad_inches=0.01)
    print("results/fig8_on_device.pdf")


if __name__ == "__main__":
    main()
