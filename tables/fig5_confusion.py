"""Fig. 5: query style against retrieved neighbor style, as lift over chance.

Input: results/fig5_lift.csv, written by table4_styles.py. The color is defined on the
logarithm of the lift, with the neutral point at chance (1x).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from common import RESULTS


def main():
    lift = pd.read_csv(RESULTS / "fig5_lift.csv", index_col=0)
    names = [n.replace("Smiling faces", "Smiling") for n in lift.columns]
    fig = plt.figure(figsize=(3.49, 2.62), dpi=400)
    ax = fig.add_axes([0.235, 0.30, 0.60, 0.62])
    norm = TwoSlopeNorm(vmin=np.log10(0.08), vcenter=0.0, vmax=np.log10(300))
    image = ax.imshow(np.log10(np.clip(lift.values, 0.08, None)), cmap="RdBu_r", norm=norm)
    for (i, j), v in np.ndenumerate(lift.values):
        text = "–" if v < 0.1 else (f"{v:.0f}" if v >= 10 else f"{v:.1f}")
        ax.text(j, i, text, ha="center", va="center", fontsize=4.6, fontweight="bold" if i == j else "normal",
                color="white" if v >= 40 or v <= 0.13 else "#111111")
    ax.set_xticks(range(9), names, fontsize=5, rotation=42, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(9), names, fontsize=5)
    ax.tick_params(length=1.6, pad=1.2)
    ax.set_xlabel("retrieved neighbor style", fontsize=5.8, labelpad=2.5)
    ax.set_ylabel("query style", fontsize=5.8, labelpad=2.5)
    bar = fig.colorbar(image, cax=fig.add_axes([0.845, 0.30, 0.026, 0.62]), ticks=np.log10([0.1, 1, 10, 100]))
    bar.ax.set_yticklabels(["0.1×", "chance", "10×", "100×"], fontsize=4.8)
    bar.ax.tick_params(length=1.4, pad=1.2)
    fig.savefig(RESULTS / "fig5_styles.pdf", bbox_inches="tight", pad_inches=0.015)
    print("results/fig5_styles.pdf")


if __name__ == "__main__":
    main()
