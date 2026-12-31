"""Figs. 2 and 3: the online stage on one query photograph, and the local explanation of one of
its neighbors -> work/figures/fig2_query.pdf, fig3_explanation.pdf

    python figures/fig2_fig3_query.py photograph.jpg --weights work/detectors/yolo26s/weights/best.pt [--rank 3]

Needs the photographs of the collection and the index built by pipeline/. The paper shows the
third neighbor because it belongs to the same type as the query. The percentile of f comes
from the similarity-conditioned reference set of E5.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path
from PIL import Image

from figurines.config import ENCODER_SIDE, FOREGROUND_SHARE, GRAY, GRAY_TOLERANCE, MARGIN, ROOT, WORK
from figurines.detection import Detector
from figurines.encoder import Encoder, pad_to_square
from figurines.images import open_upright
from figurines.search import top_k
from figurines.segmentation import Segmenter
from figurines.spatial import fit_similarity, fraction, mutual_correspondences

GREEN, BLUE, DARK, WIDTH, SHOWN = "#1b7837", "#2166ac", "#444444", 3.49, 3
OUT = WORK / "figures"


def clean(ax, color="#bbbbbb", width=0.6):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(width)


def query_figure(photograph, box, confidence, crop, descriptor, neighbors, corpus_size):
    height, top_h, low_h, top_y, low_y = 2.82, 0.85, 0.90, 1.72, 0.42
    fig = plt.figure(figsize=(WIDTH, height), dpi=400)
    axes = lambda x, y, w, h: fig.add_axes([x / WIDTH, y / height, w / WIDTH, h / height])
    x1, y1, x2, y2 = box
    widths = [top_h * photograph.width / photograph.height] * 2 + [top_h * crop.width / crop.height]
    x, top = (WIDTH - sum(widths) - 0.32) / 2, []
    for w, image, title in zip(widths, (photograph, photograph, crop),
                               ("(a) query photograph", f"(b) detection  {confidence:.2f}", "(c) segmentation")):
        ax = axes(x, top_y, w, top_h)
        ax.imshow(image)
        clean(ax)
        ax.set_title(title, fontsize=5.8, pad=2)
        top.append(ax)
        x += w + 0.16
    w, h = (x2 - x1) / (1 + 2 * MARGIN), (y2 - y1) / (1 + 2 * MARGIN)          # box without the margin
    top[1].add_patch(Rectangle((x1 + MARGIN * w, y1 + MARGIN * h), w, h, fill=False, ec=GREEN, lw=1.1))
    top[1].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=GREEN, lw=0.55, ls=(0, (2, 1.6))))

    vector, limit = axes(0.30, low_y, 0.30, low_h), np.abs(descriptor).max()
    vector.imshow(descriptor.reshape(-1, 16), cmap="RdBu_r", aspect="auto", vmin=-limit, vmax=limit)
    clean(vector)
    vector.set_title("(d) $z_q$", fontsize=5.8, pad=2)
    vector.set_xlabel("$D$ values", fontsize=5, labelpad=1.2, color=DARK)
    x, first = 0.86, None
    for j, (image, cosine) in enumerate(neighbors[:SHOWN]):
        w, color = low_h * image.width / image.height, BLUE if j == 0 else "#bbbbbb"
        ax = axes(x, low_y, w, low_h)
        ax.imshow(image)
        clean(ax, color, 1.1 if j == 0 else 0.6)
        ax.set_xlabel(f"{cosine:.3f}", fontsize=5.2, labelpad=1.2, color=BLUE if j == 0 else DARK)
        if j == 1:
            ax.set_title(f"(e) top {SHOWN} of {corpus_size:,} (cosine similarity)", fontsize=5.8, pad=2)
        first = first or ax
        x += w + 0.06

    def arrow(a, b, label=None):
        p, q = a.get_position(), b.get_position()
        y = (p.y0 + p.y1) / 2
        fig.patches.append(FancyArrowPatch((p.x1 + 0.004, y), (q.x0 - 0.004, y), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=5, lw=0.7, color="#666666", shrinkA=0, shrinkB=0))
        if label:
            fig.text((p.x1 + q.x0) / 2, y + 0.03, label, fontsize=4.6, color=DARK, ha="center")

    arrow(top[0], top[1])
    arrow(top[1], top[2], "crop")
    arrow(vector, first, "cosine")
    p, q = top[2].get_position(), vector.get_position()
    xa, xb, y, r = (p.x0 + p.x1) / 2, (q.x0 + q.x1) / 2, 1.555 / height, 0.022          # from (c) to (d), between the two rows
    elbow = Path([(xa, p.y0 - 0.008), (xa, y + r), (xa, y), (xa - r, y), (xb + r, y), (xb, y), (xb, y - r), (xb, q.y1 + 0.042)], [1, 2, 3, 3, 2, 3, 3, 2])
    fig.patches.append(FancyArrowPatch(path=elbow, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=5, lw=0.7, color="#666666", shrinkA=0, shrinkB=0))
    fig.text((xa + xb) / 2, y + 0.008, "encoder", fontsize=4.8, color=DARK, ha="center", va="bottom")
    fig.savefig(OUT / "fig2_query.pdf", bbox_inches="tight", pad_inches=0.01)


def heat_map(square, similarity, grid, opacity=0.60):
    """Maximum similarity of each patch, over the foreground of the image."""
    pixels = np.asarray(square).astype("float32")
    step = square.width // grid
    differs = (np.abs(pixels - GRAY[0]).max(axis=2) > GRAY_TOLERANCE).astype("float32")
    share = differs[:grid * step, :grid * step].reshape(grid, step, grid, step).mean(axis=(1, 3))
    h, inside = similarity.reshape(grid, grid), share > FOREGROUND_SHARE
    h = ((h - h[inside].min()) / (h[inside].max() - h[inside].min() + 1e-8)).clip(0, 1)
    enlarge = lambda a: np.asarray(Image.fromarray((a.clip(0, 1) * 255).astype("uint8")).resize(square.size, Image.BICUBIC)) / 255
    alpha = (enlarge(share) * opacity)[..., None]
    return Image.fromarray(((1 - alpha) * pixels + alpha * colormaps["turbo"](enlarge(h))[..., :3] * 255).clip(0, 255).astype("uint8"))


def explanation_figure(squares, maps, a, b, inlier, summary):
    height, gap, side = 2.75, 60, ENCODER_SIDE
    fig, x = plt.figure(figsize=(WIDTH, height), dpi=400), (WIDTH - 4 * 0.74 - 3 * 0.07) / 2
    for image, title in zip((*squares, *maps), ("(a) query", "(b) neighbor", "(c) max. corresp.", "(d) max. corresp.")):
        ax = fig.add_axes([x / WIDTH, 1.72 / height, 0.74 / WIDTH, 0.74 / height])
        ax.imshow(image)
        clean(ax)
        ax.set_title(title, fontsize=5.2, pad=1.8)
        x += 0.81
    pair = Image.new("RGB", (2 * side + gap, side), "white")
    pair.paste(squares[0], (0, 0))
    pair.paste(squares[1], (side + gap, 0))
    width = 2 * 1.15 + 0.16
    ax = fig.add_axes([(WIDTH - width) / 2 / WIDTH, 0.40 / height, width / WIDTH, 1.15 / height])
    ax.imshow(pair)
    clean(ax)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for group, color, line, opacity in ((~inlier, "#9a9a9a", 0.22, 0.28), (inlier, BLUE, 0.30, 0.85)):
        for i in np.flatnonzero(group):
            ax.plot([a[i, 0] * side, side + gap + b[i, 0] * side], [a[i, 1] * side, b[i, 1] * side], color=color, lw=line, alpha=opacity, solid_capstyle="round")
    ax.set_xlim(0, 2 * side + gap)
    ax.set_ylim(side, 0)
    ax.set_title("(e) mutual nearest neighbor matches", fontsize=5.2, pad=1.8)
    ax.set_xlabel(summary, fontsize=4.8, labelpad=1.5, color=DARK)
    fig.savefig(OUT / "fig3_explanation.pdf", bbox_inches="tight", pad_inches=0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photograph")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--rank", type=int, default=3, help="neighbor explained in Fig. 3")
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    corpus, descriptors, encoder = pd.read_csv(WORK / "corpus/boxes.csv"), np.load(WORK / "corpus/descriptors.npy"), Encoder()

    photograph = open_upright(a.photograph)
    *box, confidence = Detector(a.weights)(photograph)[0]
    crop = Segmenter()(photograph.crop(box))
    z = encoder.descriptors([crop])
    index, cosine = top_k(descriptors, z, max(a.rank, SHOWN))
    image = lambda i: Image.open(WORK / "corpus/crops" / f"{corpus.crop[i]}.png").convert("RGB")
    query_figure(photograph, box, confidence, crop, z[0], [(image(i), c) for i, c in zip(index[0], cosine[0])], len(corpus))

    neighbor = image(index[0][a.rank - 1])
    query_patches, neighbor_patches = encoder.patches([crop, neighbor])
    grid = int(round(len(query_patches[0]) ** 0.5))
    p, q = mutual_correspondences(query_patches, neighbor_patches, grid)
    inliers, n, inlier, scale, rotation = fit_similarity(p, q, np.random.default_rng(42), grid)
    f, similarity = fraction(inliers, n), query_patches[0] @ neighbor_patches[0].T
    reference = pd.read_csv(ROOT / "measurements/e5_reference_pairs.csv.gz").query("set == 'similarity_conditioned'")
    f_reference = np.where(reference.mutual < 4, 0, reference.inliers / reference.mutual.clip(lower=1))
    print(f"neighbor {a.rank}: cosine {cosine[0][a.rank - 1]:.3f}, {n} correspondences, f = {f:.3f}, percentile {100 * (f_reference < f).mean():.1f}")
    squares = pad_to_square(crop), pad_to_square(neighbor)
    maps = heat_map(squares[0], similarity[:, neighbor_patches[1]].max(axis=1), grid), heat_map(squares[1], similarity[query_patches[1]].max(axis=0), grid)
    explanation_figure(squares, maps, p, q, inlier, f"{n} mutual correspondences; {inliers} consistent with a single similarity transform\n"
                                                    f"(inlier fraction {f:.2f}; scale {scale:.2f}, rot. {rotation:+.1f}°)")


if __name__ == "__main__":
    main()
