"""Fig. 6: one query of each style with its first five eligible neighbors, and a contrast query
without any neighbor of its style -> work/figures/fig6_grid.pdf

The query of each row is selected in a fixed order: largest share of same-style neighbors among
the first seven, then of the same subtype, then larger resolution (the smaller of its shorter
side and the median of those of its neighbors, at least 105 px). The contrast query is the
Teotihuacan query of highest resolution among those with P@10 = 0. The neighbors are those of
Table IV. Needs the catalog and the output of pipeline/.
"""
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from figurines.catalog import STYLES, codes, read_catalog
from figurines.config import WORK
from figurines.inventory import digits, written_number

NAMES = {"smiling_faces": "Smiling faces", "remojadas": "Remojadas", "chupicuaro": "Chupícuaro", "colima": "Colima", "jaina": "Jaina",
         "teotihuacan": "Teotihuacan", "tlatilco": "Tlatilco", "xochitecatl": "Xochitécatl", "mezcala": "Mezcala"}
SUBTYPES = {"remojadas": ("long-nosed god", r"NARIGUDO"), "colima": ("dogs", r"\bPERR"), "teotihuacan": ("heads", r"CABEZA|MASCARA|ROSTRO"),
            "mezcala": ("penates", r"PENATE")}
K, SHOWN, COMPARED, SMALLEST = 10, 5, 7, 105
GREEN, AMBER, GRAY = "#1b7837", "#d9a441", "#c9c9c9"


catalog = read_catalog()
table, lists = codes(catalog), pd.read_csv(WORK / "neighbors.csv")
boxes = pd.concat([pd.read_csv(WORK / s / "boxes.csv").assign(subset=s) for s in ("corpus", "query")])
side_of = dict(zip(zip(boxes.subset, boxes.crop), np.minimum(boxes.x2 - boxes.x1, boxes.y2 - boxes.y1)))


def record_of(crop):
    return digits(written_number(crop))


def eligible(row):
    """First K neighbors with catalog record and another inventory number: (crop, record, cosine)."""
    out, own = [], record_of(row.query)
    for j in range(1, 51):
        crop = getattr(row, f"n{j}")
        record = record_of(crop)
        if record in table.index and record != own:
            out.append((crop, record, getattr(row, f"s{j}")))
        if len(out) == K:
            break
    return out


def resolution(row, neighbors):
    return min(side_of["query", row.query], float(np.median([side_of["corpus", crop] for crop, *_ in neighbors])))


def select():
    rows, record = [], lists["query"].map(record_of)
    for style in STYLES:
        members = set(table.index[table[f"style_{style}"] == 1])
        label, pattern = SUBTYPES.get(style, ("", ""))
        subtype = {r for r in members if re.search(pattern, catalog.Nombre_o_tema[r])} or members
        candidates = []
        for row in lists[record.isin(subtype)].itertuples():
            v = eligible(row)[:COMPARED]
            if len(v) == COMPARED:
                candidates.append((round(np.mean([r in members for _, r, _ in v]), 2), round(np.mean([r in subtype for _, r, _ in v]), 2),
                                   resolution(row, v), -row.Index, row))
        best = max([c for c in candidates if c[2] >= SMALLEST] or candidates, key=lambda c: c[:4])[-1]
        rows.append((style, label, best, eligible(best)))
    members, candidates = set(table.index[table.style_teotihuacan == 1]), []
    for row in lists[record.isin(members)].itertuples():
        v = eligible(row)
        if v and not any(r in members for _, r, _ in v):
            candidates.append((resolution(row, v[:SHOWN]), -row.Index, row))
    contrast = max(candidates, key=lambda c: c[:2])[-1]
    return rows + [("teotihuacan", "contrast: no neighbor of the style (P@10 = 0)", contrast, eligible(contrast))]


def square(subset, crop, side=360):
    image = Image.open(WORK / subset / "crops" / f"{crop}.png").convert("RGB")
    pixels, scale = np.asarray(image), side / max(image.size)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]]).reshape(-1, 3)
    image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.LANCZOS)
    out = Image.new("RGB", (side, side), tuple(int(x) for x in np.median(border, axis=0)))
    out.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return out


def draw(rows):
    width, gap, space, label, header, footer, per_block = 7.16, 0.26, 0.22, 0.155, 0.115, 0.175, 5
    block = (width - gap) / 2
    cell = block / (1 + space + SHOWN)
    height = header + per_block * (cell + label) + footer
    fig = plt.figure(figsize=(width, height), dpi=500)
    traditions = [c for c in table.columns if c.startswith("tradition_")]
    italic = dict(fontsize=5, ha="center", va="top", color="#555555", style="italic")
    for i, (style, subtype, row, neighbors) in enumerate(rows):
        left, top = i // per_block * (block + gap), height - header - i % per_block * (cell + label)
        y, name, own = top - label - cell, NAMES[style], record_of(row.query)
        fig.text((left + 0.01) / width, (top - 0.02) / height, name, fontsize=5.6, fontweight="bold", va="top", color="#222222")
        fig.text((left + 0.07 + 0.052 * len(name)) / width, (top - 0.026) / height, subtype, fontsize=4.9, va="top", color="#666666")
        for j, (crop, record, cosine) in enumerate([(row.query, own, None)] + neighbors[:SHOWN]):
            x = left + (0 if j == 0 else (space + j) * cell)
            ax = fig.add_axes([x / width, y / height, cell / width, cell / height])
            ax.imshow(square("corpus" if j else "query", crop))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                color, line = "#222222", 1.1
            elif table[f"style_{style}"][record]:
                color, line = GREEN, 1.6
            elif (table.loc[record, traditions].astype(bool) & table.loc[own, traditions].astype(bool)).any():
                color, line = AMBER, 1.6
            else:
                color, line = GRAY, 1.0
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(line)
            if j:
                ax.text(0.97, 0.03, f"{cosine:.2f}", transform=ax.transAxes, fontsize=4, color="#333333", ha="right", va="bottom",
                        bbox=dict(fc="white", ec="none", alpha=0.72, pad=0.6))
    for b in (0, 1):
        left = b * (block + gap)
        fig.text((left + cell / 2) / width, 1 - 0.01 / height, "query", **italic)
        fig.text((left + (1 + space + SHOWN / 2) * cell) / width, 1 - 0.01 / height, f"top-{SHOWN} results", **italic)
    legend, x = fig.add_axes([0, 0, 1, (footer - 0.05) / height]), 0.02
    legend.set_xlim(0, width)
    legend.set_ylim(0, 1)
    legend.axis("off")
    for color, text, line in ((GREEN, "same style", 1.6), (AMBER, "same tradition, other style", 1.6), (GRAY, "neither", 1.0)):
        legend.add_patch(Rectangle((x, 0.2), 0.085, 0.6, fc="none", ec=color, lw=line))
        legend.text(x + 0.115, 0.5, text, fontsize=5, va="center", color="#444444")
        x += 0.275 + 0.033 * len(text)
    (WORK / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(WORK / "figures/fig6_grid.pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")


if __name__ == "__main__":
    selected = select()
    for style, _, row, neighbors in selected:
        print(f"{NAMES[style]:14s} {row.query:24s} {' '.join(crop for crop, *_ in neighbors[:SHOWN])}")
    draw(selected)
