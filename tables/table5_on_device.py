"""Table V and the figures of Section V-F (E6): latency on the Galaxy Tab S9.

Each configuration was timed with 10 warm-up and 50 timed runs; `median_ms` is the median.
The factor is the device/desktop ratio with the same number of threads.
"""
import numpy as np
import pandas as pd

from common import read, save_json, save_latex, save_table

MODELS = {"yolo26s": "YOLO26s", "yolo11s": "YOLO11s", "yolov8s": "YOLOv8s", "u2netp": r"U\textsuperscript{2}-Netp"}
FORMATS = ["onnx_fp32_320", "onnx_fp32_480", "onnx_fp32_640", "onnx_fp16_640"]
THREADS = (1, 2, 4, 8)


def quadratic_fit(side, latency):
    """Least squares fit of t(r) = t0 + kappa r^2 and its R^2."""
    design = np.stack([np.ones(len(side)), side**2], axis=1)
    (t0, kappa), *_ = np.linalg.lstsq(design, latency, rcond=None)
    residual = latency - design @ [t0, kappa]
    return t0, kappa, 1 - (residual**2).sum() / ((latency - latency.mean()) ** 2).sum()


def main():
    runs, desktop = read("e6_tablet_runs.csv"), read("e6_desktop_reference.csv")
    latency = runs.pivot(index="model", columns="setting", values="median_ms")
    reference = desktop.pivot(index="model", columns="threads", values="median_ms")
    size = runs.groupby("model").size_mb.first()
    rows, tex = [], []
    for model, name in MODELS.items():
        for fmt in FORMATS:
            key = f"{model}__{fmt}"
            if key not in latency.index:
                continue
            t = {h: latency.loc[key, f"cpu_{h}h"] for h in THREADS}
            nnapi, best = latency.loc[key].get("nnapi"), min(t, key=t.get)
            rows.append(dict(model=key, size_mb=size[key], **{f"cpu_{h}": t[h] for h in THREADS}, nnapi=nnapi,
                             fastest_threads=best, factor_1=t[1] / reference.loc[key, 1], factor_4=t[4] / reference.loc[key, 4]))
            cells = [(r"\textbf{%.1f}" if h == best else "%.1f") % t[h] for h in THREADS]
            precision, side = fmt.split("_")[1:]
            tex.append(f"{name} & {precision.upper()} {side} & {size[key]:.1f} & " + " & ".join(cells)
                       + f" & {'n/s' if pd.isna(nnapi) else format(nnapi, '.1f')} & {rows[-1]['factor_4']:.2f} " + r"\\")
        tex.append(r"\addlinespace[1pt]")
    table = pd.DataFrame(rows)
    save_table(table.round(3), "table5")
    save_latex(tex[:-1], "table5")
    print(table.round(2).to_string(index=False))

    t = table.set_index("model")
    seg, d320, d640 = t.cpu_4["u2netp__onnx_fp32_320"], t.cpu_4["yolo26s__onnx_fp32_320"], t.cpu_4["yolo26s__onnx_fp32_640"]
    fits = {}
    for where, column in ((f"device, {h} threads", f"cpu_{h}") for h in THREADS):
        for model in ("yolo26s", "yolo11s", "yolov8s"):
            y = np.array([t[column][f"{model}__onnx_fp32_{r}"] for r in (320, 480, 640)])
            t0, kappa, r2 = quadratic_fit(np.array([320.0, 480.0, 640.0]), y)
            fits[f"{model}, {where}"] = dict(t0_ms=round(t0, 2), kappa=float(f"{kappa:.3g}"), r2=round(r2, 4), ratio_640_320=round(y[2] / y[0], 2))
    exports = read("e1_desktop_exports.csv").query("export.str.startswith('onnx_fp32')", engine="python")
    for model, part in exports.groupby("model"):
        part = part.sort_values("input_px")
        t0, kappa, r2 = quadratic_fit(part.input_px.values.astype(float), part.total_ms.values)
        fits[f"{model}, desktop"] = dict(t0_ms=round(t0, 2), kappa=float(f"{kappa:.3g}"), r2=round(r2, 4),
                                         ratio_640_320=round(part.total_ms.iloc[-1] / part.total_ms.iloc[0], 2))
    # Numerical parity: the device received the same input bytes as the desktop.
    parity = runs.merge(read("e6_output_reference.csv"), on="model", suffixes=("", "_desktop")).dropna(subset=["output_sum"])
    relative = (parity.output_sum - parity.output_sum_desktop).abs() / parity.output_sum_desktop.abs()
    out = dict(
        fastest_at_4_threads=int((table.fastest_threads == 4).sum()), configurations=len(table),
        speedup_1_to_4=[round(float((table.cpu_1 / table.cpu_4).min()), 2), round(float((table.cpu_1 / table.cpu_4).max()), 2)],
        factor_4_threads=dict(median=round(float(table.factor_4.median()), 2), range=[round(float(table.factor_4.min()), 2), round(float(table.factor_4.max()), 2)]),
        factor_1_thread_median=round(float(table.factor_1.median()), 2),
        detection_plus_segmentation_ms={"320 px": round(d320 + seg, 1), "640 px": round(d640 + seg, 1)},
        frames_per_second={"320 px": round(1000 / d320, 1), "640 px": round(1000 / d640, 1)},
        fp16_against_fp32_at_640={m: round(100 * (t.cpu_4[f"{m}__onnx_fp16_640"] / t.cpu_4[f"{m}__onnx_fp32_640"] - 1), 1) for m in ("yolo26s", "yolo11s", "yolov8s")},
        nnapi_not_supported=int(table.nnapi.isna().sum()), parity_within_1e3=f"{int((relative < 1e-3).sum())} of {len(parity)}",
        temperature_c=[float(runs.temp_start_c.min()), float(runs.temp_end_c.max())], latency_fits=fits)
    save_json(out, "section5f")
    for k, v in out.items():
        print(k, "->", v)


if __name__ == "__main__":
    main()
