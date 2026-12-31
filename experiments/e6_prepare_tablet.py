"""E6: files for the tablet and desktop reference measured with the protocol of the tablet
-> work/tablet/{models,inputs}/, e6_desktop_reference.csv, e6_output_reference.csv

Only session.run is timed: 10 warm-up and 50 timed runs, on an input tensor stored on disk, so
that the application reads the same bytes. The 13 models are taken from work/exports/ (see
e1_export_detectors.py) or, if it does not exist, from models/, plus U2-Netp from rembg.
"""
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from figurines.config import MODELS, WORK, save

WARM_UP, RUNS, THREADS, SEED = 10, 50, (1, 4), 1234
TABLET = WORK / "tablet"


def fixed_input(side):
    path = TABLET / "inputs" / f"input_{side}.bin"
    if not path.exists():
        np.random.default_rng(SEED).random((1, 3, side, side), dtype=np.float32).tofile(path)
    return np.fromfile(path, dtype=np.float32).reshape(1, 3, side, side)


def measure(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    start = time.perf_counter()
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    load, entry = 1000 * (time.perf_counter() - start), session.get_inputs()[0]
    feed, times = {entry.name: fixed_input(entry.shape[-1])}, []           # all the models have a fixed input size
    for _ in range(WARM_UP):
        session.run(None, feed)
    for _ in range(RUNS):
        start = time.perf_counter()
        output = session.run(None, feed)
        times.append(1000 * (time.perf_counter() - start))
    p25, median, p75 = np.percentile(times, [25, 50, 75])
    row = dict(model=path.stem, threads=threads, size_mb=round(path.stat().st_size / 1e6, 2), load_ms=round(load, 1), median_ms=round(median, 3),
               p25_ms=round(p25, 3), p75_ms=round(p75, 3), min_ms=round(min(times), 3), max_ms=round(max(times), 3), n=RUNS,
               input_shape="x".join(map(str, entry.shape)))
    first = np.asarray(output[0], dtype=np.float64)
    signature = dict(model=path.stem, output_shape="x".join(map(str, first.shape)), output_sum=first.sum(), output_mean=first.mean(), output_min=first.min(),
                     output_max=first.max(), sha1_first_1000=hashlib.sha1(np.round(first.ravel()[:1000], 4).tobytes()).hexdigest()[:16])
    return row, signature


def main():
    for name in ("models", "inputs"):
        (TABLET / name).mkdir(parents=True, exist_ok=True)
    for path in (WORK / "exports" if (WORK / "exports").exists() else MODELS).glob("*__onnx_*.onnx"):
        shutil.copy(path, TABLET / "models" / path.name)
    u2netp = TABLET / "models/u2netp__onnx_fp32_320.onnx"
    if not u2netp.exists():
        shutil.copy(Path.home() / ".u2net/u2netp.onnx", u2netp)
    results = [(measure(p, threads), threads) for p in sorted((TABLET / "models").glob("*.onnx")) for threads in THREADS]
    save(pd.DataFrame([row for (row, _), _ in results]), "e6_desktop_reference.csv")
    save(pd.DataFrame([signature for (_, signature), threads in results if threads == THREADS[0]]), "e6_output_reference.csv")


if __name__ == "__main__":
    main()
