"""E6: latency of encoding one query and of searching the index on the desktop proxy
-> e6_encoder_latency.json

Batch 1, 10 warm-up and 50 timed runs; median and quartiles. Encoding is timed on the GPU and
on the CPU with four threads; the search is the inner product with every corpus descriptor.
"""
import json
import time

import numpy as np
import timm
import torch

from figurines.config import ENCODER, ENCODER_SIDE, MEASURED, WORK
from figurines.device import best_device


def measure(run, warm_up=10, runs=50):
    for _ in range(warm_up):
        run()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        run()
        times.append(1000 * (time.perf_counter() - start))
    return [round(float(np.percentile(times, q)), 1) for q in (50, 25, 75)]


def main():
    torch.set_num_threads(4)
    model, x = timm.create_model(ENCODER, pretrained=True, num_classes=0).eval(), torch.randn(1, 3, ENCODER_SIDE, ENCODER_SIDE)
    out = dict(unit="ms", order=["median", "p25", "p75"], encoder=f"{ENCODER}, {ENCODER_SIDE} px, batch 1", torch=torch.__version__)
    with torch.no_grad():
        out["cpu_4_threads"] = measure(lambda: model(x))
        device = best_device()
        if device != "cpu":
            model, x = model.to(device), x.to(device)
            wait = torch.mps.synchronize if device == "mps" else torch.cuda.synchronize
            out[f"gpu_{device}"] = measure(lambda: (model(x), wait()))
    corpus = np.load(WORK / "corpus/descriptors.npy")
    query = corpus[0].copy()
    out["exhaustive_search"] = measure(lambda: np.argpartition(-(corpus @ query), 10)[:10])
    MEASURED.mkdir(parents=True, exist_ok=True)
    (MEASURED / "e6_encoder_latency.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
